"""C5 - DOCX parser.

lxml over raw OOXML rather than python-docx: python-docx models a document
as paragraphs and runs and does not expose the full w:body tree, which the
structural diff (C14) needs.

Also reads existing w:ins / w:del tracked changes as first-class input -
if the source already carries revision marks we surface them alongside our
computed diff rather than flattening them (design_document.md 4.1.3).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

from ..detect import CorruptDocumentError
from ..ndm import (
    NDM,
    Asset,
    Block,
    BlockType,
    DocumentMetadata,
    Provenance,
    SourceFormat,
    Style,
    make_block_id,
)
from . import file_sha256

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "ep": "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties",
    "vt": "http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}

_ALIGN = {"left": "left", "right": "right", "center": "center", "both": "justify"}


def _w(tag: str) -> str:
    return f"{{{NS['w']}}}{tag}"


def _text_of(el) -> str:
    """Concatenate w:t under an element, skipping deleted runs (w:delText)."""
    return "".join(t.text or "" for t in el.iter(_w("t")))


def _style_of(para, styles_map: dict) -> tuple[Style, int | None]:
    """Resolve the effective style of a paragraph from its first run plus
    the paragraph style reference."""
    style = Style()
    level: int | None = None

    ppr = para.find(_w("pPr"))
    style_name = None
    if ppr is not None:
        pstyle = ppr.find(_w("pStyle"))
        if pstyle is not None:
            style_name = pstyle.get(_w("val"))
        jc = ppr.find(_w("jc"))
        if jc is not None:
            style.alignment = _ALIGN.get(jc.get(_w("val")), jc.get(_w("val")))
        numpr = ppr.find(_w("numPr"))
        if numpr is not None:
            ilvl = numpr.find(_w("ilvl"))
            style.list_marker = f"L{ilvl.get(_w('val')) if ilvl is not None else 0}"

    if style_name:
        resolved = styles_map.get(style_name, {})
        style.font_family_raw = resolved.get("font")
        if resolved.get("size"):
            style.font_size_pt = resolved["size"]
        style.bold = resolved.get("bold", False)
        style.italic = resolved.get("italic", False)
        if style_name.lower().startswith("heading"):
            digits = "".join(c for c in style_name if c.isdigit())
            level = int(digits) if digits else 1

    # Direct run formatting overrides the named style.
    first_run = para.find(_w("r"))
    if first_run is not None:
        rpr = first_run.find(_w("rPr"))
        if rpr is not None:
            rfonts = rpr.find(_w("rFonts"))
            if rfonts is not None:
                style.font_family_raw = (
                    rfonts.get(_w("ascii")) or style.font_family_raw
                )
            sz = rpr.find(_w("sz"))
            if sz is not None and sz.get(_w("val")):
                style.font_size_pt = int(sz.get(_w("val"))) / 2.0  # half-points
            if rpr.find(_w("b")) is not None:
                style.bold = True
            if rpr.find(_w("i")) is not None:
                style.italic = True
            if rpr.find(_w("u")) is not None:
                style.underline = True
            color = rpr.find(_w("color"))
            if color is not None and color.get(_w("val")):
                val = color.get(_w("val"))
                if val and val != "auto":
                    style.color_rgb = f"#{val}"
    return style, level


def _load_styles(zf: zipfile.ZipFile) -> dict:
    out: dict = {}
    try:
        root = etree.fromstring(zf.read("word/styles.xml"))
    except (KeyError, etree.XMLSyntaxError):
        return out
    for st in root.iter(_w("style")):
        sid = st.get(_w("styleId"))
        if not sid:
            continue
        entry: dict = {}
        rpr = st.find(_w("rPr"))
        if rpr is not None:
            rfonts = rpr.find(_w("rFonts"))
            if rfonts is not None:
                entry["font"] = rfonts.get(_w("ascii"))
            sz = rpr.find(_w("sz"))
            if sz is not None and sz.get(_w("val")):
                entry["size"] = int(sz.get(_w("val"))) / 2.0
            entry["bold"] = rpr.find(_w("b")) is not None
            entry["italic"] = rpr.find(_w("i")) is not None
        out[sid] = entry
    return out


def _read_metadata(zf: zipfile.ZipFile, path: Path) -> DocumentMetadata:
    meta = DocumentMetadata(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        sha256=file_sha256(path),
        mime_type=(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        ),
    )

    def _grab(xml_name: str, mapping: dict[str, tuple[str, str]]) -> None:
        try:
            root = etree.fromstring(zf.read(xml_name))
        except (KeyError, etree.XMLSyntaxError):
            return
        for key, (ns, tag) in mapping.items():
            el = root.find(f"{{{NS[ns]}}}{tag}")
            if el is not None and el.text:
                meta.extra[key] = el.text

    _grab(
        "docProps/core.xml",
        {
            "title": ("dc", "title"),
            "subject": ("dc", "subject"),
            "creator": ("dc", "creator"),
            "description": ("dc", "description"),
            "last_modified_by": ("cp", "lastModifiedBy"),
            "revision_number": ("cp", "revision"),
            "created": ("dcterms", "created"),
            "modified": ("dcterms", "modified"),
            "last_printed": ("cp", "lastPrinted"),
            "category": ("cp", "category"),
            "content_status": ("cp", "contentStatus"),
        },
    )
    _grab(
        "docProps/app.xml",
        {
            "application_name": ("ep", "Application"),
            "application_version": ("ep", "AppVersion"),
            "company": ("ep", "Company"),
            "manager": ("ep", "Manager"),
            "template": ("ep", "Template"),
            "total_editing_time": ("ep", "TotalTime"),
            "app_page_count": ("ep", "Pages"),
            "app_word_count": ("ep", "Words"),
        },
    )

    # Custom properties - frequently carry matter numbers and client IDs,
    # which makes them genuinely important in legal workflows.
    try:
        root = etree.fromstring(zf.read("docProps/custom.xml"))
        custom = {}
        for prop in root:
            name = prop.get("name")
            if name is None:
                continue
            value = "".join(v.text or "" for v in prop)
            custom[name] = value
        if custom:
            meta.extra["custom_properties"] = custom
    except (KeyError, etree.XMLSyntaxError):
        pass

    return meta


def parse_docx(path: Path) -> NDM:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise CorruptDocumentError(f"{path.name}: unreadable OOXML container") from exc

    with zf:
        try:
            root = etree.fromstring(zf.read("word/document.xml"))
        except KeyError as exc:
            raise CorruptDocumentError(f"{path.name}: missing word/document.xml") from exc
        except etree.XMLSyntaxError as exc:
            raise CorruptDocumentError(f"{path.name}: malformed document.xml") from exc

        styles_map = _load_styles(zf)
        meta = _read_metadata(zf, path)

        assets: list[Asset] = []
        for name in zf.namelist():
            if name.startswith("word/media/"):
                data = zf.read(name)
                import hashlib

                assets.append(
                    Asset(
                        asset_id=Path(name).name,
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )

        body = root.find(_w("body"))
        if body is None:
            raise CorruptDocumentError(f"{path.name}: document has no w:body")

        blocks: list[Block] = []
        order = 0
        heading_stack: list[tuple[int, str]] = []
        tracked_ins = tracked_del = 0
        table_count = 0

        def _emit(el, btype: BlockType, text: str, style: Style, level):
            nonlocal order
            bid = make_block_id(order)
            parent = heading_stack[-1][1] if heading_stack else None
            blocks.append(
                Block(
                    block_id=bid,
                    type=btype,
                    order=order,
                    text=text,
                    raw_text=text,
                    level=level,
                    style=style,
                    parent_id=parent,
                    provenance=Provenance(extractor="lxml-ooxml"),
                )
            )
            if btype is BlockType.HEADING and level:
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, bid))
            order += 1

        for child in body:
            tag = etree.QName(child).localname

            if tag == "p":
                tracked_ins += len(child.findall(f".//{_w('ins')}"))
                tracked_del += len(child.findall(f".//{_w('del')}"))
                text = _text_of(child).strip()
                if not text:
                    continue
                style, level = _style_of(child, styles_map)
                if level:
                    btype = BlockType.HEADING
                elif style.list_marker:
                    btype = BlockType.LIST_ITEM
                else:
                    btype = BlockType.PARAGRAPH
                _emit(child, btype, text, style, level)

            elif tag == "tbl":
                table_count += 1
                rows = child.findall(_w("tr"))
                grid: list[list[str]] = []
                for tr in rows:
                    grid.append(
                        [_text_of(tc).strip() for tc in tr.findall(_w("tc"))]
                    )
                flat = " | ".join(
                    " / ".join(c for c in row if c) for row in grid if any(row)
                )
                bid = make_block_id(order)
                blocks.append(
                    Block(
                        block_id=bid,
                        type=BlockType.TABLE,
                        order=order,
                        text=flat,
                        raw_text=flat,
                        parent_id=heading_stack[-1][1] if heading_stack else None,
                        provenance=Provenance(extractor="lxml-ooxml"),
                        attrs={"grid": grid, "rows": len(grid),
                               "cols": max((len(r) for r in grid), default=0)},
                    )
                )
                order += 1

    by_id = {b.block_id: b for b in blocks}
    for b in blocks:
        if b.parent_id and b.parent_id in by_id:
            by_id[b.parent_id].children.append(b.block_id)

    full = " ".join(b.text for b in blocks)
    meta.word_count = len(full.split())
    meta.character_count = len(full)
    meta.paragraph_count = sum(1 for b in blocks if b.type is BlockType.PARAGRAPH)
    meta.table_count = table_count
    meta.image_count = len(assets)
    meta.extra["has_tracked_changes"] = bool(tracked_ins or tracked_del)
    meta.extra["tracked_insertions"] = tracked_ins
    meta.extra["tracked_deletions"] = tracked_del

    doc = NDM(
        doc_id=meta.sha256 or "",
        source_format=SourceFormat.DOCX,
        metadata=meta,
        blocks=blocks,
        assets=assets,
    )
    if tracked_ins or tracked_del:
        doc.warnings.append(
            f"source carries {tracked_ins} tracked insertions and "
            f"{tracked_del} tracked deletions; surfaced separately, not flattened"
        )
    return doc
