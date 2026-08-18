"""C6 - TXT / Markdown / source-code parsers.

Markdown is structurally rich (headings, lists, tables, code fences) and
treating it as plain text discards that for free, so we walk the
markdown-it-py token stream into NDM blocks.
"""

from __future__ import annotations

from pathlib import Path

from ..ndm import (
    NDM,
    Block,
    BlockType,
    DocumentMetadata,
    Provenance,
    SourceFormat,
    Style,
    make_block_id,
)
from . import file_sha256


def _read_text(path: Path) -> tuple[str, str, str]:
    """Return (text, encoding, line_ending_style)."""
    raw = path.read_bytes()
    if not raw:
        return "", "utf-8", "LF"

    encoding = "utf-8"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes

        best = from_bytes(raw).best()
        if best is None:
            raise
        text = str(best)
        encoding = best.encoding

    if "\r\n" in text:
        ending = "CRLF"
    elif "\r" in text:
        ending = "CR"
    else:
        ending = "LF"
    return text.replace("\r\n", "\n").replace("\r", "\n"), encoding, ending


def _base_metadata(path: Path, text: str, encoding: str, ending: str) -> DocumentMetadata:
    return DocumentMetadata(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        sha256=file_sha256(path),
        mime_type="text/plain",
        word_count=len(text.split()),
        character_count=len(text),
        encoding=encoding,
        line_ending_style=ending,
    )


def _parse_plain(text: str) -> list[Block]:
    """Blank-line-delimited paragraphs."""
    blocks: list[Block] = []
    order = 0
    for chunk in text.split("\n\n"):
        content = chunk.strip()
        if not content:
            continue
        blocks.append(
            Block(
                block_id=make_block_id(order),
                type=BlockType.PARAGRAPH,
                order=order,
                text=content,
                raw_text=content,
                provenance=Provenance(extractor="text-plain"),
            )
        )
        order += 1
    return blocks


def _parse_code(text: str, language: str | None) -> list[Block]:
    """One block per line for P1.

    P2.8/P2.9 replaces this with a tree-sitter AST walk (C7/C15); until then
    line blocks give a working, honest text-level diff.
    """
    blocks: list[Block] = []
    for order, line in enumerate(text.split("\n")):
        blocks.append(
            Block(
                block_id=make_block_id(order),
                type=BlockType.CODE_BLOCK,
                order=order,
                text=line,
                raw_text=line,
                provenance=Provenance(extractor="text-code"),
                attrs={"language": language, "line": order + 1},
            )
        )
    return blocks


def _parse_markdown(text: str) -> list[Block]:
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(text)

    blocks: list[Block] = []
    order = 0
    heading_stack: list[tuple[int, str]] = []  # (level, block_id)
    pending: str | None = None
    pending_level: int | None = None
    list_depth = 0
    list_marker: str | None = None

    for tok in tokens:
        if tok.type == "heading_open":
            pending = "heading"
            pending_level = int(tok.tag[1:])
        elif tok.type == "paragraph_open":
            pending = "list_item" if list_depth else "paragraph"
        elif tok.type == "fence" or tok.type == "code_block":
            blocks.append(
                Block(
                    block_id=make_block_id(order),
                    type=BlockType.CODE_BLOCK,
                    order=order,
                    text=tok.content.rstrip("\n"),
                    raw_text=tok.content.rstrip("\n"),
                    parent_id=heading_stack[-1][1] if heading_stack else None,
                    provenance=Provenance(extractor="markdown-it"),
                    attrs={"language": (tok.info or "").strip() or None},
                )
            )
            order += 1
        elif tok.type in ("bullet_list_open", "ordered_list_open"):
            list_depth += 1
            list_marker = "-" if tok.type.startswith("bullet") else "1."
        elif tok.type in ("bullet_list_close", "ordered_list_close"):
            list_depth = max(0, list_depth - 1)
            if not list_depth:
                list_marker = None
        elif tok.type == "inline" and pending:
            content = tok.content.strip()
            if content:
                btype = {
                    "heading": BlockType.HEADING,
                    "paragraph": BlockType.PARAGRAPH,
                    "list_item": BlockType.LIST_ITEM,
                }[pending]
                bid = make_block_id(order)
                parent = heading_stack[-1][1] if heading_stack else None
                blocks.append(
                    Block(
                        block_id=bid,
                        type=btype,
                        order=order,
                        text=content,
                        raw_text=content,
                        level=pending_level,
                        parent_id=parent,
                        style=Style(list_marker=list_marker if list_depth else None),
                        provenance=Provenance(extractor="markdown-it"),
                    )
                )
                if btype is BlockType.HEADING and pending_level:
                    while heading_stack and heading_stack[-1][0] >= pending_level:
                        heading_stack.pop()
                    heading_stack.append((pending_level, bid))
                order += 1
            pending = None
            pending_level = None

    # Wire children from parent links so C14 has a tree to walk.
    by_id = {b.block_id: b for b in blocks}
    for b in blocks:
        if b.parent_id and b.parent_id in by_id:
            by_id[b.parent_id].children.append(b.block_id)
    return blocks


def parse_text(
    path: Path, fmt: SourceFormat, *, language: str | None = None
) -> NDM:
    text, encoding, ending = _read_text(path)

    if fmt is SourceFormat.MD:
        blocks = _parse_markdown(text)
    elif fmt is SourceFormat.CODE:
        blocks = _parse_code(text, language)
    else:
        blocks = _parse_plain(text)

    meta = _base_metadata(path, text, encoding, ending)
    meta.paragraph_count = sum(1 for b in blocks if b.type is BlockType.PARAGRAPH)
    if fmt is SourceFormat.MD:
        meta.mime_type = "text/markdown"
    elif fmt is SourceFormat.CODE:
        meta.mime_type = "text/x-source"
        meta.extra["language"] = language
        meta.extra["line_count"] = len(text.split("\n"))
        meta.extra["blank_line_count"] = sum(
            1 for ln in text.split("\n") if not ln.strip()
        )

    return NDM(
        doc_id=meta.sha256 or "",
        source_format=fmt,
        metadata=meta,
        blocks=blocks,
    )
