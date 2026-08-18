"""The side-by-side document view — the primary UI surface (§6.2, plan.md §7.2 V1).

A ChangeSet answers "what changed". It is the wrong shape for a reviewer, who
needs to read the *document* with the changes marked in place. This module
produces that second representation: **both documents in full**, aligned row by
row, with word-level inline markup.

Two correctness properties everything else rests on. Both are tested directly
(`tests/test_render.py`) and neither is a similarity heuristic.

**Reconstruction.** Concatenating the left pane's `equal` + `delete` + `moved`
segments reproduces document A **exactly, character for character**; the right
pane's `equal` + `insert` + `moved` segments reproduce document B. This rules
out the whole class of viewer bugs where markup silently drops a word, doubles a
space, or mangles punctuation — which is what a token-level diff that re-joins
with `" ".join(...)` does, and what this replaces.

**Completeness.** A word is presented as unchanged *only* when it is matched to
an identical word in the other document — so the text the left pane styles as
unchanged is, read end to end, the same text the right pane styles as unchanged.
Reconstruction alone does not give this: it proves no characters are lost, not
that the right ones are marked, and that is the half this module got wrong for
long enough to hide 1 726 words of a contract pair behind unchanged styling
(`execution_steps.md` §9.15).

Completeness is what dictates the structure below. `build_document_view` is a
projection of one whole-document word matching (`worddiff.py`); rows *place*
highlights and cannot add or remove one. `_build_view_pairwise` is the fallback
for documents the matching will not run on, and is coarser but equally
non-suppressive. Nothing on either path un-marks text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .. import config
from ..changeset import Change, ChangeType
from ..ndm import NDM, Block
from .align import align_blocks
from .stream import norm_to_raw_map

SegmentKind = Literal["equal", "insert", "delete", "moved"]
RowKind = Literal["equal", "replace", "insert", "delete", "move", "format_only"]


# --------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------


@dataclass
class Segment:
    kind: SegmentKind
    text: str
    #: Character offsets into that side's block text. Used to map a changed run
    #: back to page coordinates for the PDF overlay (`highlight_rects`).
    start: int = 0
    end: int = 0

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "start": self.start,
            "end": self.end,
        }


def inline_segments(a_text: str, b_text: str) -> tuple[list[Segment], list[Segment]]:
    """Word-aware character diff. Returns (left_segments, right_segments).

    `diff_cleanupSemantic` is what turns a raw character diff into something a
    human reads as words rather than as letter soup — it coalesces the
    "s"/"ed" fragments an unpolished character diff produces. It rewrites the
    edit script but **never changes the characters**, so the reconstruction
    guarantee survives it.
    """
    from diff_match_patch import diff_match_patch

    if a_text == b_text:
        seg = [Segment("equal", a_text)] if a_text else []
        return list(seg), list(seg)

    dmp = diff_match_patch()
    dmp.Diff_Timeout = 2.0
    diffs = dmp.diff_main(a_text, b_text)
    dmp.diff_cleanupSemantic(diffs)
    diffs = _snap_to_word_boundaries(diffs)

    left: list[Segment] = []
    right: list[Segment] = []
    a_pos = b_pos = 0
    for op, text in diffs:
        if not text:
            continue
        n = len(text)
        if op == 0:
            left.append(Segment("equal", text, a_pos, a_pos + n))
            right.append(Segment("equal", text, b_pos, b_pos + n))
            a_pos += n
            b_pos += n
        elif op == -1:
            left.append(Segment("delete", text, a_pos, a_pos + n))
            a_pos += n
        else:
            right.append(Segment("insert", text, b_pos, b_pos + n))
            b_pos += n
    return _merge_adjacent(left), _merge_adjacent(right)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_'"


def _snap_to_word_boundaries(diffs: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Widen mid-word edit boundaries to whole words.

    Changing `thirty` to `forty` shares the letters `rty`, so a raw character
    diff marks `thi`/`fo` and leaves `rty` unmarked. Reviewers read that as
    noise rather than as a changed word.

    The correction has one hard constraint. Characters in an `equal` run belong
    to **both** documents, so they can never simply be re-labelled as `delete` —
    doing that erases them from B and breaks the reconstruction guarantee. The
    only sound move is to transfer the shared characters into the delete run
    **and** the insert run simultaneously, which keeps both reconstructions
    intact. That is possible only for a true replacement, where both runs exist;
    a pure insertion or deletion is left exactly as it is.
    """
    items = _group(diffs)

    for idx, item in enumerate(items):
        if item[0] != "change":
            continue
        _, deleted, inserted = item
        if not deleted or not inserted:
            continue  # pure insert or delete: nothing shared to redistribute

        # Extend leftwards: pull the trailing word characters of the preceding
        # equal run into the front of both sides.
        if (
            idx > 0
            and items[idx - 1][0] == "equal"
            and _is_word_char(deleted[0])
            and _is_word_char(inserted[0])
        ):
            prev_text = items[idx - 1][1]
            cut = len(prev_text)
            while cut > 0 and _is_word_char(prev_text[cut - 1]):
                cut -= 1
            moved = prev_text[cut:]
            if moved:
                items[idx - 1] = ("equal", prev_text[:cut])
                deleted, inserted = moved + deleted, moved + inserted

        # Extend rightwards: pull the leading word characters of the following
        # equal run onto the end of both sides.
        if (
            idx + 1 < len(items)
            and items[idx + 1][0] == "equal"
            and _is_word_char(deleted[-1])
            and _is_word_char(inserted[-1])
        ):
            next_text = items[idx + 1][1]
            cut = 0
            while cut < len(next_text) and _is_word_char(next_text[cut]):
                cut += 1
            moved = next_text[:cut]
            if moved:
                items[idx + 1] = ("equal", next_text[cut:])
                deleted, inserted = deleted + moved, inserted + moved

        items[idx] = ("change", deleted, inserted)

    return _ungroup(items)


def _group(diffs: list[tuple[int, str]]) -> list[tuple]:
    """Collapse the edit script into `equal` runs and `change` (delete, insert)
    pairs, so a replacement is a single object with two sides."""
    items: list[tuple] = []
    pending_del = ""
    pending_ins = ""

    def flush_change() -> None:
        nonlocal pending_del, pending_ins
        if pending_del or pending_ins:
            items.append(("change", pending_del, pending_ins))
            pending_del = pending_ins = ""

    for op, text in diffs:
        if not text:
            continue
        if op == 0:
            flush_change()
            if items and items[-1][0] == "equal":
                items[-1] = ("equal", items[-1][1] + text)
            else:
                items.append(("equal", text))
        elif op == -1:
            pending_del += text
        else:
            pending_ins += text
    flush_change()
    return items


def _ungroup(items: list[tuple]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for item in items:
        if item[0] == "equal":
            if item[1]:
                out.append((0, item[1]))
        else:
            _, deleted, inserted = item
            if deleted:
                out.append((-1, deleted))
            if inserted:
                out.append((1, inserted))
    return out


def segments_from_ranges(
    text: str, ranges: list[tuple[int, int]] | None, kind: SegmentKind
) -> list[Segment]:
    """Partition a block's text into `equal` runs and `kind` runs.

    Used for blocks the 1:1 aligner left unpaired. Without the flat token
    stream there is nothing to compare such a block against, so the whole of it
    has to be marked — which is what produced page-sized bands of solid colour
    over text that had not actually changed. `stream.py` supplies the ranges
    that genuinely differ from the *other document as a whole*, and this splits
    the block on them.

    `ranges` of None means no stream information was available (a format with no
    word offsets, or a diff that bailed out); the caller's original whole-block
    behaviour is reproduced exactly. An empty list means the stream found every
    word of this block somewhere in the other document — the block moved or was
    re-segmented, but its text is intact, so nothing is marked.

    The reconstruction guarantee holds either way: the returned segments
    partition `text` end to end, so `equal` + `kind` concatenates back to it
    character for character.
    """
    if not text:
        return []
    if ranges is None:
        return [Segment(kind, text, 0, len(text))]

    out: list[Segment] = []
    pos = 0
    for start, end in ranges:
        start = max(0, min(start, len(text)))
        end = max(start, min(end, len(text)))
        if start > pos:
            out.append(Segment("equal", text[pos:start], pos, start))
        if end > start:
            out.append(Segment(kind, text[start:end], start, end))
        pos = max(pos, end)
    if pos < len(text):
        out.append(Segment("equal", text[pos:], pos, len(text)))
    return _merge_adjacent(out)


def _merge_adjacent(segments: list[Segment]) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        if out and out[-1].kind == seg.kind and out[-1].end == seg.start:
            out[-1] = Segment(
                seg.kind, out[-1].text + seg.text, out[-1].start, seg.end
            )
        else:
            out.append(seg)
    return [s for s in out if s.text]


# --------------------------------------------------------------------------
# Page-coordinate highlight rectangles (the PDF overlay)
# --------------------------------------------------------------------------


def highlight_rects(
    block: Block, segments: list[Segment], kinds: tuple[str, ...]
) -> list[dict]:
    """Map changed character ranges onto page-space rectangles.

    This is what lets the viewer draw a highlight over exactly the text that
    changed, on top of the original rendered page, instead of over the whole
    paragraph. The parser records a bounding box per word (`attrs["words"]`); a
    changed run is projected onto every word it overlaps, and **clipped inside**
    the words at either end.

    The clipping is what keeps the overlay at the same granularity as the text,
    now that a changed run can be part of a word: `GTC 306` -> `GTC 307` marks
    the `6` alone, and painting its whole word would show the reader a wider
    change than the one reported. Draftable's rectangle for that `6` is
    111.53–116.65 — one glyph.

    Within a word the position is interpolated across the box rather than
    measured per glyph, which is exact for digits and other tabular figures and
    approximate for proportional text. Interpolating the same `6` gives
    111.2–117.0 against Draftable's 111.53–116.65. Storing a box per character
    would be exact, and costs a box per character of every document to save
    about half a point.

    One rectangle per word rather than one per run, deliberately: a changed run
    that wraps across a line — or across a column — is not a rectangle, and
    merging it into one would paint over unrelated text.
    """
    words = (block.attrs or {}).get("words") or []
    geom = block.geometry
    if not words or geom is None:
        return []

    rects: list[dict] = []
    for seg in segments:
        if seg.kind not in kinds:
            continue
        for w in words:
            if w["e"] <= seg.start or w["s"] >= seg.end:
                continue
            rects.append(
                {
                    "page": geom.page,
                    "bbox": _clip_box(w, seg.start, seg.end),
                    "kind": seg.kind,
                }
            )
    return _merge_rects(rects)


def _clip_box(word: dict, start: int, end: int) -> list[float]:
    """The part of a word's box covered by the character range `[start, end)`."""
    x0, y0, x1, y1 = word["b"]
    w_s, w_e = word["s"], word["e"]
    span = w_e - w_s
    if span <= 0 or (start <= w_s and end >= w_e):
        return [x0, y0, x1, y1]
    lo = max(start, w_s)
    hi = min(end, w_e)
    width = x1 - x0
    return [
        x0 + width * (lo - w_s) / span,
        y0,
        x0 + width * (hi - w_s) / span,
        y1,
    ]


def _merge_rects(rects: list[dict]) -> list[dict]:
    """Join rectangles that sit on the same text line and touch.

    Word-by-word boxes render as a dashed row of separate highlights; a reader
    expects one continuous band per line, which is what Draftable draws.
    """
    if not rects:
        return []
    out: list[dict] = []
    for r in rects:
        if out:
            prev = out[-1]
            same_line = (
                prev["page"] == r["page"]
                and prev["kind"] == r["kind"]
                and abs(prev["bbox"][1] - r["bbox"][1]) < 1.5
                and abs(prev["bbox"][3] - r["bbox"][3]) < 1.5
            )
            # Adjacent if the horizontal gap is no wider than a space.
            gap = r["bbox"][0] - prev["bbox"][2]
            height = max(prev["bbox"][3] - prev["bbox"][1], 1.0)
            if same_line and -1.0 <= gap <= height * 0.9:
                prev["bbox"] = [
                    min(prev["bbox"][0], r["bbox"][0]),
                    min(prev["bbox"][1], r["bbox"][1]),
                    max(prev["bbox"][2], r["bbox"][2]),
                    max(prev["bbox"][3], r["bbox"][3]),
                ]
                continue
        out.append({**r, "bbox": list(r["bbox"])})
    return out


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


@dataclass
class ViewRow:
    """One aligned line of the side-by-side view.

    Both panes render the same row list, so scroll synchronisation is exact by
    construction rather than interpolated — row *i* on the left is always row
    *i* on the right, including when a 2-page document is compared against a
    110-page one.
    """

    row_id: int
    kind: RowKind
    a_segments: list[Segment] = field(default_factory=list)
    b_segments: list[Segment] = field(default_factory=list)
    a_block_id: str | None = None
    b_block_id: str | None = None
    a_page: int | None = None
    b_page: int | None = None
    block_type: str = "paragraph"
    level: int | None = None
    change_id: str | None = None
    section_path: list[str] = field(default_factory=list)
    move_partner_row: int | None = None
    #: Page-space highlight rectangles for the PDF overlay view.
    a_rects: list[dict] = field(default_factory=list)
    b_rects: list[dict] = field(default_factory=list)
    #: Full block box, so the overlay can scroll a row into view.
    a_bbox: list[float] | None = None
    b_bbox: list[float] | None = None

    @property
    def changed(self) -> bool:
        return self.kind != "equal"

    def a_text(self) -> str:
        return "".join(s.text for s in self.a_segments)

    def b_text(self) -> str:
        return "".join(s.text for s in self.b_segments)

    def as_dict(self) -> dict:
        return {
            "row_id": self.row_id,
            "kind": self.kind,
            "a": [s.as_dict() for s in self.a_segments],
            "b": [s.as_dict() for s in self.b_segments],
            "a_block_id": self.a_block_id,
            "b_block_id": self.b_block_id,
            "a_page": self.a_page,
            "b_page": self.b_page,
            "block_type": self.block_type,
            "level": self.level,
            "change_id": self.change_id,
            "section_path": self.section_path,
            "move_partner_row": self.move_partner_row,
            "a_rects": self.a_rects,
            "b_rects": self.b_rects,
            "a_bbox": self.a_bbox,
            "b_bbox": self.b_bbox,
        }


@dataclass
class PageGeometry:
    """Page dimensions in PDF points, so the overlay can scale rectangles to
    whatever size the page is actually rendered at."""

    page: int
    width: float
    height: float

    def as_dict(self) -> dict:
        return {"page": self.page, "width": self.width, "height": self.height}


@dataclass
class DocumentView:
    rows: list[ViewRow] = field(default_factory=list)
    changed_rows: list[int] = field(default_factory=list)
    a_pages: list[PageGeometry] = field(default_factory=list)
    b_pages: list[PageGeometry] = field(default_factory=list)

    def as_dict(self, offset: int = 0, limit: int | None = None) -> dict:
        rows = self.rows[offset : offset + limit] if limit else self.rows[offset:]
        return {
            "rows": [r.as_dict() for r in rows],
            "offset": offset,
            "total": len(self.rows),
            "changed_rows": self.changed_rows,
            "a_pages": [p.as_dict() for p in self.a_pages],
            "b_pages": [p.as_dict() for p in self.b_pages],
        }


def _page_geometry(doc: NDM) -> list[PageGeometry]:
    """Distinct page sizes, taken from the blocks the parser produced."""
    seen: dict[int, PageGeometry] = {}
    for block in doc.blocks:
        if block.geometry is None:
            continue
        attrs = block.attrs or {}
        w, h = attrs.get("page_width"), attrs.get("page_height")
        if w and h and block.geometry.page not in seen:
            seen[block.geometry.page] = PageGeometry(
                page=block.geometry.page, width=float(w), height=float(h)
            )
    return [seen[k] for k in sorted(seen)]


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------


def _display_text(block: Block) -> str:
    """What the user wrote, not what the engine diffed.

    Normalisation is recorded and reversible (§4.1.6): the engine compares
    normalized text, the viewer shows the original. Showing normalized text here
    would present the user with a document they never authored.
    """
    return block.raw_text if block.raw_text is not None else block.text


def _row_kind(a: Block, b: Block, change: Change | None) -> RowKind:
    if change is not None:
        if change.type in (ChangeType.MOVE, ChangeType.MOVE_UNCERTAIN):
            return "move"
        if change.type == ChangeType.MOVE_WITH_EDIT:
            return "move"
        if change.type in (ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY):
            return "format_only"
        return "replace"
    return "equal" if a.text == b.text else "replace"


def _raw_ranges(
    segments: list[Segment], kind: str, nmap: list[int], raw_len: int
) -> list[tuple[int, int]]:
    """Project changed runs from normalised coordinates onto the raw text.

    The end is taken from the *last* character of the run rather than one past
    it, so everything normalisation dropped inside the run — the soft hyphen and
    the newline of a broken word — is carried along with it.
    """
    out: list[tuple[int, int]] = []
    for seg in segments:
        if seg.kind != kind or seg.start >= seg.end:
            continue
        start = nmap[seg.start] if seg.start < len(nmap) else raw_len
        end = nmap[seg.end - 1] + 1 if seg.end - 1 < len(nmap) else raw_len
        if end > start:
            out.append((start, min(end, raw_len)))
    return out


def _intersect_ranges(
    ranges: list[tuple[int, int]], allowed: list[tuple[int, int]] | None
) -> list[tuple[int, int]]:
    """Keep only the parts of `ranges` the whole-document diff also calls changed.

    A pairwise block diff can only see its own two blocks, so text that crossed a
    block boundary between revisions looks deleted on one side and inserted on
    the other. On page 1 of the BERT pair, v1 breaks the sentence "...where
    models are required to produce fine-grained output at the token-level."
    across a column, so the tail leads its own block; v2 keeps it mid-paragraph.
    The two blocks are paired with different partners, neither partner contains
    the tail, and both halves are marked — for text that is present, word for
    word, in both documents.

    `allowed` is that block's changed ranges according to the flat token stream,
    which reads both documents end to end and is therefore the authority on
    whether a word still exists somewhere. `None` means the stream was
    unavailable, in which case the pairwise verdict stands unmodified.
    """
    if allowed is None:
        return ranges
    if not allowed:
        return []
    out: list[tuple[int, int]] = []
    for start, end in ranges:
        for a_start, a_end in allowed:
            lo, hi = max(start, a_start), min(end, a_end)
            if lo < hi:
                out.append((lo, hi))
    out.sort()
    merged: list[tuple[int, int]] = []
    for start, end in out:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _paired_segments(
    a_raw: str,
    a_norm: str,
    a_map: list[int],
    b_raw: str,
    b_norm: str,
    b_map: list[int],
    a_allowed: list[tuple[int, int]] | None = None,
    b_allowed: list[tuple[int, int]] | None = None,
) -> tuple[list[Segment], list[Segment]]:
    """Diff two blocks (or two groups) on their normalised text, mark the raw.

    Two corrections are applied to the naive pairwise character diff. The
    normalised surface makes line wrapping, hyphenation and typography folding
    invisible to the comparison while the reviewer still reads the document as
    written; the flat stream then vetoes anything that only *looks* changed
    because it crossed a block boundary. The returned segments partition the raw
    text end to end, so the reconstruction guarantee survives both.
    """
    left_n, right_n = inline_segments(a_norm, b_norm)
    a_ranges = _intersect_ranges(
        _raw_ranges(left_n, "delete", a_map, len(a_raw)), a_allowed
    )
    b_ranges = _intersect_ranges(
        _raw_ranges(right_n, "insert", b_map, len(b_raw)), b_allowed
    )
    return (
        segments_from_ranges(a_raw, a_ranges, "delete"),
        segments_from_ranges(b_raw, b_ranges, "insert"),
    )


def _diff_surfaces(
    blocks: list[Block],
    ranges_by_block: dict[str, list[tuple[int, int]]] | None = None,
) -> tuple[
    str, str, list[int], list[tuple[int, int]], list[tuple[int, int]] | None
]:
    """What to display, what to diff, and how to get between them.

    Returns the joined raw text, the joined normalised text, the
    normalised→raw index map, each block's span in the raw text, and the flat
    stream's changed ranges rebased into the joined coordinates (None when the
    stream is unavailable).

    Diffing the raw text directly is the defect this exists to remove. Two
    revisions of one paragraph wrap at different points, so a character diff of
    the raw forms reports every moved line break as an edit — and since the
    parser keeps a broken word's soft hyphen inside that word's bounding box,
    marking `-\\n` paints a highlight over a word that never changed. Measured on
    `bert_v1 → bert_v2`, whole rows came back with every segment being `'\\n'`,
    `' '` or `'-\\n'` and one real edit buried among them.
    """
    raw_parts: list[str] = []
    norm_parts: list[str] = []
    nmap: list[int] = []
    spans: list[tuple[int, int]] = []
    raw_pos = 0

    for i, blk in enumerate(blocks):
        if i:
            raw_parts.append("\n")
            norm_parts.append("\n")
            nmap.append(raw_pos)
            raw_pos += 1
        raw = _display_text(blk)
        norm = blk.text if blk.text else raw
        spans.append((raw_pos, raw_pos + len(raw)))
        for j in norm_to_raw_map(raw, norm):
            nmap.append(raw_pos + j)
        raw_parts.append(raw)
        norm_parts.append(norm)
        raw_pos += len(raw)

    allowed: list[tuple[int, int]] | None = None
    if ranges_by_block is not None:
        allowed = [
            (lo + start, lo + end)
            for blk, (lo, _) in zip(blocks, spans)
            for start, end in ranges_by_block.get(blk.block_id, [])
        ]

    return "".join(raw_parts), "".join(norm_parts), nmap, spans, allowed


def _concat_blocks(blocks: list[Block]) -> tuple[str, list[tuple[int, int]]]:
    """Join a group's blocks into one text, keeping each block's span.

    The spans are what let a diff computed over the joined text be projected
    back onto per-block word boxes for the overlay.
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for i, blk in enumerate(blocks):
        if i:
            parts.append("\n")
            pos += 1
        text = _display_text(blk)
        spans.append((pos, pos + len(text)))
        parts.append(text)
        pos += len(text)
    return "".join(parts), spans


def _group_rects(
    blocks: list[Block],
    spans: list[tuple[int, int]],
    segments: list[Segment],
    kinds: tuple[str, ...],
) -> list[dict]:
    """Highlight rectangles for a group row.

    A group's segments are offsets into the *joined* text, but word boxes are
    per block, so each segment is clipped to each block's span and re-based
    before `highlight_rects` sees it. A run that spans the join simply
    contributes to both blocks, which is correct — it really does cover text on
    two different parts of the page.
    """
    out: list[dict] = []
    for blk, (lo, hi) in zip(blocks, spans):
        local: list[Segment] = []
        for seg in segments:
            if seg.kind not in kinds:
                continue
            start, end = max(seg.start, lo), min(seg.end, hi)
            if start < end:
                local.append(
                    Segment(
                        seg.kind,
                        seg.text[start - seg.start : end - seg.start],
                        start - lo,
                        end - lo,
                    )
                )
        if local:
            out.extend(highlight_rects(blk, local, kinds))
    return out


def _build_view_pairwise(
    doc_a: NDM, doc_b: NDM, changes: list[Change]
) -> DocumentView:
    """Block-alignment rendering — the fallback for documents the word matching
    will not run on.

    Reached only when the token streams exceed `stream.MAX_STREAM_TOKENS` (about
    a 500-page document a side) or the parser produced no words at all. It is
    strictly less accurate than `build_document_view`: highlight granularity
    here is a function of how well the 1:1 block alignment happened to do, and a
    block it cannot pair is marked whole. Degrading to coarse highlights is
    acceptable; degrading to *missing* highlights is not, which is why nothing
    on this path suppresses anything either.
    """
    a_blocks = doc_a.text_blocks()
    b_blocks = doc_b.text_blocks()
    alignment = align_blocks(a_blocks, b_blocks)

    a_ranges: dict[str, list[tuple[int, int]]] | None = None
    b_ranges: dict[str, list[tuple[int, int]]] | None = None

    # Index changes by the blocks they touch, so a row can carry its change id
    # and the UI can link a row to the change list and the AI report.
    change_by_a: dict[str, Change] = {}
    change_by_b: dict[str, Change] = {}
    for c in changes:
        for bid in c.before.block_ids:
            change_by_a[bid] = c
        for bid in c.after.block_ids:
            change_by_b[bid] = c

    view = DocumentView()
    used_b: set[int] = set()
    next_b = 0
    row_id = 0

    def emit(row: ViewRow) -> None:
        nonlocal row_id
        row.row_id = row_id
        view.rows.append(row)
        if row.changed:
            view.changed_rows.append(row_id)
        row_id += 1

    # n:m groups render as a single row: the whole re-segmented run on each
    # side, word-level diffed across the join. Rendering the halves separately
    # would put the same text back into a delete row and an insert row, which is
    # exactly what the group exists to stop.
    group_at_a = {g.a_indices[0]: g for g in alignment.groups}
    grouped_a = {i for g in alignment.groups for i in g.a_indices}
    grouped_b = {j for g in alignment.groups for j in g.b_indices}

    # B blocks that already have a partner. The "emit the insertions that come
    # before this pair" loops below must not touch them, or a B block whose
    # partner sits *later* in A gets rendered twice — once as a spurious
    # insertion here and again beside its partner. Alignment is not monotonic
    # (relocation crosses anchors on purpose), so this is reachable whenever a
    # section moved: on `attention_v1 → attention_v5` it duplicated the rotated
    # arXiv stamp, which also silently broke the reconstruction guarantee for
    # document B.
    claimed_b = set(alignment.b_to_a) | grouped_b

    for ai, a in enumerate(a_blocks):
        group = group_at_a.get(ai)
        if group is not None:
            while next_b < group.b_indices[0]:
                if next_b not in used_b and next_b not in claimed_b:
                    emit(_insert_row(b_blocks[next_b], change_by_b, b_ranges))
                    used_b.add(next_b)
                next_b += 1

            g_a = [a_blocks[i] for i in group.a_indices]
            g_b = [b_blocks[j] for j in group.b_indices]
            a_text, a_norm, a_map, a_spans, a_ok = _diff_surfaces(g_a, a_ranges)
            b_text, b_norm, b_map, b_spans, b_ok = _diff_surfaces(g_b, b_ranges)
            left, right = _paired_segments(
                a_text, a_norm, a_map, b_text, b_norm, b_map, a_ok, b_ok
            )
            change = change_by_a.get(g_a[0].block_id) or change_by_b.get(
                g_b[0].block_id
            )
            emit(
                ViewRow(
                    row_id=0,
                    kind="equal" if a_text == b_text else "replace",
                    a_segments=left,
                    b_segments=right,
                    a_block_id=g_a[0].block_id,
                    b_block_id=g_b[0].block_id,
                    a_page=g_a[0].geometry.page if g_a[0].geometry else None,
                    b_page=g_b[0].geometry.page if g_b[0].geometry else None,
                    block_type=g_a[0].type.value,
                    level=g_a[0].level,
                    change_id=change.change_id if change else None,
                    section_path=change.section_path if change else [],
                    a_rects=_group_rects(g_a, a_spans, left, ("delete",)),
                    b_rects=_group_rects(g_b, b_spans, right, ("insert",)),
                    a_bbox=list(g_a[0].geometry.bbox)
                    if g_a[0].geometry and g_a[0].geometry.bbox
                    else None,
                    b_bbox=list(g_b[0].geometry.bbox)
                    if g_b[0].geometry and g_b[0].geometry.bbox
                    else None,
                )
            )
            used_b.update(group.b_indices)
            next_b = max(next_b, group.b_indices[-1] + 1)
            continue

        if ai in grouped_a:
            continue  # already rendered by the group that starts above

        bj = alignment.a_to_b.get(ai)

        # Any B blocks that precede this pair are insertions, and must appear
        # before it or the reading order is wrong.
        if bj is not None:
            while next_b < bj:
                if next_b not in used_b and next_b not in claimed_b:
                    emit(_insert_row(b_blocks[next_b], change_by_b, b_ranges))
                    used_b.add(next_b)
                next_b += 1

        if bj is None or bj in used_b:
            # `bj in used_b` means this A block's partner was already rendered
            # beside an earlier A block. Rendering it again would duplicate B.
            emit(_delete_row(a, change_by_a, a_ranges))
            continue

        b = b_blocks[bj]
        used_b.add(bj)
        next_b = max(next_b, bj + 1)

        change = change_by_a.get(a.block_id) or change_by_b.get(b.block_id)
        kind = _row_kind(a, b, change)
        a_text, a_norm, a_map, a_spans, a_ok = _diff_surfaces([a], a_ranges)
        b_text, b_norm, b_map, b_spans, b_ok = _diff_surfaces([b], b_ranges)

        if kind == "equal" or (kind == "format_only" and a_norm == b_norm):
            left = [Segment("equal", a_text, 0, len(a_text))] if a_text else []
            right = [Segment("equal", b_text, 0, len(b_text))] if b_text else []
        else:
            left, right = _paired_segments(
                a_text, a_norm, a_map, b_text, b_norm, b_map, a_ok, b_ok
            )

        emit(
            ViewRow(
                row_id=0,
                kind=kind,
                a_segments=left,
                b_segments=right,
                a_block_id=a.block_id,
                b_block_id=b.block_id,
                a_page=a.geometry.page if a.geometry else None,
                b_page=b.geometry.page if b.geometry else None,
                block_type=a.type.value,
                level=a.level,
                change_id=change.change_id if change else None,
                section_path=change.section_path if change else [],
                a_rects=highlight_rects(a, left, ("delete",)),
                b_rects=highlight_rects(b, right, ("insert",)),
                a_bbox=list(a.geometry.bbox) if a.geometry and a.geometry.bbox else None,
                b_bbox=list(b.geometry.bbox) if b.geometry and b.geometry.bbox else None,
            )
        )

    # Trailing B blocks are insertions.
    for bj in range(len(b_blocks)):
        if bj not in used_b:
            emit(_insert_row(b_blocks[bj], change_by_b, b_ranges))

    view.a_pages = _page_geometry(doc_a)
    view.b_pages = _page_geometry(doc_b)
    _link_moves(view, changes)
    return view


_MOVE_TYPES = (
    ChangeType.MOVE,
    ChangeType.MOVE_WITH_EDIT,
    ChangeType.MOVE_UNCERTAIN,
)


def _insert_row(
    b: Block,
    change_by_b: dict[str, Change],
    ranges: dict[str, list[tuple[int, int]]] | None = None,
) -> ViewRow:
    change = change_by_b.get(b.block_id)
    text = _display_text(b)
    segments = segments_from_ranges(
        text, None if ranges is None else ranges.get(b.block_id, []), "insert"
    )
    return ViewRow(
        row_id=0,
        kind="move" if change and change.type in _MOVE_TYPES else "insert",
        a_segments=[],
        b_segments=segments,
        b_block_id=b.block_id,
        b_page=b.geometry.page if b.geometry else None,
        block_type=b.type.value,
        level=b.level,
        change_id=change.change_id if change else None,
        section_path=change.section_path if change else [],
        b_rects=highlight_rects(b, segments, ("insert",)),
        b_bbox=list(b.geometry.bbox) if b.geometry and b.geometry.bbox else None,
    )


def _delete_row(
    a: Block,
    change_by_a: dict[str, Change],
    ranges: dict[str, list[tuple[int, int]]] | None = None,
) -> ViewRow:
    change = change_by_a.get(a.block_id)
    text = _display_text(a)
    segments = segments_from_ranges(
        text, None if ranges is None else ranges.get(a.block_id, []), "delete"
    )
    return ViewRow(
        row_id=0,
        kind="move" if change and change.type in _MOVE_TYPES else "delete",
        a_segments=segments,
        b_segments=[],
        a_block_id=a.block_id,
        a_page=a.geometry.page if a.geometry else None,
        block_type=a.type.value,
        level=a.level,
        change_id=change.change_id if change else None,
        section_path=change.section_path if change else [],
        a_rects=highlight_rects(a, segments, ("delete",)),
        a_bbox=list(a.geometry.bbox) if a.geometry and a.geometry.bbox else None,
    )


def _link_moves(view: DocumentView, changes: list[Change]) -> None:
    """Cross-link the two halves of a move so the UI can draw a connector.

    A move appears twice — once where the content left, once where it arrived —
    and without the link the reviewer sees an unexplained deletion next to an
    unexplained insertion.
    """
    by_change: dict[str, list[int]] = {}
    for row in view.rows:
        if row.kind == "move" and row.change_id:
            by_change.setdefault(row.change_id, []).append(row.row_id)
    for rows in by_change.values():
        if len(rows) == 2:
            a_row, b_row = rows
            view.rows[a_row].move_partner_row = b_row
            view.rows[b_row].move_partner_row = a_row


# --------------------------------------------------------------------------
# The word-matching view (the primary path)
# --------------------------------------------------------------------------
#
# Everything above builds rows from the 1:1 block alignment and computes each
# row's highlights from a diff of its own two blocks. That arrangement has a
# ceiling it cannot be tuned past: a block-pairwise diff cannot see text that
# crossed a block boundary between revisions, so it marks the same words as
# deleted on one side and inserted on the other; and a block the aligner cannot
# pair has no partner to diff against at all, so it is marked whole. The
# previous attempt to correct this bolted a whole-document token diff on as a
# *veto* over the pairwise verdict. Vetoes only remove highlights, so its
# failure mode was the one that matters — differences the viewer showed as
# unchanged text.
#
# The path below inverts the relationship. `worddiff.match_words` matches every
# word of A against every word of B once, for the whole document, and that
# matching is the only thing that decides what is highlighted. Rows are a
# *presentation* of the matching — they group blocks so the two panes read as
# documents rather than as a word list — and they can place a highlight but
# never add or remove one.

#: Most blocks either side of one row. Rows grow when the two revisions cut the
#: same text into different blocks, and the group has to cover the whole
#: entanglement or the same words land in two rows. The cap stops a chain of
#: weak links swallowing the document: `scanned/patriot_act_A_native` extracts
#: as 7,475 blocks against the same law's 409 on the scanned side, so a single
#: B paragraph legitimately corresponds to a dozen A blocks and more.
MAX_ROW_BLOCKS = 40


def _op_kind(op: int, side: str) -> SegmentKind:
    from .worddiff import EQUAL, MOVED

    if op == EQUAL:
        return "equal"
    if op == MOVED:
        return "moved"
    return "delete" if side == "a" else "insert"


def _side_surface(
    blocks: list[Block],
    block_indices: list[int],
    tokens_by_block: dict[int, list[int]],
    tokens: list,
    ops: list[int],
) -> tuple[str, list[tuple[int, int]], list[tuple[int, int, int]]]:
    """The joined raw text of a row's blocks, plus where every word sits in it.

    Returns `(text, block_spans, marks)`. `marks` is `(start, end, op)` per word
    in joined coordinates, sorted; `block_spans` is each block's extent, which is
    what lets a highlight computed over the joined text be projected back onto
    per-block word boxes for the PDF overlay.
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    marks: list[tuple[int, int, int, int]] = []
    pos = 0
    for n, bi in enumerate(block_indices):
        if n:
            parts.append("\n")
            pos += 1
        raw = _display_text(blocks[bi])
        spans.append((pos, pos + len(raw)))
        for ti in tokens_by_block.get(bi, ()):
            tok = tokens[ti]
            marks.append((pos + tok.start, pos + tok.end, ops[ti], ti))
        parts.append(raw)
        pos += len(raw)
    marks.sort()
    return "".join(parts), spans, marks


#: An `equal` run this short, relative to the edits beside it, is letter soup
#: rather than shared content, and is folded back into the surrounding change.
#:
#: `diff_cleanupSemantic` already removes equalities *enclosed* by larger edits;
#: it cannot remove one at the end of the script, because it has nothing on the
#: far side to merge into. That leaves `goods` → `services` rendered as
#: `-good +service =s`, where Draftable reports one whole-word replacement.
#: Measured against Draftable on the five observed cases, "the equality is no
#: longer than half the larger adjacent edit" reproduces every one: `306`→`307`
#: keeps `=30` (2 > 1/2), `2026`→`2027` keeps `=202`, `shall`→`shall not` keeps
#: `=shall`, and only the stray `=s` of `goods`/`services` is absorbed.
TRIM_EQUALITY_RATIO = 0.5


def refine_region(a_text: str, b_text: str) -> tuple[list[Segment], list[Segment]]:
    """Character-level diff of one changed region. Offsets are region-relative.

    This is the granularity Draftable reports and the granularity
    `design_document.md` §4.2.2 assigns to Tier 3 — "within a `replace` of two
    similar tokens, compute a character-level diff so the UI can highlight
    `2026` -> `2027` rather than the whole token". Word-level matching finds
    *which* text changed; this decides how much of it to paint.

    Deliberately **without** `_snap_to_word_boundaries`. Widening an edit back
    out to whole words is the opposite of what Draftable does, and it is what
    made this viewer report `306` → `307` where Draftable reports `6` → `7`.
    """
    from diff_match_patch import diff_match_patch

    if not a_text or not b_text:
        left = [Segment("delete", a_text, 0, len(a_text))] if a_text else []
        right = [Segment("insert", b_text, 0, len(b_text))] if b_text else []
        return left, right

    dmp = diff_match_patch()
    dmp.Diff_Timeout = 2.0
    diffs = dmp.diff_main(a_text, b_text)
    dmp.diff_cleanupSemantic(diffs)
    diffs = _trim_stray_equalities(diffs)

    left: list[Segment] = []
    right: list[Segment] = []
    a_pos = b_pos = 0
    for op, text in diffs:
        if not text:
            continue
        n = len(text)
        if op == 0:
            left.append(Segment("equal", text, a_pos, a_pos + n))
            right.append(Segment("equal", text, b_pos, b_pos + n))
            a_pos += n
            b_pos += n
        elif op == -1:
            left.append(Segment("delete", text, a_pos, a_pos + n))
            a_pos += n
        else:
            right.append(Segment("insert", text, b_pos, b_pos + n))
            b_pos += n
    return _merge_adjacent(left), _merge_adjacent(right)


def _trim_stray_equalities(diffs: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Absorb equalities too small to be worth showing as shared text.

    Safe for the reconstruction guarantee by construction: an absorbed equality
    is appended to **both** the deletion and the insertion, so document A still
    reads back from `equal` + `delete` and document B from `equal` + `insert`.
    That is the same manoeuvre `_snap_to_word_boundaries` uses, applied for the
    opposite purpose — it widened edits to word boundaries, this narrows the
    equalities *between* edits that a reader would not recognise as words.
    """
    items = _group(diffs)
    out: list[tuple] = []
    idx = 0
    while idx < len(items):
        item = items[idx]
        idx += 1
        # An `equal` item is ("equal", text); a `change` is ("change", del, ins).
        if item[0] != "equal" or not item[1] or not out or idx >= len(items):
            out.append(item)
            continue
        prev, nxt = out[-1], items[idx]
        if prev[0] != "change" or nxt[0] != "change":
            out.append(item)
            continue
        neighbour = max(len(prev[1]), len(prev[2]), len(nxt[1]), len(nxt[2]))
        if len(item[1]) > neighbour * TRIM_EQUALITY_RATIO:
            out.append(item)
            continue
        # Fold the equality into *both* sides of the merged change, which is
        # what keeps A readable from `equal` + `delete` and B from `equal` +
        # `insert`. Then absorb the following change and skip past it.
        out[-1] = (
            "change",
            prev[1] + item[1] + nxt[1],
            prev[2] + item[1] + nxt[2],
        )
        idx += 1

    # A trailing equality with a change before it and nothing after: this is the
    # one `diff_cleanupSemantic` structurally cannot reach, and the `=s` of
    # `goods` -> `services` is exactly it.
    if len(out) >= 2 and out[-1][0] == "equal" and out[-2][0] == "change":
        prev, tail = out[-2], out[-1]
        if len(tail[1]) <= max(len(prev[1]), len(prev[2])) * TRIM_EQUALITY_RATIO:
            out[-2] = ("change", prev[1] + tail[1], prev[2] + tail[1])
            out.pop()
    return _ungroup([i for i in out if i[0] != "equal" or i[1]])


def _segments_from_marks(
    text: str,
    marks: list[tuple[int, int, int, int]],
    side: str,
    regions: dict[int, list[Segment]] | None = None,
) -> list[Segment]:
    """Turn per-word outcomes into display segments over the raw text.

    The segments partition `text` end to end, so the reconstruction guarantee
    this module is built on survives unchanged: concatenating a row's segments
    reproduces the document exactly.

    The text *between* two words — the spaces, and whatever normalisation
    dropped — takes the surrounding kind only when both neighbours agree and are
    not equal. That is what makes a rewritten clause read as one continuous band
    instead of one box per word, without ever extending a highlight across the
    boundary between changed and unchanged text.

    `regions` maps a changed region's start offset to the character-level
    segments `refine_region` produced for it; those replace the whole-word
    marking inside the region.
    """
    out: list[Segment] = []
    pos = 0
    prev_op: int | None = None
    regions = regions or {}
    skip_to = -1
    for start, end, op, _ti in marks:
        start = max(pos, min(start, len(text)))
        end = max(start, min(end, len(text)))
        if start < skip_to:
            pos = max(pos, end, skip_to)
            continue
        refined = regions.get(start)
        if refined is not None:
            if start > pos:
                out.append(Segment("equal", text[pos:start], pos, start))
            for seg in refined:
                out.append(
                    Segment(seg.kind, seg.text, start + seg.start, start + seg.end)
                )
            region_end = start + (refined[-1].end if refined else 0)
            skip_to = region_end
            pos = max(pos, region_end)
            prev_op = None
            continue
        if start > pos:
            bridge: SegmentKind = (
                _op_kind(op, side)
                if prev_op == op and _op_kind(op, side) != "equal"
                else "equal"
            )
            out.append(Segment(bridge, text[pos:start], pos, start))
        if end > start:
            out.append(Segment(_op_kind(op, side), text[start:end], start, end))
            prev_op = op
        pos = max(pos, end)
    if pos < len(text):
        out.append(Segment("equal", text[pos:], pos, len(text)))
    return _merge_adjacent(out)


def _changed_regions(
    a_marks: list[tuple[int, int, int, int]],
    b_marks: list[tuple[int, int, int, int]],
    matching,
) -> list[tuple[int, int, int, int]]:
    """Pair each run of changed A words with the run of changed B words that
    occupies the same place in the edit script.

    Returns `(a_start, a_end, b_start, b_end)` in row-joined coordinates. A run
    with nothing opposite it is a pure deletion or insertion and comes back with
    an empty range on the other side, which `refine_region` handles.

    The pairing is what makes character refinement possible at all: the word
    matching says *which* words differ, but a character diff needs to know which
    A text to compare against which B text, and that correspondence only exists
    between two consecutive anchors.
    """
    from .worddiff import CHANGED

    b_at = {ti: k for k, (_s, _e, _op, ti) in enumerate(b_marks)}
    regions: list[tuple[int, int, int, int]] = []
    pending_a: list[tuple[int, int, int, int]] = []
    bi = 0

    def flush(b_run: list[tuple[int, int, int, int]]) -> None:
        b_changed = [m for m in b_run if m[2] == CHANGED]
        if not pending_a and not b_changed:
            return
        a_s = pending_a[0][0] if pending_a else -1
        a_e = pending_a[-1][1] if pending_a else -1
        b_s = b_changed[0][0] if b_changed else -1
        b_e = b_changed[-1][1] if b_changed else -1
        regions.append((a_s, a_e, b_s, b_e))

    for mark in a_marks:
        if mark[2] == CHANGED:
            pending_a.append(mark)
            continue
        partner = matching.a_partner[mark[3]]
        k = b_at.get(partner, -1)
        if k >= bi:
            flush(b_marks[bi:k])
            bi = k + 1
        else:
            flush([])
        pending_a = []
    flush(b_marks[bi:])
    return regions


def _tokens_by_block(tokens: list) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for idx, tok in enumerate(tokens):
        out.setdefault(tok.block_idx, []).append(idx)
    return out


def _row_groups(
    n_a: int,
    n_b: int,
    a_tokens: list,
    b_tokens: list,
    matching,
) -> list[tuple[list[int], list[int]]]:
    """Group blocks into rows, following the word matching rather than leading it.

    Two blocks belong in the same row when words of one are matched to words of
    the other. Expanding that relation to a fixed point over contiguous ranges is
    what makes re-segmentation render correctly: when B splits one of A's
    paragraphs in three, all four blocks land in one row and the text between
    them is diffed across the joins, instead of being reported as one deletion
    and three insertions of the same words.

    Only in-order (`EQUAL`) matches drive the grouping. Including moved text
    would chain a row to wherever that text went and drag the whole document
    into a single group — a relocation is shown inside the rows it belongs to
    instead, as `moved` segments on both sides.
    """
    from .worddiff import EQUAL

    a_to_b: list[set[int]] = [set() for _ in range(n_a)]
    b_to_a: list[set[int]] = [set() for _ in range(n_b)]
    for ti, partner in enumerate(matching.a_partner):
        if partner < 0 or matching.a_op[ti] != EQUAL:
            continue
        ai = a_tokens[ti].block_idx
        bj = b_tokens[partner].block_idx
        a_to_b[ai].add(bj)
        b_to_a[bj].add(ai)

    groups: list[tuple[list[int], list[int]]] = []
    i = j = 0
    while i < n_a or j < n_b:
        if i >= n_a:
            groups.append(([], [j]))
            j += 1
            continue
        if j >= n_b:
            groups.append(([i], []))
            i += 1
            continue

        forward_a = any(y >= j for y in a_to_b[i])
        forward_b = any(x >= i for x in b_to_a[j])

        if not forward_a and not forward_b:
            # Neither block has a counterpart left. They are a rewrite of each
            # other as far as the document can tell, and sharing a row is how a
            # reviewer expects to read that: old on the left, new on the right.
            groups.append(([i], [j]))
            i += 1
            j += 1
            continue
        if not forward_a:
            groups.append(([i], []))
            i += 1
            continue
        if not forward_b:
            groups.append(([], [j]))
            j += 1
            continue

        a_end, b_end = i + 1, j
        while True:
            grew = False
            for x in range(i, a_end):
                for y in a_to_b[x]:
                    if j <= y and y >= b_end:
                        b_end = y + 1
                        grew = True
            for y in range(j, b_end):
                for x in b_to_a[y]:
                    if i <= x and x >= a_end:
                        a_end = x + 1
                        grew = True
            if a_end - i >= MAX_ROW_BLOCKS or b_end - j >= MAX_ROW_BLOCKS:
                a_end = min(a_end, i + MAX_ROW_BLOCKS)
                b_end = min(b_end, j + MAX_ROW_BLOCKS)
                break
            if not grew:
                break

        groups.append((list(range(i, a_end)), list(range(j, b_end))))
        i, j = a_end, b_end
    return groups


def _row_kind_from_segments(
    left: list[Segment],
    right: list[Segment],
    has_a: bool,
    has_b: bool,
    change: Change | None,
) -> RowKind:
    kinds = {s.kind for s in left} | {s.kind for s in right}
    if "delete" in kinds or "insert" in kinds:
        if not has_b:
            return "delete"
        if not has_a:
            return "insert"
        return "replace"
    if "moved" in kinds:
        return "move"
    if change is not None and change.type in (
        ChangeType.FORMAT_ONLY,
        ChangeType.CODE_FORMAT_ONLY,
    ):
        return "format_only"
    return "equal"


def build_document_view(
    doc_a: NDM, doc_b: NDM, changes: list[Change]
) -> DocumentView:
    """Produce the full aligned two-pane rendering of both documents.

    The rows are a projection of one whole-document word matching (`worddiff`),
    which is what makes the highlighting complete: a word is shown as unchanged
    only when it is matched to an identical word in the other document, so a
    difference cannot be styled away by an alignment failure or a heuristic.
    """
    from .stream import build_block_token_stream, pair_streams

    a_blocks = doc_a.text_blocks()
    b_blocks = doc_b.text_blocks()

    try:
        a_tokens = build_block_token_stream(a_blocks)
        b_tokens = build_block_token_stream(b_blocks)
        if not a_tokens or not b_tokens:
            raise ValueError("no words to match")
        matching = pair_streams(
            a_tokens, b_tokens, detect_moves=config.VIEW_DETECT_MOVES
        )
    except ValueError:
        # The *anticipated* reasons the matching cannot run: a stream past
        # MAX_STREAM_TOKENS, or a parser that produced no words. Those leave the
        # reviewer better served by the coarse block-alignment rendering than by
        # an error page.
        #
        # Deliberately not `except Exception`. A broad catch here turns a bug
        # into a silent quality regression rather than a failure, and it did
        # exactly that: an IndexError in `_trim_stray_equalities` sent every
        # comparison down the fallback path, where the ground-truth harness
        # measured it as *missed deletions* — the one error class this module
        # exists to prevent — with nothing in the logs to say why.
        return _build_view_pairwise(doc_a, doc_b, changes)

    a_by_block = _tokens_by_block(a_tokens)
    b_by_block = _tokens_by_block(b_tokens)

    change_by_a: dict[str, Change] = {}
    change_by_b: dict[str, Change] = {}
    for c in changes:
        for bid in c.before.block_ids:
            change_by_a[bid] = c
        for bid in c.after.block_ids:
            change_by_b[bid] = c

    view = DocumentView()
    for row_id, (a_idx, b_idx) in enumerate(
        _row_groups(len(a_blocks), len(b_blocks), a_tokens, b_tokens, matching)
    ):
        a_group = [a_blocks[i] for i in a_idx]
        b_group = [b_blocks[j] for j in b_idx]

        a_text, a_spans, a_marks = _side_surface(
            a_blocks, a_idx, a_by_block, a_tokens, matching.a_op
        )
        b_text, b_spans, b_marks = _side_surface(
            b_blocks, b_idx, b_by_block, b_tokens, matching.b_op
        )
        # Character-level refinement inside each changed region. The word
        # matching decided *what* changed; this decides how much of it to paint,
        # which is the difference between reporting `306` -> `307` and reporting
        # `6` -> `7`.
        a_regions: dict[int, list[Segment]] = {}
        b_regions: dict[int, list[Segment]] = {}
        for a_s, a_e, b_s, b_e in _changed_regions(a_marks, b_marks, matching):
            sub_a = a_text[a_s:a_e] if a_s >= 0 else ""
            sub_b = b_text[b_s:b_e] if b_s >= 0 else ""
            ref_a, ref_b = refine_region(sub_a, sub_b)
            if a_s >= 0 and ref_a:
                a_regions[a_s] = ref_a
            if b_s >= 0 and ref_b:
                b_regions[b_s] = ref_b

        left = _segments_from_marks(a_text, a_marks, "a", a_regions)
        right = _segments_from_marks(b_text, b_marks, "b", b_regions)

        head_a = a_group[0] if a_group else None
        head_b = b_group[0] if b_group else None
        head = head_a or head_b
        change = None
        for blk in a_group:
            change = change_by_a.get(blk.block_id)
            if change is not None:
                break
        if change is None:
            for blk in b_group:
                change = change_by_b.get(blk.block_id)
                if change is not None:
                    break

        kind = _row_kind_from_segments(
            left, right, bool(a_group), bool(b_group), change
        )
        row = ViewRow(
            row_id=row_id,
            kind=kind,
            a_segments=left,
            b_segments=right,
            a_block_id=head_a.block_id if head_a else None,
            b_block_id=head_b.block_id if head_b else None,
            a_page=head_a.geometry.page if head_a and head_a.geometry else None,
            b_page=head_b.geometry.page if head_b and head_b.geometry else None,
            block_type=head.type.value if head else "paragraph",
            level=head.level if head else None,
            change_id=change.change_id if change else None,
            section_path=change.section_path if change else [],
            a_rects=_group_rects(a_group, a_spans, left, ("delete", "moved")),
            b_rects=_group_rects(b_group, b_spans, right, ("insert", "moved")),
            a_bbox=list(head_a.geometry.bbox)
            if head_a and head_a.geometry and head_a.geometry.bbox
            else None,
            b_bbox=list(head_b.geometry.bbox)
            if head_b and head_b.geometry and head_b.geometry.bbox
            else None,
        )
        view.rows.append(row)
        if row.changed:
            view.changed_rows.append(row_id)

    view.a_pages = _page_geometry(doc_a)
    view.b_pages = _page_geometry(doc_b)
    _link_move_rows(view)
    return view


def _link_move_rows(view: DocumentView) -> None:
    """Cross-link the row a moved run left with the row it arrived in.

    Derived from the segments rather than from the ChangeSet, because the two no
    longer agree on what a move is: the matching finds relocations at word
    granularity, below the block level `engine.detect_moves` works at. Without
    the link a reviewer sees moved text marked in two places with nothing tying
    them together.
    """
    a_rows = [r for r in view.rows if any(s.kind == "moved" for s in r.a_segments)]
    b_rows = [r for r in view.rows if any(s.kind == "moved" for s in r.b_segments)]
    for a_row, b_row in zip(a_rows, b_rows):
        if a_row.row_id == b_row.row_id:
            continue
        a_row.move_partner_row = b_row.row_id
        b_row.move_partner_row = a_row.row_id
