"""C4 - PDF parser, C3 - scan gate, multi-column reading order.

Uses pypdfium2 (Apache-2.0 OR BSD-3) rather than PyMuPDF (AGPL-3.0), per
plan.md section 2.2.

OQ-1 RESOLVED (verified on real_world_corpus/statutes/17USC107_2018.pdf):
pypdfium2 exposes per-character font name, size, weight and flags through
FPDFText_GetFontInfo / GetFontSize / GetFontWeight. Font canonicalisation
(C8) and format-only classification (C13) are therefore fully supported on
the PDF path - no pdfplumber fallback needed for style.
"""

from __future__ import annotations

import ctypes
import hashlib
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

from ..ndm import (
    NDM,
    Asset,
    Block,
    BlockType,
    DocumentMetadata,
    Geometry,
    PageClass,
    Provenance,
    SourceFormat,
    Style,
    TextProvenance,
    make_block_id,
)
from . import file_sha256

# --- Scan gate thresholds (design_document.md 4.1.4) ----------------------
MIN_CHARS_FOR_TEXT = 100
IMAGE_AREA_DOMINANT = 0.60
SCANNED_REJECT_RATIO = 0.20

# --- Reading order --------------------------------------------------------
# Government publishing systems set two-column layouts with gutters as narrow
# as 9pt. A 12.2pt threshold silently classifies every such page as
# single-column and interleaves the columns, which the aligner can then only
# resolve as a mass of phantom moves. Default low and make it configurable.
DEFAULT_GUTTER_PT = 6.0

LINE_Y_TOLERANCE = 2.5

#: How far above a glyph a candidate line may start before it is out of reach.
#: Bounds the line search without reintroducing the recency window that dropped
#: short glyphs onto lines of their own. Generous enough to cover a tall line
#: plus leading; far short of the distance to an unrelated paragraph.
MAX_LINE_LOOKBACK_PT = 40.0
PARA_GAP_FACTOR = 1.6

#: Two pieces of one visual line are separate columns only when the gap between
#: them dwarfs a word space. 1.2 em clears justified spacing at its widest while
#: staying under the narrowest real gutter seen (9pt on govinfo, ~16pt on the
#: two-column ACL layout).
RUN_GAP_EM = 1.2
RUN_GAP_MIN_PT = 6.0

#: An x is inside a gutter if at most this fraction of the page's densest column
#: covers it — i.e. nothing but the occasional full-width line crosses.
COLUMN_VALLEY_RATIO = 0.25

#: ...and a real column stands on each side of it. Guards against reading the
#: blank right-hand margin of a narrow text block as a gutter.
COLUMN_FLANK_RATIO = 0.30

#: Consecutive characters advancing in y at constant x before the run is treated
#: as rotated text rather than as part of the body.
VERTICAL_RUN_MIN_CHARS = 6

#: Most characters bridged across a break in a rotated run. Three spans the
#: worst real case — a space, a single-digit day, and another space.
VERTICAL_BRIDGE_MAX = 3


@dataclass
class _Char:
    ch: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    font: str
    weight: int
    flags: int
    #: The glyph's **advance** box, from `FPDFText_GetLooseCharBox`, as opposed
    #: to `x0`/`x1` which are its *ink* box.
    #:
    #: The distinction decides whether word spacing can be recovered at all.
    #: Consecutive characters advance edge to edge, so their advance boxes touch
    #: — `G` ends at 80.66 and `T` begins at 80.64 — while their ink boxes leave
    #: a gap that varies with the glyph. A narrow glyph in a wide advance is the
    #: worst case and it is not rare: `1` inks about a third of its digit width,
    #: so the ink gap from `1` to a following `.` measures 2.32pt on
    #: `contracts/ca_gtc_2006-03.pdf` and any threshold low enough to catch a
    #: real missing space also splits `1005` into `1 005` and `ASSIGNMENT` into
    #: `AS SIGNMENT`. Ink boxes stay in `x0`/`x1` because the overlay highlights
    #: with them — Draftable's own rectangle for the `6` of `GTC 306` is
    #: 111.53–116.65, which is that glyph's ink box, not its advance.
    ax0: float = 0.0
    ax1: float = 0.0
    #: Height of that advance box, i.e. the em size **in page units**.
    #:
    #: Use this, not `size`. `FPDFText_GetFontSize` reports the size before the
    #: text matrix, so a producer that scales through the matrix reports 1.0 for
    #: 12pt text — every glyph on `contracts/ca_gtc_2006-03.pdf` does. Anything
    #: comparing a page distance against `size` then collapses: the paragraph
    #: break tested `gap > size * 1.6`, which at size 1.0 is 1.6pt against a real
    #: line spacing of ~14pt, so **every line became its own paragraph** — 120
    #: blocks for a four-page contract where Draftable reports 36.
    asize: float = 0.0


def _page_chars(textpage) -> list[_Char]:
    out: list[_Char] = []
    n = raw.FPDFText_CountChars(textpage.raw)
    buf = ctypes.create_string_buffer(256)
    loose = raw.FS_RECTF()
    for i in range(n):
        code = raw.FPDFText_GetUnicode(textpage.raw, i)
        ch = chr(code) if code else ""
        if not ch or ch in "\x00":
            continue
        # pdfTeX encodes the discretionary hyphen through a font slot with no
        # Unicode mapping and PDFium surfaces it as U+0002. The glyph on the
        # page is a hyphen — 2.45 x 0.63 pt on `research_papers/bert_v1.pdf` —
        # so it is decoded as one. Doing it here rather than in normalisation
        # keeps the character count identical, which the overlay's word boxes
        # depend on, and lets hyphenation repair see an ordinary line break.
        if ch == "\x02":
            ch = "-"
        left = ctypes.c_double()
        right = ctypes.c_double()
        bottom = ctypes.c_double()
        top = ctypes.c_double()
        ok = raw.FPDFText_GetCharBox(
            textpage.raw, i,
            ctypes.byref(left), ctypes.byref(right),
            ctypes.byref(bottom), ctypes.byref(top),
        )
        # PDFium reports no box for *generated* spaces — the ones it infers from
        # inter-glyph gaps rather than reading from the content stream — and
        # reports a **degenerate** box for spaces that are in the stream but
        # carry no advance of their own. The degenerate one is the nastier case:
        # it is not empty, it is a point at the text object's origin, which on
        # `research_papers/` sits ~7pt above the line the space belongs to. Left
        # alone it drags the space onto a neighbouring line and splits real lines
        # apart. Both cases carry the previous glyph's vertical extent instead.
        degenerate = ok and left.value == right.value and bottom.value == top.value
        if not ok or (degenerate and ch.isspace()):
            if ch.isspace() and out:
                prev = out[-1]
                out.append(
                    _Char(ch, prev.x1, prev.y0, prev.x1, prev.y1,
                          prev.size, prev.font, prev.weight, prev.flags,
                          prev.ax1, prev.ax1, prev.asize)
                )
            continue
        size = float(raw.FPDFText_GetFontSize(textpage.raw, i))
        flags = ctypes.c_int()
        ln = raw.FPDFText_GetFontInfo(
            textpage.raw, i, buf, 256, ctypes.byref(flags)
        )
        font = buf.raw[: max(ln - 1, 0)].decode("utf-8", "ignore") if ln else ""
        weight = int(raw.FPDFText_GetFontWeight(textpage.raw, i))
        # The advance box, for word-gap measurement. Falls back to the ink box
        # when PDFium will not give one, which only costs this glyph the better
        # measurement rather than breaking the line.
        if raw.FPDFText_GetLooseCharBox(textpage.raw, i, ctypes.byref(loose)):
            ax0, ax1 = float(loose.left), float(loose.right)
            asize = abs(float(loose.top) - float(loose.bottom))
        else:
            ax0, ax1 = left.value, right.value
            asize = abs(top.value - bottom.value)
        out.append(
            _Char(ch, left.value, bottom.value, right.value, top.value,
                  size, font, weight, flags.value, ax0, ax1, asize)
        )
    return out


def _visible(chars: list[_Char]) -> list[_Char]:
    """Glyphs that actually mark the page. A gutter is defined by the absence
    of *ink*; space glyphs carry boxes and would fill it in."""
    return [c for c in chars if not c.ch.isspace()]


def _same_column(chars: list[_Char], left: int, start: int, right: int) -> bool:
    """Whether `chars[start:right]` sits in the x band of its two neighbours.

    The guard on bridging. Without it a longer gap could pull genuinely
    horizontal text into a rotated run whenever the two happen to be adjacent in
    the character stream. Spaces carry no ink and are always allowed through.
    """
    lo = min(chars[left].x0, chars[right].x0)
    hi = max(chars[left].x1, chars[right].x1)
    span = max(hi - lo, 0.5)
    return all(
        c.ch.isspace() or (lo - span <= c.x0 and c.x1 <= hi + span)
        for c in chars[start:right]
    )


def _split_vertical_runs(
    chars: list[_Char],
) -> tuple[list[_Char], list[list[_Char]]]:
    """Separate rotated text from the horizontal stream.

    arXiv stamps the left margin with a 90°-rotated identifier. Every glyph of
    it sits at its own y, so line grouping treats each as a separate line and
    welds it onto whichever body line happens to overlap that y — the observed
    symptom is body blocks reading `'8 tion model called BERT, which stands
    for...'`, with the stamp's digits chewed into the prose one per line.

    The stamp is real text and a real difference between two arXiv revisions,
    so it is kept — but as its own reading-order region rather than as noise
    smeared through the body.

    Detection uses the PDF's own character order: rotated text advances in y at
    near-constant x, which upright text never does for more than a glyph or two.
    """
    n = len(chars)
    if n < VERTICAL_RUN_MIN_CHARS:
        return chars, []

    def steps_vertically(a: _Char, b: _Char) -> bool:
        w = max(a.x1 - a.x0, 0.5)
        h = max(a.y1 - a.y0, 0.5)
        return abs(b.x0 - a.x0) <= 0.6 * w and abs(b.y0 - a.y0) >= 0.4 * h

    vertical = [False] * n
    for i in range(n - 1):
        if steps_vertically(chars[i], chars[i + 1]):
            vertical[i] = vertical[i + 1] = True

    # Whitespace inside the stamp breaks the chain, because `steps_vertically`
    # compares *consecutive* glyphs and a space carries no usable advance. Short
    # gaps flanked by vertical text are therefore bridged.
    #
    # Bridging only a single character is not enough, and the failure is
    # silent. `attention_v1.pdf` is stamped `... [cs.CL] 12 Jun 2017`: the two
    # digits of `12` step vertically against each other, so each surrounding
    # space is a lone gap and closes. `attention_v5.pdf` is stamped
    # `... [cs.CL] 6 Dec 2017`, where the day is one glyph — `space, 6, space`
    # is three consecutive non-vertical characters. The run split in two, the
    # `6` was left behind in the body entirely, and the stamp came back as two
    # blocks that no longer matched the other revision's one.
    i = 1
    while i < n:
        if vertical[i] or not vertical[i - 1]:
            i += 1
            continue
        j = i
        while j < n and not vertical[j]:
            j += 1
        if j < n and (j - i) <= VERTICAL_BRIDGE_MAX and _same_column(chars, i - 1, i, j):
            for k in range(i, j):
                vertical[k] = True
        i = max(j, i + 1)

    horizontal: list[_Char] = []
    runs: list[list[_Char]] = []
    i = 0
    while i < n:
        if not vertical[i]:
            horizontal.append(chars[i])
            i += 1
            continue
        j = i
        while j < n and vertical[j]:
            j += 1
        if j - i >= VERTICAL_RUN_MIN_CHARS:
            runs.append(chars[i:j])
        else:
            horizontal.extend(chars[i:j])
        i = j
    return horizontal, runs


def _split_line_runs(line: list[_Char]) -> list[list[_Char]]:
    """Break one visual line wherever a gap dwarfs a word space.

    Used only to measure where text actually sits: two columns welded into one
    visual line must not be counted as covering the gutter between them.
    """
    vis = _visible(line)
    if not vis:
        return []
    size = max((c.size for c in vis), default=10.0) or 10.0
    threshold = max(RUN_GAP_EM * size, RUN_GAP_MIN_PT)
    runs = [[vis[0]]]
    for prev, cur in zip(vis, vis[1:]):
        if cur.x0 - prev.x1 >= threshold:
            runs.append([cur])
        else:
            runs[-1].append(cur)
    return runs


def _detect_gutters(
    lines: list[list[_Char]], page_width: float, gutter_pt: float
) -> list[tuple[float, float]]:
    """Locate vertical whitespace gutters from a **run-coverage profile**.

    Counting how many text runs cover each x, rather than hunting for gaps in
    the character distribution, is what makes a mixed-layout page work. On a
    paper's first page the full-width title, authors and affiliation cross the
    gutter, and in a midpoint histogram the gutter simply vanishes: measured on
    `research_papers/bert_v1.pdf` page 1 the real gutter shows a 4.2pt gap —
    under any usable threshold — while the widest gap on the page belongs to the
    rotated arXiv stamp out in the margin. Detection therefore fell back to
    single-column and interleaved the abstract with the introduction.

    Coverage keeps the gutter visible. Four full-width lines cross it against
    forty body lines on either side, so it still reads as a deep minimum, and
    the same profile reports it as *absent* on a genuinely single-column page.

    Returns the gutter intervals themselves, not split points: knowing a
    gutter's width is what later distinguishes a line that spans the columns
    from two column-lines that merely got grouped together.
    """
    if not lines:
        return []

    width = int(page_width) + 2
    cover = [0] * width
    runs = 0
    for line in lines:
        for run in _split_line_runs(line):
            runs += 1
            lo = max(0, int(min(c.x0 for c in run)))
            hi = min(width - 1, int(max(c.x1 for c in run)))
            for x in range(lo, hi + 1):
                cover[x] += 1

    peak = max(cover) if cover else 0
    if runs < 8 or peak < 4:
        return []

    # A gutter is crossed only by the occasional full-width line.
    ceiling = max(1.0, COLUMN_VALLEY_RATIO * peak)
    lo_bound = int(0.15 * page_width)
    hi_bound = min(int(0.85 * page_width), width - 1)

    # A gutter has columns on *both* sides. Without that requirement the blank
    # right-hand margin of a narrow text block is itself a valley, and a
    # single-column page reads as two columns with an empty second one.
    flank = max(1.0, COLUMN_FLANK_RATIO * peak)

    valleys: list[tuple[float, float, float]] = []
    x = lo_bound
    while x <= hi_bound:
        if cover[x] > ceiling:
            x += 1
            continue
        start = x
        while x <= hi_bound and cover[x] <= ceiling:
            x += 1
        if x - start < gutter_pt:
            continue
        if max(cover[:start], default=0) >= flank and \
                max(cover[x:], default=0) >= flank:
            valleys.append((x - start, float(start), float(x)))

    if not valleys:
        return []
    valleys.sort(reverse=True)
    return sorted((lo, hi) for _, lo, hi in valleys[:2])


def _crosses_gutter(vis: list[_Char], g0: float, g1: float) -> bool:
    """Does this line run *through* the gutter rather than stop either side?

    Decided on the widest ink-free interval the line leaves around the gutter,
    not on whether some glyph straddles a point. Both simpler tests fail on real
    pages: any-overlap-with-the-interval lets a hyphen poking a point past the
    column edge weld two column-lines into one (`'...SQuAD v1.1 ques- jor
    limitation is that...'`), while requiring a glyph to span the gutter's
    centre fails whenever an ordinary word space in a title lands on it.

    A genuine two-column line leaves a gap as wide as the gutter, by
    construction — the gutter is where every such line leaves one.
    """
    centre = (g0 + g1) / 2
    left = [c.x1 for c in vis if c.x1 <= centre]
    right = [c.x0 for c in vis if c.x0 >= centre]
    if not left or not right:
        return False
    return (min(right) - max(left)) < 0.9 * (g1 - g0)


def _segment_lines(
    chars: list[_Char],
    rough: list[list[_Char]],
    gutters: list[tuple[float, float]],
    page_width: float,
) -> list[tuple[int | None, list[_Char]]]:
    """Split a page into full-width lines plus per-column lines.

    A line whose ink crosses a gutter is **full width** — a title, a spanning
    caption, a table running the page. Everything else belongs to one column.

    The column text is then grouped into lines **again, within its own band**.
    That second pass is not redundant: grouping across the whole page merges a
    line in one column with a line in the next whenever their baselines land
    within a couple of points of each other, which on a two-column paper is
    most of them. Once merged, the greedy line builder has a span covering both
    and starts stranding the rest of the page's glyphs by height — the observed
    symptom is one line arriving as `'T f Ulik l'` and the next as
    `'rans ormers. n e recent anguage repre'`, the tall glyphs and the x-height
    glyphs of `'Transformers. Unlike recent language repre-'` torn apart.
    """
    if not gutters:
        return [(0, ln) for ln in rough if _visible(ln)]

    out: list[tuple[int | None, list[_Char]]] = []
    full_ids: set[int] = set()
    for line in rough:
        vis = _visible(line)
        if not vis:
            continue
        if any(_crosses_gutter(vis, g0, g1) for g0, g1 in gutters):
            out.append((None, line))
            full_ids.update(id(c) for c in line)

    rest = [c for c in chars if id(c) not in full_ids]
    centres = [(g0 + g1) / 2 for g0, g1 in gutters]

    bands: list[list[_Char]] = [[] for _ in range(len(gutters) + 1)]
    for c in rest:
        mid = (c.x0 + c.x1) / 2
        bands[sum(1 for g in centres if mid >= g)].append(c)

    for col, band in enumerate(bands):
        for line in _group_lines(band):
            if _visible(line):
                out.append((col, line))
    return out


def _reading_order(
    entries: list[tuple[int | None, list[_Char]]],
) -> list[tuple[int, list[list[_Char]]]]:
    """Order a page's lines the way it is read, as (column, lines) runs.

    Full-width lines partition the page into zones. Within a zone the columns
    are read one after another, top to bottom — but a zone boundary also ends a
    paragraph, which is why the lines are returned grouped rather than flat:
    the caller must not merge the last line of a column into the first line of
    whatever follows it.
    """
    ordered = sorted(entries, key=lambda e: -max(c.y1 for c in e[1]))

    regions: list[tuple[str, list[tuple[int | None, list[_Char]]]]] = []
    full: list[tuple[int | None, list[_Char]]] = []
    cols: list[tuple[int | None, list[_Char]]] = []
    for col, line in ordered:
        if col is None:
            if cols:
                regions.append(("cols", cols))
                cols = []
            full.append((0, line))
        else:
            if full:
                regions.append(("full", full))
                full = []
            cols.append((col, line))
    if full:
        regions.append(("full", full))
    if cols:
        regions.append(("cols", cols))

    out: list[tuple[int, list[list[_Char]]]] = []
    for kind, items in regions:
        if kind == "full":
            out.append((0, [ln for _, ln in items]))
        else:
            for col in sorted({c for c, _ in items if c is not None}):
                out.append((col, [ln for c, ln in items if c == col]))
    return out


def _group_lines(chars: list[_Char]) -> list[list[_Char]]:
    """Group characters into visual lines by **vertical overlap**, not by
    equality of box tops.

    Matching on `y1` alone splits a line wherever the glyphs have different
    heights: a comma's box top sits a quarter of an em below a capital's, which
    exceeds any tolerance tight enough to keep adjacent lines apart. The
    observed symptom on real documents was whole blocks consisting of nothing
    but punctuation — `'. , , , ,'` — with the words stranded elsewhere.

    Overlap is the right test because a comma's box, however short, still lies
    within the vertical span of the line it belongs to.
    """
    lines: list[list[_Char]] = []
    spans: list[tuple[float, float]] = []  # (y_lo, y_hi) per line

    for ch in sorted(chars, key=lambda c: (-c.y1, c.x0)):
        c_lo, c_hi = min(ch.y0, ch.y1), max(ch.y0, ch.y1)
        height = max(c_hi - c_lo, 0.1)

        # Candidates are bounded by *vertical distance*, not by how recently a
        # line was created. Bounding by recency looks equivalent — the input is
        # sorted top-down — but is not, because a glyph's sort key is its box
        # top and short glyphs sit well below the line they belong to. Any line
        # whose own top falls between the two gets created in between, and with
        # a three-line window the real line drops out of range.
        #
        # The symptom is a spurious one-glyph line. On
        # `contracts/nj_terms_2023-06.pdf` the underscore of
        # `.../contract_compliance/` — 0.5pt tall, 6pt below its neighbours —
        # became its own line, so the URL came back as `contract compliance`
        # with an inferred space and read as an edit against the 2021 edition,
        # which is byte-identical there. The same page in the 2021 file has 131
        # fewer glyphs and happened to stay inside the window.
        best_idx: int | None = None
        best_overlap = 0.0
        for idx in range(len(lines) - 1, -1, -1):
            l_lo, l_hi = spans[idx]
            if l_hi < c_hi - MAX_LINE_LOOKBACK_PT:
                break
            overlap = min(c_hi, l_hi) - max(c_lo, l_lo)
            if overlap >= 0.35 * height or abs(l_hi - c_hi) <= LINE_Y_TOLERANCE:
                # Best overlap rather than first match: a subscript can sit
                # inside two adjacent lines' spans, and it belongs to the one it
                # shares the most ink with.
                if best_idx is None or overlap > best_overlap:
                    best_idx, best_overlap = idx, overlap

        if best_idx is None:
            lines.append([ch])
            spans.append((c_lo, c_hi))
        else:
            l_lo, l_hi = spans[best_idx]
            lines[best_idx].append(ch)
            spans[best_idx] = (min(l_lo, c_lo), max(l_hi, c_hi))

    for line in lines:
        line.sort(key=lambda c: c.x0)
    return lines


#: A gap wider than this fraction of the font size is a word break. 0.22 em is
#: below a typical space advance (~0.25-0.33 em) but above normal inter-letter
#: spacing, including the loose tracking justified text produces.
SPACE_GAP_EM = 0.22


def _line_text(line: list[_Char]) -> str:
    """Assemble a line's text, **inferring spaces from horizontal gaps**.

    Many real PDFs — including most of `real_world_corpus/contracts/` and
    `regulations/` — never emit space glyphs at all. They position each word
    with a TJ displacement, so the character stream is
    `perjury,theminimum,ifnotexact`. Joining glyphs naively welds every word
    together, which destroys tokenisation, hyphenation repair, sentence
    segmentation and every similarity measure downstream. Reconstructing the
    space from geometry is not optional for this corpus.
    """
    if not line:
        return ""

    threshold = _space_threshold(line)
    parts: list[str] = [line[0].ch]
    for prev, cur in zip(line, line[1:]):
        if not cur.ch.isspace() and not prev.ch.isspace():
            if (cur.ax0 - prev.ax1) > threshold:
                parts.append(" ")
        parts.append(cur.ch)
    return "".join(parts).strip()


#: Share of a character's advance width that an inter-glyph gap must exceed
#: before it counts as a word space. A word space is a whole advance of its own
#: (~0.25em for a space glyph, more for the wider gaps producers actually emit),
#: while consecutive characters advance edge to edge, so the two regimes are
#: separated by a wide margin and the exact value is not delicate.
SPACE_GAP_RATIO = 0.28


def _space_threshold(line: list[_Char]) -> float:
    """How wide a gap has to be, on this line, to mean a word break.

    Scaled by the line's own median advance width rather than by the reported
    font size, because the font size is not reliable: every glyph on
    `contracts/ca_gtc_2006-03.pdf` reports `size` 1.0 — the text is scaled
    through the text matrix instead — so any `fraction * size` threshold
    collapses to a fraction of a point and turns every ordinary letter gap into
    a space. The advance width is measured from the page, so it is right
    whatever the producer did with the matrix.
    """
    widths = sorted(
        c.ax1 - c.ax0 for c in line if not c.ch.isspace() and c.ax1 > c.ax0
    )
    if not widths:
        return 1.0
    median_advance = widths[len(widths) // 2]
    return max(median_advance * SPACE_GAP_RATIO, 0.4)


#: Smallest first-line indent that starts a new paragraph, as a share of the em
#: and as an absolute floor. `21 CFR 11` indents by 8.2pt at a 6.94pt em — 1.2 em
#: — and justified body lines vary by well under a point, so the two regimes are
#: far apart.
PARA_INDENT_EM = 0.30
PARA_INDENT_MIN_PT = 2.0


def _starts_paragraph(
    x0: float,
    left_margin: float | None,
    prev_x1: float | None,
    col_right: float,
    size: float,
) -> bool:
    """Whether an indented line begins a new paragraph.

    Dense legal typesetting separates paragraphs by a first-line indent alone,
    with no extra leading — `21 CFR 11` sets nine-point leading throughout and
    marks every new paragraph only by indenting `(2)`, `(3)`, `(f)` — so a
    vertical-gap rule cannot see them. Left to the gap rule the whole column
    arrives as one block, which is how a five-page regulation came back with
    four consecutive paragraphs fused into a single insertion where Draftable
    reports four.

    The indent is required to coincide with the **previous line ending short of
    the column**, which is what a paragraph's last line does. That second
    condition is what keeps a hanging indent — a definition list whose
    continuation lines are indented under a flush first line — from splitting at
    every line: there the previous line runs to the right margin.
    """
    if left_margin is None or prev_x1 is None:
        return False
    indent = max(size * PARA_INDENT_EM, PARA_INDENT_MIN_PT)
    return x0 > left_margin + indent and prev_x1 < col_right - indent


def _line_text_and_boxes(
    line: list[_Char],
) -> tuple[str, list[tuple[float, float, float, float] | None]]:
    """As `_line_text`, but also returns the source glyph box for every
    character it emits.

    This is what makes Draftable-style overlay highlighting possible: to draw a
    rectangle over exactly the words that changed, the viewer needs to map a
    character range in the extracted text back to page coordinates. Inferred
    spaces have no glyph and carry `None`.
    """
    if not line:
        return "", []

    pairs = list(zip(line, line[1:]))
    threshold = _space_threshold(line)

    chars: list[str] = [line[0].ch]
    boxes: list[tuple[float, float, float, float] | None] = [
        (line[0].x0, line[0].y0, line[0].x1, line[0].y1)
    ]
    for prev, cur in pairs:
        if not cur.ch.isspace() and not prev.ch.isspace():
            if (cur.ax0 - prev.ax1) > threshold:
                chars.append(" ")
                boxes.append(None)
        chars.append(cur.ch)
        boxes.append((cur.x0, cur.y0, cur.x1, cur.y1))

    text = "".join(chars)
    # Mirror `_line_text`'s strip, keeping boxes aligned to the survivors.
    lead = len(text) - len(text.lstrip())
    trail = len(text) - len(text.rstrip())
    end = len(text) - trail
    return text[lead:end], boxes[lead:end]


def _words_from_boxes(
    text: str, boxes: list[tuple[float, float, float, float] | None]
) -> list[dict]:
    """Group per-character boxes into per-word rectangles.

    Returns `[{"s": start, "e": end, "b": [x0, y0, x1, y1]}]` with offsets into
    `text`. Words whose characters were all inferred (no glyph) are skipped —
    there is nothing on the page to highlight.
    """
    words: list[dict] = []
    i = 0
    n = min(len(text), len(boxes))
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        present: list[tuple[float, float, float, float]] = []
        while j < n and not text[j].isspace():
            if boxes[j] is not None:
                present.append(boxes[j])  # type: ignore[arg-type]
            j += 1
        if present:
            words.append(
                {
                    "s": i,
                    "e": j,
                    "b": [
                        min(b[0] for b in present),
                        min(b[1] for b in present),
                        max(b[2] for b in present),
                        max(b[3] for b in present),
                    ],
                }
            )
        i = j
    return words


def _dominant_style(chars: list[_Char]) -> Style:
    from collections import Counter

    if not chars:
        return Style()
    font = Counter(c.font for c in chars).most_common(1)[0][0]
    size = Counter(round(c.size, 1) for c in chars).most_common(1)[0][0]
    weight = Counter(c.weight for c in chars).most_common(1)[0][0]
    flags = Counter(c.flags for c in chars).most_common(1)[0][0]
    return Style(
        font_family_raw=font or None,
        font_size_pt=float(size) if size else None,
        bold=weight >= 600,
        # PDFium font flag bit 6 (0x40) is the italic bit in the FontDescriptor.
        italic=bool(flags & 0x40),
    )


def _classify_page(char_count: int, image_area_fraction: float) -> PageClass:
    has_text = char_count >= MIN_CHARS_FOR_TEXT
    dominant_image = image_area_fraction >= IMAGE_AREA_DOMINANT
    if has_text and not dominant_image:
        return PageClass.NATIVE
    if has_text and dominant_image:
        return PageClass.HYBRID
    if not has_text and dominant_image:
        return PageClass.SCANNED
    return PageClass.SPARSE


class ScannedDocumentError(ValueError):
    """Raised when the scan gate rejects. Re-exported via pipeline."""


def _attach_tables(path: Path, doc: NDM) -> None:
    """Append C16 table blocks from the pdfplumber path (`plan.md` §4.1).

    Tables are appended rather than interleaved: pypdfium2 already emitted the
    table's text as ordinary paragraphs, and splicing a second representation
    into reading order would double-count every cell in the text diff. The table
    blocks exist so C16 can compare grids; the text path is unchanged.
    """
    from .. import config
    from ..ndm import make_block_id

    if not config.PDF_TABLES_ENABLED:
        return
    from .pdf_tables import extract_tables

    found = extract_tables(path)
    if not found:
        return

    order = max((b.order for b in doc.blocks), default=-1) + 1
    for t in found:
        grid = t["grid"]
        flat = " | ".join(
            " / ".join(c for c in row if c) for row in grid if any(row)
        )
        doc.blocks.append(
            Block(
                block_id=make_block_id(order),
                type=BlockType.TABLE,
                order=order,
                text=flat,
                raw_text=flat,
                geometry=Geometry(page=t["page"], bbox=t["bbox"]),
                provenance=Provenance(extractor="pdfplumber"),
                attrs={
                    "grid": grid,
                    "rows": len(grid),
                    "cols": max((len(r) for r in grid), default=0),
                },
            )
        )
        order += 1
    doc.metadata.table_count = len(found)


def parse_pdf(path: Path, *, gutter_pt: float = DEFAULT_GUTTER_PT) -> NDM:
    pdf = pdfium.PdfDocument(str(path))

    meta = DocumentMetadata(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        sha256=file_sha256(path),
        mime_type="application/pdf",
        page_count=len(pdf),
    )
    for key, label in (
        ("Title", "title"), ("Author", "author"), ("Subject", "subject"),
        ("Keywords", "keywords"), ("Creator", "creator"),
        ("Producer", "producer"), ("CreationDate", "creation_date"),
        ("ModDate", "modification_date"),
    ):
        try:
            value = pdf.get_metadata_value(key)
            if value:
                meta.extra[label] = value
        except Exception:  # noqa: BLE001 - metadata is best-effort
            pass

    blocks: list[Block] = []
    assets: list[Asset] = []
    page_classes: list[PageClass] = []
    order = 0
    fonts_seen: set[str] = set()

    for page_index in range(len(pdf)):
        page = pdf[page_index]
        width, height = page.get_size()
        textpage = page.get_textpage()
        chars = _page_chars(textpage)

        # --- image inventory + coverage for the scan gate -----------------
        image_area = 0.0
        for obj in page.get_objects():
            if obj.type == raw.FPDF_PAGEOBJ_IMAGE:
                try:
                    x0, y0, x1, y1 = obj.get_pos()
                    image_area += abs((x1 - x0) * (y1 - y0))
                    assets.append(
                        Asset(
                            asset_id=f"img_p{page_index}_{len(assets)}",
                            sha256=hashlib.sha256(
                                f"{path.name}:{page_index}:{x0}:{y0}:{x1}:{y1}"
                                .encode()
                            ).hexdigest(),
                            bbox=(x0, y0, x1, y1),
                            page=page_index,
                        )
                    )
                except Exception:  # noqa: BLE001
                    pass

        page_area = max(width * height, 1.0)
        page_classes.append(
            _classify_page(len(chars), min(image_area / page_area, 1.0))
        )

        for c in chars:
            if c.font:
                fonts_seen.add(c.font)

        # --- reading order: zones, columns, lines, then paragraphs --------
        horizontal, vertical_runs = _split_vertical_runs(chars)
        raw_lines = _group_lines(horizontal)
        gutters = _detect_gutters(raw_lines, width, gutter_pt)
        sequences = _reading_order(
            _segment_lines(horizontal, raw_lines, gutters, width)
        )
        for run in vertical_runs:
            sequences.append((0, [run]))

        for col_index, lines in sequences:
            para_chars: list[_Char] = []
            para_lines: list[list[_Char]] = []
            prev_y: float | None = None
            prev_size: float | None = None

            def _flush() -> None:
                nonlocal order, para_chars, para_lines
                if not para_chars:
                    return
                # Text and per-character geometry are built together so word
                # boxes stay aligned with the offsets the viewer will use.
                line_texts: list[str] = []
                line_boxes: list[list] = []
                for ln in para_lines:
                    t, b = _line_text_and_boxes(ln)
                    line_texts.append(t)
                    line_boxes.append(b)

                joined: list[str] = []
                joined_boxes: list = []
                for idx, t in enumerate(line_texts):
                    if idx:
                        joined.append("\n")
                        joined_boxes.append(None)
                    joined.append(t)
                    joined_boxes.extend(line_boxes[idx])
                raw_joined = "".join(joined)

                lead = len(raw_joined) - len(raw_joined.lstrip())
                trail = len(raw_joined) - len(raw_joined.rstrip())
                text = raw_joined[lead : len(raw_joined) - trail]
                aligned_boxes = joined_boxes[lead : len(raw_joined) - trail]
                word_boxes = _words_from_boxes(text, aligned_boxes)
                if text:
                    style = _dominant_style(para_chars)
                    xs0 = min(ch.x0 for ch in para_chars)
                    ys0 = min(ch.y0 for ch in para_chars)
                    xs1 = max(ch.x1 for ch in para_chars)
                    ys1 = max(ch.y1 for ch in para_chars)
                    blocks.append(
                        Block(
                            block_id=make_block_id(order),
                            type=BlockType.PARAGRAPH,
                            order=order,
                            text=text,
                            raw_text=text,
                            style=style,
                            geometry=Geometry(
                                page=page_index,
                                bbox=(xs0, ys0, xs1, ys1),
                                column=col_index,
                            ),
                            attrs={
                                "words": word_boxes,
                                "page_width": width,
                                "page_height": height,
                            },
                            provenance=Provenance(
                                extractor="pypdfium2",
                                source=(
                                    TextProvenance.OCR_EMBEDDED
                                    if page_classes[page_index] is PageClass.HYBRID
                                    else TextProvenance.NATIVE
                                ),
                            ),
                        )
                    )
                    order += 1
                para_chars = []
                para_lines = []

            # The column's right edge, for the "previous line ended short"
            # half of the indent rule below.
            col_right = max(
                (max(c.x1 for c in _visible(ln)) for ln in lines if _visible(ln)),
                default=0.0,
            )
            left_margin: float | None = None
            prev_x1: float | None = None

            for line in lines:
                vis = _visible(line)
                if not vis:
                    continue
                # Off the whole line, not off its leftmost glyph: a line that
                # happens to begin with a comma would otherwise report a
                # baseline a quarter of an em low and split the paragraph.
                y = max(c.y1 for c in vis)
                # `asize`, not `size`: see `_Char.asize`. Falls back to the ink
                # height, which under-reports by the descender but is still the
                # right order of magnitude, and finally to 10pt.
                size = (
                    max((c.asize for c in vis), default=0.0)
                    or (max(c.y1 for c in vis) - min(c.y0 for c in vis))
                    or 10.0
                )
                x0 = min(c.x0 for c in vis)
                if prev_y is not None:
                    gap = prev_y - y
                    if gap > (prev_size or size) * PARA_GAP_FACTOR:
                        _flush()
                        left_margin = None
                    elif _starts_paragraph(
                        x0, left_margin, prev_x1, col_right, size
                    ):
                        _flush()
                        left_margin = None
                para_lines.append(line)
                para_chars.extend(line)
                left_margin = x0 if left_margin is None else min(left_margin, x0)
                prev_y, prev_size, prev_x1 = y, size, max(c.x1 for c in vis)
            _flush()

    # --- scan-gate document policy ---------------------------------------
    scanned = [i for i, pc in enumerate(page_classes) if pc is PageClass.SCANNED]
    total_pages = max(len(page_classes), 1)
    doc = NDM(
        doc_id=meta.sha256 or "",
        source_format=SourceFormat.PDF,
        metadata=meta,
        blocks=blocks,
        assets=assets,
        page_classes=page_classes,
        unanalyzable_pages=scanned,
    )

    if len(scanned) / total_pages > SCANNED_REJECT_RATIO:
        raise ScannedDocumentError(
            f"{path.name}: {len(scanned)}/{total_pages} pages are image-only "
            f"(pages {scanned[:10]}{'...' if len(scanned) > 10 else ''}). "
            "OCR is required and is out of scope for this platform."
        )
    if scanned:
        doc.warnings.append(
            f"{len(scanned)} image-only page(s) excluded from analysis: {scanned}"
        )
    hybrid = [i for i, pc in enumerate(page_classes) if pc is PageClass.HYBRID]
    if hybrid:
        doc.warnings.append(
            f"{len(hybrid)} page(s) carry a vendor OCR text layer rather than "
            "native text; reported text differences on these pages may be "
            "scanning artifacts"
        )

    _attach_tables(path, doc)

    full = " ".join(b.text for b in blocks)
    meta.word_count = len(full.split())
    meta.character_count = len(full)
    meta.paragraph_count = len(blocks)
    meta.image_count = len(assets)
    meta.extra["embedded_fonts"] = sorted(fonts_seen)[:50]
    meta.extra["page_classes"] = [pc.value for pc in page_classes]
    return doc
