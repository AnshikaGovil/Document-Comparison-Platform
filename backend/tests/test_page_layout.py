"""Page segmentation: zones, columns, rotated text, paragraphs.

Every case here was a real defect found by running two revisions of the same
paper (`research_papers/bert_v1.pdf` -> `bert_v2.pdf`) through the side-by-side
view. They share one shape: the text came out *plausible but scrambled*, which
no schema check and no type checker can catch, and which the aligner can then
only report as a document rewritten from scratch.
"""

from __future__ import annotations

import pytest

from app.diff.align import align_blocks
from app.normalize import repair_hyphenation
from app.parsers import parse
from app.parsers.pdf import (
    _Char,
    _detect_gutters,
    _group_lines,
    _reading_order,
    _segment_lines,
    _split_vertical_runs,
)


def _line(text: str, x: float, y: float, size: float = 10.0,
          advance: float = 5.0) -> list[_Char]:
    """A horizontal run of characters starting at (x, y)."""
    out = []
    for i, ch in enumerate(text):
        x0 = x + i * advance
        out.append(_Char(ch, x0, y, x0 + advance * 0.9, y + size * 0.7,
                         size, "Test", 400, 0))
    return out


def _column_page(n_lines: int = 12) -> list[list[_Char]]:
    """A two-column page: left column at x=72, right at x=320."""
    lines = []
    for i in range(n_lines):
        y = 700 - i * 12
        lines.append(_line("left column text here", 72, y))
        lines.append(_line("right column text ok", 320, y))
    return lines


# --------------------------------------------------------------------------
# Gutter detection
# --------------------------------------------------------------------------


def test_a_two_column_page_has_a_gutter():
    lines = _column_page()
    gutters = _detect_gutters(lines, 595, 6.0)
    assert len(gutters) == 1
    g0, g1 = gutters[0]
    assert 165 < g0 < g1 < 325, f"gutter {gutters[0]} is not between the columns"


def test_a_single_column_page_has_no_gutter():
    lines = [_line("one wide column of running text", 72, 700 - i * 12)
             for i in range(12)]
    assert _detect_gutters(lines, 595, 6.0) == []


def test_full_width_lines_do_not_hide_the_gutter():
    """The defect that started this: a paper's title, authors and affiliation
    span both columns, and in a character-midpoint histogram they fill the
    gutter in completely — the real gutter measured a 4.2pt gap while the widest
    gap on the page belonged to a rotated stamp in the margin. Detection fell
    back to single-column and interleaved the abstract with the introduction."""
    lines = _column_page()
    for i, y in enumerate((760, 745, 730)):
        lines.append(_line("A Title That Spans The Entire Page Width", 100, y))

    gutters = _detect_gutters(lines, 595, 6.0)
    assert gutters, "full-width header lines suppressed the gutter"
    g0, g1 = gutters[0]
    assert 165 < g0 < g1 < 325


def test_full_width_lines_are_their_own_zone_and_are_not_split():
    lines = _column_page()
    title = _line("A Title That Spans The Entire Page Width", 100, 760)
    lines.append(title)

    gutters = _detect_gutters(lines, 595, 6.0)
    chars = [c for ln in lines for c in ln]
    entries = _segment_lines(chars, _group_lines(chars), gutters, 595)

    full = [ln for col, ln in entries if col is None]
    assert len(full) == 1
    assert "".join(c.ch for c in full[0]).strip().startswith("A Title")


def test_columns_are_read_one_after_the_other_not_interleaved():
    lines = _column_page(n_lines=6)
    chars = [c for ln in lines for c in ln]
    gutters = _detect_gutters(lines, 595, 6.0)
    seqs = _reading_order(_segment_lines(chars, _group_lines(chars), gutters, 595))

    assert len(seqs) == 2, "expected one sequence per column"
    for col, seq in seqs:
        texts = {"".join(c.ch for c in ln).strip() for ln in seq}
        assert len(texts) == 1, f"column {col} mixed text from both columns: {texts}"


# --------------------------------------------------------------------------
# Rotated text
# --------------------------------------------------------------------------


def test_rotated_text_is_separated_from_the_body():
    """arXiv stamps the margin with a 90-degree-rotated identifier. Each glyph
    sits at its own y, so line grouping welds it onto whichever body line
    overlaps — body blocks arrived reading `'8 tion model called BERT...'`."""
    body = _line("ordinary body text", 72, 700)
    stamp = [
        _Char(ch, 20.0, 400.0 + i * 6, 26.0, 406.0 + i * 6, 9.0, "Test", 400, 0)
        for i, ch in enumerate("arXiv:1810.04805v1")
    ]
    horizontal, runs = _split_vertical_runs(body + stamp)

    assert len(runs) == 1
    assert "".join(c.ch for c in runs[0]) == "arXiv:1810.04805v1"
    assert all(c.y0 == 700 for c in horizontal), "body text was misclassified"


def test_upright_text_is_never_taken_for_a_rotated_run():
    _horizontal, runs = _split_vertical_runs(_line("plain upright text", 72, 700))
    assert runs == []


# --------------------------------------------------------------------------
# Paragraph integrity
# --------------------------------------------------------------------------


@pytest.mark.corpus
def test_a_paragraph_is_not_split_into_one_block_per_line(corpus_dir):
    """Guards a regression from an indent-based paragraph splitter: a paper's
    abstract sits in a narrower measure than the body, so every one of its
    lines looked both indented and preceded by a short line, and the abstract
    came out as twenty one-line blocks. Hyphenation repair works *within* a
    block, so it then could not rejoin `representa-` to `tion` either."""
    path = corpus_dir / "research_papers" / "bert_v1.pdf"
    if not path.exists():
        pytest.skip("bert_v1.pdf not present")

    doc = parse(path)
    page0 = [b for b in doc.text_blocks()
             if b.geometry and b.geometry.page == 0]
    assert page0
    longest = max(len(b.text) for b in page0)
    assert longest > 400, (
        f"longest block on the title page is {longest} chars — paragraphs are "
        "being cut into individual lines"
    )
    assert not any(b.text.rstrip().endswith("-") for b in page0), \
        "a block ends on a line-break hyphen, so the paragraph was split mid-word"


# --------------------------------------------------------------------------
# Hyphenation
# --------------------------------------------------------------------------


def test_a_pdftex_soft_hyphen_is_repaired():
    """pdfTeX encodes the discretionary hyphen through an unmapped font slot,
    which PDFium surfaces as U+0002. Repair runs before control characters are
    stripped so this is still recoverable; otherwise every hyphenated line break
    in the document becomes a phantom two-word change."""
    out, joined = repair_hyphenation("language representa\x02\ntion model")
    assert out == "language representation model"
    assert joined == 1


def test_an_ordinary_line_break_hyphen_is_still_repaired():
    out, joined = repair_hyphenation("fine-\ngrained output")
    assert out == "finegrained output"
    assert joined == 1


def test_a_compound_across_a_break_is_not_joined_when_capitalised():
    out, joined = repair_hyphenation("Ming-\nWei Chang")
    assert joined == 0
    assert out == "Ming-\nWei Chang"


# --------------------------------------------------------------------------
# End to end, on the corpus
# --------------------------------------------------------------------------


@pytest.mark.corpus
def test_the_bert_first_page_is_not_scrambled(corpus_dir):
    """The whole point, checked on the real file: page 1 of a two-column paper
    must yield the abstract and the introduction as separate running text, not
    one interleaved with the other."""
    path = corpus_dir / "research_papers" / "bert_v1.pdf"
    if not path.exists():
        pytest.skip("bert_v1.pdf not present")

    doc = parse(path)
    page0 = [b for b in doc.text_blocks()
             if b.geometry and b.geometry.page == 0]
    assert page0

    joined = " ".join(b.text for b in page0)
    assert "Bidirectional Encoder Representations from Transformers" in joined
    # The interleaved output welded the abstract's first line to the second
    # column's running text.
    assert "representation model called BERT, which stands for" in joined
    for blk in page0:
        assert "\x02" not in blk.text

    # The rotated stamp survives as its own block rather than as digits chewed
    # into the prose.
    assert any(b.text.startswith("arXiv:") for b in page0), \
        "the rotated arXiv stamp was lost or merged into the body"


@pytest.mark.corpus
def test_relocated_sections_are_matched_not_reported_as_rewrites(corpus_dir):
    """bert_v2 moves whole sections into appendices. Anchors are monotonic, so
    those blocks can never meet their partner inside an anchor segment; without
    the global pass each one is a delete plus an unrelated insert."""
    a = corpus_dir / "research_papers" / "bert_v1.pdf"
    b = corpus_dir / "research_papers" / "bert_v2.pdf"
    if not (a.exists() and b.exists()):
        pytest.skip("bert corpus pair not present")

    doc_a, doc_b = parse(a), parse(b)
    blocks_a, blocks_b = doc_a.text_blocks(), doc_b.text_blocks()
    alignment = align_blocks(blocks_a, blocks_b)

    # The anchored segment pass alone reaches ~37% of A's blocks on this pair;
    # the global pass takes it to ~50%. The bar guards that recovery, not a
    # target — see execution_steps.md §9.6 for what the remaining half is.
    assert len(alignment.relocated) >= 20, (
        f"the global pass recovered only {len(alignment.relocated)} blocks"
    )
    matched = len(alignment.a_to_b) / len(blocks_a)
    assert matched > 0.45, f"only {matched:.0%} of A blocks aligned"


# --------------------------------------------------------------------------
# Line grouping must not depend on how recently a line was created
# --------------------------------------------------------------------------


def _vrun(text: str, x: float, y_top: float, step: float = 12.0) -> list[_Char]:
    """A 90°-rotated run, with spaces boxed the way `_page_chars` boxes them.

    The space handling is the whole point. PDFium reports no usable box for a
    space, so the extractor gives it a zero-width box carrying the *previous*
    glyph's vertical extent. That is what breaks the vertical chain either side
    of a space — model spaces as ordinary stepping glyphs and the defect cannot
    be reproduced at all.
    """
    out: list[_Char] = []
    y = y_top
    for ch in text:
        if ch.isspace() and out:
            prev = out[-1]
            out.append(
                _Char(ch, prev.x1, prev.y0, prev.x1, prev.y1, 10.0, "Test", 400, 0)
            )
            continue
        out.append(_Char(ch, x, y - step * 0.7, x + 8.0, y, 10.0, "Test", 400, 0))
        y -= step
    return out


@pytest.mark.corpus
def test_a_low_short_glyph_joins_its_own_line_not_a_new_one(corpus_dir):
    """An underscore is 0.5pt tall and sits below its neighbours, so it sorts
    long after them by box top. Candidate lines were bounded by *recency*, and
    any line whose own top fell in between pushed the real line out of the
    three-line window.

    Symptom: the underscore of `.../contract_compliance/` became a line of its
    own, the URL came back as `contract compliance` with an inferred space, and
    it read as an edit against the 2021 edition — which is byte-identical there.
    The 2021 file has 131 fewer glyphs on the page and happened to stay inside
    the window, so both editions are asserted.

    Deliberately a corpus test: the trigger is how one real page's glyphs
    distribute in y, and a synthetic fixture small enough to write by hand keeps
    all its filler on one merged line and reproduces nothing.
    """
    for name in ("nj_terms_2021-12.pdf", "nj_terms_2023-06.pdf"):
        path = corpus_dir / "contracts" / name
        if not path.exists():
            pytest.skip(f"{name} not present")
        text = "\n".join(b.text for b in parse(path).text_blocks())
        assert "contract_compliance" in text, f"{name}: underscore lost"
        assert "contract compliance" not in text, f"{name}: underscore became a space"


def test_line_grouping_picks_the_best_overlap_not_the_first_match():
    """A glyph whose box straddles two lines belongs to the one it shares the
    most vertical extent with."""
    chars = _line("upper", 100.0, 700.0) + _line("lower", 100.0, 686.0)
    # A comma sitting squarely in the lower line's band.
    chars += [_Char(",", 160.0, 686.0, 162.0, 688.0, 10.0, "Test", 400, 0)]
    lines = _group_lines(chars)
    home = [ln for ln in lines if any(c.ch == "," for c in ln)][0]
    assert any(c.ch == "l" for c in home), "comma joined the wrong line"


# --------------------------------------------------------------------------
# Rotated runs must survive a single-glyph token
# --------------------------------------------------------------------------


def test_single_char_token_does_not_break_a_rotated_run():
    """`... [cs.CL] 6 Dec 2017` — the day is one glyph, so `space 6 space` is
    three consecutive non-vertical characters and a single-gap bridge cannot
    span it.

    On `attention_v5.pdf` the run split in two and the `6` was dropped into the
    body entirely, leaving a stamp that no longer matched `attention_v1.pdf`'s.
    """
    chars = _vrun("arXiv:1706.03762v5 [cs.CL] 6 Dec 2017", 18.0, 575.0)
    body, runs = _split_vertical_runs(chars)
    assert len(runs) == 1, f"stamp split into {len(runs)} runs"
    text = "".join(c.ch for c in sorted(runs[0], key=lambda c: -c.y1))
    assert text == "arXiv:1706.03762v5 [cs.CL] 6 Dec 2017"
    assert not [c for c in body if c.ch.strip()], "glyphs stranded in the body"


def test_two_digit_day_still_works():
    """The case that happened to pass before, kept as a guard."""
    chars = _vrun("arXiv:1810.04805v1 [cs.CL] 11 Oct 2018", 18.0, 575.0)
    _, runs = _split_vertical_runs(chars)
    assert len(runs) == 1
    text = "".join(c.ch for c in sorted(runs[0], key=lambda c: -c.y1))
    assert text == "arXiv:1810.04805v1 [cs.CL] 11 Oct 2018"


def test_bridging_does_not_swallow_horizontal_text():
    """The bridge is bounded and guarded by the x band; body text adjacent in
    the character stream must stay in the body."""
    chars = _vrun("arXiv:1706.03762v5", 18.0, 575.0)
    chars += _line("ordinary body prose here", 200.0, 400.0)
    chars += _vrun("[cs.CL] 6 Dec 2017", 18.0, 300.0)
    body, runs = _split_vertical_runs(chars)
    joined = "".join(c.ch for c in body)
    assert "ordinary body prose here" in joined
