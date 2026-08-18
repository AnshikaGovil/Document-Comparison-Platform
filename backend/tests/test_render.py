"""The side-by-side document view.

**The one property that matters most is reconstruction:** concatenating the left
pane's `equal` + `delete` segments must reproduce document A exactly, character
for character, and the right pane's `equal` + `insert` must reproduce document B.

That is a hard guarantee rather than a similarity score, and it rules out the
whole class of viewer bugs where markup silently drops a word, doubles a space,
or mangles punctuation. It is tested first, on synthetic text and on the real
corpus.
"""

from __future__ import annotations

import pytest

from app.diff.render import (
    Segment,
    _diff_surfaces,
    _paired_segments,
    build_document_view,
    highlight_rects,
    inline_segments,
)
from app.ndm import Block, BlockType, Geometry
from app.parsers import parse
from app.pipeline import compare_documents

DOC_A = """# Master Services Agreement

1. DELIVERY. Supplier shall deliver the Goods within thirty (30) days of the
Order Date, and shall notify the Buyer promptly upon shipment.

2. PAYMENT. Buyer shall pay all undisputed invoices within forty-five (45) days.

3. TERMINATION. Either party may terminate upon ninety (90) days written notice.

4. INDEMNITY. Supplier shall indemnify the Buyer against all third party claims.
"""

DOC_B = """# Master Services Agreement

1. DELIVERY. Supplier shall use commercially reasonable efforts to deliver the
Goods within forty-five (45) days of the Order Date.

2. PAYMENT. Buyer shall pay all undisputed invoices within forty-five (45) days.

2A. AUDIT. Buyer may audit Supplier records upon ten (10) business days notice.

3. TERMINATION. Either party may terminate upon thirty (30) days written notice.

4. INDEMNITY. Supplier shall indemnify the Buyer against all third party claims.
"""


# --------------------------------------------------------------------------
# The reconstruction guarantee
# --------------------------------------------------------------------------


#: Every segment kind that carries characters belonging to that side's
#: document. `moved` is on both lists: relocated text is present in A *and* in
#: B, so leaving it out of either would fail reconstruction for text that never
#: changed.
A_KINDS = ("equal", "delete", "moved")
B_KINDS = ("equal", "insert", "moved")


def _left(row) -> str:
    return "".join(s.text for s in row.a_segments if s.kind in A_KINDS)


def _right(row) -> str:
    return "".join(s.text for s in row.b_segments if s.kind in B_KINDS)


def _rebuild(view, side) -> str:
    """The whole of one document, as the view renders it.

    Compared as one string rather than row by row because a row may carry
    several blocks: when the two revisions cut the same text differently, the
    view groups the entangled blocks into one row so the text is diffed across
    the join. That is a presentation decision and it must not be able to change
    what characters come out, which is exactly what this asserts.
    """
    get = _left if side == "a" else _right
    return "\n".join(t for t in (get(r) for r in view.rows) if t)


def _source(doc) -> str:
    return "\n".join(
        t
        for t in (
            (b.raw_text if b.raw_text is not None else b.text)
            for b in doc.text_blocks()
        )
        if t
    )


@pytest.mark.parametrize(
    "a,b",
    [
        ("hello world", "hello brave world"),
        ("thirty (30) days", "forty-five (45) days"),
        ("", "entirely new content"),
        ("content that vanished", ""),
        ("same", "same"),
        ("a  double  spaced  line", "a double spaced line"),
        ("Ends with punctuation.", "Ends with punctuation!"),
        ("tabs\tand\nnewlines", "tabs\tand\nnewlines changed"),
        ("Ünïcödé çontent — em dash", "Ünïcödé çontent – en dash"),
        ("shall indemnify", "shall not indemnify"),
    ],
)
def test_inline_segments_reconstruct_both_sides_exactly(a, b):
    left, right = inline_segments(a, b)
    assert "".join(s.text for s in left if s.kind in ("equal", "delete")) == a
    assert "".join(s.text for s in right if s.kind in ("equal", "insert")) == b


def test_document_view_reconstructs_both_documents(write):
    doc_a = parse(write("a.md", DOC_A))
    doc_b = parse(write("b.md", DOC_B))
    cs = compare_documents(write("a.md", DOC_A), write("b.md", DOC_B))
    view = build_document_view(doc_a, doc_b, cs.changes)

    assert _rebuild(view, "a") == _source(doc_a)
    assert _rebuild(view, "b") == _source(doc_b)


@pytest.mark.corpus
def test_reconstruction_holds_on_a_real_corpus_pair(corpus_dir):
    """Synthetic text is forgiving. Real PDFs have ligatures, soft hyphens,
    section symbols and inconsistent spacing — which is where a viewer that
    re-joins tokens falls apart."""
    a_path = corpus_dir / "contracts" / "ca_gtc_2006-03.pdf"
    b_path = corpus_dir / "contracts" / "ca_gtc_2007-03.pdf"
    if not (a_path.exists() and b_path.exists()):
        pytest.skip("corpus pair not present")

    doc_a, doc_b = parse(a_path), parse(b_path)
    cs = compare_documents(a_path, b_path)
    view = build_document_view(doc_a, doc_b, cs.changes)

    assert _rebuild(view, "a") == _source(doc_a)
    assert _rebuild(view, "b") == _source(doc_b)


# --------------------------------------------------------------------------
# Completeness — the defect that prompted this module
# --------------------------------------------------------------------------


def test_view_contains_unchanged_content_not_only_changes(write):
    """The original viewer rendered only changed blocks, so a reviewer never
    saw the document. Most rows of a lightly-edited pair must be `equal`."""
    doc_a = parse(write("a.md", DOC_A))
    doc_b = parse(write("b.md", DOC_B))
    cs = compare_documents(write("a.md", DOC_A), write("b.md", DOC_B))
    view = build_document_view(doc_a, doc_b, cs.changes)

    equal_rows = [r for r in view.rows if r.kind == "equal"]
    assert equal_rows, "the view contains no unchanged content at all"
    assert len(view.rows) > len(view.changed_rows)


def test_identical_documents_produce_all_equal_rows(write):
    p = write("a.md", DOC_A)
    doc = parse(p)
    cs = compare_documents(p, p)
    view = build_document_view(doc, doc, cs.changes)
    assert view.changed_rows == []
    assert all(r.kind == "equal" for r in view.rows)
    assert len(view.rows) == len(doc.text_blocks())


# --------------------------------------------------------------------------
# Pairing and ordering
# --------------------------------------------------------------------------


def test_inserted_block_gets_its_own_row_in_reading_order(write):
    doc_a = parse(write("a.md", DOC_A))
    doc_b = parse(write("b.md", DOC_B))
    cs = compare_documents(write("a.md", DOC_A), write("b.md", DOC_B))
    view = build_document_view(doc_a, doc_b, cs.changes)

    inserted = [r for r in view.rows if r.kind == "insert"]
    assert any("AUDIT" in r.b_text() for r in inserted)
    # The insertion must sit between PAYMENT and TERMINATION, not at the end.
    audit_row = next(r.row_id for r in inserted if "AUDIT" in r.b_text())
    payment_row = next(
        r.row_id for r in view.rows if "PAYMENT" in r.b_text()
    )
    termination_row = next(
        r.row_id for r in view.rows if "TERMINATION" in r.b_text()
    )
    assert payment_row < audit_row < termination_row


def test_every_row_has_at_least_one_side(write):
    doc_a = parse(write("a.md", DOC_A))
    doc_b = parse(write("b.md", DOC_B))
    cs = compare_documents(write("a.md", DOC_A), write("b.md", DOC_B))
    view = build_document_view(doc_a, doc_b, cs.changes)
    for r in view.rows:
        assert r.a_block_id or r.b_block_id
        assert r.a_segments or r.b_segments


def test_changed_rows_index_matches_the_rows(write):
    doc_a = parse(write("a.md", DOC_A))
    doc_b = parse(write("b.md", DOC_B))
    cs = compare_documents(write("a.md", DOC_A), write("b.md", DOC_B))
    view = build_document_view(doc_a, doc_b, cs.changes)
    for rid in view.changed_rows:
        assert view.rows[rid].kind != "equal"
    for r in view.rows:
        if r.kind != "equal":
            assert r.row_id in view.changed_rows


# --------------------------------------------------------------------------
# Word-level markup quality
# --------------------------------------------------------------------------


def test_a_single_word_change_marks_only_that_word():
    left, right = inline_segments(
        "Supplier shall deliver within thirty days.",
        "Supplier shall deliver within ninety days.",
    )
    deleted = "".join(s.text for s in left if s.kind == "delete")
    inserted = "".join(s.text for s in right if s.kind == "insert")
    assert deleted.strip() == "thirty"
    assert inserted.strip() == "ninety"


def test_partial_word_overlap_snaps_to_whole_words():
    """`thirty` -> `forty` shares 'rty'. Highlighting `thi`/`fo` and leaving
    `rty` unmarked reads as noise; the boundary snaps outward to the word."""
    left, right = inline_segments("within thirty days", "within forty days")
    deleted = "".join(s.text for s in left if s.kind == "delete").strip()
    inserted = "".join(s.text for s in right if s.kind == "insert").strip()
    assert deleted == "thirty"
    assert inserted == "forty"


def test_negation_insertion_is_marked_precisely():
    left, right = inline_segments(
        "Supplier shall indemnify the Buyer.",
        "Supplier shall not indemnify the Buyer.",
    )
    assert not [s for s in left if s.kind == "delete"]
    inserted = "".join(s.text for s in right if s.kind == "insert")
    assert "not" in inserted


def test_equal_text_produces_a_single_equal_segment():
    left, right = inline_segments("identical text", "identical text")
    assert [s.kind for s in left] == ["equal"]
    assert [s.kind for s in right] == ["equal"]


def test_segments_are_merged_not_fragmented():
    left, right = inline_segments(
        "one two three four five", "one two THREE four five"
    )
    assert all(
        left[i].kind != left[i + 1].kind for i in range(len(left) - 1)
    ), "adjacent same-kind segments were not merged"


# --------------------------------------------------------------------------
# Overlay highlight rectangles
# --------------------------------------------------------------------------
#
# These back the PDF overlay view. The property that matters is that a changed
# character range paints over *its own words and no others* — a rectangle that
# over-reaches covers unrelated text on the rendered page, which is worse than
# no highlight at all because it is silently wrong.


def _block_with_words(text: str, words: list[tuple[int, int, list[float]]]):
    """A block carrying per-word boxes, as the PDF parser emits them."""
    return Block(
        block_id="b1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        geometry=Geometry(page=3),
        attrs={"words": [{"s": s, "e": e, "b": b} for s, e, b in words]},
    )


#: "alpha beta gamma" laid out on one line, 10pt apart, plus a second line.
_ONE_LINE = [
    (0, 5, [10.0, 100.0, 40.0, 110.0]),   # alpha
    (6, 10, [42.0, 100.0, 66.0, 110.0]),  # beta
    (11, 16, [68.0, 100.0, 98.0, 110.0]),  # gamma
]


def test_only_words_overlapping_the_changed_run_are_highlighted():
    block = _block_with_words("alpha beta gamma", _ONE_LINE)
    segs = [
        Segment("equal", "alpha ", 0, 6),
        Segment("delete", "beta", 6, 10),
        Segment("equal", " gamma", 10, 16),
    ]
    rects = highlight_rects(block, segs, ("delete",))
    assert len(rects) == 1
    assert rects[0]["bbox"] == [42.0, 100.0, 66.0, 110.0]
    assert rects[0]["page"] == 3
    assert rects[0]["kind"] == "delete"


def test_adjacent_words_on_one_line_merge_into_a_single_band():
    """Word-by-word boxes render as a dashed row; a reader expects one band."""
    block = _block_with_words("alpha beta gamma", _ONE_LINE)
    segs = [Segment("delete", "alpha beta", 0, 10), Segment("equal", " gamma", 10, 16)]
    rects = highlight_rects(block, segs, ("delete",))
    assert len(rects) == 1
    assert rects[0]["bbox"] == [10.0, 100.0, 66.0, 110.0]


def test_a_run_that_wraps_a_line_is_two_rectangles_not_one():
    """The bounding box of a wrapped run spans the whole column, painting over
    text that did not change. It has to stay one rectangle per line."""
    words = [
        (0, 5, [10.0, 100.0, 40.0, 110.0]),   # alpha, line 1
        (6, 10, [42.0, 100.0, 66.0, 110.0]),  # beta,  line 1
        (11, 16, [10.0, 86.0, 40.0, 96.0]),   # gamma, line 2
    ]
    block = _block_with_words("alpha beta gamma", words)
    rects = highlight_rects(block, [Segment("delete", "alpha beta gamma", 0, 16)],
                            ("delete",))
    assert len(rects) == 2
    assert rects[0]["bbox"] == [10.0, 100.0, 66.0, 110.0]
    assert rects[1]["bbox"] == [10.0, 86.0, 40.0, 96.0]


def test_a_wide_gap_on_one_line_does_not_merge():
    """Two columns of a form line up vertically but are not one run of text."""
    words = [
        (0, 5, [10.0, 100.0, 40.0, 110.0]),
        (6, 10, [300.0, 100.0, 330.0, 110.0]),
    ]
    block = _block_with_words("alpha beta", words)
    rects = highlight_rects(block, [Segment("delete", "alpha beta", 0, 10)],
                            ("delete",))
    assert len(rects) == 2


def test_unrequested_kinds_are_not_projected():
    block = _block_with_words("alpha beta gamma", _ONE_LINE)
    segs = [Segment("insert", "alpha", 0, 5), Segment("equal", " beta gamma", 5, 16)]
    assert highlight_rects(block, segs, ("delete",)) == []
    assert len(highlight_rects(block, segs, ("insert",))) == 1


def test_a_block_without_word_boxes_yields_no_rectangles():
    """DOCX, Markdown and code have no page to overlay onto. The viewer falls
    back to the text mode; it must not receive fabricated coordinates."""
    block = Block(
        block_id="b1", type=BlockType.PARAGRAPH, order=0, text="alpha beta",
        geometry=Geometry(page=0),
    )
    assert highlight_rects(block, [Segment("delete", "alpha", 0, 5)], ("delete",)) == []


@pytest.mark.corpus
def test_corpus_rects_stay_inside_their_page(corpus_dir):
    """Every rectangle must be non-degenerate and land on a real page, or the
    overlay draws outside the canvas."""
    path_a = corpus_dir / "contracts" / "ca_gtc_2006-03.pdf"
    path_b = corpus_dir / "contracts" / "ca_gtc_2007-03.pdf"
    if not (path_a.exists() and path_b.exists()):
        pytest.skip("corpus pair not present")
    doc_a, doc_b = parse(path_a), parse(path_b)
    cs = compare_documents(path_a, path_b)
    view = build_document_view(doc_a, doc_b, cs.changes)

    sides = (
        ("a", {p.page: p for p in view.a_pages}),
        ("b", {p.page: p for p in view.b_pages}),
    )
    seen = 0
    for row in view.rows:
        for side, pages in sides:
            for r in row.a_rects if side == "a" else row.b_rects:
                seen += 1
                x0, y0, x1, y1 = r["bbox"]
                assert r["page"] in pages, f"rect on non-existent page {r['page']}"
                page = pages[r["page"]]
                assert x0 < x1 and y0 < y1, f"degenerate rect {r['bbox']}"
                assert -1 <= x0 and x1 <= page.width + 1, f"rect off page: {r['bbox']}"
                assert -1 <= y0 and y1 <= page.height + 1, f"rect off page: {r['bbox']}"
    assert seen, "the graded pair produced no highlights at all"


def test_identical_documents_still_produce_a_view(write):
    """Comparing a file with itself short-circuits the diff, but must not
    short-circuit the *rendering*.

    Without a view the `/view` endpoint answers 409 and the viewer reports "the
    side-by-side view is not available for this comparison" — which reads as a
    failure rather than as the correct answer of zero changes.
    """
    path_a = write("a.md", DOC_A)
    path_b = write("b.md", DOC_A)
    cs = compare_documents(path_a, path_b)

    assert cs.stats["total"] == 0, "identical content cannot differ"
    assert cs.view is not None, "identical documents must still render"
    rows = cs.view["rows"]
    assert rows, "the view must contain both documents in full"
    assert all(r["kind"] == "equal" for r in rows)
    assert not any(r["a_rects"] or r["b_rects"] for r in rows), "nothing to highlight"

    # The reconstruction guarantee holds on this path too.
    left = "".join(s["text"] for r in rows for s in r["a"])
    right = "".join(s["text"] for r in rows for s in r["b"])
    assert left == right


# --------------------------------------------------------------------------
# Reflow must be invisible to the diff
# --------------------------------------------------------------------------


def _wrapped(bid: str, raw: str, order: int = 0) -> Block:
    """A block as a PDF parser leaves it: `raw_text` wrapped and hyphenated,
    `text` normalised. Word boxes span the soft hyphen, as the real parser's do,
    because that is what turns a marked `-\n` into a highlight over a whole
    unchanged word."""
    import re as _re

    from app.normalize import normalize_block_text

    norm, _ = normalize_block_text(raw)
    words = [
        {"s": m.start(), "e": m.end(), "b": [i * 12.0, 100.0, i * 12.0 + 10, 110.0]}
        for i, m in enumerate(_re.finditer(r"\S+", raw))
    ]
    return Block(
        block_id=bid,
        type=BlockType.PARAGRAPH,
        order=order,
        text=norm,
        raw_text=raw,
        geometry=Geometry(page=0, bbox=(0.0, 100.0, 500.0, 110.0)),
        attrs={"words": words},
    )


def test_rewrapping_alone_produces_no_highlight():
    """The same sentence wrapped at different points has not changed.

    Diffing `raw_text` reports every moved line break as an edit; whole rows
    came back with every segment being '\n', ' ' or '-\n'.
    """
    a = _wrapped("a1", "the supplier shall deliver\nthe goods within thirty days")
    b = _wrapped("b1", "the supplier shall\ndeliver the goods within\nthirty days")

    left, right = _paired_segments(*_diff_surfaces([a])[:3], *_diff_surfaces([b])[:3])
    assert all(s.kind == "equal" for s in left), [s for s in left if s.kind != "equal"]
    assert all(s.kind == "equal" for s in right)


def test_hyphenation_across_a_line_break_is_not_a_change():
    """`representa-\ntion` and `representation` are the same word, and the soft
    hyphen sits inside the word's box — marking it paints the whole word."""
    a = _wrapped("a1", "a new language representa-\ntion model called BERT")
    b = _wrapped("b1", "a new language representation\nmodel called BERT")

    left, right = _paired_segments(*_diff_surfaces([a])[:3], *_diff_surfaces([b])[:3])
    assert all(s.kind == "equal" for s in left)
    assert all(s.kind == "equal" for s in right)
    assert highlight_rects(a, left, ("delete",)) == []
    assert highlight_rects(b, right, ("insert",)) == []


def test_a_real_edit_survives_rewrapping():
    """The correction must not silently swallow content changes."""
    a = _wrapped("a1", "the supplier shall deliver\nthe goods within thirty days")
    b = _wrapped("b1", "the supplier shall\ndeliver the goods within forty days")

    left, right = _paired_segments(*_diff_surfaces([a])[:3], *_diff_surfaces([b])[:3])
    assert "thirty" in "".join(s.text for s in left if s.kind == "delete")
    assert "forty" in "".join(s.text for s in right if s.kind == "insert")


def test_reflow_correction_preserves_reconstruction():
    a = _wrapped("a1", "a new language representa-\ntion model called BERT")
    b = _wrapped("b1", "a new language representation\nmodel is now called ALBERT")

    left, right = _paired_segments(*_diff_surfaces([a])[:3], *_diff_surfaces([b])[:3])
    assert "".join(s.text for s in left) == a.raw_text
    assert "".join(s.text for s in right) == b.raw_text


@pytest.mark.corpus
def test_bert_pair_highlights_are_not_whitespace(corpus_dir):
    """Regression guard: the defect showed up as highlight runs that were pure
    whitespace or a soft hyphen."""
    path_a = corpus_dir / "research_papers" / "bert_v1.pdf"
    path_b = corpus_dir / "research_papers" / "bert_v2.pdf"
    if not (path_a.exists() and path_b.exists()):
        pytest.skip("corpus pair not present")

    doc_a, doc_b = parse(path_a), parse(path_b)
    cs = compare_documents(path_a, path_b)
    view = build_document_view(doc_a, doc_b, cs.changes)

    runs = [s for r in view.rows for s in r.a_segments if s.kind == "delete"]
    runs += [s for r in view.rows for s in r.b_segments if s.kind == "insert"]
    blank = [s for s in runs if not s.text.strip(" \n\r\t-")]
    assert len(blank) < len(runs) * 0.05, (
        f"{len(blank)} of {len(runs)} highlights are whitespace-only"
    )


# --------------------------------------------------------------------------
# A B block must be rendered exactly once
# --------------------------------------------------------------------------


def _ndoc(did: str, *texts: str):
    from app.ndm import NDM, SourceFormat

    return NDM(
        doc_id=did,
        source_format=SourceFormat.TXT,
        blocks=[
            Block(block_id=f"{did}_{i}", type=BlockType.PARAGRAPH, order=i, text=t)
            for i, t in enumerate(texts)
        ],
    )


def test_a_relocated_partner_is_not_rendered_twice():
    """Alignment is not monotonic — relocation crosses anchors on purpose — so a
    B block can have a partner that sits *later* in A. The "emit the insertions
    that come before this pair" loop used to render it as a spurious insertion
    first and then again beside its partner.

    On `attention_v1 → attention_v5` that duplicated the rotated arXiv stamp and
    silently broke the reconstruction guarantee for document B.
    """
    from app.diff.engine import diff_documents

    p = "the supplier shall deliver the goods within thirty days of the order date"
    q = "either party may terminate this agreement upon ninety days written notice"
    a = _ndoc("a", p, q)
    b = _ndoc("b", q, p)

    view = build_document_view(a, b, diff_documents(a, b))

    b_ids = [r.b_block_id for r in view.rows if r.b_block_id]
    assert len(b_ids) == len(set(b_ids)), f"a B block rendered twice: {b_ids}"
    assert set(b_ids) == {"b_0", "b_1"}, "every B block must appear exactly once"

    rendered = "".join(
        s.text for r in view.rows for s in r.b_segments
    )
    assert rendered.count(p) == 1 and rendered.count(q) == 1


@pytest.mark.corpus
def test_every_block_is_rendered_exactly_once_on_a_relocating_pair(corpus_dir):
    """The pair that used to render the rotated arXiv stamp twice.

    Relocation is what makes duplication reachable: a B block whose partner sits
    *later* in A can be emitted once where it falls in reading order and again
    beside its partner. Rebuilding the whole document and comparing it to the
    source catches that — a duplicated block makes the rebuild longer than the
    original, a dropped one makes it shorter — without assuming anything about
    how rows group blocks."""
    path_a = corpus_dir / "research_papers" / "attention_v1.pdf"
    path_b = corpus_dir / "research_papers" / "attention_v5.pdf"
    if not (path_a.exists() and path_b.exists()):
        pytest.skip("corpus pair not present")

    doc_a, doc_b = parse(path_a), parse(path_b)
    cs = compare_documents(path_a, path_b)
    view = build_document_view(doc_a, doc_b, cs.changes)

    assert _rebuild(view, "a") == _source(doc_a)
    assert _rebuild(view, "b") == _source(doc_b)


# --------------------------------------------------------------------------
# Completeness — nothing that differs may be styled as unchanged
# --------------------------------------------------------------------------
#
# The reconstruction tests above prove no characters are lost. They say nothing
# about whether the *right* characters are marked, and that is the half the
# viewer got wrong: a block-pairwise diff vetoed by an n-gram suppression rule
# hid 1,726 words of `contracts/nj_terms_2019-10 → 2021-12` behind unchanged
# styling, a 214-word insertion and a deleted Prevailing Wage clause among them.
#
# The property below catches that class directly, without needing an annotated
# corpus. Read every character the left pane presents as unchanged, in order,
# and every character the right pane presents as unchanged: they must be the
# same text. They can only differ if something the reader can see was not
# marked. Whitespace is excluded because the two documents legitimately wrap
# differently, and that is a formatting difference rather than a content one.


def _unmarked(view, side, kinds=("equal",)) -> list[str]:
    out = []
    for row in view.rows:
        for seg in row.a_segments if side == "a" else row.b_segments:
            if seg.kind in kinds:
                out.append(seg.text)
    return " ".join(out).split()


#: `normalize_unicode`'s typography map, as far as this check is concerned: two
#: glyphs that fold together are the same character to the comparison, so a run
#: differing only in which one the producer emitted is unmarked by design.
_TYPOGRAPHY = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
}


def _fold(text: str) -> str:
    """The declared normalisation folds, applied in the order the engine applies
    them: typography first, then intra-word hyphens.

    A difference that survives this is a difference the reader can see and the
    viewer failed to mark. A difference that does not survive it is one the
    comparison key was told to ignore — `execution_steps.md` §9.9 records what
    un-folding hyphens costs on reflowed pairs, and §9.5 lists the trade.

    This is the exact fold, not a fuzz factor: it deletes hyphens and unifies
    quote and dash glyphs, and nothing else. A regression in the *matching*
    hides whole words, and whole words survive a character fold, so the
    assertion stays at zero rather than becoming a tolerance threshold.
    """
    return "".join(_TYPOGRAPHY.get(ch, ch) for ch in text).replace("-", "")


def assert_unmarked_text_agrees(view) -> None:
    """The two panes must agree on what they present as unchanged.

    This is the completeness half of the module's contract, and it needs no
    annotated corpus: if a word that differs is styled as unchanged on one side,
    the two unchanged streams stop matching.

    Two things are allowed to differ, and neither is a content difference.
    Whitespace and word grouping, because the two documents legitimately wrap
    and space differently (`10:5-31` against `10:5- 31` is one run against two);
    and the characters in `_FOLDED`, which the comparison key removes on
    purpose.
    """
    import difflib

    left = _unmarked(view, "a")
    right = _unmarked(view, "b")
    problems = []
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        a_text, b_text = "".join(left[i1:i2]), "".join(right[j1:j2])
        if _fold(a_text) == _fold(b_text):
            continue
        problems.append((a_text, b_text))
    assert not problems, (
        f"{len(problems)} run(s) shown as unchanged differ between the panes; "
        f"first: {problems[0][0][:80]!r} vs {problems[0][1][:80]!r}"
    )


def test_unmarked_text_agrees_on_the_synthetic_pair(write):
    doc_a = parse(write("a.md", DOC_A))
    doc_b = parse(write("b.md", DOC_B))
    cs = compare_documents(write("a.md", DOC_A), write("b.md", DOC_B))
    assert_unmarked_text_agrees(build_document_view(doc_a, doc_b, cs.changes))


def test_a_deletion_buried_in_repeated_boilerplate_is_marked():
    """The nj_terms failure, reduced to its mechanism.

    The deleted clause sits between two runs of boilerplate that appear many
    times over. Any rule that un-marks text because it reappears elsewhere loses
    this deletion completely.
    """
    boiler = "The Contractor shall comply with all applicable State laws."
    clause = "The Prevailing Wage Act, N.J.S.A. 34:11-56.25, applies to this contract."
    doc_a = _ndoc("a", *([boiler] * 4 + [clause] + [boiler] * 4))
    doc_b = _ndoc("b", *([boiler] * 8))

    view = build_document_view(doc_a, doc_b, [])
    deleted = "".join(
        s.text for r in view.rows for s in r.a_segments if s.kind == "delete"
    )
    assert "Prevailing Wage Act" in deleted
    assert_unmarked_text_agrees(view)


def test_an_insertion_of_repeated_boilerplate_is_marked():
    """The mirror image: text added to B that already occurs in A elsewhere."""
    boiler = "The Contractor shall comply with all applicable State laws."
    doc_a = _ndoc("a", *([boiler] * 4))
    doc_b = _ndoc("b", *([boiler] * 6))

    view = build_document_view(doc_a, doc_b, [])
    inserted = "".join(
        s.text for r in view.rows for s in r.b_segments if s.kind in ("insert", "moved")
    )
    assert boiler in inserted
    assert_unmarked_text_agrees(view)


def test_a_split_paragraph_reports_no_change():
    """Re-segmentation alone must produce no highlight at all.

    This is the case a 1:1 block alignment structurally cannot express: one A
    block corresponds to two B blocks, so the assignment drops all three and the
    viewer marks a whole-block deletion beside two whole-block insertions — for
    text that is identical.
    """
    whole = (
        "Supplier shall deliver the Goods within thirty days of the Order Date. "
        "Supplier shall notify the Buyer promptly upon shipment of the Goods."
    )
    first, second = whole.split(". ", 1)
    doc_a = _ndoc("a", "Heading One", whole, "Heading Two")
    doc_b = _ndoc("b", "Heading One", first + ".", second, "Heading Two")

    view = build_document_view(doc_a, doc_b, [])
    marked = [
        s
        for r in view.rows
        for s in (r.a_segments + r.b_segments)
        if s.kind in ("delete", "insert") and s.text.strip()
    ]
    assert not marked, f"re-segmentation produced {len(marked)} highlights"
    assert_unmarked_text_agrees(view)


@pytest.mark.corpus
@pytest.mark.parametrize(
    "rel_a,rel_b",
    [
        ("contracts/ca_gtc_2006-03.pdf", "contracts/ca_gtc_2007-03.pdf"),
        ("contracts/nj_terms_2019-10.pdf", "contracts/nj_terms_2021-12.pdf"),
        ("regulations/21cfr11_2019.pdf", "regulations/21cfr11_2023.pdf"),
    ],
)
def test_unmarked_text_agrees_on_real_pairs(corpus_dir, rel_a, rel_b):
    path_a, path_b = corpus_dir / rel_a, corpus_dir / rel_b
    if not (path_a.exists() and path_b.exists()):
        pytest.skip("corpus pair not present")

    doc_a, doc_b = parse(path_a), parse(path_b)
    cs = compare_documents(path_a, path_b)
    view = build_document_view(doc_a, doc_b, cs.changes)
    assert_unmarked_text_agrees(view)
    assert _rebuild(view, "a") == _source(doc_a)
    assert _rebuild(view, "b") == _source(doc_b)
