"""The flat token-stream diff behind the side-by-side display layer.

The property this module exists to deliver: **a word is unchanged if it is
unchanged somewhere in the other document, regardless of how the blocks around
it were re-cut.** Block alignment is 1:1 and cannot express a split or a merge,
so before the stream existed a paragraph that v2 broke in two was rendered as a
whole-block delete plus a whole-block insert — page-sized bands of solid colour
over text that had not changed at all.

The reconstruction guarantee from `test_render.py` still has to hold through
all of it, so it is re-asserted here for the segment partitioning specifically.
"""

from __future__ import annotations

import re

import pytest

from app.diff.render import Segment, segments_from_ranges
from app.diff.stream import (
    Token,
    build_token_stream,
    changed_ranges_by_block,
    diff_streams,
)
from app.ndm import NDM, Block, BlockType, Geometry, SourceFormat


def _block(block_id: str, text: str, order: int, *, words: bool = True) -> Block:
    """A text block carrying the per-word boxes a PDF parser would attach."""
    attrs = {}
    if words:
        boxes = []
        x = 0.0
        for m in re.finditer(r"\S+", text):
            boxes.append(
                {"s": m.start(), "e": m.end(), "b": [x, 100.0, x + 10.0, 110.0]}
            )
            x += 12.0
        attrs["words"] = boxes
    return Block(
        block_id=block_id,
        type=BlockType.PARAGRAPH,
        order=order,
        text=text,
        geometry=Geometry(page=0, bbox=(0.0, 100.0, 500.0, 110.0)),
        attrs=attrs,
    )


def _doc(*blocks: Block) -> NDM:
    return NDM(doc_id="d", source_format=SourceFormat.PDF, blocks=list(blocks))


# --------------------------------------------------------------------------
# Token stream construction
# --------------------------------------------------------------------------


def test_token_offsets_index_the_block_display_text():
    doc = _doc(_block("b1", "alpha beta gamma", 0))
    toks = build_token_stream(doc)
    assert [t.text for t in toks] == ["alpha", "beta", "gamma"]
    text = doc.blocks[0].text
    for t in toks:
        assert text[t.start : t.end] == t.text


def test_blocks_without_word_boxes_still_tokenise():
    """DOCX/Markdown carry no per-word geometry; the text view still benefits,
    the overlay simply has nothing to draw."""
    doc = _doc(_block("b1", "alpha beta", 0, words=False))
    toks = build_token_stream(doc)
    assert [t.text for t in toks] == ["alpha", "beta"]
    assert all(t.bbox is None for t in toks)


# --------------------------------------------------------------------------
# The split/merge case the 1:1 aligner cannot express
# --------------------------------------------------------------------------


def test_split_block_reports_no_change():
    """One A block re-cut as two B blocks is not a change.

    This is the exact shape that produced 56 verbatim-unchanged blocks reported
    as changed on the BERT pair.
    """
    a = _doc(_block("a1", "the quick brown fox jumps over the lazy dog", 0))
    b = _doc(
        _block("b1", "the quick brown fox", 0),
        _block("b2", "jumps over the lazy dog", 1),
    )
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)

    assert set(a_ops) == {0}, "no A word should be marked deleted"
    assert set(b_ops) == {0}, "no B word should be marked inserted"
    assert changed_ranges_by_block(at, a_ops) == {}
    assert changed_ranges_by_block(bt, b_ops) == {}


def test_merge_of_three_blocks_into_two_reports_no_change():
    a = _doc(
        _block("a1", "alpha beta", 0),
        _block("a2", "gamma delta", 1),
        _block("a3", "epsilon zeta", 2),
    )
    b = _doc(
        _block("b1", "alpha beta gamma", 0),
        _block("b2", "delta epsilon zeta", 1),
    )
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)
    assert set(a_ops) == {0} and set(b_ops) == {0}


def test_real_edit_inside_a_split_block_is_still_reported():
    """The flip side: re-segmentation must not mask an actual edit."""
    a = _doc(_block("a1", "the quick brown fox jumps over the lazy dog", 0))
    b = _doc(
        _block("b1", "the quick brown fox", 0),
        _block("b2", "vaults over the lazy dog", 1),
    )
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)

    deleted = [t.text for t, op in zip(at, a_ops) if op == -1]
    inserted = [t.text for t, op in zip(bt, b_ops) if op == 1]
    assert deleted == ["jumps"]
    assert inserted == ["vaults"]


# --------------------------------------------------------------------------
# Relocation — what a sequential diff structurally cannot see
# --------------------------------------------------------------------------

_MOVED = (
    "the parties agree that all disputes arising under this agreement "
    "shall be resolved by binding arbitration in the state of delaware"
)


def test_relocated_text_is_not_marked_as_changed():
    """A section moved to the end of the document has not changed.

    An order-bound diff reports the move as a whole-section delete plus a
    whole-section insert. BERT v2 relocates several of v1's sections into an
    appendix, and that alone accounted for a large share of the solid-colour
    bands.
    """
    a = _doc(_block("a1", _MOVED, 0), _block("a2", "closing remarks follow", 1))
    b = _doc(_block("b1", "closing remarks follow", 0), _block("b2", _MOVED, 1))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)

    moved_a = [op for tok, op in zip(at, a_ops) if tok.block_id == "a1"]
    moved_b = [op for tok, op in zip(bt, b_ops) if tok.block_id == "b2"]
    assert set(moved_a) == {0}, "relocated words must not read as deleted"
    assert set(moved_b) == {0}, "relocated words must not read as inserted"

    # And the block is left with nothing to highlight at all.
    assert changed_ranges_by_block(at, a_ops).get("a1") is None
    assert changed_ranges_by_block(bt, b_ops).get("b2") is None


def test_genuinely_deleted_text_survives_the_relocation_pass():
    """The pass must only forgive text that really is present elsewhere."""
    a = _doc(_block("a1", _MOVED, 0))
    b = _doc(_block("b1", "an entirely unrelated closing paragraph appears here", 0))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, _ = diff_streams(at, bt)
    assert all(op == -1 for op in a_ops)


def test_short_repeated_phrase_does_not_suppress_a_deletion():
    """Below the n-gram window a coincidental repeat must not forgive text."""
    a = _doc(_block("a1", "the supplier shall deliver the goods promptly", 0))
    b = _doc(_block("b1", "the buyer pays", 0))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, _ = diff_streams(at, bt)
    assert any(op == -1 for op in a_ops), "a 1-2 word overlap must not clear the run"


# --------------------------------------------------------------------------
# Degenerate inputs
# --------------------------------------------------------------------------


def test_identical_documents_have_no_changed_ranges():
    a = _doc(_block("a1", "identical text here", 0))
    b = _doc(_block("b1", "identical text here", 0))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)
    assert changed_ranges_by_block(at, a_ops) == {}
    assert changed_ranges_by_block(bt, b_ops) == {}


def test_fully_disjoint_documents_mark_everything():
    a = _doc(_block("a1", "alpha beta gamma", 0))
    b = _doc(_block("b1", "delta epsilon zeta", 0))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)
    assert set(a_ops) == {-1}
    assert set(b_ops) == {1}


def test_empty_side_is_all_insert_or_all_delete():
    at = build_token_stream(_doc(_block("a1", "alpha beta", 0)))
    assert diff_streams(at, []) == ([-1, -1], [])
    assert diff_streams([], at) == ([], [1, 1])
    assert diff_streams([], []) == ([], [])


def test_oversized_streams_are_refused_so_the_caller_can_fall_back():
    """render._stream_ranges turns this into the pre-stream whole-block
    rendering rather than letting a quadratic diff hang the request."""
    from app.diff.stream import MAX_STREAM_TOKENS

    huge = [Token("w", 0, "b1", 0, 1)] * (MAX_STREAM_TOKENS + 1)
    small = [Token("w", 0, "b1", 0, 1)]
    with pytest.raises(ValueError):
        diff_streams(huge, small)


def test_the_view_falls_back_rather_than_failing(monkeypatch):
    """A matching that cannot run must cost precision, never the whole view.

    The word matching *is* the viewer's source of truth, so there is no
    "degrade the refinement" option any more — the fallback is the older
    block-alignment rendering, which is coarser but still marks everything it
    cannot account for.
    """
    from app.diff import render

    doc_a = _doc(_block("a1", "the contractor shall deliver the goods", 0))
    doc_b = _doc(_block("b1", "the contractor shall deliver the widgets", 0))

    def boom(*_args, **_kwargs):
        # A `ValueError` — the anticipated "this matching cannot run" signal, as
        # raised for an oversized stream. The view deliberately does *not* catch
        # anything broader: a broad catch turns a bug into a silent quality
        # regression instead of a failure, which is how an IndexError in the
        # character refinement once routed every comparison down this path.
        raise ValueError("stream too large")

    monkeypatch.setattr("app.diff.stream.pair_streams", boom)
    view = render.build_document_view(doc_a, doc_b, [])

    assert view.rows, "the fallback produced no view at all"
    marked = [
        s
        for r in view.rows
        for s in (r.a_segments + r.b_segments)
        if s.kind in ("delete", "insert")
    ]
    assert any("widgets" in s.text or "goods" in s.text for s in marked)


def test_ops_always_match_stream_length():
    """Downstream code zips ops against tokens; a length mismatch would silently
    shift every offset."""
    a = _doc(_block("a1", " ".join(f"w{i}" for i in range(200)), 0))
    b = _doc(_block("b1", " ".join(f"w{i}" for i in range(5, 240)), 0))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)
    assert len(a_ops) == len(at)
    assert len(b_ops) == len(bt)


# --------------------------------------------------------------------------
# Range projection
# --------------------------------------------------------------------------


def test_adjacent_changed_tokens_coalesce_into_one_range():
    """A rewritten clause should read as one continuous band, not one band per
    word with the spaces punched out."""
    toks = [
        Token("alpha", 0, "b1", 0, 5),
        Token("beta", 0, "b1", 6, 10),
        Token("gamma", 0, "b1", 11, 16),
    ]
    assert changed_ranges_by_block(toks, [-1, -1, -1]) == {"b1": [(0, 16)]}


def test_non_adjacent_changes_stay_separate():
    toks = [
        Token("alpha", 0, "b1", 0, 5),
        Token("beta", 0, "b1", 6, 10),
        Token("gamma", 0, "b1", 11, 16),
    ]
    assert changed_ranges_by_block(toks, [-1, 0, -1]) == {"b1": [(0, 5), (11, 16)]}


# --------------------------------------------------------------------------
# segments_from_ranges — the reconstruction guarantee
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,ranges",
    [
        ("the quick brown fox", [(4, 9)]),
        ("the quick brown fox", [(0, 3), (10, 15)]),
        ("the quick brown fox", []),
        ("the quick brown fox", [(0, 19)]),
        ("  leading and trailing  ", [(2, 9)]),
        ("multi\nline\ntext here", [(6, 10)]),
    ],
)
@pytest.mark.parametrize("kind", ["insert", "delete"])
def test_segments_from_ranges_reconstructs_the_text(text, ranges, kind):
    segs = segments_from_ranges(text, ranges, kind)
    assert "".join(s.text for s in segs) == text
    for s in segs:
        assert text[s.start : s.end] == s.text


def test_no_ranges_marks_nothing():
    segs = segments_from_ranges("unchanged text", [], "insert")
    assert [s.kind for s in segs] == ["equal"]


def test_none_ranges_reproduces_whole_block_behaviour():
    """The fallback path when the stream is unavailable must be byte-identical
    to the pre-stream rendering."""
    segs = segments_from_ranges("some text", None, "insert")
    assert segs == [Segment("insert", "some text", 0, 9)]


def test_empty_text_yields_no_segments():
    assert segments_from_ranges("", [], "insert") == []
    assert segments_from_ranges("", None, "delete") == []


def test_out_of_bounds_ranges_are_clamped():
    """Defensive: a bad offset must not raise or drop characters."""
    segs = segments_from_ranges("short", [(2, 999)], "delete")
    assert "".join(s.text for s in segs) == "short"


# --------------------------------------------------------------------------
# Tokenisation — punctuation and hyphens must not block a word match
# --------------------------------------------------------------------------


def _pblock(block_id: str, raw: str, order: int = 0) -> Block:
    """A block as the parser leaves it: `raw_text` as written, `text`
    normalised. The distinction is the point of these tests — normalisation
    *deletes* an intra-word hyphen and *joins* a line-break one, so a fixture
    that skips it does not exercise the real path."""
    from app.normalize import normalize_block_text

    norm, _ = normalize_block_text(raw)
    return Block(
        block_id=block_id,
        type=BlockType.PARAGRAPH,
        order=order,
        text=norm,
        raw_text=raw,
        geometry=Geometry(page=0, bbox=(0.0, 100.0, 500.0, 110.0)),
    )


def _pdoc(*blocks: Block) -> NDM:
    return NDM(doc_id="d", source_format=SourceFormat.PDF, blocks=list(blocks))


def test_punctuation_is_its_own_token():
    """`level.` against `level` must match on the word and differ only on the
    stop. Draftable tokenises the same way — its change list carries standalone
    `INSERTED "-"` entries."""
    a = _doc(_block("a1", "output at the token level.", 0))
    b = _doc(_block("b1", "output at the token level (Smith, 2019).", 0))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, _ = diff_streams(at, bt)
    changed = [t.text for t, op in zip(at, a_ops) if op != 0]
    assert "level" not in changed, "the word moved punctuation, not content"


def test_hyphen_is_equivalent_to_a_space_for_matching():
    """`token-level` against `token level`.

    Normalisation *deletes* an intra-word hyphen, so this arrives as the single
    token `tokenlevel`, which can never match two tokens on the other side — and
    the whole phrase then reads as rewritten. This is the exact case reported on
    page 1 of the BERT pair, where Draftable highlights nothing at all.
    """
    a = _pdoc(_pblock("a1", "produce fine-grained output at the token-level"))
    b = _pdoc(_pblock("b1", "produce fine-grained output at the token level"))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)
    assert set(a_ops) == {0}, [t.text for t, o in zip(at, a_ops) if o]
    assert set(b_ops) == {0}, [t.text for t, o in zip(bt, b_ops) if o]


def test_hyphen_split_keeps_raw_offsets_on_the_right_characters():
    a = _pdoc(_pblock("a1", "state-of-the-art results"))
    toks = build_token_stream(a)
    raw = a.blocks[0].raw_text
    assert [t.text for t in toks] == ["state", "of", "the", "art", "results"]
    for t in toks:
        assert raw[t.start : t.end] == t.text


def test_line_break_hyphen_is_not_treated_as_a_separator():
    """A word broken across lines is one word; only an *intra*-word hyphen is a
    separator."""
    a = _pdoc(_pblock("a1", "a new language representa-\ntion model"))
    b = _pdoc(_pblock("b1", "a new language representation model"))
    at, bt = build_token_stream(a), build_token_stream(b)
    a_ops, b_ops = diff_streams(at, bt)
    assert set(a_ops) == {0}, [t.text for t, o in zip(at, a_ops) if o]
    assert set(b_ops) == {0}, [t.text for t, o in zip(bt, b_ops) if o]


# --------------------------------------------------------------------------
# The content-keyed caches
# --------------------------------------------------------------------------
#
# Both caches exist because one comparison asks four call sites for the same
# work, and building the two token streams costs 4.00s against 0.28s to match
# them on `contracts/nj_terms_2019-10 → 2021-12`. Both are keyed on content
# rather than object identity, because each call site builds its own stream and
# there is no identity to key on. Content keying is also what makes them safe,
# and these tests are about that safety rather than about the speed.


def test_the_stream_cache_returns_the_same_stream_for_the_same_blocks():
    doc = _doc(
        _block("b1", "the contractor shall comply with all applicable laws", 0),
        _block("b2", "and regulations of this state as set forth herein", 1),
    )
    first = build_token_stream(doc)
    second = build_token_stream(doc)
    assert [(t.text, t.start, t.end, t.block_id) for t in first] == [
        (t.text, t.start, t.end, t.block_id) for t in second
    ]


def test_editing_a_block_misses_the_stream_cache():
    """The property that makes a content-keyed cache safe.

    An identity- or length-keyed cache would return the stale stream here, and a
    stale stream means the viewer marks the wrong characters — a silent
    correctness failure rather than a visible one.
    """
    doc = _doc(_block("b1", "the contractor shall comply with all laws", 0))
    before = [t.text for t in build_token_stream(doc)]

    doc.blocks[0].raw_text = "the contractor shall disregard all laws"
    doc.blocks[0].text = doc.blocks[0].raw_text
    after = [t.text for t in build_token_stream(doc)]

    assert "comply" in before and "disregard" not in before
    assert "disregard" in after and "comply" not in after


def test_a_same_length_edit_misses_the_stream_cache():
    """Same block count *and* same total length, different words."""
    doc = _doc(_block("b1", "alpha bravo charlie delta echo foxtrot golf", 0))
    before = [t.text for t in build_token_stream(doc)]
    doc.blocks[0].raw_text = "alpha bravo charlie DELTA echo foxtrot golf"
    doc.blocks[0].text = doc.blocks[0].raw_text
    after = [t.text for t in build_token_stream(doc)]
    assert before != after


def test_the_matching_cache_distinguishes_the_move_setting():
    """`detect_moves` is part of the key.

    The viewer asks with moves off (Draftable parity, §9.16) and the similarity
    score asks with them on. Returning one for the other would make a relocation
    either invisible or a rewrite, depending on which call landed first.
    """
    from app.diff.stream import pair_streams
    from app.diff.worddiff import CHANGED, MOVED

    head = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    tail = "the remainder of the document stays exactly where it was".split()
    a = _doc(_block("a1", " ".join(head + tail), 0))
    b = _doc(_block("b1", " ".join(tail + head), 0))
    at, bt = build_token_stream(a), build_token_stream(b)

    with_moves = pair_streams(at, bt, detect_moves=True)
    without = pair_streams(at, bt, detect_moves=False)

    assert any(op == MOVED for op in with_moves.a_op)
    assert not any(op == MOVED for op in without.a_op)
    assert any(op == CHANGED for op in without.a_op)
