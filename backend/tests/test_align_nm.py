"""C10b — n:m block correspondence.

1:1 assignment cannot express a split or a merge. When v2 breaks a paragraph in
two, Hungarian matching is asked "which single B block is this A block?" and the
honest answer is "neither, it is both", so the solve drops all three and the
engine reports a wholesale delete plus two insertions. That is wrong as a change
record, it renders as a wall of solid colour, and it is what pinned the textual
similarity component to zero on two revisions of the same paper.

These tests pin the shapes that must be recovered, and — just as important —
the ones that must *not* be, since the failure mode of a greedy grouper is
welding unrelated blocks together through one shared word.
"""

from __future__ import annotations

import pytest

from app.diff.align import align_blocks
from app.diff.engine import diff_documents
from app.diff.render import build_document_view
from app.ndm import NDM, Block, BlockType, SourceFormat

# Distinct, low-frequency words so similarity reflects the split rather than
# incidental vocabulary overlap.
LEFT = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
RIGHT = "kilo lima mike november oscar papa quebec romeo sierra tango"


def _blk(bid: str, text: str, order: int) -> Block:
    return Block(block_id=bid, type=BlockType.PARAGRAPH, order=order, text=text)


def _doc(did: str, *texts: str) -> NDM:
    return NDM(
        doc_id=did,
        source_format=SourceFormat.TXT,
        blocks=[_blk(f"{did}_{i}", t, i) for i, t in enumerate(texts)],
    )


# --------------------------------------------------------------------------
# The shapes that must be recovered
# --------------------------------------------------------------------------


def test_split_paragraph_becomes_one_group_not_a_delete_plus_two_inserts():
    a = _doc("a", f"{LEFT} {RIGHT}")
    b = _doc("b", LEFT, RIGHT)
    al = align_blocks(a.text_blocks(), b.text_blocks())

    assert len(al.groups) == 1
    g = al.groups[0]
    assert g.a_indices == [0]
    assert g.b_indices == [0, 1]
    assert not al.unmatched_a and not al.unmatched_b


def test_merged_paragraphs_become_one_group():
    a = _doc("a", LEFT, RIGHT)
    b = _doc("b", f"{LEFT} {RIGHT}")
    al = align_blocks(a.text_blocks(), b.text_blocks())

    assert len(al.groups) == 1
    assert al.groups[0].a_indices == [0, 1]
    assert al.groups[0].b_indices == [0]


def test_grouped_blocks_leave_the_unmatched_lists():
    """Otherwise the engine reports the group *and* a delete *and* an insert for
    the same text."""
    a = _doc("a", f"{LEFT} {RIGHT}")
    b = _doc("b", LEFT, RIGHT)
    al = align_blocks(a.text_blocks(), b.text_blocks())

    grouped_a = {i for g in al.groups for i in g.a_indices}
    grouped_b = {j for g in al.groups for j in g.b_indices}
    assert not (grouped_a & set(al.unmatched_a))
    assert not (grouped_b & set(al.unmatched_b))


def test_group_indices_are_contiguous():
    """A group renders as one row, so its blocks must be adjacent."""
    a = _doc("a", f"{LEFT} {RIGHT}")
    b = _doc("b", LEFT, RIGHT)
    al = align_blocks(a.text_blocks(), b.text_blocks())
    for g in al.groups:
        assert g.a_indices[-1] - g.a_indices[0] == len(g.a_indices) - 1
        assert g.b_indices[-1] - g.b_indices[0] == len(g.b_indices) - 1


# --------------------------------------------------------------------------
# The shapes that must NOT be recovered
# --------------------------------------------------------------------------


def test_unrelated_blocks_are_not_grouped():
    a = _doc("a", LEFT)
    b = _doc("b", RIGHT)
    al = align_blocks(a.text_blocks(), b.text_blocks())
    assert al.groups == []
    assert al.unmatched_a == [0] and al.unmatched_b == [0]


def test_one_shared_word_does_not_weld_blocks_together():
    """The failure mode of a greedy grouper: an incidental overlap chains
    unrelated blocks into a component."""
    a = _doc("a", f"alpha {LEFT}")
    b = _doc("b", "alpha zulu whiskey victor uniform tango sierra romeo quebec papa")
    al = align_blocks(a.text_blocks(), b.text_blocks())
    assert al.groups == []


def test_existing_pairs_are_never_disturbed():
    """The pass is additive: a block the 1:1 passes matched keeps that match."""
    shared = "the supplier shall deliver the goods within thirty days of the order date"
    a = _doc("a", shared, f"{LEFT} {RIGHT}")
    b = _doc("b", shared, LEFT, RIGHT)
    al = align_blocks(a.text_blocks(), b.text_blocks())

    assert al.a_to_b.get(0) == 0, "the identical block must still pair 1:1"
    assert any(g.a_indices == [1] and g.b_indices == [1, 2] for g in al.groups)


# --------------------------------------------------------------------------
# What the consumers do with a group
# --------------------------------------------------------------------------


def test_engine_reports_a_split_as_one_replace():
    a = _doc("a", f"{LEFT} {RIGHT}")
    b = _doc("b", LEFT, RIGHT)
    changes = diff_documents(a, b)

    kinds = [c.type.value for c in changes]
    assert kinds.count("insert") == 0, f"split reported as insertions: {kinds}"
    assert kinds.count("delete") == 0, f"split reported as deletions: {kinds}"


def test_group_change_carries_every_block_id():
    a = _doc("a", f"{LEFT} {RIGHT} extra")
    b = _doc("b", LEFT, f"{RIGHT} changed")
    changes = [c for c in diff_documents(a, b) if c.type.value == "replace"]
    assert changes, "the group should produce a replace"
    assert len(changes[0].after.block_ids) == 2


def test_view_renders_a_group_as_a_single_row():
    """Two rows would put the same text into a delete row and an insert row —
    the wall of solid colour the group exists to remove."""
    a = _doc("a", f"{LEFT} {RIGHT}")
    b = _doc("b", LEFT, RIGHT)
    view = build_document_view(a, b, diff_documents(a, b))

    assert len(view.rows) == 1
    row = view.rows[0]
    assert row.a_text() == f"{LEFT} {RIGHT}"
    assert row.b_text() == f"{LEFT}\n{RIGHT}"


def test_group_row_preserves_the_reconstruction_guarantee():
    a = _doc("a", f"{LEFT} {RIGHT}")
    b = _doc("b", LEFT, f"{RIGHT} appended")
    view = build_document_view(a, b, diff_documents(a, b))

    left = "".join(s.text for r in view.rows for s in r.a_segments)
    right = "".join(s.text for r in view.rows for s in r.b_segments)
    assert left == f"{LEFT} {RIGHT}"
    assert right == f"{LEFT}\n{RIGHT} appended"


@pytest.mark.corpus
def test_bert_pair_recall_improves(corpus_dir):
    """The pair §9.6 recorded at ~50% recall. Guards the regression, not a
    target: the ceiling is bounded by how much of v2 is genuinely new."""
    from app.parsers import parse

    path_a = corpus_dir / "research_papers" / "bert_v1.pdf"
    path_b = corpus_dir / "research_papers" / "bert_v2.pdf"
    if not (path_a.exists() and path_b.exists()):
        pytest.skip("corpus pair not present")

    a_blocks = parse(path_a).text_blocks()
    b_blocks = parse(path_b).text_blocks()
    al = align_blocks(a_blocks, b_blocks)
    grouped = {i for g in al.groups for i in g.a_indices}
    recall = (len(al.a_to_b) + len(grouped)) / len(a_blocks)
    assert recall > 0.60, f"alignment recall regressed to {recall:.1%}"


# --------------------------------------------------------------------------
# C10c — short blocks need a character-level similarity fallback
# --------------------------------------------------------------------------


def test_rotated_arxiv_stamp_pairs_instead_of_delete_plus_insert():
    """The page-1 arXiv stamp: one version marker and one date changed.

    Token-set Jaccard reads 0.53 here — just under TAU_BLOCK — because six
    words tokenise to thirteen tokens once punctuation is counted, so two
    differing dates swamp the overlap. Unpaired, the whole line is reported as a
    deletion plus an unrelated insertion, and the viewer paints all of it.
    """
    a = _doc("a", "arXiv:1810.04805v1 [cs.CL] 11 Oct 2018")
    b = _doc("b", "arXiv:1810.04805v2 [cs.CL] 24 May 2019")
    al = align_blocks(a.text_blocks(), b.text_blocks())
    assert al.a_to_b.get(0) == 0, "the two stamps must pair"
    assert not al.unmatched_a and not al.unmatched_b


def test_stamp_highlights_only_the_version_and_the_date():
    """Only the version marker and the date may be marked.

    Asserted by *position* rather than by the text of the highlights, because
    highlighting is character-level: `2018` -> `2019` marks the final digit
    alone, exactly as Draftable does (`GTC 306` -> `307` comes back from its
    `changes.json` as `6` -> `7`, not `306` -> `307`). Looking for the whole
    `2018` in the deleted text asserts the old whole-token behaviour, so it is
    the character ranges that are checked here instead.
    """
    a = _doc("a", "arXiv:1810.04805v1 [cs.CL] 11 Oct 2018")
    b = _doc("b", "arXiv:1810.04805v2 [cs.CL] 24 May 2019")
    view = build_document_view(a, b, diff_documents(a, b))

    assert len(view.rows) == 1
    row = view.rows[0]
    text = row.a_text()
    marked = {
        i
        for seg in row.a_segments
        if seg.kind == "delete"
        for i in range(seg.start, seg.end)
    }
    assert marked, "the changed version marker and date must be marked"

    # Everything marked lies in the version suffix or the date; nothing in the
    # identifier or the subject class does.
    allowed = set(range(text.index("v1"), len(text)))
    assert marked <= allowed, (
        f"marked outside the version/date: {sorted(marked - allowed)}"
    )
    for span in ("arXiv:1810.04805", "[cs.CL]"):
        lo = text.index(span)
        assert not (marked & set(range(lo, lo + len(span)))), (
            f"{span!r} is unchanged and must not be marked"
        )


def test_long_blocks_do_not_get_the_character_fallback():
    """On a paragraph, character similarity is dominated by shared function
    words and English letter frequency — it would pair anything with anything."""
    from app.diff.align import SHORT_BLOCK_CHARS, block_similarity
    from app.tokenizer import normalized_token_strings

    x = (
        "The supplier shall deliver the goods within thirty days of the order "
        "date and shall notify the buyer promptly upon shipment of the goods."
    )
    y = (
        "The contractor may terminate this agreement upon ninety days notice "
        "and shall return all confidential materials to the disclosing party."
    )
    assert len(x) > SHORT_BLOCK_CHARS
    sim = block_similarity(
        normalized_token_strings(x), normalized_token_strings(y), x, y
    )
    assert sim < 0.55, f"unrelated paragraphs must not pair (got {sim:.2f})"
