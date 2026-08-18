"""Reconciling the ChangeSet with the word matching.

The AI report is generated from the change list and the viewer is painted from
the word matching. When those disagree the reviewer sees the disagreement as an
analysed change with nothing on screen to point at, which is what this module
exists to prevent.

The tests are written from both ends. The unit cases below pin the rule — what is
dropped, and the three classes of change that must never be — and the corpus case
asserts the property that actually matters: after reconciliation, no change in
the list is one the matching calls unchanged.
"""

from __future__ import annotations

import pytest

from app.changeset import Change, ChangeType, Side
from app.diff.reconcile import reconcile_changes
from app.ndm import NDM, Block, BlockType, SourceFormat


def _doc(doc_id: str, *texts: str) -> NDM:
    return NDM(
        doc_id=doc_id,
        source_format=SourceFormat.TXT,
        blocks=[
            Block(
                block_id=f"{doc_id}_{i}",
                type=BlockType.PARAGRAPH,
                order=i,
                text=t,
                raw_text=t,
            )
            for i, t in enumerate(texts)
        ],
    )


def _change(kind: ChangeType, before_ids=(), after_ids=(), before="", after=""):
    return Change(
        change_id="chg_test",
        type=kind,
        before=Side(block_ids=list(before_ids), text=before),
        after=Side(block_ids=list(after_ids), text=after),
    )


WHOLE = (
    "The contractor agrees to comply with all applicable State laws and "
    "regulations governing equal employment opportunity."
)


def test_a_resegmented_paragraph_is_dropped():
    """The defect this exists for, reduced to its mechanism.

    A is one paragraph; B is the same words cut in two. A 1:1 block assignment
    cannot pair one block with two, so `align_blocks` drops all three and the
    engine reports a whole-block deletion plus two insertions — for text that is
    present, word for word, on both sides.
    """
    head, tail = WHOLE.split("laws ", 1)
    doc_a = _doc("a", "HEADING", WHOLE, "TRAILING")
    doc_b = _doc("b", "HEADING", head + "laws", tail, "TRAILING")

    changes = [
        _change(ChangeType.DELETE, before_ids=["a_1"], before=WHOLE),
        _change(ChangeType.INSERT, after_ids=["b_1"], after=head + "laws"),
        _change(ChangeType.INSERT, after_ids=["b_2"], after=tail),
    ]
    kept, dropped = reconcile_changes(doc_a, doc_b, changes)
    assert kept == []
    assert len(dropped) == 3


def test_a_real_edit_is_kept():
    edited = WHOLE.replace("comply with", "disregard")
    doc_a = _doc("a", "HEADING", WHOLE)
    doc_b = _doc("b", "HEADING", edited)

    changes = [
        _change(
            ChangeType.REPLACE,
            before_ids=["a_1"],
            after_ids=["b_1"],
            before=WHOLE,
            after=edited,
        )
    ]
    kept, dropped = reconcile_changes(doc_a, doc_b, changes)
    assert len(kept) == 1 and dropped == []


def test_a_genuine_deletion_is_kept():
    doc_a = _doc("a", "HEADING", WHOLE, "A clause that is about to vanish.")
    doc_b = _doc("b", "HEADING", WHOLE)

    changes = [
        _change(
            ChangeType.DELETE,
            before_ids=["a_2"],
            before="A clause that is about to vanish.",
        )
    ]
    kept, dropped = reconcile_changes(doc_a, doc_b, changes)
    assert len(kept) == 1 and dropped == []


# --------------------------------------------------------------------------
# The three classes that must never be dropped
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind", [ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY]
)
def test_format_only_changes_survive(kind):
    """Their text is identical *by definition*, so "no word changed" is not
    evidence. A font, size or emphasis difference over unchanged characters is a
    real finding and the viewer gives it its own row kind."""
    doc_a = _doc("a", WHOLE)
    doc_b = _doc("b", WHOLE)
    changes = [
        _change(kind, before_ids=["a_0"], after_ids=["b_0"], before=WHOLE, after=WHOLE)
    ]
    kept, dropped = reconcile_changes(doc_a, doc_b, changes)
    assert len(kept) == 1 and dropped == []


def test_changes_on_non_text_blocks_survive():
    """Table, image, metadata and structure changes reference ids that are not
    text blocks, so "every word matched" is vacuously true of them."""
    doc_a = _doc("a", WHOLE)
    doc_b = _doc("b", WHOLE)
    changes = [
        _change(ChangeType.IMAGE_CHANGE, before_ids=["asset_1"], after_ids=["asset_2"]),
        _change(ChangeType.TABLE_CHANGE, before_ids=["tbl_1"], after_ids=["tbl_1"]),
        _change(ChangeType.METADATA_CHANGE),
    ]
    kept, dropped = reconcile_changes(doc_a, doc_b, changes)
    assert len(kept) == 3 and dropped == []


def test_everything_survives_when_the_matching_cannot_run(monkeypatch):
    """Dropping changes because a matching failed would be the worst outcome
    available, so an unavailable matching keeps the whole list."""
    doc_a = _doc("a", WHOLE)
    doc_b = _doc("b", WHOLE)
    changes = [_change(ChangeType.DELETE, before_ids=["a_0"], before=WHOLE)]

    def boom(*_a, **_k):
        raise ValueError("stream too large")

    monkeypatch.setattr("app.diff.stream.pair_streams", boom)
    kept, dropped = reconcile_changes(doc_a, doc_b, changes)
    assert len(kept) == 1 and dropped == []


def test_an_empty_change_list_is_handled():
    assert reconcile_changes(_doc("a", WHOLE), _doc("b", WHOLE), []) == ([], [])


# --------------------------------------------------------------------------
# The property, on real documents
# --------------------------------------------------------------------------


@pytest.mark.corpus
@pytest.mark.parametrize(
    "rel_a,rel_b",
    [
        ("contracts/ca_gtc_2006-03.pdf", "contracts/ca_gtc_2007-03.pdf"),
        ("contracts/nj_terms_2019-10.pdf", "contracts/nj_terms_2021-12.pdf"),
        ("regulations/21cfr11_2019.pdf", "regulations/21cfr11_2023.pdf"),
    ],
)
def test_no_surviving_change_is_one_the_matching_calls_unchanged(
    corpus_dir, rel_a, rel_b
):
    """The property the AI report's credibility rests on.

    Before reconciliation this failed with 18 changes on `nj_terms` and 3 on
    `21cfr11` — each an analysed entry a reviewer could not find on screen.
    """
    from app.diff.engine import diff_documents
    from app.diff.reconcile import _changed_words_by_block
    from app.parsers import parse

    path_a, path_b = corpus_dir / rel_a, corpus_dir / rel_b
    if not (path_a.exists() and path_b.exists()):
        pytest.skip("corpus pair not present")

    doc_a, doc_b = parse(path_a), parse(path_b)
    kept, _dropped = reconcile_changes(
        doc_a, doc_b, diff_documents(doc_a, doc_b)
    )

    changed = _changed_words_by_block(doc_a, doc_b)
    assert changed is not None

    offenders = []
    for change in kept:
        if change.type in (ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY):
            continue
        ids = [
            b
            for b in (*change.before.block_ids, *change.after.block_ids)
            if b in changed
        ]
        if ids and not any(changed[b] for b in ids):
            offenders.append(change.change_id)
    assert not offenders, f"{len(offenders)} phantom change(s): {offenders[:5]}"
