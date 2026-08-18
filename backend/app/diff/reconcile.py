"""Reconcile the ChangeSet with the word matching the viewer uses.

The problem this exists for
---------------------------

`engine.diff_documents` builds the change list from `align.align_blocks`, a
strictly 1:1 block assignment. The side-by-side view is built from
`worddiff.match_words`, a total word-level matching (§9.15). Where the two
disagree, the reviewer sees the disagreement: the AI report is generated from the
change list, so a change the viewer does not mark produces an analysed entry with
**nothing on screen to point at**.

Measured before this module existed, with the matching as arbiter:

| pair | changes | matching agrees | disagrees |
|---|---|---|---|
| `contracts/ca_gtc_2006-03 → 2007-03` | 3 | 3 | 0 |
| `contracts/nj_terms_2019-10 → 2021-12` | 288 | 270 | 18 |
| `regulations/21cfr11_2019 → 2023` | 81 | 78 | 3 |

Every disagreement was the same shape, and it is the one §9.7 predicted: a 1:1
assignment cannot express re-segmentation, so when a revision re-cuts a
paragraph the aligner drops the pair and reports a whole-block deletion
alongside a whole-block insertion of *the same words*. On `nj_terms` that is
`'advertising; layoff or termination; rates of pay…'` reported deleted and the
same clause reported inserted a few changes later, plus headings like
`'4.2 INSURANCE'` reported as insertions because the heading split away from its
paragraph.

Why filter rather than fix the aligner
--------------------------------------

Making `align_blocks` n:m is the deeper fix and `align._match_nm` already
attempts it; it recovers most cases but not all, and the cases it misses are
exactly the ones where word-level evidence is needed to see that nothing changed.
Rather than tune a block-level heuristic against a word-level truth, this asks
the word-level truth directly — the same matching the viewer paints from, so the
two cannot drift.

The direction of the filter is the safe one. It only ever *removes* a change the
matching says is not a change; it never invents one. The reverse direction was
measured too and is empty: no row the viewer marks lacks a change record.
"""

from __future__ import annotations

from ..changeset import Change, ChangeType
from ..ndm import NDM

#: Change types whose text is identical **by definition**, so "no word changed"
#: is not evidence of anything. A format-only change is a font, size, emphasis or
#: colour difference over unchanged characters, and the viewer renders it as its
#: own row kind — dropping those would delete real findings.
_TEXT_IDENTICAL_BY_DESIGN = frozenset(
    {ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY}
)


def reconcile_changes(
    doc_a: NDM, doc_b: NDM, changes: list[Change]
) -> tuple[list[Change], list[Change]]:
    """Split `changes` into `(kept, dropped)` against the word matching.

    A change is dropped when the matching accounts for **every** word of every
    block it touches — i.e. the text on both sides is present in the other
    document, so what the aligner saw was a block boundary moving, not content
    changing.

    Conservative in three ways, each of which is a class of change that would
    otherwise be lost:

    * a change whose blocks carry no words in the stream at all is kept. Table,
      image, metadata and structure changes reference ids that are not text
      blocks (`NDM.text_blocks` excludes them), and "no words changed" is
      vacuously true of them.
    * format-only changes are kept, per `_TEXT_IDENTICAL_BY_DESIGN`.
    * if the matching cannot be computed, everything is kept. Degrading to the
      previous behaviour is right; dropping changes because a matching failed
      would be the worst possible failure mode.
    """
    if not changes:
        return list(changes), []

    changed_by_block = _changed_words_by_block(doc_a, doc_b)
    if changed_by_block is None:
        return list(changes), []

    kept: list[Change] = []
    dropped: list[Change] = []
    for change in changes:
        if change.type in _TEXT_IDENTICAL_BY_DESIGN:
            kept.append(change)
            continue
        ids = [
            bid
            for bid in (*change.before.block_ids, *change.after.block_ids)
            if bid in changed_by_block
        ]
        if not ids or any(changed_by_block[bid] for bid in ids):
            kept.append(change)
        else:
            dropped.append(change)
    return kept, dropped


def _changed_words_by_block(
    doc_a: NDM, doc_b: NDM
) -> dict[str, bool] | None:
    """Per block id, whether the word matching leaves any of its words unmatched.

    `None` when the matching could not run, which the caller treats as "keep
    everything".

    Uses the viewer's move setting so the two agree on relocation: with moves off
    (the default, matching Draftable — §9.16) a relocated block's words are
    unmatched and its change is real, and with moves on they are matched and it
    is not. Reading the same flag is what keeps the change list and the view from
    disagreeing about the same block.
    """
    from .. import config
    from .stream import build_block_token_stream, pair_streams
    from .worddiff import CHANGED

    try:
        a_tokens = build_block_token_stream(doc_a.text_blocks())
        b_tokens = build_block_token_stream(doc_b.text_blocks())
        if not a_tokens or not b_tokens:
            return None
        matching = pair_streams(
            a_tokens, b_tokens, detect_moves=config.VIEW_DETECT_MOVES
        )
    except ValueError:
        return None

    out: dict[str, bool] = {}
    for tokens, ops in ((a_tokens, matching.a_op), (b_tokens, matching.b_op)):
        for token, op in zip(tokens, ops):
            if op == CHANGED:
                out[token.block_id] = True
            else:
                out.setdefault(token.block_id, False)
    return out


__all__ = ["reconcile_changes"]
