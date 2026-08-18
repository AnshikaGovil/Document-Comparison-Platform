"""C31 — benchmark scoring (`plan.md` §6.2, `design_document.md` §7.1).

Turns a ChangeSet plus a MutationLog into micro-F1, **stratified by change
type**. The stratification is not cosmetic: `plan.md` G2 requires micro-F1 >=
0.99 with *no per-type F1 below 0.95*, and an aggregate number happily hides a
move detector that never fires.

**Matching rule.** `design_document.md` §7.1 specifies IoU 0.5 over spans. Our
mutation records identify a change by the text it touched, so a predicted change
matches an expected record when the *kind* agrees and the before/after texts
overlap at token-IoU >= 0.5. Text-IoU is the honest analogue of span-IoU here
and avoids the trap of scoring the engine against its own block indexing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.changeset import ChangeSet, ChangeType
from app.corpus.mutations import MutationLog, MutationRecord

IOU_THRESHOLD = 0.5

#: Mutation kinds map onto ChangeType families. A `move` that the engine reports
#: as `move_with_edit` is still a move found; scoring at family granularity
#: avoids penalising a strictly more informative answer.
_FAMILY: dict[str, set[str]] = {
    "insert": {"insert"},
    "delete": {"delete"},
    "replace": {"replace", "move_with_edit"},
    "move": {"move", "move_with_edit", "move_uncertain"},
    "format_only": {"format_only", "code_format_only"},
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"\w+", text.lower()) if t}


def _iou(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _record_matches(rec: MutationRecord, change) -> bool:
    family = _FAMILY.get(rec.kind, {rec.kind})
    if change.type.value not in family:
        return False

    if rec.kind == "insert":
        return _iou(rec.after_text, change.after.text) >= IOU_THRESHOLD
    if rec.kind == "delete":
        return _iou(rec.before_text, change.before.text) >= IOU_THRESHOLD

    # replace / move / format_only are two-sided.
    before_ok = _iou(rec.before_text, change.before.text) >= IOU_THRESHOLD
    after_ok = _iou(rec.after_text, change.after.text) >= IOU_THRESHOLD
    return before_ok or after_ok


@dataclass
class TypeScore:
    kind: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 1.0


@dataclass
class PairScore:
    name: str
    expected: int
    predicted: int
    by_type: dict[str, TypeScore] = field(default_factory=dict)
    unmatched_predictions: list[str] = field(default_factory=list)
    is_null_pair: bool = False

    @property
    def tp(self) -> int:
        return sum(s.tp for s in self.by_type.values())

    @property
    def fp(self) -> int:
        return sum(s.fp for s in self.by_type.values())

    @property
    def fn(self) -> int:
        return sum(s.fn for s in self.by_type.values())

    @property
    def micro_f1(self) -> float:
        p = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0
        r = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0
        return 2 * p * r / (p + r) if (p + r) else 1.0


def score_changeset(
    cs: ChangeSet, log: MutationLog, *, name: str = ""
) -> PairScore:
    """Greedy best-IoU matching between expected records and predicted changes."""
    expected = log.records
    predicted = list(cs.changes)

    score = PairScore(
        name=name or log.seed_name,
        expected=len(expected),
        predicted=len(predicted),
        is_null_pair=len(expected) == 0,
    )

    def bucket(kind: str) -> TypeScore:
        return score.by_type.setdefault(kind, TypeScore(kind=kind))

    used: set[int] = set()
    for rec in expected:
        best_i, best_iou = None, 0.0
        for i, change in enumerate(predicted):
            if i in used or not _record_matches(rec, change):
                continue
            overlap = max(
                _iou(rec.before_text, change.before.text),
                _iou(rec.after_text, change.after.text),
            )
            if overlap > best_iou:
                best_i, best_iou = i, overlap
        if best_i is None:
            bucket(rec.kind).fn += 1
        else:
            used.add(best_i)
            bucket(rec.kind).tp += 1

    for i, change in enumerate(predicted):
        if i in used:
            continue
        # A format-only prediction against a content mutation is not a content
        # false positive; it is scored in its own bucket.
        kind = "format_only" if change.type in (
            ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY
        ) else change.type.value
        bucket(kind).fp += 1
        score.unmatched_predictions.append(
            f"{change.change_id}:{change.type.value}:"
            f"{(change.before.text or change.after.text)[:60]!r}"
        )

    return score


@dataclass
class SuiteScore:
    pairs: list[PairScore] = field(default_factory=list)

    def add(self, p: PairScore) -> None:
        self.pairs.append(p)

    @property
    def by_type(self) -> dict[str, TypeScore]:
        agg: dict[str, TypeScore] = {}
        for p in self.pairs:
            for kind, s in p.by_type.items():
                t = agg.setdefault(kind, TypeScore(kind=kind))
                t.tp += s.tp
                t.fp += s.fp
                t.fn += s.fn
        return agg

    @property
    def micro_f1(self) -> float:
        tp = sum(p.tp for p in self.pairs)
        fp = sum(p.fp for p in self.pairs)
        fn = sum(p.fn for p in self.pairs)
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        return 2 * prec * rec / (prec + rec) if (prec + rec) else 1.0

    @property
    def worst_type(self) -> tuple[str, float]:
        types = self.by_type
        if not types:
            return ("none", 1.0)
        kind = min(types, key=lambda k: types[k].f1)
        return (kind, types[kind].f1)

    def null_pair_false_positives(self) -> int:
        """FPs on pairs whose correct answer is zero changes.

        `plan.md` §6.2 makes this a **hard gate**: identical documents must
        produce exactly 0. Reported separately because a handful of spurious
        changes on null pairs is invisible in an aggregate F1 dominated by
        thousands of true positives elsewhere.
        """
        return sum(p.fp for p in self.pairs if p.is_null_pair)
