"""C31 — corpus tooling: the synthetic mutation engine and benchmark harness.

`plan.md` §6.1 defines four corpus tiers. This package builds **T1**, the
5,000-pair synthetic tier whose ground truth comes free from the mutation log,
and provides the scoring harness that turns a ChangeSet into per-type F1.

T1 is the tier that unblocks everything downstream: `plan.md` §6.2 gates C10,
C11, C12, C13, C14 and C17 on it, and both C20 (classifier training) and C22c
(weight fitting) need labelled pairs that do not exist anywhere else in this
repository.
"""

from app.corpus.mutations import (
    MUTATORS,
    MutatedPair,
    MutationLog,
    MutationRecord,
    generate_pair,
    generate_suite,
)
from app.corpus.scoring import PairScore, TypeScore, score_changeset

__all__ = [
    "MUTATORS",
    "MutatedPair",
    "MutationLog",
    "MutationRecord",
    "PairScore",
    "TypeScore",
    "generate_pair",
    "generate_suite",
    "score_changeset",
]
