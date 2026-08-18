"""C31 — mutation engine and scoring harness.

The engine's own correctness matters more than usual, because every T1 number
downstream is measured against its log. A mutator that lies makes the benchmark
lie in the same direction, silently.
"""

from __future__ import annotations

import pytest

from app.changeset import ChangeSet, ChangeType, DocRef, Side, Change
from app.corpus.mutations import (
    MUTATORS,
    NULL_MUTATORS,
    generate_pair,
    generate_suite,
)
from app.corpus.scoring import score_changeset
from app.normalize import canonicalize_font
from app.parsers import parse

SEED_TEXT = """# Master Services Agreement

1. APPROVAL. This Agreement is of no force or effect until signed by both
parties and approved by the Department of General Services.

2. DELIVERY. Supplier shall deliver the Goods within thirty days of the Order
Date and shall notify the Buyer promptly upon shipment.

3. PAYMENT. Buyer shall pay all undisputed invoices within 45 days of receipt.

4. TERMINATION. Either party may terminate this Agreement upon 90 days written
notice to the other party.

5. INDEMNITY. Supplier shall indemnify and hold harmless the Buyer against all
claims arising from the Goods supplied under this Agreement.

6. GOVERNING LAW. This Agreement is governed by the laws of the State of
California without regard to conflict of laws principles.

7. CONFIDENTIALITY. Each party shall keep confidential all proprietary
information disclosed by the other party during the term of this Agreement.

8. INSURANCE. Supplier shall maintain commercial general liability insurance
with limits of not less than 1000000 dollars per occurrence.

9. ASSIGNMENT. Neither party may assign this Agreement without the prior
written consent of the other party, which consent shall not be unreasonably
withheld.

10. NOTICES. All notices required under this Agreement shall be in writing and
delivered to the addresses set forth in the signature block below.

11. AUDIT. Buyer may audit Supplier records relating to this Agreement upon 10
business days prior written notice during normal business hours.

12. FORCE MAJEURE. Neither party is liable for delays caused by events beyond
its reasonable control including acts of God and government action.
"""


@pytest.fixture
def seed(write):
    return parse(write("seed.md", SEED_TEXT))


def test_every_registered_mutator_fires_on_a_realistic_seed(seed):
    """A mutator that silently never fires contributes nothing but the
    appearance of coverage."""
    never_fired = []
    for kind in MUTATORS:
        fired = any(
            generate_pair(seed, name="t", seed=s, kinds=[kind], n_mutations=1)
            .log.records
            or kind in NULL_MUTATORS
            for s in range(6)
        )
        if not fired:
            never_fired.append(kind)
    assert not never_fired, f"mutators never fired: {never_fired}"


def test_null_mutators_record_nothing(seed):
    """reflow and producer_change change no content, so the correct expected
    change count is zero. If they logged records the benchmark would demand
    the engine report changes that do not exist."""
    for kind in sorted(NULL_MUTATORS):
        pair = generate_pair(seed, name="t", seed=1, kinds=[kind], n_mutations=1)
        assert pair.log.records == [], f"{kind} logged a record"
        assert pair.expected_content_count() == 0


def test_reflow_actually_changes_the_raw_text(seed):
    """A null mutator that is a no-op measures nothing at all."""
    pair = generate_pair(seed, name="t", seed=3, kinds=["reflow"], n_mutations=1)
    a = [b.text for b in pair.doc_a.text_blocks()]
    b = [b.text for b in pair.doc_b.text_blocks()]
    assert a != b, "reflow left the document untouched"


def test_reflow_only_hyphenates_inside_words(seed):
    """Typesetters break words, not numbers or punctuation. Generating
    `1122-\\n.9890` would fabricate false positives no real document produces."""
    pair = generate_pair(seed, name="t", seed=5, kinds=["reflow"], n_mutations=1)
    for block in pair.doc_b.text_blocks():
        for line in block.text.split("\n"):
            if line.endswith("-"):
                stem = line.rsplit(" ", 1)[-1][:-1]
                assert stem.isalpha(), f"hyphenated a non-word: {stem!r}"


def test_producer_change_preserves_the_canonical_font_family(seed):
    """The whole point of the mutator: the typeface is unchanged, only its
    identifier churns. If canonicalization disagrees, the null pair is
    unsatisfiable and the benchmark is measuring the mutator."""
    for block in seed.blocks:
        block.style.font_family_raw = "TimesNewRomanPSMT"
    pair = generate_pair(
        seed, name="t", seed=2, kinds=["producer_change"], n_mutations=1
    )
    for a, b in zip(pair.doc_a.blocks, pair.doc_b.blocks):
        if not a.style.font_family_raw:
            continue
        assert canonicalize_font(a.style.font_family_raw) == canonicalize_font(
            b.style.font_family_raw
        ), (
            f"{a.style.font_family_raw!r} vs {b.style.font_family_raw!r} "
            "canonicalize differently"
        )


def test_mutation_log_matches_applied_mutation_count(seed):
    pair = generate_pair(seed, name="t", seed=7, n_mutations=3)
    assert 1 <= len(pair.log.records) <= 3


def test_suite_rotates_null_pairs_across_all_seeds(seed, write):
    """Regression: a `i % 5` null selector against a `i % len(seeds)` rotation
    puts them in lockstep at five seeds, so every null pair comes from one
    document and the precision gate silently covers a fifth of the corpus."""
    seeds = [(f"s{i}", parse(write(f"s{i}.md", SEED_TEXT))) for i in range(5)]
    suite = generate_suite(seeds, n_pairs=50)
    null_sources = {
        p.log.seed_name.split("-null-")[0] for p in suite if not p.log.records
    }
    assert len(null_sources) >= 3, (
        f"null pairs drawn from only {null_sources}; the seed rotation is in "
        "lockstep with the null-pair stride"
    )


# --------------------------------------------------------------------------
# Scoring harness
# --------------------------------------------------------------------------


def _cs(changes: list[Change]) -> ChangeSet:
    from app.changeset import Similarity

    cs = ChangeSet(
        changeset_id="cs_x",
        doc_a=DocRef(doc_id="a"),
        doc_b=DocRef(doc_id="b"),
        similarity=Similarity(overall=1.0),
        changes=changes,
    )
    cs.recompute_stats()
    return cs


def test_scoring_rewards_a_matching_prediction(seed):
    pair = generate_pair(seed, name="t", seed=11, kinds=["delete"], n_mutations=1)
    rec = pair.log.records[0]
    cs = _cs([
        Change(
            change_id="chg_0000",
            type=ChangeType.DELETE,
            before=Side(text=rec.before_text),
        )
    ])
    score = score_changeset(cs, pair.log)
    assert score.by_type["delete"].tp == 1
    assert score.micro_f1 == 1.0


def test_scoring_counts_a_spurious_prediction_as_a_false_positive(seed):
    pair = generate_pair(
        seed, name="t", seed=13, kinds=["reflow"], n_mutations=1
    )
    cs = _cs([
        Change(
            change_id="chg_0000",
            type=ChangeType.REPLACE,
            before=Side(text="something that was never changed at all"),
            after=Side(text="something else entirely different here"),
        )
    ])
    score = score_changeset(cs, pair.log)
    assert score.is_null_pair
    assert score.fp == 1
    assert score.tp == 0


def test_scoring_counts_a_missed_mutation_as_a_false_negative(seed):
    pair = generate_pair(seed, name="t", seed=17, kinds=["delete"], n_mutations=1)
    score = score_changeset(_cs([]), pair.log)
    assert score.fn == 1
    assert score.micro_f1 < 1.0


def test_move_reported_as_move_with_edit_still_counts_as_found(seed):
    """Scoring at family granularity: a strictly more informative answer must
    not be penalised."""
    pair = generate_pair(seed, name="t", seed=19, kinds=["move"], n_mutations=1)
    if not pair.log.records:
        pytest.skip("move did not fire on this seed")
    rec = pair.log.records[0]
    cs = _cs([
        Change(
            change_id="chg_0000",
            type=ChangeType.MOVE_WITH_EDIT,
            before=Side(text=rec.before_text),
            after=Side(text=rec.after_text),
        )
    ])
    assert score_changeset(cs, pair.log).by_type["move"].tp == 1
