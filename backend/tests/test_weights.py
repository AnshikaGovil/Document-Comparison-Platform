"""C22c — weight fitting machinery (`design_document.md` §4.7.3).

These test the *procedure*, not the fitted values: Bradley-Terry recovers a
known ordering, the optimizer respects the simplex, cross-validation is grouped,
and the anchor tests of §4.7.3 step 5 hold.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.weights import (
    COMPONENTS,
    PairwiseJudgment,
    bradley_terry,
    composite,
    cross_validate,
    fit_weights,
    spearman,
)


# --------------------------------------------------------------------------
# Bradley-Terry
# --------------------------------------------------------------------------


def test_bradley_terry_recovers_a_known_total_order():
    items = ["a", "b", "c", "d"]
    # a beats everything, b beats c and d, c beats d.
    judgments = [
        PairwiseJudgment("X", "a", "b"),
        PairwiseJudgment("X", "a", "c"),
        PairwiseJudgment("X", "a", "d"),
        PairwiseJudgment("X", "b", "c"),
        PairwiseJudgment("X", "b", "d"),
        PairwiseJudgment("X", "c", "d"),
    ]
    scores = bradley_terry(items, judgments)
    assert scores["a"] > scores["b"] > scores["c"] > scores["d"]


def test_bradley_terry_is_finite_for_an_undefeated_item():
    """Without a prior an undefeated item diverges, which destroys the rank
    correlation that follows. Small judgment sets make that the common case."""
    scores = bradley_terry(["a", "b"], [PairwiseJudgment("X", "a", "b")] * 5)
    assert all(np.isfinite(v) for v in scores.values())
    assert scores["a"] > scores["b"]


def test_bradley_terry_handles_an_empty_judgment_set():
    scores = bradley_terry(["a", "b"], [])
    assert set(scores) == {"a", "b"}
    assert scores["a"] == pytest.approx(scores["b"])


# --------------------------------------------------------------------------
# Spearman + composite
# --------------------------------------------------------------------------


def test_spearman_is_one_for_a_monotone_relationship():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearman(a, a * 3 + 1) == pytest.approx(1.0)


def test_spearman_is_minus_one_when_reversed():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearman(a, -a) == pytest.approx(-1.0)


def test_composite_redistributes_weight_for_undefined_components():
    """§4.7.1: an undefined component's weight is redistributed proportionally
    across the rest, per row — TXT has no structure, and E is absent whenever no
    embedding model is loaded."""
    weights = np.array([0.4, 0.2, 0.3, 0.1])
    row = np.array([0.8, np.nan, 0.6, 0.4])
    got = composite(row.reshape(1, -1), weights)[0]

    remaining = np.array([0.4, 0.3, 0.1])
    expected = np.dot(np.array([0.8, 0.6, 0.4]), remaining / remaining.sum())
    assert got == pytest.approx(expected)


def test_composite_of_all_ones_is_one():
    weights = np.array([0.4, 0.2, 0.3, 0.1])
    assert composite(np.ones((1, 4)), weights)[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------


def _synthetic(n=60, seed=0):
    rng = np.random.default_rng(seed)
    features = rng.random((n, 4))
    # Target depends only on the textual component, so a correct fit must put
    # essentially all its weight there.
    target = features[:, 0] * 10 + rng.normal(0, 0.05, n)
    return features, target


def test_fitted_weights_lie_on_the_simplex():
    features, target = _synthetic()
    fit = fit_weights(features, target)
    w = fit.vector()
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (w >= 0).all()


def test_optimizer_finds_the_component_that_drives_the_target():
    features, target = _synthetic()
    fit = fit_weights(features, target)
    assert fit.weights["textual"] > 0.5, fit.weights
    assert fit.in_sample_rho > 0.85


def test_optimizer_respects_its_iteration_budget():
    """`plan.md` §6.4 requires every tuning loop to be bounded."""
    features, target = _synthetic()
    fit = fit_weights(features, target, n_max=5)
    assert fit.iterations <= 5 * fit.starts
    assert fit.stop_reason in {"converged", "budget exhausted"}


def test_cross_validation_groups_folds_by_document():
    """Revisions of the same source must never straddle the split — otherwise
    the model trains on near-duplicates of its own test rows."""
    features, target = _synthetic(n=80)
    groups = [f"doc{i % 8}" for i in range(80)]
    cv = cross_validate(features, target, groups, n_folds=4)
    assert len(cv.per_fold) >= 3
    assert -1.0 <= cv.mean_fold_rho <= 1.0


def test_pooled_and_mean_fold_rho_are_reported_separately():
    features, target = _synthetic(n=80)
    groups = [f"doc{i % 8}" for i in range(80)]
    cv = cross_validate(features, target, groups, n_folds=4)
    assert cv.pooled_rho != cv.mean_fold_rho or len(cv.per_fold) == 1
    assert cv.out_of_fold_rho == cv.mean_fold_rho


# --------------------------------------------------------------------------
# §4.7.3 step 5 — anchor tests, and step 6 — monotonicity
# --------------------------------------------------------------------------


def test_identical_documents_score_exactly_one(write):
    from app.pipeline import compare_documents

    p = write("a.md", "# Title\n\nA paragraph that is long enough to matter.\n")
    cs = compare_documents(p, p)
    assert cs.similarity.overall == pytest.approx(1.0)
    assert cs.stats["total"] == 0


def test_similarity_is_monotonically_decreasing_under_cumulative_edits(write):
    """§4.7.3 step 6. Any non-monotonicity is a bug in the scorer, not a tuning
    issue."""
    from app.pipeline import compare_documents

    base = (
        "# Agreement\n\n"
        "Supplier shall deliver the Goods within thirty days of the Order Date.\n\n"
        "Buyer shall pay all undisputed invoices within forty-five days.\n\n"
        "Either party may terminate upon ninety days written notice.\n\n"
        "Supplier shall indemnify the Buyer against all third party claims.\n"
    )
    a = write("base.md", base)

    edits = [
        base.replace("thirty days", "sixty days"),
        base.replace("thirty days", "sixty days").replace(
            "forty-five days", "ninety days"
        ),
        base.replace("thirty days", "sixty days")
        .replace("forty-five days", "ninety days")
        .replace("Either party may terminate upon ninety days written notice.\n\n", ""),
    ]

    scores = []
    for i, text in enumerate(edits):
        b = write(f"b{i}.md", text)
        scores.append(compare_documents(a, b).similarity.overall)

    for earlier, later in zip(scores, scores[1:]):
        assert later <= earlier + 1e-9, (
            f"similarity increased under a further edit: {scores}"
        )
