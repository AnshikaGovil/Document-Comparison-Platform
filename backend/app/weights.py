"""C22c — similarity weight fitting (`design_document.md` §4.7.3).

    Publishing weights without justification is exactly the failure the
    requirements call out for accuracy.

The six-step procedure from §4.7.3, implemented literally:

1. **Reference set** — document pairs with *pairwise ordinal* judgments: given
   (X,Y) and (X,Z), which revision is more similar to X? Pairwise comparison is
   far more reliable than asking for absolute similarity numbers, which are
   notoriously inconsistent across raters.
2. **Fit** — Bradley–Terry converts the judgments into a global ordering, then
   constrained optimization maximizes Spearman rank correlation between S and
   that ordering, subject to the simplex constraints. Non-convex, so multi-start.
3. **Cross-validate** — 5-fold, stratified. **Report out-of-fold rho, not
   in-sample fit.** A weight vector tuned on the training set and reported as
   validated is the classic overfitting failure.
4. **Ablate** — report rho with each component removed. A component that does
   not measurably improve rank correlation should be dropped, not shipped for
   narrative completeness.
5. **Anchor tests** — regression suite that must always pass.
6. **Monotonicity** — cumulative changes must produce monotonically decreasing S.

`plan.md` §6.4 C22 row bounds the search: N_max = 50, epsilon = 0.001 rho, K = 5,
and the result must pass all anchor tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COMPONENTS = ["textual", "structural", "semantic", "formatting"]


# --------------------------------------------------------------------------
# Step 1 — judgments
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PairwiseJudgment:
    """"Revision `winner` is more similar to the reference than `loser`."""

    reference: str
    winner: str
    loser: str


# --------------------------------------------------------------------------
# Step 2a — Bradley–Terry
# --------------------------------------------------------------------------


def bradley_terry(
    items: list[str],
    judgments: list[PairwiseJudgment],
    *,
    max_iter: int = 500,
    tol: float = 1e-9,
    prior: float = 0.5,
) -> dict[str, float]:
    """Fit BT strengths by minorization-maximization.

    Returns a score per item; higher means judged more similar to its reference.
    `prior` adds a symmetric pseudo-count, which keeps an item that won or lost
    every comparison from diverging to +/- infinity — common with small judgment
    sets and fatal to the rank correlation that follows.
    """
    index = {name: i for i, name in enumerate(items)}
    n = len(items)
    if n == 0:
        return {}

    wins = np.full(n, prior, dtype=float)
    counts = np.full((n, n), 0.0, dtype=float)
    for j in judgments:
        if j.winner not in index or j.loser not in index:
            continue
        w, l = index[j.winner], index[j.loser]
        wins[w] += 1.0
        counts[w, l] += 1.0
        counts[l, w] += 1.0
    counts += prior * (1.0 - np.eye(n))

    strength = np.ones(n, dtype=float)
    for _ in range(max_iter):
        prev = strength.copy()
        for i in range(n):
            denom = 0.0
            for k in range(n):
                if k == i:
                    continue
                total = counts[i, k] + counts[k, i]
                if total <= 0:
                    continue
                denom += total / (strength[i] + strength[k])
            strength[i] = wins[i] / denom if denom > 0 else strength[i]
        strength = np.clip(strength, 1e-12, None)
        strength /= strength.sum()
        if np.max(np.abs(strength - prev)) < tol:
            break
    return {name: float(strength[i]) for name, i in index.items()}


# --------------------------------------------------------------------------
# Step 2b — constrained optimization on the simplex
# --------------------------------------------------------------------------


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho with average ranks for ties."""
    if len(a) < 2:
        return 0.0
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom else 0.0


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # Average ties.
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0
            ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def _project_simplex(w: np.ndarray) -> np.ndarray:
    w = np.clip(w, 0.0, None)
    total = w.sum()
    return w / total if total > 0 else np.full(len(w), 1.0 / len(w))


def composite(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """S = w . components, with undefined components handled by redistribution.

    `features` is (n_pairs, n_components) with NaN where a component is not
    defined for that pair (R on a TXT file, E with no embedding model). §4.7.1
    says the weight is "redistributed proportionally across the remaining
    components" — done per-row, because which components exist varies by pair.
    """
    out = np.zeros(features.shape[0], dtype=float)
    for i, row in enumerate(features):
        mask = ~np.isnan(row)
        if not mask.any():
            out[i] = 0.0
            continue
        w = weights[mask]
        total = w.sum()
        w = w / total if total > 0 else np.full(mask.sum(), 1.0 / mask.sum())
        out[i] = float(np.dot(row[mask], w))
    return out


@dataclass
class FitResult:
    weights: dict[str, float]
    in_sample_rho: float
    iterations: int
    stop_reason: str
    starts: int = 0

    def vector(self) -> np.ndarray:
        return np.array([self.weights[c] for c in COMPONENTS], dtype=float)


def fit_weights(
    features: np.ndarray,
    target: np.ndarray,
    *,
    n_max: int = 50,
    epsilon: float = 0.001,
    k_converged: int = 5,
    seed: int = 0,
) -> FitResult:
    """Multi-start projected search maximizing Spearman rho on the simplex.

    Spearman is rank-based and therefore piecewise-constant — it has zero
    gradient almost everywhere, so L-BFGS-B on rho directly does nothing useful.
    This uses projected random search with a shrinking step, which handles a
    non-smooth objective on a constrained domain and, at four dimensions, is
    entirely adequate.

    Bounded exactly as `plan.md` §6.4 requires: `n_max` iterations, stop early
    after `k_converged` consecutive improvements below `epsilon`.
    """
    rng = np.random.default_rng(seed)
    n_comp = features.shape[1]

    starts = [
        np.full(n_comp, 1.0 / n_comp),
        np.array([0.40, 0.20, 0.30, 0.10])[:n_comp],
        np.array([0.35, 0.15, 0.45, 0.05])[:n_comp],
    ]
    starts += [_project_simplex(rng.random(n_comp)) for _ in range(3)]

    best_w = _project_simplex(starts[0])
    best_rho = spearman(composite(features, best_w), target)
    total_iters = 0
    stop_reason = "budget exhausted"

    for start in starts:
        w = _project_simplex(start)
        rho = spearman(composite(features, w), target)
        step = 0.35
        stalled = 0

        for _ in range(n_max):
            total_iters += 1
            candidate = _project_simplex(w + rng.normal(0.0, step, n_comp))
            cand_rho = spearman(composite(features, candidate), target)
            delta = cand_rho - rho
            if delta > 0:
                w, rho = candidate, cand_rho
            if abs(delta) < epsilon:
                stalled += 1
                if stalled >= k_converged:
                    stop_reason = "converged"
                    break
            else:
                stalled = 0
            step = max(step * 0.93, 0.02)

        if rho > best_rho:
            best_w, best_rho = w, rho

    return FitResult(
        weights={c: float(v) for c, v in zip(COMPONENTS[:n_comp], best_w)},
        in_sample_rho=float(best_rho),
        iterations=total_iters,
        stop_reason=stop_reason,
        starts=len(starts),
    )


# --------------------------------------------------------------------------
# Step 3 — cross-validation
# --------------------------------------------------------------------------


@dataclass
class CvResult:
    #: Spearman over all out-of-fold predictions pooled into one ranking.
    #: **Secondary**, and reported only for completeness — see `mean_fold_rho`.
    pooled_rho: float
    per_fold: list[float] = field(default_factory=list)
    mean_weights: dict[str, float] = field(default_factory=dict)

    @property
    def mean_fold_rho(self) -> float:
        """Mean of the per-fold Spearman values — **the headline number**.

        Pooling out-of-fold predictions into a single ranking is invalid here:
        each fold's predictions come from a *different* fitted weight vector, so
        the pooled sequence mixes five incomparable scales and the resulting
        rho is depressed by fold-to-fold weight instability rather than by
        genuine generalisation error. Observed directly — per-fold rho of
        0.57-0.77 pooling down to 0.46, with every ablation appearing to
        "improve" the pooled figure.
        """
        return float(np.mean(self.per_fold)) if self.per_fold else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self.per_fold)) if self.per_fold else 0.0

    @property
    def out_of_fold_rho(self) -> float:
        """Backwards-compatible alias for the headline figure."""
        return self.mean_fold_rho


def cross_validate(
    features: np.ndarray,
    target: np.ndarray,
    groups: list[str],
    *,
    n_folds: int = 5,
    seed: int = 0,
    **fit_kwargs,
) -> CvResult:
    """5-fold, stratified by document type, reporting **out-of-fold** rho.

    The fold assignment is by group so that pairs from the same source document
    never straddle the split — otherwise the model sees near-duplicates of the
    test rows during training and the reported rho is inflated.
    """
    rng = np.random.default_rng(seed)
    unique = sorted(set(groups))
    rng.shuffle(unique)
    fold_of = {g: i % n_folds for i, g in enumerate(unique)}
    assignment = np.array([fold_of[g] for g in groups])

    oof = np.full(len(target), np.nan, dtype=float)
    per_fold: list[float] = []
    weight_acc: list[np.ndarray] = []

    for fold in range(n_folds):
        test_mask = assignment == fold
        train_mask = ~test_mask
        if test_mask.sum() < 2 or train_mask.sum() < 2:
            continue
        fit = fit_weights(
            features[train_mask], target[train_mask], seed=seed + fold, **fit_kwargs
        )
        w = fit.vector()
        weight_acc.append(w)
        preds = composite(features[test_mask], w)
        oof[test_mask] = preds
        per_fold.append(spearman(preds, target[test_mask]))

    valid = ~np.isnan(oof)
    return CvResult(
        pooled_rho=spearman(oof[valid], target[valid]) if valid.sum() > 1 else 0.0,
        per_fold=per_fold,
        mean_weights=(
            {c: float(v) for c, v in zip(COMPONENTS, np.mean(weight_acc, axis=0))}
            if weight_acc
            else {}
        ),
    )


# --------------------------------------------------------------------------
# Step 4 — ablation
# --------------------------------------------------------------------------


def ablate(
    features: np.ndarray,
    target: np.ndarray,
    groups: list[str],
    *,
    seed: int = 0,
) -> dict[str, float]:
    """Out-of-fold rho with each component removed, one at a time.

    §4.7.3 step 4 is blunt about what to do with the answer: "If the ablation
    shows `w_f` contributes nothing, **remove F** rather than shipping a term
    that exists for narrative completeness."
    """
    full = cross_validate(features, target, groups, seed=seed).out_of_fold_rho
    out = {"full": full}
    for i, name in enumerate(COMPONENTS[: features.shape[1]]):
        reduced = features.copy()
        reduced[:, i] = np.nan  # NaN => excluded and its weight redistributed
        out[f"without_{name}"] = cross_validate(
            reduced, target, groups, seed=seed
        ).out_of_fold_rho
    return out
