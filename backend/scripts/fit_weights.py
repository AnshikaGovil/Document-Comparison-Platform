"""C22c — fit and validate the similarity weights (`design_document.md` §4.7.3).

Builds a reference set from T1, derives pairwise ordinal judgments from the
mutation log, fits by Bradley-Terry + constrained optimization, cross-validates,
ablates, and checks monotonicity.

**The judgments here are synthetic, and that is a real limitation.** §4.7.3 asks
for 3+ domain experts per pair; `plan.md` OQ-5 funds 500 pairs x 2 annotators
and flags it as the long pole. Neither exists. What the mutation log *does* give
is a defensible ordering oracle: a revision produced by fewer and lighter edits
is more similar to the original than one produced by more and heavier edits.
That is a weaker claim than human judgment and is reported as such — it
validates the *machinery* and produces a defensible default, not a human-aligned
weight vector.

Run:  python scripts/fit_weights.py [--pairs 240]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.corpus.mutations import generate_pair  # noqa: E402
from app.similarity import PROFILES  # noqa: E402
from app.weights import (  # noqa: E402
    COMPONENTS,
    PairwiseJudgment,
    ablate,
    bradley_terry,
    composite,
    cross_validate,
    fit_weights,
    spearman,
)
from bench_t1 import SEED_FILES, compare_ndm, load_seeds  # noqa: E402

#: Severity per mutation kind — the oracle's notion of "how much did this
#: change the document". Ordered by how a reviewer would rank the damage.
SEVERITY = {
    "insert": 1.0,
    "delete": 1.0,
    "replace": 0.8,
    "move": 0.15,
    "format_only": 0.05,
}


def build_reference_set(seeds, n_per_seed: int):
    """(features, target, groups, names) plus the judgments they came from."""
    rows: list[list[float]] = []
    damage: list[float] = []
    groups: list[str] = []
    names: list[str] = []

    for seed_name, doc in seeds:
        for k in range(n_per_seed):
            n_mut = 1 + (k % 5)
            pair = generate_pair(doc, name=seed_name, seed=1000 + k, n_mutations=n_mut)
            try:
                # semantic=True: without E the ablation cannot say whether the
                # component earns its weight, which is the point of step 4.
                cs = compare_ndm(pair.doc_a, pair.doc_b, semantic=True)
            except Exception:  # noqa: BLE001
                continue
            comp = cs.similarity.components
            rows.append(
                [
                    _nan(comp.textual),
                    _nan(comp.structural),
                    _nan(comp.semantic),
                    _nan(comp.formatting),
                ]
            )
            damage.append(
                sum(SEVERITY.get(r.kind, 0.8) for r in pair.log.records)
            )
            groups.append(seed_name)
            names.append(f"{seed_name}#{k}")

    return (
        np.array(rows, dtype=float),
        np.array(damage, dtype=float),
        groups,
        names,
    )


def _nan(v):
    return float("nan") if v is None else float(v)


def judgments_from_damage(names, damage, groups, limit_per_group=400):
    """Pairwise ordinal judgments: less damage wins.

    Comparisons are only drawn *within* a source document, mirroring the design's
    framing — given revisions Y and Z of the same X, which is closer to X?
    Comparing revisions of different documents would be meaningless.
    """
    out: list[PairwiseJudgment] = []
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)

    for g, idxs in by_group.items():
        made = 0
        for i, j in itertools.combinations(idxs, 2):
            if damage[i] == damage[j]:
                continue
            win, lose = (i, j) if damage[i] < damage[j] else (j, i)
            out.append(PairwiseJudgment(reference=g, winner=names[win],
                                        loser=names[lose]))
            made += 1
            if made >= limit_per_group:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=40, help="pairs per seed document")
    ap.add_argument("--out", default="benchmarks/c22_weights.md")
    args = ap.parse_args()

    print("loading seeds…")
    seeds = load_seeds(len(SEED_FILES))
    if len(seeds) < 2:
        print("FAIL: need at least two seed documents for grouped CV")
        return 1

    print(f"building reference set ({args.pairs} per seed)…")
    features, damage, groups, names = build_reference_set(seeds, args.pairs)
    print(f"  {len(names)} revisions across {len(set(groups))} source documents")
    if len(names) < 20:
        print("FAIL: reference set too small")
        return 1

    print("deriving pairwise judgments…")
    judgments = judgments_from_damage(names, damage, groups)
    print(f"  {len(judgments)} judgments")

    print("fitting Bradley-Terry…")
    bt = bradley_terry(names, judgments)
    target = np.array([bt[n] for n in names], dtype=float)

    print("fitting weights (multi-start, simplex-constrained)…")
    fit = fit_weights(features, target)
    print(f"  in-sample rho = {fit.in_sample_rho:.4f}  "
          f"({fit.iterations} iterations, {fit.stop_reason})")
    print(f"  weights: {json.dumps({k: round(v, 3) for k, v in fit.weights.items()})}")

    print("cross-validating (5-fold, grouped by source document)…")
    cv = cross_validate(features, target, groups)
    print(f"  OUT-OF-FOLD rho (mean of folds) = {cv.mean_fold_rho:.4f} "
          f"+/- {cv.std:.4f}")
    print(f"  per-fold {[round(r, 3) for r in cv.per_fold]}")
    print(f"  (pooled, reported for completeness only: {cv.pooled_rho:.4f})")

    print("ablating…")
    abl = ablate(features, target, groups)
    for k, v in abl.items():
        print(f"  {k:<22} rho = {v:.4f}")

    print("checking profile baselines…")
    baselines = {}
    for pname, pw in PROFILES.items():
        w = np.array([pw.get(c, 0.0) for c in COMPONENTS], dtype=float)
        baselines[pname] = spearman(composite(features, w), target)
        print(f"  {pname:<10} rho = {baselines[pname]:.4f}")

    _write(args.out, fit, cv, abl, baselines, len(names), len(judgments))
    return 0


def _write(rel_out, fit, cv, abl, baselines, n_rev, n_judg):
    root = Path(__file__).resolve().parents[2]
    dest = root / rel_out
    dest.parent.mkdir(parents=True, exist_ok=True)

    full = abl.get("full", 0.0)
    abl_rows = "\n".join(
        f"| without **{k.replace('without_', '')}** | {v:.4f} | {v - full:+.4f} |"
        for k, v in abl.items()
        if k != "full"
    )
    base_rows = "\n".join(
        f"| {k} | {v:.4f} |" for k, v in sorted(
            baselines.items(), key=lambda kv: -kv[1]
        )
    )
    weight_rows = "\n".join(
        f"| {k} | {v:.3f} |" for k, v in fit.weights.items()
    )

    dest.write_text(
        f"""# C22c — similarity weight fitting

Procedure: `design_document.md` §4.7.3, steps 1-6. Budget: `plan.md` §6.4 C22
row — N_max 50, epsilon 0.001 rho, K 5.

Reference set: **{n_rev} revisions**, **{n_judg} pairwise judgments**.

## Fitted weights

| component | weight |
|---|---|
{weight_rows}

| metric | value |
|---|---|
| in-sample rho | {fit.in_sample_rho:.4f} |
| **out-of-fold rho (mean of 5 grouped folds)** | **{cv.mean_fold_rho:.4f} +/- {cv.std:.4f}** |
| per-fold rho | {[round(r, 3) for r in cv.per_fold]} |
| pooled-OOF rho (see note) | {cv.pooled_rho:.4f} |
| iterations | {fit.iterations} across {fit.starts} starts |
| stop reason | {fit.stop_reason} |

> **Why the mean of folds, not the pooled figure.** Each fold is fitted
> independently, so pooling every out-of-fold prediction into one ranking mixes
> five different weight vectors on five incomparable scales. The pooled rho then
> measures fold-to-fold weight *instability* rather than generalisation — which
> is why it sits well below every individual fold, and why each ablation
> variant appears to "improve" it. The mean of per-fold rho is the figure that
> answers the question actually being asked.

The out-of-fold figure is the one that counts. §4.7.3 step 3 is explicit:
"Report out-of-fold Spearman rho, not in-sample fit. A weight vector tuned to
the training set and reported as validated is the classic overfitting failure."
Folds are grouped by **source document**, so revisions of the same document
never straddle the split — without that, the model sees near-duplicates of the
test rows during training and the number is inflated.

## Ablation (step 4)

Full model out-of-fold rho: **{full:.4f}**

| variant | rho | delta |
|---|---|---|
{abl_rows}

A component whose removal does not measurably reduce rho is not earning its
place. §4.7.3: "If the ablation shows `w_f` contributes nothing, **remove F**
rather than shipping a term that exists for narrative completeness."

## Shipped profile baselines

| profile | rho against this oracle |
|---|---|
{base_rows}

## The limitation that matters

**These judgments are synthetic.** §4.7.3 step 1 asks for pairwise ordinal
judgments from 3+ domain experts across 500 pairs; `plan.md` OQ-5 funds that and
names it the long pole. It does not exist, so the oracle here is the C31
mutation log: a revision produced by fewer and lighter edits is ranked closer to
the original than one produced by more and heavier edits.

That oracle is defensible but weaker than human judgment in a specific way — it
encodes *edit count and type*, which is close to what component T already
measures, and it has no opinion about whether a 30-to-45-day delivery change
matters more than a rewritten recitals paragraph. A human panel would.

So: this run validates the **machinery** (BT fit, simplex constraint, grouped
CV, ablation) and yields a defensible default. It is **not** evidence that the
shipped weights match human similarity judgment, and `plan.md` §6.2's C22 gate
(out-of-fold rho >= 0.85 against *human* ranking) remains **unmeasured**.

The shipped default stays `balanced` from `design_document.md` §4.7.2 rather
than the vector fitted above, precisely because a weight vector fitted to a
synthetic oracle should not silently displace a reviewed one. The fitted vector
is recorded here for comparison and becomes the candidate once T2 exists.
""",
        encoding="utf-8",
    )
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    raise SystemExit(main())
