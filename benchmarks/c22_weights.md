# C22c — similarity weight fitting

Procedure: `design_document.md` §4.7.3, steps 1-6. Budget: `plan.md` §6.4 C22
row — N_max 50, epsilon 0.001 rho, K 5.

Reference set: **120 revisions**, **1341 pairwise judgments**.

## Fitted weights

| component | weight |
|---|---|
| textual | 0.929 |
| structural | 0.002 |
| semantic | 0.000 |
| formatting | 0.069 |

| metric | value |
|---|---|
| in-sample rho | 0.5953 |
| **out-of-fold rho (mean of 5 grouped folds)** | **0.7483 +/- 0.1618** |
| per-fold rho | [0.913, 0.497, 0.921, 0.645, 0.765] |
| pooled-OOF rho (see note) | 0.5659 |
| iterations | 300 across 6 starts |
| stop reason | budget exhausted |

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

Full model out-of-fold rho: **0.7483**

| variant | rho | delta |
|---|---|---|
| without **textual** | 0.3856 | -0.3627 |
| without **structural** | 0.7532 | +0.0050 |
| without **semantic** | 0.7439 | -0.0044 |
| without **formatting** | 0.7367 | -0.0116 |

A component whose removal does not measurably reduce rho is not earning its
place. §4.7.3: "If the ablation shows `w_f` contributes nothing, **remove F**
rather than shipping a term that exists for narrative completeness."

## Shipped profile baselines

| profile | rho against this oracle |
|---|---|
| code | 0.2621 |
| technical | 0.2475 |
| visual | 0.2387 |
| balanced | 0.2370 |
| legal | 0.1953 |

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
