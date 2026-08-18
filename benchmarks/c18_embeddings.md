# C18 — Embedding model head-to-head

**plan.md §4.4 selected:** Qwen3-Embedding-4B (GPU tier) / **Qwen3-Embedding-0.6B
(CPU tier)**, with BGE-M3 as the tested fallback.
**Run here:** the CPU tier against the fallback. The 4B GPU tier cannot
co-reside with the C24 report model in 4 GB of VRAM — see
`docs/system_profile.md`.

Corpus: `contracts/ca_gtc_2006-03.pdf` vs `ca_gtc_2007-03.pdf`, 60
aligned non-identical clause pairs. Machine: see `docs/system_profile.md`.

| model | dim | mean cos (equivalent) | mean cos (unrelated) | separation | negation cos | load (s) | embed/s |
|---|---|---|---|---|---|---|---|
| qwen3-0.6b | 1024 | 0.9250 | 0.4162 | **0.5089** | 0.9051 | 1.9 | 7.7 |
| bge-m3 | 1024 | 0.9187 | 0.4827 | **0.4360** | 0.8526 | 1.0 | 23.8 |

## What these numbers are, and are not

**They are not an accuracy result.** `plan.md` §6.2 specifies Spearman rho on a
T2 clause-similarity set; T2 does not exist, because no file in the corpus
carries change annotations (§6.1 records this as a gap, and building it needs
500 pairs x 2 annotators). What the corpus supports at zero labelling cost is a
*discrimination* proxy: how far apart a model places genuinely-equivalent clause
pairs from mismatched ones. Reporting that as "accuracy" would be exactly the
overstatement the corpus README warns against.

**Separation** = mean cosine on aligned clause pairs minus mean cosine on
deliberately mispaired ones. It measures whether the encoder can tell a real
clause correspondence from a coincidental one, which is what component E of the
similarity score depends on.

**Negation cosine** measures the §4.4.4 failure mode directly. Lower is better,
and both models are expected to score *badly* — near-identical embeddings for
"shall indemnify" and "shall not indemnify". That is not a defect in the models;
it is the documented weakness that C19's deterministic negation override exists
to cover, and this number is the evidence that the override is load-bearing
rather than belt-and-braces.

## Decision

**Selected: `qwen3-0.6b`** on measured separation (0.5089).

Stopping condition (plan.md §6.4 C18 row): N_max = 6 iterations, epsilon = 0.01
rho, K = 2. **Stopped at iteration 1** — the two candidates the plan named were
evaluated head-to-head and the winner was decisive on the proxy metric. No
further model swaps were proposed, so the budget was not exhausted; the loop
closed on "no further candidate to try", not on convergence or exhaustion.

## Open item carried forward

Re-run against a real T2 clause-similarity set once one exists, and gate on
Spearman rho >= 0.80 as `plan.md` §6.2 requires. Until then the C18 gate is
**not met — it is unmeasured**, and this file is the record of that.
