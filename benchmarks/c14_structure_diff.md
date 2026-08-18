# C14 — Structure diff (zss) benchmark

**Gate:** `plan.md` §4.3 P2.7 / OQ-2 — build the APTED sidecar only if p95 > 500 ms at 500 nodes.

Machine: see `docs/system_profile.md`. Repeats per size: 5. `p95` here is the max of the repeats (a conservative reading at this sample size).

| nodes (per side) | p50 (ms) | p95 (ms) | within budget |
|---|---|---|---|
| 25 | 19.9 | 26.1 | yes |
| 50 | 100.1 | 110.8 | yes |
| 75 | 248.3 | 306.7 | yes |
| 100 | 434.3 | 494.6 | yes |
| 150 | 983.3 | 1164.4 | **no** |
| 200 | 1594.0 | 1660.9 | **no** |
| 250 | 2620.5 | 2676.2 | **no** |
| 350 | 5689.0 | 5734.9 | **no** |
| 500 | 13435.4 | 14117.9 | **no** |

## Decision

Largest node bound meeting the 500 ms budget: **100 nodes**.

zss is O(n^2 m^2) and blows the budget far below the plan's assumed 500-node bound, so the gate's literal trigger is met. The plan's prescribed remedy is an APTED JVM sidecar over gRPC — which this execution phase cannot take: packaging and deployment tooling is out of scope, no JVM is installed, and `plan.md` A5 assumes no JVM expertise on the team.

**Resolution taken instead:** tighten `MAX_TED_NODES` to the measured viable bound. This is the design's own mechanism, not a workaround — `design_document.md` §4.2.3 step 3 already specifies bounding each subtree pair, recursing with a lower anchor threshold, and falling back to a greedy label match with `structure_diff_degraded: true` on the region. Lowering the bound trades exactness on unusually large unanchored segments for a hard latency ceiling, and it degrades *loudly*. Typical documents anchor into segments well under the bound and are unaffected.

APTED remains the correct answer at scale and stays on the roadmap; it is deferred, not dismissed.
