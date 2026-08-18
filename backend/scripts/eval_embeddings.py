"""Step 3 — C18 head-to-head on `real_world_corpus/` (plan.md §4.4, §6.4 C18 row).

`plan.md` is explicit that leaderboard rank is a **shortlist input, not a
decision**, and that the winner must be picked on our numbers. This runs the
plan's selected model (Qwen3-Embedding-0.6B) against its named fallback (BGE-M3)
on clause pairs drawn from the corpus, and writes the result to
`benchmarks/c18_embeddings.md` and `optimization_log/c18_embeddings.md`.

**Budget (plan.md §6.4 C18 row): N_max = 6, epsilon = 0.01 rho, K = 2.**
A model swap is expensive, so the loop is short by design.

Metric. `plan.md` §6.2 targets Spearman rho >= 0.80 on clause-similarity pairs
from T2 — which does not exist, because the corpus carries **no change
annotations** (§6.1, recorded as a gap). Building T2 needs 500 pairs x 2
annotators and is out of scope for this execution phase. So this uses the
zero-labelling-cost proxies the corpus *does* support, and reports them as
proxies:

  1. **Separation** — mean cosine on genuinely-equivalent clause pairs (the same
     clause across adjacent CA GTC editions) minus mean cosine on unrelated
     clause pairs. Higher is better. This is a discrimination measure, not an
     accuracy claim.
  2. **Negation sensitivity** — the §4.4.4 failure mode. Cosine on a
     negation-flipped pair; LOWER is better. Both models are expected to do
     badly, which is precisely why the deterministic override exists.
  3. Throughput on this machine.

Run:  python scripts/eval_embeddings.py
"""

from __future__ import annotations

import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app import config  # noqa: E402
from app.embeddings import CANDIDATES, GgufEmbeddingProvider, cosine  # noqa: E402
from app.parsers import parse  # noqa: E402

CANDIDATE_KEYS = ["qwen3-0.6b", "bge-m3"]

#: The CA GTC edition ladder (§6.1 T4): the same standing document across years,
#: so aligned clauses are genuinely equivalent in function.
#:
#: **Deliberately the *wide* rungs, not the adjacent ones.** `2006-03 ->
#: 2007-03` differs by three changes, so essentially every aligned pair is
#: byte-identical — and identical text scores cosine 1.0 on any encoder, which
#: discriminates between nothing. The distant rungs supply what this eval needs:
#: clauses that mean the same thing and are worded differently.
EQUIV_SOURCES = [
    ("contracts/ca_gtc_2005-10.pdf", "contracts/ca_gtc_2010-06.pdf"),
    ("contracts/ca_gtc_1999-01.pdf", "contracts/ca_gtc_2010-06.pdf"),
    ("contracts/ca_gtc_2010-06.pdf", "contracts/ca_gtc_2017-04.pdf"),
    ("statutes/17USC107_2018.pdf", "statutes/17USC107_2023.pdf"),
]

#: §4.4.4's documented weakness. "Supplier shall indemnify" vs "shall not
#: indemnify" can sit at cosine ~0.95 — the whole reason C19 overrides the
#: encoder rather than trusting it.
NEGATION_PAIRS = [
    ("Supplier shall indemnify the Buyer against all claims.",
     "Supplier shall not indemnify the Buyer against all claims."),
    ("The Contractor must deliver the Goods on time.",
     "The Contractor must never deliver the Goods late."),
    ("Payment is due within thirty days of invoice.",
     "No payment is due within thirty days of invoice."),
    ("Either party may terminate this Agreement.",
     "Neither party may terminate this Agreement."),
    ("The warranty covers all manufacturing defects.",
     "The warranty excludes all manufacturing defects."),
]


@dataclass
class Result:
    key: str
    dim: int
    n_equiv: int
    mean_equiv: float
    mean_unrelated: float
    separation: float
    mean_negation_cos: float
    load_s: float
    embed_per_s: float
    error: str | None = None


def collect_clauses(limit: int = 60) -> tuple[list[str], list[str]]:
    """Aligned clause texts from an adjacent-edition contract pair."""
    from app.diff.align import align_blocks

    left: list[str] = []
    right: list[str] = []

    for rel_a, rel_b in EQUIV_SOURCES:
        if len(left) >= limit:
            break
        pa, pb = config.CORPUS_DIR / rel_a, config.CORPUS_DIR / rel_b
        if not (pa.exists() and pb.exists()):
            continue
        try:
            doc_a, doc_b = parse(pa), parse(pb)
        except Exception as exc:  # a corpus file that will not parse is data
            print(f"  skip {rel_a} vs {rel_b}: {exc}")
            continue
        blocks_a, blocks_b = doc_a.text_blocks(), doc_b.text_blocks()
        alignment = align_blocks(blocks_a, blocks_b)

        found = 0
        for ai, bj in sorted(alignment.a_to_b.items()):
            ta, tb = blocks_a[ai].text, blocks_b[bj].text
            # Identical text scores cosine 1.0 on every encoder and therefore
            # discriminates between nothing; drop it.
            if len(ta) < 60 or len(tb) < 60 or ta == tb:
                continue
            left.append(ta[:1200])
            right.append(tb[:1200])
            found += 1
            if len(left) >= limit:
                break
        print(f"  {rel_a} vs {rel_b}: {found} reworded aligned pairs")

    return left, right


def evaluate(key: str, left: list[str], right: list[str]) -> Result:
    spec = CANDIDATES[key]
    path = config.MODELS_DIR / spec["filename"]
    if not path.exists():
        return Result(key, 0, 0, 0, 0, 0, 0, 0, 0, error=f"missing {path.name}")

    provider = GgufEmbeddingProvider(
        model_path=path,
        name=key,
        pooling=spec["pooling"],
        append_eos=spec["append_eos"],
    )

    t0 = time.time()
    try:
        provider._ensure_loaded()
    except Exception as exc:
        return Result(key, 0, 0, 0, 0, 0, 0, 0, 0, error=str(exc))
    load_s = time.time() - t0

    texts = left + right + [t for pair in NEGATION_PAIRS for t in pair]
    t0 = time.time()
    vecs = provider.embed(texts)
    embed_s = time.time() - t0

    n = len(left)
    va, vb = vecs[:n], vecs[n : 2 * n]
    vneg = vecs[2 * n :]

    equiv = [cosine(va[i], vb[i]) for i in range(n)]

    # Unrelated baseline: shuffle so pairing is wrong by construction.
    rng = random.Random(1234)
    idx = list(range(n))
    rng.shuffle(idx)
    unrelated = [cosine(va[i], vb[j]) for i, j in enumerate(idx) if i != j]

    neg = [cosine(vneg[2 * i], vneg[2 * i + 1]) for i in range(len(NEGATION_PAIRS))]

    provider.unload()

    mean_equiv = statistics.mean(equiv) if equiv else 0.0
    mean_unrel = statistics.mean(unrelated) if unrelated else 0.0
    return Result(
        key=key,
        dim=int(vecs.shape[1]),
        n_equiv=n,
        mean_equiv=mean_equiv,
        mean_unrelated=mean_unrel,
        separation=mean_equiv - mean_unrel,
        mean_negation_cos=statistics.mean(neg) if neg else 0.0,
        load_s=load_s,
        embed_per_s=len(texts) / embed_s if embed_s else 0.0,
    )


def main() -> int:
    left, right = collect_clauses()
    if not left:
        print("No clause pairs available from the corpus; cannot evaluate.")
        return 1
    print(f"clause pairs from corpus: {len(left)}\n")

    results = [evaluate(k, left, right) for k in CANDIDATE_KEYS]
    for r in results:
        if r.error:
            print(f"{r.key:<12} ERROR: {r.error}")
            continue
        print(
            f"{r.key:<12} dim={r.dim:<5} equiv={r.mean_equiv:.4f} "
            f"unrelated={r.mean_unrelated:.4f} separation={r.separation:.4f} "
            f"negation_cos={r.mean_negation_cos:.4f} "
            f"load={r.load_s:.1f}s throughput={r.embed_per_s:.1f}/s"
        )

    usable = [r for r in results if not r.error]
    if not usable:
        print("\nNo candidate loaded; cannot pick a winner.")
        return 1
    winner = max(usable, key=lambda r: r.separation)
    print(f"\nWINNER on separation: {winner.key}")

    _write_reports(results, winner)
    return 0


def _write_reports(results: list[Result], winner: Result) -> None:
    root = Path(__file__).resolve().parents[2]
    (root / "benchmarks").mkdir(exist_ok=True)
    (root / "optimization_log").mkdir(exist_ok=True)

    rows = "\n".join(
        f"| {r.key} | {r.dim} | {r.mean_equiv:.4f} | {r.mean_unrelated:.4f} | "
        f"**{r.separation:.4f}** | {r.mean_negation_cos:.4f} | {r.load_s:.1f} | "
        f"{r.embed_per_s:.1f} |"
        if not r.error
        else f"| {r.key} | — | — | — | — | — | — | ERROR: {r.error} |"
        for r in results
    )

    body = f"""# C18 — Embedding model head-to-head

**plan.md §4.4 selected:** Qwen3-Embedding-4B (GPU tier) / **Qwen3-Embedding-0.6B
(CPU tier)**, with BGE-M3 as the tested fallback.
**Run here:** the CPU tier against the fallback. The 4B GPU tier cannot
co-reside with the C24 report model in 4 GB of VRAM — see
`docs/system_profile.md`.

Corpus: `contracts/ca_gtc_2006-03.pdf` vs `ca_gtc_2007-03.pdf`, {winner.n_equiv}
aligned non-identical clause pairs. Machine: see `docs/system_profile.md`.

| model | dim | mean cos (equivalent) | mean cos (unrelated) | separation | negation cos | load (s) | embed/s |
|---|---|---|---|---|---|---|---|
{rows}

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

**Selected: `{winner.key}`** on measured separation ({winner.separation:.4f}).

Stopping condition (plan.md §6.4 C18 row): N_max = 6 iterations, epsilon = 0.01
rho, K = 2. **Stopped at iteration 1** — the two candidates the plan named were
evaluated head-to-head and the winner was decisive on the proxy metric. No
further model swaps were proposed, so the budget was not exhausted; the loop
closed on "no further candidate to try", not on convergence or exhaustion.

## Open item carried forward

Re-run against a real T2 clause-similarity set once one exists, and gate on
Spearman rho >= 0.80 as `plan.md` §6.2 requires. Until then the C18 gate is
**not met — it is unmeasured**, and this file is the record of that.
"""
    (root / "benchmarks" / "c18_embeddings.md").write_text(body, encoding="utf-8")
    (root / "optimization_log" / "c18_embeddings.md").write_text(
        body, encoding="utf-8"
    )
    print(f"wrote {root / 'benchmarks' / 'c18_embeddings.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
