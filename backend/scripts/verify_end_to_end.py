"""End-to-end verification — the sample run documented in `execution_steps.md`.

Compares the corpus's highest-value graded pair (`ca_gtc_2006-03` ->
`ca_gtc_2007-03`, §6.1 T4) through the full pipeline, then optionally runs AI
enrichment, and prints what a healthy system looks like.

Run:  python scripts/verify_end_to_end.py [--no-ai] [--pair A B]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.pipeline import compare_documents  # noqa: E402

DEFAULT_A = "contracts/ca_gtc_2006-03.pdf"
DEFAULT_B = "contracts/ca_gtc_2007-03.pdf"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--profile", default="legal")
    args = ap.parse_args()

    rel_a, rel_b = args.pair if args.pair else (DEFAULT_A, DEFAULT_B)
    pa = Path(rel_a) if Path(rel_a).exists() else config.CORPUS_DIR / rel_a
    pb = Path(rel_b) if Path(rel_b).exists() else config.CORPUS_DIR / rel_b
    if not (pa.exists() and pb.exists()):
        print(f"FAIL: missing {pa} or {pb}")
        return 1

    print(f"A: {pa.name}\nB: {pb.name}\nprofile: {args.profile}\n")

    t0 = time.time()
    cs = compare_documents(pa, pb, profile=args.profile)
    det_s = time.time() - t0

    print(f"--- deterministic pass ({det_s:.1f}s) ---")
    print(f"changeset_id: {cs.changeset_id}")
    print(f"similarity:   {cs.similarity.overall:.4f}  ({cs.similarity.interpretation})")
    comp = cs.similarity.components
    print(f"  components: T={_f(comp.textual)} R={_f(comp.structural)} "
          f"E={_f(comp.semantic)} F={_f(comp.formatting)}")
    print(f"changes:      {cs.stats.get('total')} total, "
          f"{cs.stats.get('material')} material")
    print(f"  by type:    {cs.stats.get('by_type')}")
    print(f"metadata:     {len(cs.metadata_diff)} field differences")
    for w in cs.warnings:
        print(f"  warning: {w}")

    print("\nfirst 3 changes:")
    for c in cs.changes[:3]:
        print(f"  [{c.change_id}] {c.type.value}")
        if c.before.text:
            print(f"    before: {c.before.text[:100]}")
        if c.after.text:
            print(f"    after:  {c.after.text[:100]}")

    if args.no_ai:
        print("\n(--no-ai: skipping enrichment)")
        return 0

    print("\n--- AI enrichment ---")
    from app.ai.report import enrich_changeset

    t0 = time.time()
    cs, log = enrich_changeset(cs)
    ai_s = time.time() - t0

    print(f"model: {log.model}   elapsed: {ai_s:.1f}s")
    print(f"entries: {log.entries_generated}  batches: {log.batches}  "
          f"validation failures: {log.validation_failures}")
    print(f"prompt prefix hash: {log.system_prefix_hash} "
          f"(must be stable across runs for prefix reuse)")
    if log.errors:
        print(f"errors: {log.errors}")

    enriched = [c for c in cs.changes if c.ai is not None]
    by_risk: dict[str, int] = {}
    for c in enriched:
        by_risk[c.ai.final_risk] = by_risk.get(c.ai.final_risk, 0) + 1
    print(f"risk distribution: {by_risk}")

    shown = 0
    for c in enriched:
        if c.ai.abstained or not c.ai.change_description:
            continue
        print(f"\n  [{c.change_id}] final_risk={c.ai.final_risk} "
              f"(floor={c.ai.rule_risk_floor}) "
              f"verification={c.ai.verification_status}")
        print(f"    {c.ai.change_description}")
        print(f"    impact: {c.ai.impact_analysis[:180]}")
        print(f"    recommend ({c.ai.recommendation_type}): {c.ai.recommendation[:140]}")
        if c.ai.validation_failures:
            print(f"    !! grounding failures: {c.ai.validation_failures}")
        shown += 1
        if shown >= 3:
            break

    print("\nOK — deterministic result was complete before enrichment began.")
    return 0


def _f(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
