"""Step 2 verification — does the selected GGUF actually load and generate here?

Checks the three things `docs/system_profile.md` asserts:
  1. the model loads with full GPU offload inside 4 GB VRAM
  2. grammar-constrained JSON decoding works (the XGrammar replacement)
  3. throughput is usable for the C24 batch size

Run:  python scripts/smoke_llm.py [--model PATH] [--cpu]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai.llm import LlamaCppProvider, resolve_model_path  # noqa: E402
from app.ai.prompts import CHANGE_ANALYSIS_SCHEMA, build_system_prompt, render_change_batch  # noqa: E402

SAMPLE = [
    {
        "change_id": "chg_0042",
        "type": "replace",
        "section_path": ["4. Delivery", "4.2 Delivery Window"],
        "before_text": "Supplier shall deliver the Goods within thirty (30) days of the Order Date.",
        "after_text": (
            "Supplier shall use commercially reasonable efforts to deliver the "
            "Goods within forty-five (45) days of the Order Date."
        ),
        "signals": {
            "numeric_changed": True,
            "obligation_modal_changed": True,
            "obligation_direction": "weakened",
            "numeric_deltas": [{"unit": "day", "before": 30, "after": 45}],
        },
        "rule_risk_floor": "medium",
        "floor_reasons": ["obligation modal weakened"],
    }
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--cpu", action="store_true", help="force CPU (n_gpu_layers=0)")
    args = ap.parse_args()

    path = resolve_model_path(args.model)
    if path is None:
        print("FAIL: no GGUF found. Run scripts/download_models.py first.")
        return 1
    print(f"model: {path.name} ({path.stat().st_size / 1e9:.2f} GB)")

    provider = LlamaCppProvider(
        model_path=path, n_gpu_layers=0 if args.cpu else -1
    )

    t0 = time.time()
    try:
        provider._ensure_loaded()
    except Exception as exc:
        print(f"FAIL: load error: {exc}")
        return 1
    print(f"loaded in {time.time() - t0:.1f}s (n_gpu_layers={provider.n_gpu_layers})")

    system = build_system_prompt()
    user = render_change_batch(SAMPLE, doc_context="Comparing msa_v3.docx to msa_v4.docx.")

    print("\ngenerating (grammar-constrained JSON)…")
    gen = provider.generate_json(system, user, CHANGE_ANALYSIS_SCHEMA, max_tokens=700)

    try:
        data = gen.parsed()
    except json.JSONDecodeError as exc:
        print(f"FAIL: grammar did not produce valid JSON: {exc}")
        print(gen.text[:800])
        return 1

    entries = data.get("entries", [])
    tps = gen.completion_tokens / gen.elapsed_s if gen.elapsed_s else 0
    print(f"OK: {len(entries)} entry/entries in {gen.elapsed_s:.1f}s "
          f"({gen.completion_tokens} tok, {tps:.1f} tok/s)")
    print(json.dumps(entries[:1], indent=2)[:1600])

    required = {"change_id", "risk_level", "evidence_change_ids", "evidence_quotes"}
    missing = required - set(entries[0]) if entries else required
    if missing:
        print(f"FAIL: schema fields missing from output: {missing}")
        return 1
    print("\nschema enforcement: OK — all required fields present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
