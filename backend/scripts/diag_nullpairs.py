"""Diagnostic: what exactly does the engine report on a pair whose correct
answer is zero changes?

`plan.md` §6.2 makes null-pair false positives a **hard gate**. Aggregate F1
hides them, so this prints them verbatim.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import config  # noqa: E402
from app.corpus.mutations import NULL_MUTATORS, generate_pair  # noqa: E402
from app.parsers import parse  # noqa: E402
from bench_t1 import SEED_FILES, compare_ndm  # noqa: E402


def main() -> int:
    total = 0
    for rel in SEED_FILES:
        path = config.CORPUS_DIR / rel
        if not path.exists():
            continue
        doc = parse(path)
        for kind in sorted(NULL_MUTATORS):
            for seed in range(4):
                pair = generate_pair(
                    doc, name=f"{Path(rel).stem}-{kind}", seed=seed,
                    kinds=[kind], n_mutations=1,
                )
                cs = compare_ndm(pair.doc_a, pair.doc_b)
                if not cs.changes:
                    continue
                total += len(cs.changes)
                print(f"\n{rel} [{kind}] seed={seed}: "
                      f"{len(cs.changes)} FALSE POSITIVES")
                for c in cs.changes[:4]:
                    print(f"  {c.type.value}")
                    print(f"    A: {c.before.text[:150]!r}")
                    print(f"    B: {c.after.text[:150]!r}")
    print(f"\ntotal false positives: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
