"""T1 synthetic benchmark (`plan.md` §6.1, §6.2, P1.14).

Generates mutated pairs from `real_world_corpus/` seeds, runs the deterministic
engine over each, and reports micro-F1 stratified by change type against the
mutation log.

Run:  python scripts/bench_t1.py [--pairs 200] [--seeds 6] [--out benchmarks/t1.md]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.corpus.mutations import generate_suite  # noqa: E402
from app.corpus.scoring import SuiteScore, score_changeset  # noqa: E402
from app.diff.engine import diff_documents  # noqa: E402
from app.changeset import ChangeSet, DocRef  # noqa: E402
from app.normalize import normalize_ndm  # noqa: E402
from app.parsers import parse  # noqa: E402
from app.similarity import score as score_similarity  # noqa: E402

#: Seeds chosen for producer and structure diversity, not size. A suite grown
#: from one source measures that source.
SEED_FILES = [
    "contracts/ca_gtc_2010-06.pdf",
    "contracts/ca_gtc_2017-04.pdf",
    "statutes/17USC107_2018.pdf",
    "regulations/21CFR11_2019.pdf",
    "research_papers/1706.03762v1.pdf",
    "tax_forms/f1040_2022.pdf",
]


def load_seeds(limit: int) -> list[tuple[str, object]]:
    seeds: list[tuple[str, object]] = []
    for rel in SEED_FILES[:limit]:
        path = config.CORPUS_DIR / rel
        if not path.exists():
            print(f"  skip (missing): {rel}")
            continue
        try:
            doc = parse(path)
        except Exception as exc:  # a seed that will not parse is data, not a crash
            print(f"  skip (parse failed): {rel}: {exc}")
            continue
        if len(doc.text_blocks()) < 12:
            print(f"  skip (too few blocks): {rel}")
            continue
        seeds.append((Path(rel).stem, doc))
        print(f"  seed: {rel} ({len(doc.text_blocks())} text blocks)")
    return seeds


def compare_ndm(
    doc_a, doc_b, profile: str = "balanced", *, semantic: bool = False
) -> ChangeSet:
    """Diff two in-memory NDMs, bypassing file IO.

    Normalisation is re-run on both sides because the mutation engine writes raw
    text directly (reflow and producer_change in particular leave `raw_text`
    changed and the canonical font cleared).
    """
    normalize_ndm(doc_a)
    normalize_ndm(doc_b)
    changes = diff_documents(doc_a, doc_b)
    if semantic:
        # Off by default: T1 measures the deterministic engine, and paying for
        # embeddings on every one of thousands of pairs would make the nightly
        # run unaffordable. C22c turns it on because the ablation is meaningless
        # without E.
        from app.semantic import annotate_semantic_similarity

        annotate_semantic_similarity(changes)
    cs = ChangeSet(
        changeset_id="cs_t1",
        doc_a=DocRef(doc_id=doc_a.doc_id, filename="a", source_format="synthetic"),
        doc_b=DocRef(doc_id=doc_b.doc_id, filename="b", source_format="synthetic"),
        similarity=score_similarity(doc_a, doc_b, changes, profile),
        changes=changes,
    )
    cs.recompute_stats()
    return cs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--out", default="benchmarks/t1_synthetic.md")
    args = ap.parse_args()

    print("loading seeds…")
    seeds = load_seeds(args.seeds)
    if not seeds:
        print("FAIL: no usable seeds")
        return 1

    print(f"\ngenerating {args.pairs} mutated pairs…")
    suite = generate_suite(seeds, n_pairs=args.pairs)

    print("running the engine…")
    scored = SuiteScore()
    t0 = time.time()
    failures: list[str] = []
    for i, pair in enumerate(suite):
        try:
            cs = compare_ndm(pair.doc_a, pair.doc_b)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{pair.name}: {exc}")
            continue
        scored.add(score_changeset(cs, pair.log, name=pair.name))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(suite)}")
    elapsed = time.time() - t0

    types = scored.by_type
    worst_kind, worst_f1 = scored.worst_type
    null_fp = scored.null_pair_false_positives()
    n_null = sum(1 for p in scored.pairs if p.is_null_pair)

    print(f"\n--- T1 results ({len(scored.pairs)} pairs, {elapsed:.1f}s) ---")
    print(f"micro-F1: {scored.micro_f1:.4f}")
    for kind in sorted(types):
        s = types[kind]
        print(f"  {kind:<14} P={s.precision:.3f} R={s.recall:.3f} F1={s.f1:.3f} "
              f"(tp={s.tp} fp={s.fp} fn={s.fn})")
    print(f"worst type: {worst_kind} @ {worst_f1:.4f}")
    print(f"null-pair false positives: {null_fp} across {n_null} null pairs")
    if failures:
        print(f"engine errors: {len(failures)}")
        for f in failures[:5]:
            print(f"  {f}")

    _write(args.out, scored, elapsed, failures, n_null)
    return 0


def _write(rel_out: str, scored: SuiteScore, elapsed: float,
           failures: list[str], n_null: int) -> None:
    root = Path(__file__).resolve().parents[2]
    dest = root / rel_out
    dest.parent.mkdir(parents=True, exist_ok=True)

    types = scored.by_type
    worst_kind, worst_f1 = scored.worst_type
    null_fp = scored.null_pair_false_positives()

    rows = "\n".join(
        f"| {k} | {types[k].precision:.3f} | {types[k].recall:.3f} | "
        f"{types[k].f1:.3f} | {types[k].tp} | {types[k].fp} | {types[k].fn} |"
        for k in sorted(types)
    )

    gate_micro = "PASS" if scored.micro_f1 >= 0.99 else "**FAIL**"
    gate_type = "PASS" if worst_f1 >= 0.95 else "**FAIL**"
    gate_null = "PASS" if null_fp == 0 else "**FAIL**"

    dest.write_text(
        f"""# T1 — synthetic benchmark

Generated by `scripts/bench_t1.py` from `real_world_corpus/` seeds via the C31
mutation engine. Ground truth is the mutation log, so labelling cost is zero and
the labels are exact.

Pairs: **{len(scored.pairs)}** ({n_null} null pairs). Wall clock: {elapsed:.1f}s.
Machine: see `docs/system_profile.md`.

## Results

**micro-F1: {scored.micro_f1:.4f}**

| change type | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
{rows}

## Gates (`plan.md` §6.2)

| gate | target | measured | verdict |
|---|---|---|---|
| System micro-F1 | >= 0.99 | {scored.micro_f1:.4f} | {gate_micro} |
| Worst per-type F1 | >= 0.95 | {worst_f1:.4f} ({worst_kind}) | {gate_type} |
| False positives on null pairs | **0** | {null_fp} | {gate_null} |

Engine errors: {len(failures)}

## Reading these numbers honestly

T1 measures the engine against **synthetic** mutations of real documents. It is
the right instrument for precision, per-type coverage and regression detection,
and it is what `plan.md` §6.2 gates C10-C14 on.

It is **not** a substitute for T2. Synthetic edits are drawn from a fixed
mutator vocabulary, so recall here is recall *against that vocabulary*, not
against the distribution of edits real revisions contain. `plan.md` §6.1 records
T2 (500 expert-annotated pairs) as the long pole for exactly this reason, and it
does not exist yet.

The **null-pair** row is the most load-bearing line in the table. Those pairs
are reflowed or producer-swapped versions of the same content, so every reported
change is a false positive by construction — the same property that made the
`patriot_act` pair valuable in the prior accuracy audit.
""",
        encoding="utf-8",
    )
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    raise SystemExit(main())
