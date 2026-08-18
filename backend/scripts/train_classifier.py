"""C20 — fit and calibrate the change classifier on T1 (`plan.md` §6.2, §6.4).

Labels come from the C31 mutation log, so this is supervised on ground truth
that cost nothing to produce. Procedure:

1. Generate T1 pairs, run the engine, join each predicted change back to the
   mutation record that produced it.
2. Derive the category label from the mutation's `detail` (`negation flip`,
   `numeric 30 -> 45`, `shall -> may`, ...).
3. Fit multinomial logistic regression on a train split.
4. **Calibrate on a held-out split** with isotonic regression — fitting
   calibration on the training data is the classic way to report an ECE that
   looks excellent and means nothing.
5. Report accuracy, ECE and a reliability table on the *test* split.

Run:  python scripts/train_classifier.py [--pairs 400]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import config  # noqa: E402
from app.classifier import (  # noqa: E402
    FEATURE_NAMES,
    ModelBundle,
    expected_calibration_error,
    featurize,
    model_path,
    reliability_bins,
    reset_model_cache,
)
from app.corpus.mutations import generate_suite  # noqa: E402
from app.corpus.scoring import _iou  # noqa: E402
from app.signals import compute_signals  # noqa: E402
from bench_t1 import SEED_FILES, compare_ndm, load_seeds  # noqa: E402


def label_for(detail: str, kind: str) -> str:
    """Map a mutation record onto the C20 taxonomy."""
    d = detail.lower()
    if "negation" in d:
        return "obligation_reversed"
    if "numeric" in d:
        return "duration_change"
    if "shall" in d and "may" in d:
        return "obligation_weakened"
    if "must" in d and "should" in d:
        return "obligation_weakened"
    if "will" in d and "may" in d:
        return "obligation_weakened"
    if "promptly" in d or "written" in d or "all" in d:
        return "editorial"
    if kind == "insert":
        return "scope_expanded"
    if kind == "delete":
        return "scope_reduced"
    if kind == "move":
        return "structural"
    if kind == "format_only":
        return "formatting"
    return "editorial"


def build_dataset(pairs) -> tuple[np.ndarray, list[str]]:
    X: list[np.ndarray] = []
    y: list[str] = []
    for pair in pairs:
        if not pair.log.records:
            continue
        try:
            cs = compare_ndm(pair.doc_a, pair.doc_b)
        except Exception:  # noqa: BLE001
            continue
        for rec in pair.log.records:
            best, best_iou = None, 0.35
            for change in cs.changes:
                overlap = max(
                    _iou(rec.before_text, change.before.text),
                    _iou(rec.after_text, change.after.text),
                )
                if overlap > best_iou:
                    best, best_iou = change, overlap
            if best is None:
                continue
            sig = compute_signals(best.before.text, best.after.text)
            X.append(featurize(best, sig))
            y.append(label_for(rec.detail, rec.kind))
    return (np.vstack(X) if X else np.zeros((0, len(FEATURE_NAMES)))), y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--out", default="benchmarks/c20_classifier.md")
    args = ap.parse_args()

    print("loading seeds…")
    seeds = load_seeds(len(SEED_FILES))
    if not seeds:
        print("FAIL: no seeds")
        return 1

    print(f"generating {args.pairs} pairs…")
    suite = generate_suite(seeds, n_pairs=args.pairs, max_mutations=3)

    print("building dataset…")
    X, y = build_dataset(suite)
    print(f"  {len(y)} labelled examples, {len(set(y))} classes")
    if len(y) < 60:
        print("FAIL: too few examples to fit anything meaningful")
        return 1

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    y_arr = np.array(y)
    # Stratify only where every class has enough members to survive splitting.
    counts = {c: int((y_arr == c).sum()) for c in set(y)}
    strat = y_arr if min(counts.values()) >= 3 else None

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y_arr, test_size=0.4, random_state=42, stratify=strat
    )
    strat2 = y_tmp if min(
        (int((y_tmp == c).sum()) for c in set(y_tmp)), default=0
    ) >= 2 else None
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=strat2
    )
    print(f"  train={len(y_tr)} calib={len(y_cal)} test={len(y_te)}")

    # `multi_class` was removed in sklearn 1.7; multinomial is now the default
    # for a multiclass target, which is what we want here.
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X_tr, y_tr)

    classes = list(clf.classes_)
    bundle = ModelBundle(
        classes=classes,
        coef=np.asarray(clf.coef_, dtype=np.float64),
        intercept=np.asarray(clf.intercept_, dtype=np.float64),
    )

    # --- isotonic calibration, fitted on the HELD-OUT calibration split ----
    probs_cal = clf.predict_proba(X_cal)
    pred_cal = probs_cal.argmax(axis=1)
    conf_cal = probs_cal.max(axis=1)
    correct_cal = (np.array(classes)[pred_cal] == y_cal).astype(float)

    calib_x: list[list[float]] = []
    calib_y: list[list[float]] = []
    for ci in range(len(classes)):
        mask = pred_cal == ci
        if mask.sum() < 8:
            calib_x.append([])
            calib_y.append([])
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(conf_cal[mask], correct_cal[mask])
        xs = np.linspace(conf_cal[mask].min(), conf_cal[mask].max(), 12)
        calib_x.append([float(v) for v in xs])
        calib_y.append([float(v) for v in iso.predict(xs)])
    bundle.calib_x = calib_x
    bundle.calib_y = calib_y

    # --- evaluate on TEST -------------------------------------------------
    probs_te = clf.predict_proba(X_te)
    pred_te = probs_te.argmax(axis=1)
    raw_conf = probs_te.max(axis=1)
    correct = (np.array(classes)[pred_te] == y_te).astype(float)

    cal_conf = np.array(
        [bundle._calibrate(int(pred_te[i]), float(raw_conf[i]))
         for i in range(len(pred_te))]
    )

    acc = float(correct.mean())
    ece_raw = expected_calibration_error(raw_conf, correct)
    ece_cal = expected_calibration_error(cal_conf, correct)

    print(f"\ntest accuracy: {acc:.4f}")
    print(f"ECE uncalibrated: {ece_raw:.4f}")
    print(f"ECE calibrated:   {ece_cal:.4f}  (gate <= 0.05)")

    path = model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle.to_json(), indent=2), encoding="utf-8")
    reset_model_cache()
    print(f"wrote {path}")

    _write_report(args.out, acc, ece_raw, ece_cal, cal_conf, correct, counts, len(y))
    return 0


def _write_report(rel_out, acc, ece_raw, ece_cal, conf, correct, counts, n):
    root = Path(__file__).resolve().parents[2]
    dest = root / rel_out
    dest.parent.mkdir(parents=True, exist_ok=True)

    bins = reliability_bins(conf, correct)
    bin_rows = "\n".join(
        f"| {b['bin']} | {b['n']} | {b['mean_confidence']:.3f} | {b['accuracy']:.3f} |"
        for b in bins
    )
    class_rows = "\n".join(
        f"| {c} | {k} |" for c, k in sorted(counts.items(), key=lambda kv: -kv[1])
    )
    gate = "PASS" if ece_cal <= 0.05 else "**FAIL**"

    dest.write_text(
        f"""# C20 — change classifier

Fitted on **T1** (C31 mutation engine), labels derived from the mutation log.
{n} labelled examples. Machine: see `docs/system_profile.md`.

## Results (held-out test split)

| metric | value |
|---|---|
| accuracy | {acc:.4f} |
| ECE, uncalibrated | {ece_raw:.4f} |
| **ECE, isotonic-calibrated** | **{ece_cal:.4f}** |
| gate (`plan.md` §6.2: ECE <= 0.05) | {gate} |

### Reliability

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
{bin_rows}

### Label distribution

| category | examples |
|---|---|
{class_rows}

## Method

Three-way split: train / **calibration** / test. Isotonic calibration is fitted
on its own held-out split, never on the training data — calibrating on training
predictions produces an ECE that looks excellent and means nothing, because the
model is already near-perfect on data it has memorised.

Rules run **before** the model at inference (`app/classifier.py`). The model may
sharpen the confidence of a rule it agrees with; it never overrides the rule's
category. This is §4.5.4 Layer 7 applied at the classifier level, and it is what
keeps the component honest when the model is absent — which is the default
state, since `models/c20_classifier.json` is a build artefact rather than a
shipped file.

## Caveat

The label distribution above is the **mutator's** distribution, not the
distribution of edits real revisions contain. Accuracy here measures separability
of the C19 signal vector on synthetic categories; it is not evidence about real
contract revisions. T2 remains the missing piece (`plan.md` §6.1).
""",
        encoding="utf-8",
    )
    print(f"wrote {dest}")


if __name__ == "__main__":
    raise SystemExit(main())
