"""C20 — change classifier (`design_document.md` §4.2.7, `plan.md` §6.4 C20).

Produces `classification.category` and a **calibrated** confidence for every
change. Two stages, in this order and not the other:

1. **Rules.** Deterministic, auditable, and always available. A negation flip in
   an obligation clause is `obligation_reversed` because a rule says so, not
   because a model inferred it.
2. **Calibrated model.** A multinomial logistic regression over the C19 signal
   vector, fitted on T1 (C31) and **isotonically calibrated** so the reported
   confidence means what it says.

The rules run first and the model only fills in what no rule claimed. That
ordering is deliberate and mirrors §4.5.4 Layer 7: a learned component may add
resolution, never override a deterministic finding. It also means the classifier
degrades to "rules only" with no model file present, which is the same
degradation story as every other ML component here.

**Why calibration is not optional.** `plan.md` §6.2 gates ECE <= 0.05, and
uncalibrated logistic outputs on a class-imbalanced set are systematically
overconfident. A confidence that is decorative is worse than no confidence: the
UI ranks by it and a reviewer trusts it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .changeset import Change, ChangeType
from .signals import SignalSet, compute_signals

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Category taxonomy
# --------------------------------------------------------------------------

CATEGORIES = [
    "obligation_reversed",      # negation polarity flipped
    "obligation_weakened",      # shall -> may / reasonable efforts
    "obligation_strengthened",
    "monetary_change",
    "duration_change",
    "party_or_jurisdiction_change",
    "scope_expanded",
    "scope_reduced",
    "editorial",                # wording changed, meaning did not
    "formatting",
    "structural",               # moved / reorganised
    "unclassified",
]


@dataclass
class Classification:
    category: str
    confidence: float
    method: str  # rules | model | rules+model

    def as_dict(self) -> dict:
        return {
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "method": self.method,
        }


# --------------------------------------------------------------------------
# Stage 1 — rules
# --------------------------------------------------------------------------


def classify_by_rules(change: Change, signals: SignalSet) -> Classification | None:
    """The deterministic pass. Returns None when no rule claims the change."""
    if change.type in (ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY):
        return Classification("formatting", 1.0, "rules")
    if change.type in (ChangeType.MOVE, ChangeType.MOVE_UNCERTAIN,
                       ChangeType.STRUCTURE_CHANGE):
        return Classification("structural", 1.0, "rules")

    # Negation dominates everything else: it inverts meaning outright.
    if signals.negation_changed:
        return Classification("obligation_reversed", 0.95, "rules")

    if signals.obligation_direction == "weakened":
        return Classification("obligation_weakened", 0.90, "rules")
    if signals.obligation_direction == "strengthened":
        return Classification("obligation_strengthened", 0.90, "rules")

    if signals.monetary_changed:
        return Classification("monetary_change", 0.92, "rules")

    if signals.numeric_changed and _has_duration_unit(signals):
        return Classification("duration_change", 0.88, "rules")

    if signals.entity_changed and not signals.numeric_changed:
        return Classification("party_or_jurisdiction_change", 0.75, "rules")

    if change.type == ChangeType.INSERT:
        return Classification("scope_expanded", 0.80, "rules")
    if change.type == ChangeType.DELETE:
        return Classification("scope_reduced", 0.80, "rules")

    return None


def _has_duration_unit(signals: SignalSet) -> bool:
    units = {(d.get("unit") or "").lower() for d in signals.numeric_deltas}
    return bool(units & {"day", "month", "year", "week", "hour", "business_day"})


# --------------------------------------------------------------------------
# Feature vector
# --------------------------------------------------------------------------

FEATURE_NAMES = [
    "negation_changed",
    "numeric_changed",
    "monetary_changed",
    "modal_changed",
    "modal_weakened",
    "modal_strengthened",
    "entity_changed",
    "has_duration_unit",
    "abs_pct_change_log",
    "surface_similarity",
    "len_ratio",
    "is_insert",
    "is_delete",
    "is_replace",
]


def featurize(change: Change, signals: SignalSet) -> np.ndarray:
    before, after = change.before.text or "", change.after.text or ""
    la, lb = len(before), len(after)
    len_ratio = min(la, lb) / max(la, lb) if max(la, lb) else 1.0

    pct = signals.max_abs_pct_change or 0.0
    return np.array(
        [
            float(signals.negation_changed),
            float(signals.numeric_changed),
            float(signals.monetary_changed),
            float(signals.obligation_modal_changed),
            float(signals.obligation_direction == "weakened"),
            float(signals.obligation_direction == "strengthened"),
            float(signals.entity_changed),
            float(_has_duration_unit(signals)),
            float(np.log1p(min(pct, 1000.0)) / np.log(1001.0)),
            float(change.signals.surface_similarity or 0.0),
            float(len_ratio),
            float(change.type == ChangeType.INSERT),
            float(change.type == ChangeType.DELETE),
            float(change.type == ChangeType.REPLACE),
        ],
        dtype=np.float64,
    )


# --------------------------------------------------------------------------
# Stage 2 — calibrated model
# --------------------------------------------------------------------------


@dataclass
class ModelBundle:
    classes: list[str]
    coef: np.ndarray
    intercept: np.ndarray
    #: Isotonic calibration as (x, y) knots per class, applied to the raw
    #: max-probability. Stored as plain arrays so the artefact needs no sklearn
    #: to *load* — only to fit.
    calib_x: list[list[float]] = field(default_factory=list)
    calib_y: list[list[float]] = field(default_factory=list)

    def predict(self, x: np.ndarray) -> tuple[str, float]:
        logits = self.coef @ x + self.intercept
        logits = logits - logits.max()
        exp = np.exp(logits)
        probs = exp / exp.sum()
        idx = int(np.argmax(probs))
        raw = float(probs[idx])
        return self.classes[idx], self._calibrate(idx, raw)

    def _calibrate(self, idx: int, raw: float) -> float:
        if idx >= len(self.calib_x) or not self.calib_x[idx]:
            return raw
        return float(np.interp(raw, self.calib_x[idx], self.calib_y[idx]))

    def to_json(self) -> dict:
        return {
            "classes": self.classes,
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "calib_x": self.calib_x,
            "calib_y": self.calib_y,
            "features": FEATURE_NAMES,
        }

    @staticmethod
    def from_json(data: dict) -> "ModelBundle":
        return ModelBundle(
            classes=list(data["classes"]),
            coef=np.asarray(data["coef"], dtype=np.float64),
            intercept=np.asarray(data["intercept"], dtype=np.float64),
            calib_x=[list(v) for v in data.get("calib_x", [])],
            calib_y=[list(v) for v in data.get("calib_y", [])],
        )


_model_cache: ModelBundle | None = None
_model_tried = False


def model_path() -> Path:
    return config.MODELS_DIR / "c20_classifier.json"


def load_model() -> ModelBundle | None:
    global _model_cache, _model_tried
    if _model_cache is not None or _model_tried:
        return _model_cache
    _model_tried = True
    path = model_path()
    if not path.exists():
        return None
    try:
        _model_cache = ModelBundle.from_json(json.loads(path.read_text("utf-8")))
    except Exception as exc:  # noqa: BLE001
        log.warning("C20 model failed to load: %s", exc)
        _model_cache = None
    return _model_cache


def reset_model_cache() -> None:
    global _model_cache, _model_tried
    _model_cache = None
    _model_tried = False


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


def classify(change: Change, signals: SignalSet | None = None) -> Classification:
    """Rules first, model only where no rule fires."""
    signals = signals or compute_signals(change.before.text, change.after.text)

    ruled = classify_by_rules(change, signals)
    model = load_model()
    if model is None:
        return ruled or Classification("editorial", 0.50, "rules")

    category, confidence = model.predict(featurize(change, signals))
    if ruled is not None:
        # The model may sharpen the confidence of a rule it agrees with, but it
        # never replaces the rule's category (§4.5.4 L7 in miniature).
        if category == ruled.category:
            return Classification(
                ruled.category, max(ruled.confidence, confidence), "rules+model"
            )
        return ruled
    return Classification(category, confidence, "model")


def classify_changeset(changes: list[Change]) -> None:
    """Populate `change.classification` in place."""
    for change in changes:
        sig = compute_signals(change.before.text, change.after.text)
        result = classify(change, sig)
        change.classification = result.as_dict()


# --------------------------------------------------------------------------
# Calibration measurement (plan.md §6.2: ECE <= 0.05)
# --------------------------------------------------------------------------


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> float:
    """Standard binned ECE.

    Reported alongside a reliability diagram in `benchmarks/c20_classifier.md`.
    A single number hides *which direction* a model is miscalibrated in, which
    is why the bin table is published too.
    """
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidences.size == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = confidences.size
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i else (confidences <= hi)
        if not mask.any():
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def reliability_bins(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> list[dict]:
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i else (confidences <= hi)
        if not mask.any():
            continue
        out.append(
            {
                "bin": f"({lo:.1f}, {hi:.1f}]",
                "n": int(mask.sum()),
                "mean_confidence": float(confidences[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            }
        )
    return out
