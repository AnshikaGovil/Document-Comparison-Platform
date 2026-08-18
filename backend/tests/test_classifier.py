"""C20 — change classifier.

The structural property under test is the ordering: **rules first, model
second, model never overrides a rule's category.** That is §4.5.4 Layer 7
applied at the classifier level, and it is what makes the component safe when
the model is absent, stale, or wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.changeset import Change, ChangeType, Side
from app.classifier import (
    FEATURE_NAMES,
    ModelBundle,
    classify,
    classify_by_rules,
    classify_changeset,
    expected_calibration_error,
    featurize,
    reliability_bins,
)
from app.signals import compute_signals


def _change(before: str, after: str, ctype=ChangeType.REPLACE) -> Change:
    return Change(
        change_id="chg_0001",
        type=ctype,
        before=Side(text=before),
        after=Side(text=after),
    )


def _classified(before: str, after: str, ctype=ChangeType.REPLACE):
    c = _change(before, after, ctype)
    return classify(c, compute_signals(before, after))


# --------------------------------------------------------------------------
# Stage 1 — rules
# --------------------------------------------------------------------------


def test_negation_flip_is_obligation_reversed():
    r = _classified(
        "Supplier shall indemnify the Buyer.",
        "Supplier shall not indemnify the Buyer.",
    )
    assert r.category == "obligation_reversed"
    assert r.method in {"rules", "rules+model"}


def test_modal_weakening_is_classified_as_such():
    r = _classified(
        "Supplier shall deliver the Goods.",
        "Supplier shall use commercially reasonable efforts to deliver the Goods.",
    )
    assert r.category == "obligation_weakened"


def test_modal_strengthening_is_distinguished_from_weakening():
    r = _classified("Supplier may deliver.", "Supplier must deliver.")
    assert r.category == "obligation_strengthened"


def test_monetary_change_is_its_own_category():
    r = _classified("The cap is $1,000,000.", "The cap is $250,000.")
    assert r.category == "monetary_change"


def test_duration_change_is_distinguished_from_a_bare_number():
    r = _classified(
        "Deliver within thirty (30) days.", "Deliver within forty-five (45) days."
    )
    assert r.category == "duration_change"


def test_format_only_is_formatting_with_full_confidence():
    r = _classified("Same text.", "Same text.", ChangeType.FORMAT_ONLY)
    assert r.category == "formatting"
    assert r.confidence == 1.0


def test_move_is_structural():
    r = _classified("A clause.", "A clause.", ChangeType.MOVE)
    assert r.category == "structural"


def test_insert_and_delete_map_to_scope():
    assert _classified("", "A brand new clause.", ChangeType.INSERT).category == (
        "scope_expanded"
    )
    assert _classified("An old clause.", "", ChangeType.DELETE).category == (
        "scope_reduced"
    )


def test_negation_outranks_every_other_signal():
    """A change that flips negation AND alters a number is reversed first.
    Reporting it as a duration change would bury the part that matters."""
    r = _classified(
        "Supplier shall deliver within 30 days.",
        "Supplier shall not deliver within 45 days.",
    )
    assert r.category == "obligation_reversed"


def test_purely_editorial_change_claims_no_rule():
    c = _change(
        "The Parties acknowledge the foregoing.",
        "The Parties hereby acknowledge the foregoing.",
    )
    assert classify_by_rules(c, compute_signals(c.before.text, c.after.text)) is None


# --------------------------------------------------------------------------
# Stage 2 — the model must not override a rule
# --------------------------------------------------------------------------


def _adversarial_model() -> ModelBundle:
    """A model that always predicts `editorial` with high confidence.

    If the ordering is wrong, this silently downgrades a negation flip to an
    editorial tweak — the exact failure the layering exists to prevent.
    """
    n_classes, n_features = 2, len(FEATURE_NAMES)
    coef = np.zeros((n_classes, n_features))
    intercept = np.array([8.0, -8.0])
    return ModelBundle(classes=["editorial", "formatting"],
                       coef=coef, intercept=intercept)


def test_model_cannot_override_a_rule_category(monkeypatch):
    monkeypatch.setattr("app.classifier.load_model", _adversarial_model)
    r = _classified(
        "Supplier shall indemnify the Buyer.",
        "Supplier shall not indemnify the Buyer.",
    )
    assert r.category == "obligation_reversed", (
        "the model overrode a deterministic rule"
    )


def test_model_fills_in_where_no_rule_fires(monkeypatch):
    monkeypatch.setattr("app.classifier.load_model", _adversarial_model)
    r = _classified(
        "The Parties acknowledge the foregoing.",
        "The Parties hereby acknowledge the foregoing.",
    )
    assert r.category == "editorial"
    assert r.method == "model"


def test_absent_model_degrades_to_rules(monkeypatch):
    monkeypatch.setattr("app.classifier.load_model", lambda: None)
    r = _classified("The cap is $1,000,000.", "The cap is $250,000.")
    assert r.category == "monetary_change"
    assert r.method == "rules"


# --------------------------------------------------------------------------
# Features and calibration
# --------------------------------------------------------------------------


def test_feature_vector_matches_the_declared_names():
    c = _change("Deliver in 30 days.", "Deliver in 45 days.")
    v = featurize(c, compute_signals(c.before.text, c.after.text))
    assert v.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(v).all()


def test_ece_is_zero_for_a_perfectly_calibrated_predictor():
    conf = np.array([0.5] * 100)
    correct = np.array([1.0] * 50 + [0.0] * 50)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.0, abs=1e-9)


def test_ece_detects_overconfidence():
    conf = np.array([0.95] * 100)
    correct = np.array([1.0] * 50 + [0.0] * 50)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.45, abs=1e-6)


def test_reliability_bins_cover_the_predictions():
    conf = np.linspace(0.05, 0.99, 50)
    correct = (conf > 0.5).astype(float)
    bins = reliability_bins(conf, correct)
    assert sum(b["n"] for b in bins) == 50


def test_classify_changeset_populates_every_change():
    changes = [
        _change("Supplier shall deliver.", "Supplier may deliver."),
        _change("The cap is $100.", "The cap is $900."),
    ]
    classify_changeset(changes)
    for c in changes:
        assert c.classification.get("category")
        assert 0.0 <= c.classification["confidence"] <= 1.0
        assert c.classification["method"] in {"rules", "model", "rules+model"}
