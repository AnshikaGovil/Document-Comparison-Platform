"""C19 — deterministic semantic signals.

`plan.md` §6.2 gate: **negation-flip detection recall == 1.00**. Not 0.99. A
missed "not" in an indemnity clause is the single worst failure this system can
produce, so the suite below is written as a recall test with no tolerance.
"""

from __future__ import annotations

import pytest

from app import config
from app.signals import (
    compute_signals,
    extract_numeric_values,
    modal_shift,
    negation_changed,
    numeric_deltas,
)

# --------------------------------------------------------------------------
# 1. Negation — recall must be exactly 1.00
# --------------------------------------------------------------------------

NEGATION_FLIPS = [
    ("Supplier shall indemnify the Buyer.", "Supplier shall not indemnify the Buyer."),
    ("The Contractor must deliver on time.", "The Contractor must never deliver late."),
    ("Payment is due within 30 days.", "No payment is due within 30 days."),
    ("Either party may terminate.", "Neither party may terminate."),
    ("Licensee is permitted to sublicense.", "Licensee is permitted to sublicense unless prohibited."),
    ("The warranty covers defects.", "The warranty excludes defects."),
    ("Vendor is liable for damages.", "Vendor is not liable for damages."),
    ("The Company will disclose the terms.", "The Company won't disclose the terms."),
    ("Buyer accepts the goods.", "Buyer accepts the goods without reservation."),
    ("Fees apply in all cases.", "In no event shall fees apply."),
]

NEGATION_PRESERVED = [
    # Rewordings that do NOT flip polarity. Flagging these would be a false
    # positive on ordinary editorial cleanup.
    ("Supplier shall indemnify Buyer.", "Supplier shall indemnify the Buyer promptly."),
    ("Supplier shall not be liable.", "Supplier shall not be liable for any damages."),
    ("Payment due in 30 days.", "Payment due in 45 days."),
    ("The parties agree to arbitrate.", "The parties agree to binding arbitration."),
]


@pytest.mark.parametrize("before,after", NEGATION_FLIPS)
def test_negation_flip_recall_is_total(before, after):
    assert negation_changed(before, after) is True, (
        "plan.md §6.2 requires negation-flip recall == 1.00; this pair was missed"
    )


@pytest.mark.parametrize("before,after", NEGATION_PRESERVED)
def test_negation_preserved_is_not_flagged(before, after):
    assert negation_changed(before, after) is False


def test_negation_flip_caps_semantic_similarity():
    """§4.4.4: the cap is a deterministic override of the encoder, not a hint.
    'shall indemnify' vs 'shall not indemnify' sits at cosine ~0.95."""
    sig = compute_signals(
        "Supplier shall indemnify the Buyer.",
        "Supplier shall not indemnify the Buyer.",
    )
    assert sig.negation_changed
    assert sig.semantic_cap() == config.NEGATION_FLIP_SEMANTIC_CAP


# --------------------------------------------------------------------------
# 2. Numerics
# --------------------------------------------------------------------------


def test_spelled_and_digit_forms_collapse_to_one_value():
    """`thirty (30) days` is one duration, not two (§4.1.6 number
    canonicalization)."""
    values = extract_numeric_values("within thirty (30) days of the Order Date")
    days = [v for v in values if v.unit == "day"]
    assert len(days) == 1
    assert days[0].value == 30.0


def test_duration_change_is_detected_with_magnitude():
    deltas = numeric_deltas(
        "deliver within thirty (30) days", "deliver within forty-five (45) days"
    )
    assert deltas
    d = next(d for d in deltas if d.unit == "day")
    assert d.before == 30.0 and d.after == 45.0
    assert d.pct_change == pytest.approx(50.0)


def test_monetary_change_percentage_drives_the_risk_floor():
    """§4.5.4 L7: 'monetary amount changed by > 10%' is a hard `high` floor, so
    the percentage must be computed rather than merely detected."""
    sig = compute_signals(
        "Liability is capped at $1,000,000.", "Liability is capped at $250,000."
    )
    assert sig.numeric_changed and sig.monetary_changed
    assert sig.max_abs_pct_change == pytest.approx(75.0)


def test_identical_text_produces_no_numeric_delta():
    assert numeric_deltas("30 days", "30 days") == []


def test_percentage_unit_is_tracked_separately_from_bare_numbers():
    deltas = numeric_deltas("a fee of 5%", "a fee of 8%")
    assert any(d.unit == "%" for d in deltas)


# --------------------------------------------------------------------------
# 3. Modal lattice
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "before,after,direction",
    [
        ("Supplier shall deliver.", "Supplier may deliver.", "weakened"),
        (
            "Supplier shall deliver.",
            "Supplier shall use commercially reasonable efforts to deliver.",
            "weakened",
        ),
        ("Supplier may deliver.", "Supplier must deliver.", "strengthened"),
        ("Supplier should deliver.", "Supplier shall deliver.", "strengthened"),
    ],
)
def test_modal_movement_direction(before, after, direction):
    changed, got = modal_shift(before, after)
    assert changed is True
    assert got == direction


def test_same_modal_is_not_a_shift():
    changed, direction = modal_shift("Supplier shall deliver.", "Supplier shall deliver goods.")
    assert changed is False and direction is None


# --------------------------------------------------------------------------
# 4. Entities + aggregate
# --------------------------------------------------------------------------


def test_entity_change_is_detected_and_method_is_reported():
    """The method is recorded so a reader is never misled about whether spaCy
    NER or the fallback heuristic produced the signal."""
    sig = compute_signals(
        "Governed by the laws of Delaware.", "Governed by the laws of New York."
    )
    assert sig.entity_changed
    assert sig.entity_method in {"spacy", "heuristic"}


def test_unchanged_text_produces_a_clean_signal_set():
    text = "Supplier shall deliver the Goods within thirty (30) days."
    sig = compute_signals(text, text)
    assert not sig.negation_changed
    assert not sig.numeric_changed
    assert not sig.obligation_modal_changed
    assert not sig.entity_changed
    assert sig.semantic_cap() is None


def test_the_surgical_edit_case_sets_three_signals_at_once():
    """§4.4.3's highest-priority quadrant: few words changed, meaning changed."""
    sig = compute_signals(
        "Supplier shall deliver the Goods within thirty (30) days.",
        "Supplier may deliver the Goods within ninety (90) days.",
    )
    assert sig.numeric_changed
    assert sig.obligation_modal_changed
    assert sig.obligation_direction == "weakened"
