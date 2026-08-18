"""C25 (grounding validator) + C27 (risk floor) + the containment guarantees.

These test the parts of `design_document.md` §4.5.4 that are **plain code**.
That is deliberate: the layers that must hold even when the model misbehaves are
exactly the layers that can be tested without one.

`plan.md` §6.2 gates exercised here:
  C25  number-grounding catch rate >= 99.5%
  C27  high -> low misclassification < 1%   (structurally impossible: see
       `test_model_cannot_lower_risk_below_the_floor`)
"""

from __future__ import annotations

import pytest

from app.ai.risk import apply_floor, classify_clause, risk_floor
from app.ai.validator import validate_all, validate_entry
from app.changeset import (
    AIEntry,
    Change,
    ChangeType,
    EvidenceQuote,
    Side,
)
from app.signals import compute_signals


def _change(
    cid: str,
    before: str,
    after: str,
    ctype: ChangeType = ChangeType.REPLACE,
    section: list[str] | None = None,
) -> Change:
    return Change(
        change_id=cid,
        type=ctype,
        before=Side(text=before, block_ids=["b_00001"]),
        after=Side(text=after, block_ids=["b_00002"]),
        section_path=section or [],
    )


# ==========================================================================
# C27 — deterministic risk floor
# ==========================================================================


def test_indemnification_clause_touched_at_all_is_high():
    c = _change(
        "chg_0001",
        "Supplier shall indemnify and hold harmless the Buyer.",
        "Supplier shall indemnify the Buyer.",
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "high"
    assert any("indemnification" in r for r in decision.reasons)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Total liability shall not exceed the fees paid.", "limitation_of_liability"),
        ("This Agreement is governed by the laws of Delaware.", "governing_law"),
        ("Either party may terminate for convenience.", "termination"),
        ("Supplier shall indemnify Buyer.", "indemnification"),
    ],
)
def test_clause_typing_recognises_the_always_high_families(text, expected):
    assert expected in classify_clause(text)


def test_monetary_change_over_ten_percent_is_high():
    c = _change(
        "chg_0002",
        "The fee is $100,000 per annum.",
        "The fee is $150,000 per annum.",
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "high"
    assert any("50.0%" in r for r in decision.reasons)


def test_small_monetary_change_is_medium_not_high():
    c = _change("chg_0003", "The fee is $100,000.", "The fee is $105,000.")
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "medium"


def test_format_only_is_floor_low_and_never_reaches_the_model():
    c = _change("chg_0004", "Same text.", "Same text.", ChangeType.FORMAT_ONLY)
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "low"
    assert c.is_material() is False


def test_obligation_weakening_is_at_least_medium():
    c = _change(
        "chg_0005",
        "Supplier shall deliver the Goods.",
        "Supplier shall use commercially reasonable efforts to deliver the Goods.",
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level in {"medium", "high"}


def test_notice_period_reduction_is_medium():
    c = _change(
        "chg_0006",
        "Either party shall give ninety (90) days written notice.",
        "Either party shall give thirty (30) days written notice.",
        section=["12. Notices"],
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level in {"medium", "high"}


def test_a_line_wrap_artifact_in_a_high_risk_clause_does_not_reach_the_floor():
    """The extractor's missing space is not a change to the termination clause.

    Real case from `contracts/nj_terms_2019-10 -> 2021-12`: PDF space inference
    read `the Director` on one side and `theDirector` on the other. The clause
    rule fires on *touched*, so it floored the artifact `high` and it took a slot
    from `chg_0286`, a genuinely new clause. The change stays in the ChangeSet
    and stays highlighted — only its claim on the model's time is corrected.
    """
    body = (
        "Upon termination for cause, theDirector may terminate this contract "
        "in whole or in part."
    )
    c = _change("chg_0008", body.replace("theDirector", "the Director"), body)
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "low"
    assert any("whitespace" in r for r in decision.reasons)


def test_indentation_is_content_in_code_so_the_whitespace_rule_stays_out():
    c = Change(
        change_id="chg_0009",
        type=ChangeType.CODE_SEMANTIC,
        before=Side(text="if user.is_admin:\n    grant()"),
        after=Side(text="if user.is_admin:\ngrant()"),
    )
    assert risk_floor(c, compute_signals(c.before.text, c.after.text)).reasons != [
        "only whitespace differs; the words are identical"
    ]


def test_an_inserted_prohibition_is_high_but_is_not_called_a_polarity_flip():
    """Same level, honest reason.

    An empty side contains no negation, so `negation_changed` is satisfied by any
    one-sided change. The floor is still high — a prohibition appearing is not
    routine — but the *reason* travels into the prompt and the model repeats it
    to the reviewer, so it has to describe what actually happened.
    """
    c = _change(
        "chg_0011",
        "",
        "No vendor shall pay any fee to a State officer or employee.",
        ctype=ChangeType.INSERT,
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "high"
    assert not any("flipped" in r for r in decision.reasons)
    assert any("introduced" in r for r in decision.reasons)


def test_a_real_polarity_flip_is_still_described_as_one():
    c = _change(
        "chg_0012",
        "The contractor shall indemnify the State against all claims.",
        "The contractor shall not indemnify the State against any claims.",
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "high"
    assert any("flipped" in r for r in decision.reasons)


def test_an_insertion_is_never_read_as_whitespace_only():
    c = _change("chg_0010", "", "Supplier shall indemnify the Buyer against all claims.")
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "high"


def test_benign_editorial_change_has_no_floor():
    c = _change(
        "chg_0007",
        "The Parties acknowledge the foregoing.",
        "The Parties hereby acknowledge the foregoing.",
    )
    decision = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert decision.level == "low"


# --- the property the whole layer exists for ------------------------------


def test_model_cannot_lower_risk_below_the_floor():
    """§4.5.4 L7: `final_risk = max(rule_risk_floor, model_risk)`.

    `plan.md` §6.2 targets high->low misclassification at < 1%. With this rule it
    is not a rate at all — it is structurally impossible, which is what makes an
    open 4B model acceptable in the C24 slot (plan.md R1).
    """
    c = _change(
        "chg_0008",
        "Supplier's aggregate liability shall not exceed $1,000,000.",
        "Supplier's aggregate liability shall not exceed $10,000.",
    )
    floor = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert floor.level == "high"

    for model_says in ("low", "medium", "high", "", "banana", None):
        assert apply_floor(model_says, floor) == "high"


def test_model_may_raise_risk_above_the_floor():
    c = _change("chg_0009", "Delivery in 30 days.", "Delivery in 31 days.")
    floor = risk_floor(c, compute_signals(c.before.text, c.after.text))
    assert floor.level == "low"
    assert apply_floor("high", floor) == "high"


# ==========================================================================
# C25 — grounding validator
# ==========================================================================


@pytest.fixture
def changes_by_id():
    c = _change(
        "chg_0042",
        "Supplier shall deliver the Goods within thirty (30) days of the Order Date.",
        "Supplier shall use commercially reasonable efforts to deliver the Goods "
        "within forty-five (45) days of the Order Date.",
    )
    return {c.change_id: c}


def _entry(**over) -> AIEntry:
    base = dict(
        change_description="The delivery window was extended.",
        impact_analysis="The delivery window moves from 30 days to 45 days.",
        risk_level="medium",
        risk_rationale="A 45 day window delays downstream commitments.",
        recommendation="Confirm with Operations.",
        recommendation_type="review",
        evidence_change_ids=["chg_0042"],
        evidence_quotes=[
            EvidenceQuote(
                change_id="chg_0042",
                side="after",
                quote="within forty-five (45) days of the Order Date",
            )
        ],
        confidence=0.8,
    )
    base.update(over)
    return AIEntry(**base)


def test_a_well_grounded_entry_passes(changes_by_id):
    report = validate_entry(_entry(), changes_by_id)
    assert report.ok, report.failures


def test_nonexistent_change_id_fails(changes_by_id):
    report = validate_entry(_entry(evidence_change_ids=["chg_9999"]), changes_by_id)
    assert not report.ok
    assert any("does not exist" in f for f in report.failures)


def test_paraphrased_quote_fails_verbatim_check(changes_by_id):
    report = validate_entry(
        _entry(
            evidence_quotes=[
                EvidenceQuote(
                    change_id="chg_0042",
                    side="after",
                    quote="within 45 days of the order date",  # paraphrased
                )
            ]
        ),
        changes_by_id,
    )
    assert not report.ok
    assert any("not verbatim" in f for f in report.failures)


def test_fabricated_number_is_caught(changes_by_id):
    """The highest-yield rule in the stack (§4.5.4 L2). Fabricated specifics in
    this domain are overwhelmingly numeric — invented amounts, dates, notice
    periods."""
    report = validate_entry(
        _entry(
            impact_analysis=(
                "The delivery window moves from 30 days to 45 days, exposing the "
                "Buyer to a $250,000 penalty under the master agreement."
            )
        ),
        changes_by_id,
    )
    assert not report.ok
    assert "250000" in report.ungrounded_numbers
    assert any("not in the cited evidence" in f for f in report.failures)


def test_derived_percentage_is_allowed(changes_by_id):
    """30 -> 45 is a 50% increase. Rejecting arithmetic the model could do from
    two cited figures would push it towards vaguer analysis for no safety gain."""
    report = validate_entry(
        _entry(impact_analysis="The window increases from 30 to 45 days, a 50% extension."),
        changes_by_id,
    )
    assert report.ok, report.failures


def test_missing_evidence_is_a_failure(changes_by_id):
    report = validate_entry(_entry(evidence_quotes=[], evidence_change_ids=[]), changes_by_id)
    assert not report.ok
    assert len(report.failures) >= 2


def test_abstention_is_valid_and_skips_quote_checks(changes_by_id):
    """§4.5.4 L5: a model with no permitted way to say 'I don't know' will
    invent an answer. Abstaining must therefore be a *passing* state."""
    report = validate_entry(
        _entry(
            abstained=True,
            evidence_quotes=[],
            impact_analysis="",
            risk_rationale="",
        ),
        changes_by_id,
    )
    assert report.ok, report.failures


def test_aggregate_metrics_match_the_plan_gate_names(changes_by_id):
    entries = [_entry(), _entry(evidence_change_ids=["chg_9999"])]
    _, metrics = validate_all(entries, changes_by_id)
    assert set(metrics) == {
        "citation_validity_rate",
        "quote_verbatim_rate",
        "number_grounding_rate",
        "entries_passing",
    }
    assert metrics["citation_validity_rate"] < 1.0
    assert metrics["entries_passing"] == 0.5


# ==========================================================================
# Layer 0 — architectural containment
# ==========================================================================


def test_ai_package_never_imports_a_parser():
    """Layer 0 is the strongest control and is enforced by module boundaries,
    not prompt text. If this fails, the model can see a document."""
    import pkgutil
    import re
    from pathlib import Path

    import app.ai as ai_pkg

    forbidden = re.compile(r"^\s*(from|import)\s+.*\b(parsers|pypdfium2|pdfplumber|lxml)\b")
    for mod in pkgutil.iter_modules(ai_pkg.__path__):
        src = (Path(ai_pkg.__path__[0]) / f"{mod.name}.py").read_text(encoding="utf-8")
        for line in src.splitlines():
            assert not forbidden.match(line), (
                f"app/ai/{mod.name}.py imports a parser — this breaks §4.5.4 "
                f"Layer 0 containment: {line.strip()!r}"
            )


# ==========================================================================
# C24 — generation budget and the grammar's entry count
# ==========================================================================


def test_schema_pins_the_entry_count_to_the_batch():
    """`minItems: 1` lets a constrained model satisfy the grammar by analysing
    the first change and stopping. Measured: on a four-change batch
    Qwen3-1.7B returned one entry and 221 tokens, and the other three degraded
    to floor-only with nothing in the report to say why. Pinning both bounds
    makes under-generation unrepresentable at decode time.
    """
    from app.ai import prompts

    schema = prompts.schema_for_batch(6)
    entries = schema["properties"]["entries"]
    assert entries["minItems"] == 6
    assert entries["maxItems"] == 6
    # The shared constant must not be mutated by building a per-batch schema.
    assert prompts.CHANGE_ANALYSIS_SCHEMA["properties"]["entries"]["minItems"] == 1
    assert "maxItems" not in prompts.CHANGE_ANALYSIS_SCHEMA["properties"]["entries"]


def test_schema_for_batch_is_independent_between_calls():
    from app.ai import prompts

    a = prompts.schema_for_batch(2)
    b = prompts.schema_for_batch(9)
    assert a["properties"]["entries"]["maxItems"] == 2
    assert b["properties"]["entries"]["maxItems"] == 9


def _floors(changes, level="low"):
    from app.ai.risk import FloorDecision

    return {c.change_id: FloorDecision(level=level, reasons=[]) for c in changes}


def test_budget_keeps_the_highest_risk_changes():
    """Generation is linear in changes at ~16 tok/s, so the budget decides what
    a reviewer actually gets analysed. It must be spent on risk, not position."""
    from app.ai.report import _apply_budget
    from app.ai.risk import FloorDecision

    changes = [_change(f"chg_{i:04d}", f"before {i}", f"after {i}") for i in range(10)]
    floors = {c.change_id: FloorDecision(level="low", reasons=[]) for c in changes}
    floors["chg_0007"] = FloorDecision(level="high", reasons=["indemnity"])
    floors["chg_0009"] = FloorDecision(level="medium", reasons=["monetary"])

    enriched, deferred = _apply_budget(changes, floors, 3)
    ids = {c.change_id for c in enriched}
    assert "chg_0007" in ids, "the high-floor change must be analysed"
    assert "chg_0009" in ids, "the medium-floor change must be analysed"
    assert len(enriched) == 3 and len(deferred) == 7


def test_budget_preserves_document_order_within_the_selection():
    """Batching groups neighbouring changes by section; reordering the selection
    would scatter them and make the prompts incoherent."""
    from app.ai.report import _apply_budget

    changes = [_change(f"chg_{i:04d}", f"before {i}", f"after {i}") for i in range(8)]
    enriched, _ = _apply_budget(changes, _floors(changes), 4)
    assert [c.change_id for c in enriched] == sorted(c.change_id for c in enriched)


def test_budget_is_a_no_op_below_the_cap():
    from app.ai.report import _apply_budget

    changes = [_change(f"chg_{i:04d}", "a", "b") for i in range(5)]
    enriched, deferred = _apply_budget(changes, _floors(changes), 120)
    assert enriched == changes and deferred == []


def test_budget_of_zero_disables_the_cap():
    from app.ai.report import _apply_budget

    changes = [_change(f"chg_{i:04d}", "a", "b") for i in range(50)]
    enriched, deferred = _apply_budget(changes, _floors(changes), 0)
    assert len(enriched) == 50 and deferred == []


def test_deferred_changes_are_partitioned_not_dropped():
    """Every material change must appear in exactly one side of the split, or
    the report silently loses changes."""
    from app.ai.report import _apply_budget

    changes = [_change(f"chg_{i:04d}", "a", "b") for i in range(20)]
    enriched, deferred = _apply_budget(changes, _floors(changes), 7)
    assert len(enriched) + len(deferred) == 20
    assert {c.change_id for c in enriched} | {c.change_id for c in deferred} == {
        c.change_id for c in changes
    }
    assert not ({c.change_id for c in enriched} & {c.change_id for c in deferred})


# ==========================================================================
# C24 — generation cost: batching and prompt size
# ==========================================================================


def test_short_sections_are_packed_into_one_generation():
    """A generation costs the same fixed overhead whether it carries one entry
    or six, so one batch per section is one generation per section: a 12-change
    budget spread over 12 sections is 12 calls where 2 would do.

    Latent on today's corpus — every change there has an empty `section_path`,
    so they all share one group — which is why the fixture constructs the
    fragmentation explicitly rather than reading it off a document.
    """
    from app.ai.report import _batch_by_section

    changes = [
        _change(f"chg_{i:04d}", "a", "b", section=[f"{i}. CLAUSE"]) for i in range(12)
    ]
    batches = _batch_by_section(changes, 6)

    assert [len(b) for b in batches] == [6, 6]
    # Packed in document order, so a batch still holds neighbouring changes.
    assert [c.change_id for c in batches[0]] == [f"chg_{i:04d}" for i in range(6)]
    # And nothing is lost or duplicated by the packing.
    assert sum(len(b) for b in batches) == 12


def test_packing_never_exceeds_the_batch_size():
    """The cap is what keeps one oversized section from blowing the context
    budget; packing must respect it or it trades one failure for another."""
    from app.ai.report import _batch_by_section

    changes = [
        _change(f"chg_{i:04d}", "a", "b", section=[f"S{i % 5}"]) for i in range(37)
    ]
    batches = _batch_by_section(changes, 6)
    assert all(1 <= len(b) <= 6 for b in batches)
    assert sum(len(b) for b in batches) == 37


def test_a_long_clause_is_truncated_for_the_prompt_only(monkeypatch):
    """The model reads a bounded span; everything else keeps the full text.

    A section-length rewrite otherwise makes the model *read* thousands of
    tokens before it writes anything, and can push a batch past the context
    window. Grounding is unaffected because the validator still matches quotes
    against the change's full text — a prefix of a substring is a substring.
    """
    from app import config
    from app.ai.report import _for_prompt, _serialize
    from app.ai.risk import FloorDecision

    monkeypatch.setattr(config, "LLM_MAX_SIDE_CHARS", 60)
    long_text = "The Supplier shall indemnify the Buyer " * 20
    change = _change("chg_0001", long_text, long_text + " in full.")

    payload = _serialize(change, FloorDecision(level="low", reasons=[]))
    assert len(payload["before_text"]) <= 62
    assert payload["before_text"].endswith("…")
    # The truncated span is a genuine prefix, so a quote taken from it still
    # validates against the untouched change record.
    head = payload["before_text"].rstrip(" …")
    assert change.before.text.startswith(head)
    assert change.before.text == long_text  # the record itself is untouched

    monkeypatch.setattr(config, "LLM_MAX_SIDE_CHARS", 0)
    assert _for_prompt(long_text) == long_text  # 0 disables the cut


# ==========================================================================
# C25 — number grounding compares values, not spellings
# ==========================================================================


@pytest.mark.parametrize(
    "evidence,prose",
    [
        # Both observed on real ca_gtc generations, both flagged as fabricated.
        ("the document CCC 1 005 and CCC 3 07", "changed from 1 to 3 and 5 to 7"),
        (r"S :\ADMIN\HOMEPAGE\GTC-3 06.doc to GTC-3 07 .doc", "version 6 to 7"),
        ("a retention period of 007 days", "the 7 day period"),
        ("an amount of 1.50 dollars", "the 1.5 figure"),
        ("a penalty of $1,000", "a penalty of 1000"),
    ],
)
def test_leading_zeros_and_formatting_do_not_read_as_fabrication(evidence, prose):
    """`'005' != '5'` as strings. Comparing spellings made two of four entries
    in a real report come back `failed` with confidence 0.0 for numbers sitting
    in their own quoted evidence — worse than not checking, because it teaches
    a reviewer to ignore the badge."""
    from app.ai.validator import _numbers_in, _numeric_key, _numeric_keys

    keys = _numeric_keys(_numbers_in(evidence))
    ungrounded = [n for n in _numbers_in(prose) if _numeric_key(n) not in keys]
    assert ungrounded == [], f"falsely flagged {ungrounded}"


def test_a_genuinely_invented_number_is_still_caught():
    """The relaxation must not hollow out the check."""
    from app.ai.validator import _numbers_in, _numeric_key, _numeric_keys

    keys = _numeric_keys(_numbers_in("retention of three (3) years"))
    ungrounded = [
        n for n in _numbers_in("an invented $250,000 penalty") if _numeric_key(n) not in keys
    ]
    assert ungrounded == ["250000"]


def test_numeric_key_rejects_non_numbers():
    from app.ai.validator import _numeric_key

    assert _numeric_key("abc") is None
    assert _numeric_key("") is None
    assert _numeric_key("5") == _numeric_key("005") == _numeric_key("5.00")


def test_grounding_failure_survives_end_to_end_validation():
    """The same case through `validate_entry`, not just the helper."""
    change = _change(
        "chg_0001",
        "contained in the document CCC 1 005 are hereby incorporated",
        "contained in the document CCC 3 07 are hereby incorporated",
    )
    changes_by_id = {"chg_0001": change}
    entry = AIEntry(
        change_id="chg_0001",
        change_description="Reference updated from 1 005 to 3 07.",
        impact_analysis="The reference moved from 1 to 3 and 5 to 7.",
        risk_rationale="A numeric re-reference.",
        recommendation="Verify the new document.",
        recommendation_type="review",
        risk_level="medium",
        evidence_change_ids=["chg_0001"],
        evidence_quotes=[EvidenceQuote(change_id="chg_0001", side="before", quote="CCC 1 005")],
        confidence=0.8,
    )
    report = validate_entry(entry, changes_by_id)
    assert not report.ungrounded_numbers, report.failures


# ==========================================================================
# C24 — the evidence-quote grammar
# ==========================================================================


def test_quote_grammar_forbids_an_empty_string():
    """`minItems: 1` forces a quote *object*, not a quote. A real generation
    returned two items both with `"quote": ""`, satisfying the grammar and
    failing Layer 2 validation."""
    from app.ai import prompts

    q = (
        prompts.CHANGE_ANALYSIS_SCHEMA["properties"]["entries"]["items"]
        ["properties"]["evidence_quotes"]["items"]["properties"]["quote"]
    )
    assert q["minLength"] == 1
    assert q["maxLength"] == prompts.QUOTE_MAX_CHARS


def test_quote_bounds_survive_the_per_batch_schema():
    from app.ai import prompts

    q = (
        prompts.schema_for_batch(4)["properties"]["entries"]["items"]
        ["properties"]["evidence_quotes"]["items"]["properties"]["quote"]
    )
    assert q["minLength"] == 1 and q["maxLength"] == prompts.QUOTE_MAX_CHARS


def test_quote_bounds_compile_into_the_grammar():
    """The cap is only worth having if it binds at decode time. If the grammar
    converter ever stops honouring maxLength this silently becomes advice."""
    import json as _json

    from llama_cpp.llama_grammar import json_schema_to_gbnf

    from app.ai import prompts

    capped = {"type": "object", "properties": {"q": prompts.CHANGE_ANALYSIS_SCHEMA
              ["properties"]["entries"]["items"]["properties"]["evidence_quotes"]
              ["items"]["properties"]["quote"]}, "required": ["q"]}
    plain = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    assert json_schema_to_gbnf(_json.dumps(capped)) != json_schema_to_gbnf(
        _json.dumps(plain)
    )


def test_a_grounded_entry_is_not_labelled_unverified():
    """`unverified` meant two different things and one of them was wrong.

    Entailment (Layer 4) needs an NLI model that is not configured on this
    machine, so `_run_entailment` returns immediately and every entry — including
    ones whose quotes and numbers all checked out — ended as `unverified`.
    A badge that reads the same for "checked and clean" and "not checked" is not
    a badge. `grounded` says which one it was; `verified` still requires
    entailment.
    """
    from app.ai.report import _assemble, GenerationLog

    c = _change(
        "chg_0001",
        "The Supplier shall indemnify the Buyer against all claims.",
        "The Supplier shall not indemnify the Buyer against any claims.",
    )
    floor = risk_floor(c, compute_signals(c.before.text, c.after.text))
    raw = [
        {
            "change_id": "chg_0001",
            "change_description": "The indemnity obligation is reversed.",
            "impact_analysis": "The Buyer carries the claims it was indemnified for.",
            "risk_level": "high",
            "risk_rationale": "An indemnity was turned into its opposite.",
            "recommendation": "Send to counsel.",
            "recommendation_type": "review",
            "evidence_change_ids": ["chg_0001"],
            "evidence_quotes": [
                {
                    "change_id": "chg_0001",
                    "side": "after",
                    "quote": "shall not indemnify the Buyer",
                }
            ],
            "confidence": 0.9,
        }
    ]
    _assemble([c], raw, {"chg_0001": floor}, {"chg_0001": c}, GenerationLog())
    assert c.ai is not None
    assert c.ai.validation_failures == []
    assert c.ai.verification_status == "grounded"


# ==========================================================================
# C25 — quote repair. The failures this fixes were caused by our own schema.
# ==========================================================================

_CLAUSE = (
    "No vendor shall influence, or attempt to influence or cause to be "
    "influenced, any State officer or employee or special State officer or "
    "employee in his/her official capacity in any manner which might tend to "
    "impair the objectivity or independence of judgment of said officer or "
    "employee."
)


def test_a_quote_cut_off_by_the_length_cap_is_trimmed_not_rejected():
    """The real case, verbatim from `contracts/nj_terms_2019-10 -> 2021-12`.

    `QUOTE_MAX_CHARS` is enforced by the constrained sampler, so a quote nearing
    the cap can only continue with a token short enough to fit — and a CJK token
    fits where an English word does not. The model wrote 157 correct characters
    and then the correct continuation in Chinese. Failing the entry for that
    punishes it for our constraint.
    """
    from app.ai.validator import repair_quote

    truncated = _CLAUSE[:155] + "官方容量在"  # "official capacity in"
    fixed = repair_quote(truncated, _CLAUSE)
    assert fixed is not None
    assert fixed in _CLAUSE, "a repaired quote must still be verbatim"
    assert "官方" not in fixed
    assert len(fixed) > 100


def test_repair_does_not_leave_half_a_word():
    """The cap cuts mid-token by construction, so the trim has to back up."""
    from app.ai.validator import repair_quote

    fixed = repair_quote(_CLAUSE[:118] + "XQZ", _CLAUSE)
    assert fixed is not None
    assert fixed in _CLAUSE
    assert not _CLAUSE[len(fixed) : len(fixed) + 1].isalnum() or _CLAUSE[
        len(fixed)
    ].isspace()


def test_a_fabricated_quote_is_not_repaired_into_a_grounded_one():
    """The guard that makes trimming safe: a fabrication has no long verbatim
    prefix, so there is nothing to trim back to."""
    from app.ai.validator import repair_quote

    assert repair_quote(
        "The vendor may pay any fee it wishes to any State officer at any time.",
        _CLAUSE,
    ) is None


def test_a_quote_that_diverges_early_is_left_to_fail():
    """Half a grounded quote is not a length-cap artifact; it is divergence,
    which is exactly what this validator exists to catch."""
    from app.ai.validator import repair_quote

    half_and_invention = _CLAUSE[:60] + " and the vendor shall be paid a bonus of $50,000 per annum forthwith."
    assert repair_quote(half_and_invention, _CLAUSE) is None


def test_a_short_coincidental_prefix_is_not_enough_to_repair():
    from app.ai.validator import repair_quote

    assert repair_quote("No vendor shall be liable for anything at all here.", _CLAUSE) is None


def test_an_already_grounded_quote_is_left_alone():
    from app.ai.validator import repair_quote

    assert repair_quote(_CLAUSE[:120], _CLAUSE) is None


def test_the_repair_runs_before_validation_so_the_badge_matches_the_quote():
    """Repairing after the verdict would leave a `failed` badge above a quote
    that is now verbatim — which is the same "badge fires on correct work"
    problem, moved one step later."""
    from app.ai.report import GenerationLog, _assemble

    c = _change("chg_0001", _CLAUSE, "", ctype=ChangeType.DELETE)
    floor = risk_floor(c, compute_signals(c.before.text, c.after.text))
    gl = GenerationLog()
    _assemble(
        [c],
        [
            {
                "change_id": "chg_0001",
                "change_description": "The prohibition on influencing State officers is deleted.",
                "impact_analysis": "Vendors may now attempt to influence State officers.",
                "risk_level": "high",
                "risk_rationale": "A core conflict-of-interest prohibition was withdrawn.",
                "recommendation": "Send to counsel.",
                "recommendation_type": "escalate",
                "evidence_change_ids": ["chg_0001"],
                "evidence_quotes": [
                    {
                        "change_id": "chg_0001",
                        "side": "before",
                        "quote": _CLAUSE[:155] + "官方容量在",
                    }
                ],
                "confidence": 0.9,
            }
        ],
        {"chg_0001": floor},
        {"chg_0001": c},
        gl,
    )
    assert c.ai is not None
    assert c.ai.verification_status == "grounded"
    assert c.ai.validation_failures == []
    assert c.ai.evidence_quotes[0].quote in _CLAUSE
    assert gl.quotes_repaired == 1
