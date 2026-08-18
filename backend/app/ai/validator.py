"""C25 — deterministic grounding validator (`design_document.md` §4.5.4 Layer 2).

Plain code, no model. Three checks, each a hard failure:

1. Every cited `change_id` exists in the ChangeSet.
2. Every `evidence_quote` appears **verbatim** in the referenced change's
   before/after text, after the same normalization.
3. **Every number appearing in `impact_analysis` or `risk_rationale` appears in
   the cited evidence spans.**

Check 3 is the highest-yield single rule in the whole hallucination stack.
Fabricated specifics in this domain are overwhelmingly numeric — invented dollar
amounts, invented dates, invented notice periods — and a regex-level check
catches them. `plan.md` §6.2 sets its target at >= 99.5%.

A validator that only *reports* failures is decoration. Callers use
`ValidationReport.ok` to drive regeneration (L6) and, on a second failure, to
ship the entry with `confidence = 0.0` and `verification_status = "failed"`
while **still displaying the deterministic change record**.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from ..changeset import AIEntry, Change

# Numbers we do not require grounding for: section references and ordinals that
# appear in the section path, plus years, which are routinely contextual.
_NUM_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _normalize_for_match(text: str) -> str:
    """Same normalization the diff engine applied, so a quote that was verbatim
    in the source is still verbatim here.

    Without this the validator would reject correct quotes purely because the
    model echoed a curly quote as a straight one.
    """
    text = unicodedata.normalize("NFKC", text)
    for a, b in (
        ("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'),
        ("–", "-"), ("—", "-"), (" ", " "), ("­", ""),
        ("ﬁ", "fi"), ("ﬂ", "fl"),
    ):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip().casefold()


#: How a model marks a quote it cut short. Writing one of these is the model
#: being *honest* about eliding, and it must not be read as fabrication.
_ELISION = ("...", "…", ". . .")


def _quote_is_grounded(needle: str, haystack: str) -> bool:
    """Whether an evidence quote really came from the cited text.

    Three ways to match, in order of strictness. Every relaxation below was
    added because the strict check rejected a quote that was **genuinely
    grounded**, and a grounding badge that fires on correct quotes is worse than
    no badge — it teaches a reviewer to ignore it.

    1. Verbatim after the shared normalisation. The common case.

    2. Verbatim after dropping a trailing ellipsis. `prompts.QUOTE_MAX_CHARS`
       caps a quote at 160 characters, so a model quoting a long clause runs into
       the cap and closes with `...` to say so. Measured on
       `contracts/nj_terms_2019-10 → 2021-12`: three of five entries failed this
       way, and all three matched **exactly** once the three dots were removed —
       156 of 156, 156 of 156, and 149 of 149 characters. The model was right and
       the check was wrong.

    3. Verbatim ignoring whitespace entirely. PDF space inference is heuristic
       and known imperfect (`execution_steps.md` §9.5): the same corpus pair
       extracts the citation `N.J.S.A. 52:13D-13g` as `52: 13D-13g`, with a
       space the document does not contain. The model wrote the citation
       correctly and was flagged for inventing it. Provenance cannot be held to a
       standard the extractor does not meet, and the same characters in the same
       order is the property that actually matters here.
    """
    if needle in haystack:
        return True

    trimmed = needle
    for mark in _ELISION:
        if trimmed.endswith(mark):
            trimmed = trimmed[: -len(mark)].rstrip()
            break
    if trimmed and trimmed != needle and trimmed in haystack:
        return True

    squashed_needle = re.sub(r"\s+", "", trimmed or needle)
    if not squashed_needle:
        return False
    return squashed_needle in re.sub(r"\s+", "", haystack)


#: Below this, a shared prefix is coincidence rather than provenance — plenty of
#: unrelated contract sentences agree for thirty characters.
_REPAIR_MIN_PREFIX = 40

#: A quote whose grounded prefix is only half of it was not cut short by a length
#: cap; it diverged, and divergence is what this validator exists to catch.
_REPAIR_MIN_RATIO = 0.75


def repair_quote(quote: str, source: str) -> str | None:
    """Trim a quote to its longest verbatim prefix, or `None` if it is not the
    kind of near-miss worth trimming.

    This exists because the failures it fixes were **caused by our own schema**.
    `prompts.QUOTE_MAX_CHARS` is enforced by the constrained sampler, so as a
    quote approaches the cap the grammar rejects every English continuation that
    would overrun it — and accepts a short CJK token that fits. Measured on
    `contracts/nj_terms_2019-10 -> 2021-12`, all three failing entries carried a
    quote of *exactly* 160 characters whose tail was the correct continuation
    written in Chinese:

        source: "... in his/her official capacity in any manner ..."
        model:  "... in his/her" + 官方容量在        ("official capacity in")

        source: "... lease any land or building from any business entity ..."
        model:  "... from" + 任何商                  ("any business")

    The model was quoting correctly and ran out of grammar budget mid-phrase.
    Failing the entry for that punishes it for our constraint.

    Trimming is safe in a way that accepting the tail would not be: a prefix of a
    verbatim quote is still verbatim, so what the reviewer is shown remains
    exactly what the document says. Nothing unverified is displayed and nothing
    is invented — the claim simply gets smaller. A genuinely fabricated quote has
    no long grounded prefix and is rejected as before.
    """
    haystack = _normalize_for_match(source)
    if not haystack or len(quote) < _REPAIR_MIN_PREFIX:
        return None

    # Longest raw prefix whose normalised form is grounded.
    lo, hi = 0, len(quote)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _quote_is_grounded(_normalize_for_match(quote[:mid]), haystack):
            lo = mid
        else:
            hi = mid - 1

    if lo >= len(quote):
        return None  # already grounded; nothing to repair
    if lo < _REPAIR_MIN_PREFIX or lo < _REPAIR_MIN_RATIO * len(quote):
        return None

    # Do not leave half a word behind — the cap cuts mid-token by construction.
    trimmed = quote[:lo].rstrip()
    if lo < len(quote) and not quote[lo].isspace():
        head, sep, _tail = trimmed.rpartition(" ")
        if sep and len(head) >= _REPAIR_MIN_PREFIX:
            trimmed = head
    trimmed = trimmed.rstrip(" ,;:-")
    if len(trimmed) < _REPAIR_MIN_PREFIX:
        return None
    return trimmed


def _numbers_in(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in _NUM_TOKEN.finditer(text)}


def _numeric_key(token: str) -> str | None:
    """Canonical form of a numeric token, or None if it is not a number.

    Grounding must compare *values*, not spellings. Comparing the matched text
    made a document reference ground-truth-correct and still fail: the evidence
    reads `CCC 1 005` and `GTC-3 06`, the model wrote `5` and `6`, and `'005' !=
    '5'` flagged both as fabricated. Two of the four entries in a real report
    came back `verification_status: failed` with confidence 0.0 for numbers that
    were sitting in the quoted evidence — which is worse than not checking,
    because it teaches a reviewer to ignore the badge.

    `_is_derivable` already worked in floats, so this also makes the two halves
    of the check agree.
    """
    try:
        return format(Decimal(token).normalize(), "f")
    except (InvalidOperation, ValueError):
        return None


def _numeric_keys(tokens: set[str]) -> set[str]:
    return {k for k in (_numeric_key(t) for t in tokens) if k is not None}


@dataclass
class ValidationReport:
    ok: bool = True
    failures: list[str] = field(default_factory=list)
    checked_quotes: int = 0
    checked_numbers: int = 0
    ungrounded_numbers: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.ok = False
        self.failures.append(reason)

    def feedback(self) -> str:
        """Specific failure text appended to the regeneration prompt (L6).

        Regenerating with "that was wrong" teaches nothing; regenerating with
        "the quote 'X' does not appear in chg_0042" is actionable.
        """
        return "\n".join(f"- {f}" for f in self.failures)


def validate_entry(
    entry: AIEntry,
    changes_by_id: dict[str, Change],
) -> ValidationReport:
    report = ValidationReport()

    # --- 1. cited change ids exist -----------------------------------------
    if not entry.evidence_change_ids:
        report.fail("evidence_change_ids is empty; every entry must cite at least one change")
    for cid in entry.evidence_change_ids:
        if cid not in changes_by_id:
            report.fail(f"cited change_id {cid!r} does not exist in the ChangeSet")

    # An abstained entry makes no claims, so quote and number grounding do not
    # apply — but it must still cite the change it declined to assess.
    if entry.abstained:
        return report

    # --- 2. quotes are verbatim --------------------------------------------
    if not entry.evidence_quotes:
        report.fail("evidence_quotes is empty; every non-abstained entry must quote its evidence")

    grounded_text_parts: list[str] = []
    for q in entry.evidence_quotes:
        report.checked_quotes += 1
        change = changes_by_id.get(q.change_id)
        if change is None:
            report.fail(f"evidence_quote cites unknown change_id {q.change_id!r}")
            continue
        source = change.before.text if q.side == "before" else change.after.text
        haystack = _normalize_for_match(source)
        needle = _normalize_for_match(q.quote)
        if not needle:
            report.fail(f"empty evidence_quote on {q.change_id}")
            continue
        if not _quote_is_grounded(needle, haystack):
            report.fail(
                f"evidence_quote is not verbatim in {q.change_id}.{q.side}: {q.quote!r}"
            )
            continue
        grounded_text_parts.append(source)

    # --- 3. numbers in prose appear in the cited evidence -------------------
    # The evidence pool is the cited changes' full text, not only the quoted
    # spans: a model may legitimately reference a figure it did not quote, so
    # long as that figure is in the evidence it cited.
    evidence_pool = " ".join(
        [
            *(changes_by_id[cid].before.text for cid in entry.evidence_change_ids
              if cid in changes_by_id),
            *(changes_by_id[cid].after.text for cid in entry.evidence_change_ids
              if cid in changes_by_id),
            *grounded_text_parts,
        ]
    )
    evidence_numbers = _numbers_in(evidence_pool)
    evidence_keys = _numeric_keys(evidence_numbers)

    prose = f"{entry.impact_analysis}\n{entry.risk_rationale}\n{entry.change_description}"
    for num in sorted(_numbers_in(prose)):
        report.checked_numbers += 1
        key = _numeric_key(num)
        if key is not None and key in evidence_keys:
            continue
        # Arithmetic the model derived from two grounded figures is legitimate,
        # not fabrication; only flag a number with no basis in the evidence.
        if _is_derivable(num, evidence_numbers):
            continue
        report.ungrounded_numbers.append(num)
        report.fail(
            f"number {num!r} appears in the analysis but not in the cited evidence"
        )

    return report


def _is_derivable(num: str, evidence: set[str]) -> bool:
    """Allow a figure the model could have computed from two cited numbers.

    Evidence has 30 and 45; "a 50% increase" and "15 days longer" are both
    honest arithmetic, and a real Qwen3-4B generation produced exactly the
    latter. Rejecting derived values would push the model towards vaguer, less
    useful analysis for no safety gain — the thing the rule exists to catch is
    an *unrelated* figure such as an invented $250,000 penalty.

    Deliberately limited to two-operand difference, sum, ratio and percentage.
    A wider search would start matching arbitrary numbers by coincidence and
    quietly hollow out the check.
    """
    try:
        value = float(num)
    except ValueError:  # pragma: no cover
        return False
    if value < 0 or value > 1e9:
        return False

    vals: list[float] = []
    for e in evidence:
        try:
            vals.append(float(e))
        except ValueError:
            continue

    tol = 0.51
    for a in vals:
        for b in vals:
            if a == b:
                continue
            if abs(abs(b - a) - value) < tol:          # difference
                return True
            if abs((a + b) - value) < tol:             # sum
                return True
            if a:
                if abs(abs((b - a) / a) * 100.0 - value) < tol:   # % change
                    return True
                if abs(abs(b / a) * 100.0 - value) < tol:         # % of
                    return True
    return False


def validate_all(
    entries: list[AIEntry],
    changes_by_id: dict[str, Change],
) -> tuple[list[ValidationReport], dict[str, float]]:
    """Returns per-entry reports plus the aggregate rates `plan.md` §6.2 gates on."""
    reports = [validate_entry(e, changes_by_id) for e in entries]

    total_quotes = sum(r.checked_quotes for r in reports)
    bad_quotes = sum(
        1 for r in reports for f in r.failures if "not verbatim" in f
    )
    total_numbers = sum(r.checked_numbers for r in reports)
    bad_numbers = sum(len(r.ungrounded_numbers) for r in reports)
    total_citations = sum(len(e.evidence_change_ids) for e in entries)
    bad_citations = sum(
        1 for r in reports for f in r.failures if "does not exist" in f
    )

    metrics = {
        "citation_validity_rate": _rate(total_citations - bad_citations, total_citations),
        "quote_verbatim_rate": _rate(total_quotes - bad_quotes, total_quotes),
        "number_grounding_rate": _rate(total_numbers - bad_numbers, total_numbers),
        "entries_passing": _rate(sum(1 for r in reports if r.ok), len(reports)),
    }
    return reports, metrics


def _rate(good: int, total: int) -> float:
    return 1.0 if total == 0 else good / total
