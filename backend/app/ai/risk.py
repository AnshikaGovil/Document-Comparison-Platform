"""C27 — the deterministic risk floor (`design_document.md` §4.5.4 Layer 7).

    final_risk = max(rule_risk_floor, model_risk)

**The model can raise risk. It cannot lower it below the floor.** That single
property is what bounds the worst case: even a badly-behaved model cannot mark a
liability-cap change as low risk. `plan.md` R1 leans on this explicitly — an open
4B model is meaningfully weaker at open-ended judgement than the frontier model
the design assumed, and the floor is the reason that is survivable rather than
disqualifying.

`plan.md` OQ-7 sets the initial taxonomy domain to **commercial contracts**,
matching the corpus's strongest tier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..changeset import Change, ChangeType
from ..signals import SignalSet

# --------------------------------------------------------------------------
# Clause typing — cheap, lexical, and deliberately high-recall
# --------------------------------------------------------------------------
#
# A clause classifier that misses an indemnity clause defeats the floor, so the
# patterns below err towards over-matching. The cost of a false positive is a
# change reviewed at `high` that did not need to be; the cost of a false negative
# is a liability change presented as routine.

CLAUSE_PATTERNS: dict[str, tuple[str, ...]] = {
    "indemnification": (r"\bindemnif", r"\bhold harmless\b", r"\bdefend\b.{0,40}\bclaims?\b"),
    "limitation_of_liability": (
        r"\blimitation of liability\b", r"\bliabilit\w+\b.{0,40}\b(cap|capped|limited|exceed)\b",
        r"\bin no event\b.{0,60}\bliabl", r"\bconsequential damages\b",
        r"\baggregate liability\b",
    ),
    "termination": (r"\bterminat", r"\bexpiration\b", r"\bcancel(lation)?\b"),
    "governing_law": (
        r"\bgoverning law\b", r"\bgoverned by the laws\b", r"\bjurisdiction\b",
        r"\bvenue\b", r"\bchoice of law\b",
    ),
    "confidentiality": (r"\bconfidential", r"\bnon-?disclosure\b", r"\btrade secret"),
    "payment": (r"\bpayment\b", r"\binvoic", r"\bfees?\b", r"\bcompensation\b", r"\bprice\b"),
    "warranty": (r"\bwarrant", r"\bas is\b", r"\bmerchantab", r"\bfitness for\b"),
    "intellectual_property": (
        r"\bintellectual property\b", r"\bcopyright\b", r"\bpatent\b",
        r"\btrademark\b", r"\blicen[cs]e\b",
    ),
    "data_protection": (
        r"\bpersonal data\b", r"\bgdpr\b", r"\bdata protection\b", r"\bprivacy\b",
        r"\bprocessor\b", r"\bdata subject\b",
    ),
    "insurance": (r"\binsurance\b", r"\bcoverage\b", r"\bpolicy limits\b"),
    "notice": (r"\bnotice\b", r"\bnotify\b", r"\bwritten notice\b"),
    "assignment": (r"\bassign(ment)?\b", r"\bnovation\b", r"\bchange of control\b"),
    "force_majeure": (r"\bforce majeure\b", r"\bacts? of god\b"),
    "dispute_resolution": (r"\barbitrat", r"\bmediat", r"\bdispute resolution\b"),
    "delivery": (r"\bdeliver", r"\bshipment\b", r"\blead time\b"),
    "audit": (r"\baudit\b", r"\binspect", r"\brecords?\b.{0,30}\bexamine\b"),
}

#: Clause types where *any* change is `high` (§4.5.4 L7).
ALWAYS_HIGH_CLAUSES = frozenset(
    {"indemnification", "limitation_of_liability", "termination", "governing_law"}
)

#: Clause types where a change is at least `medium`.
ALWAYS_MEDIUM_CLAUSES = frozenset(
    {"confidentiality", "data_protection", "intellectual_property", "insurance",
     "assignment", "dispute_resolution", "warranty"}
)

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}
RISK_NAME = {0: "low", 1: "medium", 2: "high"}


def classify_clause(text: str, section_path: list[str] | None = None) -> list[str]:
    """Clause types present in the text (and its section heading path)."""
    haystack = " ".join([*(section_path or []), text]).lower()
    return [
        name
        for name, patterns in CLAUSE_PATTERNS.items()
        if any(re.search(p, haystack) for p in patterns)
    ]


@dataclass
class FloorDecision:
    level: str
    reasons: list[str]

    @property
    def rank(self) -> int:
        return RISK_ORDER[self.level]


def _raise(current: int, level: str, reason: str, reasons: list[str]) -> int:
    rank = RISK_ORDER[level]
    if rank >= current:
        reasons.append(reason)
        return max(current, rank)
    return current


def risk_floor(
    change: Change,
    signals: SignalSet | None = None,
    *,
    monetary_threshold_pct: float = 10.0,
) -> FloorDecision:
    """The non-negotiable minimum risk for one change.

    Every rule here is a `design_document.md` §4.5.4 L7 row or a direct
    consequence of one. Each fires with a stated reason, because a floor the user
    cannot see the justification for is indistinguishable from a magic number.
    """
    reasons: list[str] = []
    level = RISK_ORDER["low"]

    # format_only is floor `low` AND the model is not invoked at all (§4.5.4 L7).
    if change.type in (ChangeType.FORMAT_ONLY, ChangeType.CODE_FORMAT_ONLY,
                       ChangeType.METADATA_CHANGE):
        return FloorDecision("low", ["formatting or metadata change only"])

    if _whitespace_only(change):
        return FloorDecision("low", ["only whitespace differs; the words are identical"])

    text = " ".join(filter(None, [change.before.text, change.after.text]))
    clauses = classify_clause(text, change.section_path)

    for clause in clauses:
        if clause in ALWAYS_HIGH_CLAUSES:
            level = _raise(
                level, "high",
                f"{clause.replace('_', ' ')} clause touched — any change is high risk",
                reasons,
            )
        elif clause in ALWAYS_MEDIUM_CLAUSES:
            level = _raise(
                level, "medium",
                f"{clause.replace('_', ' ')} clause touched",
                reasons,
            )

    if signals is not None:
        # Negation flip in an obligation clause -> high.
        if signals.negation_changed:
            # `negation_changed` compares the two sides, so a clause that was
            # only ever added or only ever removed satisfies it trivially: an
            # empty side contains no negation. The risk is right — a prohibition
            # appearing or disappearing is high either way — but "polarity
            # flipped" is the wrong account of it, and the model repeats the
            # floor's reasoning to the reviewer verbatim. Measured on
            # `nj_terms_2019-10 -> 2021-12`: chg_0017 inserts an Ownership
            # Disclosure requirement and chg_0004 deletes a terms-precedence
            # clause, and both were explained to the reader as a polarity flip
            # within an obligation clause. Nothing flipped in either.
            introduced = not change.before.text.strip()
            withdrawn = not change.after.text.strip()
            if introduced or withdrawn:
                verb = "introduced" if introduced else "withdrawn"
                level = _raise(
                    level, "high",
                    f"a clause carrying a prohibition or exception was {verb}",
                    reasons,
                )
            elif clauses or signals.obligation_modal_changed:
                level = _raise(
                    level, "high",
                    "negation polarity flipped within an obligation clause",
                    reasons,
                )
            else:
                level = _raise(level, "medium", "negation polarity flipped", reasons)

        # Monetary amount changed by more than the threshold -> high.
        if signals.monetary_changed and signals.max_abs_pct_change is not None:
            if signals.max_abs_pct_change > monetary_threshold_pct:
                level = _raise(
                    level, "high",
                    f"monetary amount changed by "
                    f"{signals.max_abs_pct_change:.1f}% (> {monetary_threshold_pct:.0f}%)",
                    reasons,
                )
            else:
                level = _raise(level, "medium", "monetary amount changed", reasons)
        elif signals.monetary_changed:
            level = _raise(level, "medium", "monetary amount changed", reasons)

        # Obligation weakened -> at least medium.
        if signals.obligation_direction == "weakened":
            level = _raise(
                level, "medium",
                "obligation modal weakened (e.g. shall -> commercially reasonable efforts)",
                reasons,
            )

        # Notice period reduced -> medium (§4.5.4 L7 table).
        if _notice_period_reduced(signals, clauses):
            level = _raise(level, "medium", "notice period reduced", reasons)

        # Governing law / jurisdiction entity change -> high.
        if "governing_law" in clauses and signals.entity_changed:
            level = _raise(
                level, "high", "governing law or jurisdiction changed", reasons
            )

    # Wholesale removal of a clause is never routine.
    if change.type == ChangeType.DELETE and clauses:
        level = _raise(
            level, "medium",
            f"clause deleted ({', '.join(clauses)})",
            reasons,
        )

    if not reasons:
        reasons.append("no deterministic floor rule matched")
    return FloorDecision(RISK_NAME[level], reasons)


#: Whitespace is content in these: Python indentation is semantic, and a diff
#: that collapsed it would call a re-indented block unchanged.
_WHITESPACE_IS_SEMANTIC = frozenset({ChangeType.CODE_SEMANTIC})

_WS_RUN = re.compile(r"\s+")


def _whitespace_only(change: Change) -> bool:
    """Whether the two sides carry the same words and differ only in spacing.

    This exists because of what the clause rules do with such a change. "Any
    change to a termination clause is high risk" is the right rule, but it fires
    on *touched*, and PDF space inference is heuristic (`execution_steps.md`
    §9.5): a line wrap makes the extractor read `in the` on one side and `inthe`
    on the other. Measured on `contracts/nj_terms_2019-10 → 2021-12`, five such
    artifacts were floored **high** — `in the`/`inthe`, `a`/`A`,
    `the Director`/`theDirector` — and because `_apply_budget` spends the model's
    time floor-first, they took 5 of the 60 slots while `chg_0286`, a genuinely
    new subcontractor-integration clause also floored high, was deferred
    unanalysed. The model was being asked to explain a missing space instead of a
    new obligation.

    The change itself is untouched: it stays in the ChangeSet, stays in the
    Changes tab, and stays highlighted in the side-by-side view, where it is
    real — the extracted text genuinely differs. Only its claim on the model's
    attention changes, and the reason says so.
    """
    if change.type in _WHITESPACE_IS_SEMANTIC:
        return False
    # A pure insertion or deletion falls out of this comparison on its own: one
    # side squashes to "" and the other does not, so they differ.
    return (
        _WS_RUN.sub("", change.before.text) == _WS_RUN.sub("", change.after.text)
    )


def _notice_period_reduced(signals: SignalSet, clauses: list[str]) -> bool:
    if "notice" not in clauses and "termination" not in clauses:
        return False
    for d in signals.numeric_deltas:
        unit = (d.get("unit") or "").lower()
        before, after = d.get("before"), d.get("after")
        if unit in {"day", "month", "week", "year", "business_day"}:
            if before is not None and after is not None and after < before:
                return True
    return False


def apply_floor(model_risk: str, floor: FloorDecision) -> str:
    """`final_risk = max(rule_risk_floor, model_risk)`.

    Unknown model output is treated as `low` so that a malformed or missing
    model verdict can never *lower* the outcome — it simply leaves the floor
    standing.
    """
    model_rank = RISK_ORDER.get(str(model_risk).lower(), RISK_ORDER["low"])
    return RISK_NAME[max(model_rank, floor.rank)]
