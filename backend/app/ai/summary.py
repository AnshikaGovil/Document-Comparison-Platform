"""C24b — the document-level synthesis that turns a change list into a report.

What this fixes
---------------

Per-change analysis answers "what does *this* change mean". Stack forty of those
in document order and the reviewer is back where they started: §2.3 of the design
document says the real job is **triage**, and a list of forty analysed changes is
still a list of forty things to read.

A reviewer opening a revised contract wants three answers before anything else:

1. What is the single most important thing that happened here?
2. Which handful of changes actually need me?
3. Can I sign this, or does it go to counsel?

None of those are per-change questions, so no per-change prompt can answer them.
This module asks them once, over the whole set.

Why this is safe to generate
----------------------------

The summariser sees **only the entries the per-change pass already produced**,
never the documents — the same containment as §4.5.4 Layer 0, one level up. It
therefore cannot introduce a change that is not in the record, because it has no
access to anything that is not already in the record.

It also cannot lower risk. `overall_risk` is clamped to the maximum
`final_risk` across the entries it summarises, computed in code after the model
returns, for the same reason `apply_floor` exists: a summary that reads
"low risk overall" over a high-risk indemnity change is worse than no summary.

The themes are deterministic
----------------------------

Grouping is **not** asked of the model. `risk.classify_clause` already labels
every change with its clause types, and counting them is exact where a model
would approximate. The model is given the counts and asked only to write the
narrative — which is the division of labour the whole design rests on: compute
what can be computed, generate only what must be written.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..changeset import AISummary, Change, ChangeSet
from .llm import AnalysisProvider, LLMUnavailable
from .risk import RISK_ORDER, classify_clause

log = logging.getLogger(__name__)

#: Entries handed to the summariser. The highest-risk ones, because those are
#: what a summary is *for*; beyond this the prompt stops fitting alongside the
#: system prefix and the model starts truncating rather than prioritising.
MAX_SUMMARY_ENTRIES = 24

#: Longest per-entry line in the summariser prompt. The summariser reasons over
#: descriptions, not over source text, so full clause bodies buy nothing and
#: cost context.
SUMMARY_LINE_CHARS = 240

SUMMARY_SYSTEM = """\
You are writing the executive summary of a document comparison report for a \
reviewer who has not read the changes yet.

You receive ANALYSED CHANGES — each already has a risk level and a description \
produced by an earlier pass. You never see the source documents.

HARD CONSTRAINTS:
1. Use ONLY the analysed changes given to you. Never mention a change that is \
not listed.
2. Every key finding MUST cite the change_ids it is drawn from.
3. Do not invent numbers. Any figure you write must appear in the text you were \
given.
4. Do not restate every change. A summary that lists everything is not a summary.
5. Never state how MANY changes there are, how many were analysed, or any \
percentage of them. The counts below are context for your judgement, not \
material for your prose. Write "the liability cap was removed", never "3 of 60 \
changes were high risk". Figures that come from the documents — a payment term, \
a cap, a notice period — are exactly what you SHOULD name.

WHAT TO WRITE:
- headline: ONE sentence a reviewer could read alone and know whether this \
revision needs their attention. Name the specific thing, not the category. \
"Payment terms move from net-30 to net-60 and the liability cap is removed" is \
a headline; "Several important changes were found" is not.
- key_findings: the 2 to 5 items that actually decide whether this is safe to \
accept. Order them most important first. Each states what changed and why it \
matters, in one or two sentences. If only one thing matters, write one finding.
- themes: for each theme you were given counts for, one short sentence on the \
NET effect across those changes — not a list of them.
- overall_recommendation: what the reviewer should do next, and who should do \
it. Be concrete: "Route the indemnity change to counsel before signature" beats \
"Review carefully".
- reviewer_effort: your honest estimate of how much of this a human must read: \
"skim", "targeted_review", or "full_review".

STYLE: plain, direct, specific. No hedging, no filler, no restating the brief. \
A reviewer should be able to act on this in thirty seconds.
"""

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "headline",
        "key_findings",
        "themes",
        "overall_recommendation",
        "overall_risk",
        "reviewer_effort",
    ],
    "properties": {
        "headline": {"type": "string", "minLength": 20, "maxLength": 320},
        "key_findings": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["finding", "change_ids", "risk"],
                "properties": {
                    "finding": {"type": "string", "minLength": 20, "maxLength": 400},
                    "change_ids": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    },
                    "risk": {"type": "string", "enum": ["low", "medium", "high"]},
                },
            },
        },
        "themes": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["theme", "net_effect"],
                "properties": {
                    "theme": {"type": "string", "maxLength": 60},
                    "net_effect": {"type": "string", "minLength": 10, "maxLength": 300},
                },
            },
        },
        "overall_recommendation": {"type": "string", "minLength": 20, "maxLength": 400},
        "overall_risk": {"type": "string", "enum": ["low", "medium", "high"]},
        "reviewer_effort": {
            "type": "string",
            "enum": ["skim", "targeted_review", "full_review"],
        },
    },
}


def theme_counts(changes: list[Change]) -> dict[str, int]:
    """Clause types present across the analysed changes, with counts.

    Deterministic on purpose — this is the same classifier the risk floor uses,
    so the summary's grouping and the floor's reasoning cannot disagree.
    """
    counts: dict[str, int] = {}
    for c in changes:
        text = " ".join(filter(None, [c.before.text, c.after.text]))
        for clause in classify_clause(text, c.section_path):
            counts[clause] = counts.get(clause, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _render_entries(changes: list[Change]) -> str:
    lines: list[str] = []
    for c in changes:
        ai = c.ai
        if ai is None:
            continue
        head = f"[{c.change_id}] risk={ai.final_risk} type={c.type.value}"
        if c.section_path:
            head += f" section={' > '.join(c.section_path)[:80]}"
        lines.append(head)
        body = ai.change_description or ai.risk_rationale or ""
        if body:
            lines.append(f"    {body[:SUMMARY_LINE_CHARS]}")
        if ai.impact_analysis:
            lines.append(f"    impact: {ai.impact_analysis[:SUMMARY_LINE_CHARS]}")
    return "\n".join(lines)


def _select(cs: ChangeSet) -> list[Change]:
    """Highest-risk analysed changes first, document order within a level."""
    analysed = [c for c in cs.changes if c.ai is not None and not c.ai.abstained]
    order = {c.change_id: i for i, c in enumerate(cs.changes)}
    return sorted(
        analysed,
        key=lambda c: (-RISK_ORDER.get(c.ai.final_risk, 0), order[c.change_id]),
    )[:MAX_SUMMARY_ENTRIES]


def build_summary(
    cs: ChangeSet,
    provider: AnalysisProvider | None,
    *,
    playbook: str | None = None,
) -> AISummary | None:
    """The executive summary, or `None` if it cannot be produced.

    `None` rather than a raised exception, and never a partial object: a report
    without a summary is a complete report, and the caller treats it that way.
    """
    if provider is None or not provider.available():
        return None

    selected = _select(cs)
    if not selected:
        return None

    analysed = [c for c in cs.changes if c.ai is not None]
    themes = theme_counts(analysed)
    risk_counts: dict[str, int] = {}
    for c in analysed:
        risk_counts[c.ai.final_risk] = risk_counts.get(c.ai.final_risk, 0) + 1

    # The counts stay in the prompt — they are what lets the model judge whether
    # this is a skim or a full review, and the themes have to be counted
    # somewhere or the model recounts them badly. They are labelled as context so
    # they do not come back out in the prose: the rendered report states no
    # counts (see `ReportView.tsx`), and a headline reading "18 of 270 changes
    # analysed" would put them straight back on the page.
    parts = [
        f"DOCUMENTS: {cs.doc_a.filename} compared to {cs.doc_b.filename}",
        f"SIMILARITY: {cs.similarity.overall:.3f} ({cs.similarity.interpretation})",
        "SCALE (context only — never state these figures): "
        f"{len(cs.changes)} changes, {len(analysed)} with an assessment",
        "RISK DISTRIBUTION (context only — never state these figures): "
        + (", ".join(f"{k} {v}" for k, v in sorted(risk_counts.items())) or "none"),
    ]
    if themes:
        parts.append(
            "CLAUSE THEMES (deterministic counts — use these to weigh what "
            "matters, do not recount them and do not print them): "
            + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in themes.items())
        )
    if len(selected) < len(analysed):
        parts.append(
            "NOTE (context only — never state these figures): showing the "
            f"{len(selected)} highest-risk of {len(analysed)} analysed changes."
        )
    parts.append("\nANALYSED CHANGES\n" + _render_entries(selected))
    parts.append(
        "\nWrite the executive summary. Cite change_ids in every key finding."
    )

    system = SUMMARY_SYSTEM if not playbook else f"{SUMMARY_SYSTEM}\n{playbook}"
    try:
        gen = provider.generate_json(
            system, "\n".join(parts), SUMMARY_SCHEMA, max_tokens=1024
        )
        data = gen.parsed()
    except (LLMUnavailable, json.JSONDecodeError, KeyError, ValueError) as exc:
        log.info("summary generation failed: %s", exc)
        return None

    # The model may raise the overall risk above what the entries show; it may
    # not lower it. Same rule as `apply_floor`, applied to the whole document.
    entry_max = max(
        (RISK_ORDER.get(c.ai.final_risk, 0) for c in analysed), default=0
    )
    model_risk = RISK_ORDER.get(str(data.get("overall_risk", "low")).lower(), 0)
    overall = {0: "low", 1: "medium", 2: "high"}[max(entry_max, model_risk)]

    known = {c.change_id for c in cs.changes}
    findings = []
    for f in data.get("key_findings", []):
        cited = [i for i in f.get("change_ids", []) if i in known]
        if not cited:
            # A finding whose citations are all fabricated is unverifiable, and
            # the evidence chain is the whole reason this layer is trusted.
            continue
        findings.append(
            {
                "finding": f.get("finding", ""),
                "change_ids": cited,
                "risk": str(f.get("risk", "low")).lower(),
            }
        )
    if not findings:
        return None

    return AISummary(
        headline=data.get("headline", ""),
        key_findings=findings,
        themes=[
            {"theme": t.get("theme", ""), "net_effect": t.get("net_effect", "")}
            for t in data.get("themes", [])
            if t.get("net_effect")
        ],
        overall_recommendation=data.get("overall_recommendation", ""),
        overall_risk=overall,
        reviewer_effort=str(data.get("reviewer_effort", "full_review")),
        theme_counts=themes,
        analysed_count=len(analysed),
        total_changes=len(cs.changes),
    )


__all__ = ["AISummary", "build_summary", "theme_counts", "SUMMARY_SCHEMA"]
