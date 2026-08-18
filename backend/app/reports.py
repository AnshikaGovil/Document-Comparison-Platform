"""PDF export of the four review surfaces (Changes, Similarity, Metadata, AI).

Why this lives on the server rather than in the browser
-------------------------------------------------------

The four reports are rendered from the ChangeSet, which the backend already
holds; the frontend holds a paginated projection of it. Generating here means the
export sees the *whole* comparison rather than the rows currently loaded, the
output is byte-identical whatever browser asked for it, and — the deciding
reason — it is testable. `CLAUDE.md` records that `npm run typecheck` is the only
automated guard on the frontend, so layout logic put there would ship unverified.
`tests/test_reports_pdf.py` builds every section and reads the text back out with
`pypdfium2`, which is already a dependency because the parser uses it.

Fidelity to the on-screen view is deliberate and specific: the Changes export
marks inline edits with `diff.render.refine_region`, the same character-level
refinement the side-by-side viewer uses, so a reader comparing the PDF against
the screen sees the same words marked at the same granularity.

Dependency note
---------------

`reportlab` is BSD-3-Clause, which is inside the green-tier license policy at the
head of `requirements.txt`. It declares `chardet` (LGPL-2.1, *outside* that
policy) as a dependency, used only for guessing the encoding of `bytes` input.
Nothing here passes bytes, so `chardet` is deliberately not installed and
`requirements.txt` says so. If a future change starts handing reportlab raw
bytes, that decision has to be revisited rather than silently satisfied.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .changeset import ChangeSet

#: The four review surfaces, keyed the way the frontend's tabs are.
SECTIONS = ("changes", "similarity", "metadata", "ai")

#: Changes included in full before the export starts summarising. A 7,000-change
#: comparison (see `scanned/patriot_act_*` in `execution_steps.md` §9.15) would
#: otherwise produce a document nobody can open, and the cut is reported in the
#: PDF rather than left for the reader to notice.
MAX_CHANGES = 500

#: Longest before/after text rendered per change. Whole-section rewrites exist
#: and quoting one in full turns a change list into a copy of the document.
MAX_SIDE_CHARS = 1200

#: Wording per `changeset.AIEntry.analysis_state`, kept in step with the UI.
_ABSTENTION_TEXT = {
    "deferred": (
        "Not analysed — the analysis budget was reached. The risk shown is the "
        "deterministic floor, which is computed for every change."
    ),
    "unavailable": (
        "No model analysis available. The risk shown is the deterministic "
        "floor, which is computed for every change."
    ),
    "abstained": (
        "Abstained — the model declined to assess this change from the "
        "evidence available."
    ),
}

DELETE_COLOR = "#b91c1c"
INSERT_COLOR = "#047857"

_RISK_COLOR = {"high": "#b91c1c", "medium": "#b45309", "low": "#047857"}
_CLASS_COLOR = {
    "forensic": "#b91c1c",
    "significant": "#b45309",
    "notable": "#334155",
    "expected": "#64748b",
}
#: Metadata classes in the order `MetadataPanel` shows them — most alarming
#: first, "changes on any save" last.
_CLASS_ORDER = ("forensic", "significant", "notable", "expected")
_CLASS_LABEL = {
    "forensic": "Forensic",
    "significant": "Significant",
    "notable": "Notable",
    "expected": "Expected (changes on any save)",
}
_COMPONENT_LABEL = {
    "textual": "Textual (T)",
    "structural": "Structural (R)",
    "semantic": "Semantic (E)",
    "formatting": "Formatting (F)",
}


# --------------------------------------------------------------------------
# Text safety
# --------------------------------------------------------------------------

_WS = re.compile(r"[ \t ]+")


def _safe(text: Any, limit: int | None = None) -> str:
    """Escape for reportlab's mini-markup and drop what the base fonts cannot show.

    Two hazards, both of which produce a corrupt or unopenable file rather than
    a visible defect. Reportlab parses `Paragraph` text as XML, so a literal `<`
    in document content ends the run; and the base-14 fonts are WinAnsi, so a
    character outside cp1252 — a CJK glyph, or the `U+FFFD` this corpus's
    cross-producer PDFs contain — renders as a void. Both are handled here so no
    caller has to remember to.
    """
    s = "" if text is None else str(text)
    s = s.encode("cp1252", "replace").decode("cp1252")
    s = _WS.sub(" ", s).replace("\r", "")
    if limit is not None and len(s) > limit:
        s = s[:limit].rstrip() + " […]"
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def _filename(cs: ChangeSet, section: str) -> str:
    def stem(name: str | None) -> str:
        base = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name or "document")
        return re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:60] or "document"

    return f"{stem(cs.doc_a.filename)}_vs_{stem(cs.doc_b.filename)}_{section}.pdf"


# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        spaceAfter=0,
        alignment=TA_LEFT,
    )
    return {
        "title": ParagraphStyle(
            "T", parent=base["Title"], fontSize=16, leading=19, spaceAfter=2
        ),
        "subtitle": ParagraphStyle(
            "S", parent=body, fontSize=9.5, textColor=colors.HexColor("#475569")
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontSize=11,
            leading=14,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": body,
        "mono": ParagraphStyle(
            "M", parent=body, fontName="Courier", fontSize=7.5, leading=10
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=body,
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#64748b"),
        ),
        "note": ParagraphStyle(
            "Note", parent=body, fontSize=8, textColor=colors.HexColor("#b45309")
        ),
        # Needs its own leading: an inline `<font size="22">` does not grow the
        # style's leading, so the next paragraph rides up into the digits.
        "score": ParagraphStyle("Score", parent=body, fontSize=22, leading=27),
    }


_TABLE_STYLE = TableStyle(
    [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#334155")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#94a3b8")),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
)


# --------------------------------------------------------------------------
# Inline diff markup
# --------------------------------------------------------------------------


def _inline_markup(before: str, after: str) -> tuple[str, str]:
    """Character-level marked-up `(before, after)` for one change.

    Uses the viewer's own `refine_region`, so the export marks exactly what the
    screen marks: `GTC 306` -> `GTC 307` highlights the `6` and the `7`, not the
    whole token. Matching the viewer here is the point of the export — a PDF that
    disagreed with the screen about which words changed would be worse than no
    PDF.
    """
    from .diff.render import refine_region

    left_segs, right_segs = refine_region(before, after)

    def render(segs, color: str, strike: bool) -> str:
        out: list[str] = []
        for seg in segs:
            text = _safe(seg.text)
            if seg.kind == "equal":
                out.append(text)
            elif strike:
                out.append(f'<strike><font color="{color}">{text}</font></strike>')
            else:
                out.append(f'<u><font color="{color}">{text}</font></u>')
        return "".join(out) or "<i>(empty)</i>"

    return (
        render(left_segs, DELETE_COLOR, True),
        render(right_segs, INSERT_COLOR, False),
    )


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def _header(cs: ChangeSet, section: str, st: dict) -> list:
    titles = {
        "changes": "Changes report",
        "similarity": "Similarity report",
        "metadata": "Metadata report",
        "ai": "AI report",
    }
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return [
        Paragraph(titles[section], st["title"]),
        Paragraph(
            f"<b>{_safe(cs.doc_a.filename)}</b> &#8212;&gt; "
            f"<b>{_safe(cs.doc_b.filename)}</b>",
            st["subtitle"],
        ),
        Paragraph(
            f"Generated {stamp} &#183; engine {_safe(cs.engine_version)} &#183; "
            f"similarity {cs.similarity.overall:.3f} "
            f"({_safe(cs.similarity.profile)} profile)",
            st["meta"],
        ),
        Spacer(1, 8),
    ]


def _changes_section(cs: ChangeSet, st: dict) -> list:
    out: list = [Paragraph("Summary", st["h2"])]
    by_type = cs.stats.get("by_type") or {}
    rows = [["Change type", "Count"]] + [
        [_safe(k.replace("_", " ")), str(v)] for k, v in sorted(by_type.items())
    ]
    rows.append(["Total", str(cs.stats.get("total", len(cs.changes)))])
    table = Table(rows, colWidths=[70 * mm, 25 * mm], hAlign="LEFT")
    table.setStyle(_TABLE_STYLE)
    out.append(table)

    # Stated rather than silent. Without it, a reader comparing this total
    # against an earlier run of the same pair sees a smaller number and has no
    # way to tell a reconciliation from a missed edit.
    reconciled = int(cs.stats.get("reconciled_out") or 0)
    if reconciled:
        out.append(Spacer(1, 5))
        out.append(
            Paragraph(
                f"{reconciled} further difference(s) the block aligner reported "
                "were dropped because the word-level matching found their text "
                "present, unchanged, in both documents — a paragraph boundary "
                "moved rather than content changing. They are excluded here and "
                "from the AI report so this list matches the side-by-side view.",
                st["meta"],
            )
        )

    changes = cs.changes
    out.append(Paragraph("Changes", st["h2"]))
    if not changes:
        out.append(Paragraph("No changes were detected.", st["body"]))
        return out

    shown = changes[:MAX_CHANGES]
    if len(changes) > len(shown):
        out.append(
            Paragraph(
                f"Showing the first {len(shown):,} of {len(changes):,} changes. "
                "The remainder are counted in the summary above but not listed, "
                "so this file stays openable.",
                st["note"],
            )
        )
        out.append(Spacer(1, 4))

    for change in shown:
        before = change.before.text or ""
        after = change.after.text or ""
        left, right = _inline_markup(
            before[:MAX_SIDE_CHARS], after[:MAX_SIDE_CHARS]
        )
        head = f"<b>{_safe(change.change_id)}</b> &#183; {_safe(change.type.value)}"
        if change.section_path:
            head += " &#183; " + _safe(" > ".join(change.section_path), 160)
        if change.ai is not None:
            head += (
                f' &#183; <font color="{_RISK_COLOR.get(change.ai.final_risk, "#334155")}">'
                f"risk {_safe(change.ai.final_risk)}</font>"
            )
        pages = []
        if change.before.page is not None:
            pages.append(f"A p{change.before.page + 1}")
        if change.after.page is not None:
            pages.append(f"B p{change.after.page + 1}")
        if pages:
            head += " &#183; " + " / ".join(pages)

        body = Table(
            [
                [Paragraph("before", st["meta"]), Paragraph(left, st["body"])],
                [Paragraph("after", st["meta"]), Paragraph(right, st["body"])],
            ],
            colWidths=[14 * mm, 155 * mm],
            hAlign="LEFT",
        )
        body.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]
            )
        )
        out.append(
            KeepTogether(
                [Paragraph(head, st["meta"]), body, Spacer(1, 6)]
            )
        )
    return out


def _bar(value: float, width_mm: float, color: str) -> Table:
    """A one-cell table used as a bar. Cheaper than a Drawing and it flows."""
    filled = max(0.4, min(1.0, value)) * width_mm
    bar = Table([[""]], colWidths=[filled * mm], rowHeights=[3.2 * mm])
    bar.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return bar


_COMPONENT_COLOR = {
    "textual": "#3b82f6",
    "structural": "#14b8a6",
    "semantic": "#a855f7",
    "formatting": "#94a3b8",
}


def _similarity_section(cs: ChangeSet, st: dict) -> list:
    sim = cs.similarity
    out: list = [
        Paragraph(
            f"<b>{sim.overall:.3f}</b> "
            f'<font size="9" color="#475569">overall &#183; '
            f"{_safe(sim.profile)} profile</font>",
            st["score"],
        ),
        Spacer(1, 2),
        Paragraph(_safe(sim.interpretation), st["body"]),
        Paragraph("Components", st["h2"]),
    ]

    comps = sim.components.model_dump()
    present = [(k, float(v)) for k, v in comps.items() if v is not None]
    missing = [k for k, v in comps.items() if v is None]

    rows = [["Component", "", "Score", "Weight", "Contribution"]]
    for key, value in present:
        weight = float((sim.weights or {}).get(key, 0.0))
        rows.append(
            [
                _COMPONENT_LABEL.get(key, key),
                _bar(value, 34, _COMPONENT_COLOR.get(key, "#64748b")),
                f"{value:.3f}",
                f"{weight:.2f}",
                f"{value * weight:.3f}",
            ]
        )
    table = Table(
        rows,
        colWidths=[34 * mm, 38 * mm, 20 * mm, 20 * mm, 26 * mm],
        hAlign="LEFT",
    )
    table.setStyle(_TABLE_STYLE)
    table.setStyle(
        TableStyle([("ALIGN", (2, 1), (-1, -1), "RIGHT"), ("VALIGN", (1, 1), (1, -1), "MIDDLE")])
    )
    out.append(table)

    if missing:
        out.append(Spacer(1, 6))
        out.append(
            Paragraph(
                "Not applicable for this pair: "
                + _safe(", ".join(_COMPONENT_LABEL.get(m, m) for m in missing))
                + ". Their weight is redistributed proportionally across the "
                "remaining components.",
                st["meta"],
            )
        )
    if cs.warnings:
        out.append(Paragraph("Warnings", st["h2"]))
        for w in cs.warnings[:40]:
            out.append(Paragraph("&#183; " + _safe(w, 400), st["meta"]))
    return out


def _metadata_section(cs: ChangeSet, st: dict) -> list:
    diffs = cs.metadata_diff or []
    if not diffs:
        return [Paragraph("No metadata differences detected.", st["body"])]

    out: list = []
    forensic = [d for d in diffs if d.change_class == "forensic"]
    if forensic:
        out.append(
            Paragraph(
                f"<b>{len(forensic)} forensic signal(s) detected.</b> "
                "Creation-after-modification timestamps and unexpected producer "
                "changes are reported here because a reviewer wants them "
                "surfaced, not because they prove anything on their own.",
                st["note"],
            )
        )
        out.append(Spacer(1, 6))

    for cls in _CLASS_ORDER:
        items = [d for d in diffs if d.change_class == cls]
        if not items:
            continue
        out.append(
            Paragraph(
                f'<font color="{_CLASS_COLOR[cls]}">{_CLASS_LABEL[cls]}</font>'
                f" ({len(items)})",
                st["h2"],
            )
        )
        rows = [["Field", "Document A", "Document B"]]
        for d in items:
            rows.append(
                [
                    Paragraph(_safe(d.field), st["mono"]),
                    Paragraph(_safe(d.value_a, 300), st["body"]),
                    Paragraph(_safe(d.value_b, 300), st["body"]),
                ]
            )
        table = Table(
            rows, colWidths=[42 * mm, 62 * mm, 62 * mm], hAlign="LEFT"
        )
        table.setStyle(_TABLE_STYLE)
        out.append(table)
    return out


def _summary_block(cs: ChangeSet, st: dict) -> list:
    """The executive summary, first, before any per-change detail.

    A printed report is read top to bottom and rarely twice, so the ordering
    matters more here than on screen: whatever answers "does this need me" has
    to be on page one.
    """
    summary = cs.ai_summary
    if summary is None:
        return []

    effort = {
        "skim": "Skim",
        "targeted_review": "Targeted review",
        "full_review": "Full review",
    }.get(summary.reviewer_effort, summary.reviewer_effort)

    # Deliberately no counts here. The AI report is the judgement surface: what
    # it owes the reader is which changes matter and what to do about them, and
    # "18 of 270 changes analysed" answers neither while reading as a coverage
    # score for an analysis that was never meant to be exhaustive. The counts
    # remain on the Changes report, which is the surface that *is* a tally.
    out: list = [
        Paragraph("Executive summary", st["h2"]),
        Paragraph(
            f'<font color="{_RISK_COLOR.get(summary.overall_risk, "#334155")}">'
            f"<b>Overall risk: {_safe(summary.overall_risk)}</b></font> &#183; "
            f"{_safe(effort)}",
            st["meta"],
        ),
        Spacer(1, 4),
        Paragraph(f"<b>{_safe(summary.headline, 400)}</b>", st["body"]),
    ]

    if summary.key_findings:
        out.append(Spacer(1, 6))
        out.append(Paragraph("<b>Key findings</b>", st["body"]))
        rows = [
            [
                Paragraph(
                    f'<font color="{_RISK_COLOR.get(f.risk, "#334155")}">'
                    f"{_safe(f.risk)}</font>",
                    st["meta"],
                ),
                Paragraph(_safe(f.finding, 500), st["body"]),
                Paragraph(_safe(", ".join(f.change_ids), 120), st["meta"]),
            ]
            for f in summary.key_findings
        ]
        table = Table(rows, colWidths=[14 * mm, 128 * mm, 27 * mm], hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        out.append(table)

    if summary.themes:
        out.append(Spacer(1, 6))
        for theme in summary.themes:
            out.append(
                Paragraph(
                    f"<b>{_safe(theme.theme, 60)}</b> &#8212; "
                    f"{_safe(theme.net_effect, 320)}",
                    st["meta"],
                )
            )

    if summary.overall_recommendation:
        out.append(Spacer(1, 6))
        out.append(
            Paragraph(
                f"<b>Next step:</b> {_safe(summary.overall_recommendation, 400)}",
                st["body"],
            )
        )
    out.append(Spacer(1, 10))
    return out


def _ai_section(cs: ChangeSet, st: dict) -> list:
    entries = [c for c in cs.changes if c.ai is not None]
    if not entries:
        return [
            Paragraph(
                "<b>AI analysis unavailable.</b> No model layer produced entries "
                "for this comparison.",
                st["note"],
            ),
            Spacer(1, 6),
            Paragraph(
                "This does not affect the comparison. The deterministic change "
                "record, similarity score, metadata comparison and rule-based "
                "risk floors are complete and unaffected — export the Changes "
                "report for the full record.",
                st["body"],
            ),
        ]

    # Which risk levels are present, not how many of each: see `_summary_block`.
    # The levels still lead the section because they tell the reader what kind of
    # document this is before they read an entry; a histogram does not.
    levels = {c.ai.final_risk for c in entries}
    present = [lvl for lvl in ("high", "medium", "low") if lvl in levels]
    out: list = _summary_block(cs, st)
    out += [
        Paragraph(
            "Risk levels present: " + _safe(", ".join(present) or "none")
            + " &#183; highest first",
            st["meta"],
        ),
        Spacer(1, 4),
    ]

    rank = {"high": 0, "medium": 1, "low": 2}
    order = {c.change_id: i for i, c in enumerate(cs.changes)}
    entries.sort(key=lambda c: (rank.get(c.ai.final_risk, 3), order[c.change_id]))

    for c in entries[:MAX_CHANGES]:
        ai = c.ai
        head = (
            f"<b>{_safe(c.change_id)}</b> &#183; {_safe(c.type.value)} &#183; "
            f'<font color="{_RISK_COLOR.get(ai.final_risk, "#334155")}">'
            f"<b>risk {_safe(ai.final_risk)}</b></font> &#183; "
            f"{_safe(ai.verification_status)} &#183; "
            f"confidence {ai.confidence:.2f}"
        )
        rows: list[list] = []

        def add(label: str, value: str, limit: int = 900) -> None:
            if value:
                rows.append(
                    [
                        Paragraph(label, st["meta"]),
                        Paragraph(_safe(value, limit), st["body"]),
                    ]
                )

        if ai.abstained:
            # Same distinction the UI draws (`changeset.AIEntry.analysis_state`):
            # a change the model declined and a change it never saw are not the
            # same result, and printing both as "insufficient context" reads as
            # the tool failing on changes it was simply never asked about.
            add("status", _ABSTENTION_TEXT.get(
                ai.analysis_state, _ABSTENTION_TEXT["abstained"]
            ))
        add("change", ai.change_description)
        add("impact", ai.impact_analysis)
        if ai.impact_dimensions:
            add("dimensions", ", ".join(ai.impact_dimensions), 300)
        add("risk why", ai.risk_rationale)
        add("recommend", ai.recommendation)
        if ai.rule_risk_floor and ai.floor_reasons:
            add(
                "rule floor",
                f"{ai.rule_risk_floor} — " + "; ".join(ai.floor_reasons),
                400,
            )
        for q in ai.evidence_quotes[:4]:
            add(f"quote ({q.side})", q.quote, 300)
        if ai.policy_refs:
            add("policy", ", ".join(ai.policy_refs), 300)
        if ai.validation_failures:
            add("validation", "; ".join(ai.validation_failures), 300)

        body = Table(rows, colWidths=[20 * mm, 149 * mm], hAlign="LEFT")
        body.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]
            )
        )
        out.append(
            KeepTogether([Paragraph(head, st["meta"]), body, Spacer(1, 7)])
        )
    if len(entries) > MAX_CHANGES:
        # A truncation still has to be declared — a reader who cannot see that
        # the list stops early will read the last entry as the last finding — but
        # it is declared without the arithmetic. The Changes report carries the
        # totals for anyone who needs them.
        out.append(
            Paragraph(
                "The highest-risk entries are listed above; the remainder are "
                "not printed so this file stays openable. Export the Changes "
                "report for the complete record.",
                st["note"],
            )
        )
    return out


_BUILDERS = {
    "changes": _changes_section,
    "similarity": _similarity_section,
    "metadata": _metadata_section,
    "ai": _ai_section,
}


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def build_report_pdf(cs: ChangeSet, section: str) -> tuple[bytes, str]:
    """Render one report. Returns `(pdf_bytes, suggested_filename)`.

    `section` is one of `SECTIONS`; anything else is a `ValueError`, so a
    mistyped query string is a 400 rather than an empty document.
    """
    if section not in _BUILDERS:
        raise ValueError(f"unknown section {section!r}; expected one of {SECTIONS}")

    import io

    st = _styles()
    story = _header(cs, section, st) + _BUILDERS[section](cs, st)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"{section} report - {cs.doc_a.filename} vs {cs.doc_b.filename}",
        author="Document Comparison Platform",
        subject="Document comparison report",
    )

    label = f"{cs.doc_a.filename} -> {cs.doc_b.filename}"

    def decorate(canvas, _doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#94a3b8"))
        canvas.drawString(
            18 * mm, 10 * mm, label.encode("cp1252", "replace").decode("cp1252")
        )
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"page {canvas.getPageNumber()}")
        canvas.restoreState()

    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buf.getvalue(), _filename(cs, section)


__all__ = ["SECTIONS", "build_report_pdf"]
