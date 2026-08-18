"""PDF export of the four review surfaces.

The point of generating these server-side is that they can be checked, and this
file is that check: every section is built and then **read back** with
`pypdfium2` — already a dependency, because the PDF parser uses it — so the
assertions are about what a reader will actually see rather than about the code
having run without raising.

That round trip catches the failure mode a "did it return bytes" test cannot: a
reportlab `Paragraph` parses its text as XML, so an unescaped `<` in document
content silently truncates the run, and a character outside cp1252 renders as a
void. Both produce a file that opens fine and is missing content.
"""

from __future__ import annotations

import io
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from app.changeset import (
    AIEntry,
    Change,
    ChangeSet,
    ChangeType,
    DocRef,
    EvidenceQuote,
    MetadataDiff,
    Side,
    Similarity,
    SimilarityComponents,
)
from app.reports import SECTIONS, build_report_pdf


def _text(pdf: bytes) -> str:
    doc = pdfium.PdfDocument(io.BytesIO(pdf))
    return "".join(
        doc[i].get_textpage().get_text_range() for i in range(len(doc))
    )


def _changeset(**over) -> ChangeSet:
    cs = ChangeSet(
        changeset_id="cs_test",
        doc_a=DocRef(doc_id="a", filename="older.pdf", source_format="pdf"),
        doc_b=DocRef(doc_id="b", filename="newer.pdf", source_format="pdf"),
        similarity=Similarity(
            overall=0.842,
            components=SimilarityComponents(
                textual=0.81, structural=0.95, semantic=None, formatting=1.0
            ),
            profile="legal",
            weights={"textual": 0.5, "structural": 0.2, "formatting": 0.1},
            interpretation="Substantially similar with material edits.",
        ),
        metadata_diff=[
            MetadataDiff(
                field="pdf_producer",
                value_a="Acrobat Distiller 9",
                value_b="Microsoft Word",
                change_class="forensic",
            ),
            MetadataDiff(
                field="file_size_bytes",
                value_a=1024,
                value_b=2048,
                change_class="expected",
            ),
        ],
        changes=[
            Change(
                change_id="chg_0000",
                type=ChangeType.REPLACE,
                before=Side(text="GTC 306", page=0),
                after=Side(text="GTC 307", page=0),
                section_path=["EXHIBIT C", "GENERAL TERMS"],
            ),
            Change(
                change_id="chg_0001",
                type=ChangeType.DELETE,
                before=Side(text="The Prevailing Wage Act applies.", page=2),
                after=Side(),
            ),
        ],
        warnings=["hyphenation: joined 13 line-broken words"],
    )
    for k, v in over.items():
        setattr(cs, k, v)
    cs.recompute_stats()
    return cs


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_produces_a_readable_pdf(section):
    pdf, filename = build_report_pdf(_changeset(), section)

    assert pdf.startswith(b"%PDF-"), "not a PDF"
    assert len(pdf) > 1000
    assert filename == f"older_vs_newer_{section}.pdf"

    text = _text(pdf)
    # The header every report carries, so a printed page is self-identifying.
    assert "older.pdf" in text and "newer.pdf" in text
    assert "engine" in text
    assert "page 1" in text


def test_changes_report_lists_the_changes_and_the_summary():
    pdf, _ = build_report_pdf(_changeset(), "changes")
    text = _text(pdf)
    assert "chg_0000" in text and "chg_0001" in text
    assert "replace" in text and "delete" in text
    assert "GTC 306" in text and "GTC 307" in text
    assert "Prevailing Wage" in text
    # Section path and page references are what make a change findable in the
    # source document from a printed page.
    assert "EXHIBIT C" in text
    assert "A p1" in text


def test_changes_report_marks_edits_at_the_same_granularity_as_the_viewer():
    """`GTC 306` -> `GTC 307` must mark the digit, not the token.

    The marking is `<strike>`/`<u>` plus colour, which text extraction cannot
    see, so this asserts on the segments `_inline_markup` produces — the same
    `refine_region` the side-by-side uses. A PDF that disagreed with the screen
    about which characters changed would be worse than no PDF.
    """
    from app.reports import _inline_markup

    left, right = _inline_markup("GTC 306", "GTC 307")
    assert "GTC 30" in left and "GTC 30" in right
    assert "<strike>" in left and ">6</font></strike>" in left
    assert "<u>" in right and ">7</font></u>" in right
    assert "306" not in left.replace("<strike>", "").replace("</strike>", "")


def test_similarity_report_shows_components_and_the_redistribution_note():
    pdf, _ = build_report_pdf(_changeset(), "similarity")
    text = _text(pdf)
    assert "0.842" in text
    assert "legal" in text
    assert "Substantially similar" in text
    assert "Textual (T)" in text and "Structural (R)" in text
    # `semantic` is None here; the reader has to be told its weight moved.
    assert "Not applicable" in text and "Semantic (E)" in text


def test_metadata_report_groups_by_class_and_flags_forensic():
    pdf, _ = build_report_pdf(_changeset(), "metadata")
    text = _text(pdf)
    assert "Forensic" in text
    assert "forensic signal" in text, "the forensic banner must be present"
    assert "pdf_producer" in text
    assert "Acrobat Distiller 9" in text and "Microsoft Word" in text
    assert "Expected" in text and "file_size_bytes" in text


def test_metadata_report_handles_no_differences():
    pdf, _ = build_report_pdf(_changeset(metadata_diff=[]), "metadata")
    assert "No metadata differences" in _text(pdf)


def test_ai_report_explains_itself_when_no_model_ran():
    """A download button must not return an error for a state the UI shows calmly.

    The AI tab already says "AI analysis unavailable" without treating it as a
    failure; the export says the same thing on one page rather than 404ing.
    """
    pdf, _ = build_report_pdf(_changeset(), "ai")
    text = _text(pdf)
    assert "AI analysis unavailable" in text
    assert "does not affect the comparison" in text


def test_ai_report_renders_entries_when_the_model_ran():
    cs = _changeset()
    cs.changes[0].ai = AIEntry(
        change_description="The GTC revision number advanced.",
        impact_analysis="No substantive obligation changed.",
        impact_dimensions=["administrative"],
        risk_rationale="Version marker only.",
        recommendation="No action required.",
        confidence=0.91,
        final_risk="low",
        rule_risk_floor="low",
        floor_reasons=["numeric change without monetary effect"],
        verification_status="verified",
        evidence_quotes=[
            EvidenceQuote(change_id="chg_0000", side="before", quote="GTC 306")
        ],
        policy_refs=["POL-7"],
    )
    cs.recompute_stats()

    text = _text(build_report_pdf(cs, "ai")[0])
    assert "chg_0000" in text
    assert "risk low" in text
    assert "verified" in text
    assert "revision number advanced" in text
    assert "No action required" in text
    assert "POL-7" in text


def test_abstained_entries_say_so_rather_than_being_hidden():
    cs = _changeset()
    cs.changes[0].ai = AIEntry(abstained=True, confidence=0.0, final_risk="low")
    cs.recompute_stats()
    assert "Abstained" in _text(build_report_pdf(cs, "ai")[0])


def test_markup_and_unrepresentable_characters_survive():
    """Document content is not markup, and is not guaranteed to be cp1252.

    `<` would end a reportlab run and take the rest of the paragraph with it;
    `U+FFFD` and CJK have no glyph in the base-14 fonts. Both appear in this
    corpus — the first in code and XML fixtures, the second wherever a
    cross-producer PDF failed to map a glyph.
    """
    cs = _changeset()
    cs.changes[0].before = Side(text="if a < b && c > d then <b>bold</b>", page=0)
    cs.changes[0].after = Side(text="if a <= b && c >= d then � 漢字", page=0)
    cs.recompute_stats()

    text = _text(build_report_pdf(cs, "changes")[0])
    assert "then" in text, "the run was truncated by unescaped markup"
    assert "bold" in text
    assert "&&" in text


def test_an_unknown_section_is_rejected():
    with pytest.raises(ValueError, match="unknown section"):
        build_report_pdf(_changeset(), "everything")


def test_a_large_change_list_is_capped_and_says_so():
    from app.reports import MAX_CHANGES

    cs = _changeset()
    cs.changes = [
        Change(
            change_id=f"chg_{i:04d}",
            type=ChangeType.REPLACE,
            before=Side(text=f"clause {i} before", page=0),
            after=Side(text=f"clause {i} after", page=0),
        )
        for i in range(MAX_CHANGES + 25)
    ]
    cs.recompute_stats()

    text = _text(build_report_pdf(cs, "changes")[0])
    assert f"{MAX_CHANGES:,}" in text
    assert "not listed" in text
    # The summary still counts every change, so the cap cannot hide the total.
    assert f"{MAX_CHANGES + 25}" in text
    assert "chg_0000" in text
    assert f"chg_{MAX_CHANGES + 24:04d}" not in text


# --------------------------------------------------------------------------
# The HTTP contract
# --------------------------------------------------------------------------
#
# The download is an ordinary `<a download>` in the frontend, so the response
# headers *are* the feature: the browser picks the filename from
# `Content-Disposition` and decides whether to save or display from the media
# type. Getting either wrong shows the PDF in a tab instead of saving it, which
# no amount of correct PDF content fixes.


@pytest.fixture()
def client_with_job():
    """A job in the store with a ready ChangeSet, and no comparison run.

    Injected rather than produced by `POST /v1/comparisons` because a real job
    would parse two PDFs and then wait on the local model; none of that is what
    these assertions are about.
    """
    from fastapi.testclient import TestClient

    from app.api import app
    from app.pipeline import JOB_STORE, Job, JobStatus

    job = Job(job_id="cmp_reporttest", path_a=Path("a.pdf"), path_b=Path("b.pdf"))
    job.changeset = _changeset()
    job.status = JobStatus.COMPLETE
    job.deterministic_ready = True
    JOB_STORE._jobs[job.job_id] = job
    try:
        yield TestClient(app), job.job_id
    finally:
        JOB_STORE._jobs.pop(job.job_id, None)


@pytest.mark.parametrize("section", SECTIONS)
def test_endpoint_serves_each_section_as_an_attachment(client_with_job, section):
    client, job_id = client_with_job
    res = client.get(f"/v1/comparisons/{job_id}/report.pdf?section={section}")

    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    disposition = res.headers["content-disposition"]
    assert disposition.startswith("attachment; ")
    assert f"older_vs_newer_{section}.pdf" in disposition
    assert res.content.startswith(b"%PDF-")
    assert int(res.headers["content-length"]) == len(res.content)


def test_endpoint_defaults_to_the_changes_section(client_with_job):
    client, job_id = client_with_job
    res = client.get(f"/v1/comparisons/{job_id}/report.pdf")
    assert res.status_code == 200
    assert "older_vs_newer_changes.pdf" in res.headers["content-disposition"]


def test_endpoint_rejects_an_unknown_section(client_with_job):
    client, job_id = client_with_job
    res = client.get(f"/v1/comparisons/{job_id}/report.pdf?section=everything")
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "BAD_SECTION"


def test_endpoint_404s_for_an_unknown_job(client_with_job):
    client, _ = client_with_job
    res = client.get("/v1/comparisons/cmp_nope/report.pdf")
    assert res.status_code == 404


def test_the_pdf_route_does_not_shadow_the_json_report_route(client_with_job):
    """`/report.pdf` and `/report` are different endpoints.

    `{job_id}` cannot swallow a `/`, so the two literal paths are distinct — but
    a future refactor that made `report` a path parameter would silently route
    both to one handler, and the JSON route is what V4 renders from.
    """
    client, job_id = client_with_job
    res = client.get(f"/v1/comparisons/{job_id}/report")
    assert res.headers["content-type"].startswith("application/json")
    # No AI entries on this fixture, which the JSON route reports as 404
    # AI_UNAVAILABLE — the point here is that it is still JSON, not a PDF.
    assert res.status_code in (200, 404)


def test_the_ai_pdf_does_not_report_floor_only_entries_as_analysed():
    """Every change carries a risk; only some carry an analysis.

    `_attach_floor_only` gives a deferred change a complete `AIEntry` so the
    reviewer still sees its deterministic risk. Presenting those as analysed
    claims work the model never did.

    The distinction used to be drawn by a pair of header counts and is now drawn
    per entry, which is where it is actually actionable: a reader looking at
    *this* change is told why there is no prose under it. See
    `test_the_ai_pdf_states_no_change_counts` for why the counts went.
    """
    cs = _changeset()
    cs.changes = [
        Change(
            change_id="chg_0001",
            type=ChangeType.REPLACE,
            before=Side(text="Supplier shall indemnify the Buyer."),
            after=Side(text="Supplier shall not indemnify the Buyer."),
            ai=AIEntry(
                change_description="Indemnity obligation reversed.",
                impact_analysis="The Buyer loses its indemnity.",
                risk_level="high",
                final_risk="high",
                rule_risk_floor="high",
                analysis_state="analysed",
                evidence_change_ids=["chg_0001"],
            ),
        ),
        Change(
            change_id="chg_0002",
            type=ChangeType.REPLACE,
            before=Side(text="Payment is due in 30 days."),
            after=Side(text="Payment is due in 60 days."),
            ai=AIEntry(
                risk_level="medium",
                final_risk="medium",
                rule_risk_floor="medium",
                floor_reasons=["payment clause touched"],
                abstained=True,
                analysis_state="deferred",
                evidence_change_ids=["chg_0002"],
            ),
        ),
    ]
    pdf, _filename = build_report_pdf(cs, "ai")
    text = _text(pdf)
    assert "analysis budget was reached" in text
    assert "insufficient context" not in text.lower()
    # The analysed entry keeps its prose; the deferred one has none to show.
    assert "Indemnity obligation reversed." in text


def test_the_ai_pdf_states_no_change_counts():
    """The AI report is the judgement surface, not the tally.

    Every count it used to print described the queue rather than the documents —
    entries listed, changes analysed, changes found — and each read as a coverage
    score for an analysis that is deliberately a triage of the highest-risk
    changes rather than an exhaustive pass. The totals live on the Changes
    report, which is the surface that means them.

    Risk *levels* still lead the section: which levels are present tells the
    reader what kind of revision this is, where a histogram of them does not.
    """
    cs = _changeset()
    cs.changes = [
        Change(
            change_id=f"chg_{i:04d}",
            type=ChangeType.REPLACE,
            before=Side(text="Payment is due in 30 days."),
            after=Side(text="Payment is due in 60 days."),
            ai=AIEntry(
                change_description="Payment window doubled.",
                risk_level="medium",
                final_risk="medium",
                rule_risk_floor="low",
                analysis_state="analysed",
                evidence_change_ids=[f"chg_{i:04d}"],
            ),
        )
        for i in range(1, 4)
    ]
    text = _text(build_report_pdf(cs, "ai")[0])

    assert "Risk levels present: medium" in text
    for banned in ("3 change", "changes analysed", "analysed by the model",
                   "of 3", "risk assessment"):
        assert banned not in text, banned

    # The Changes report is unaffected — it is the one that counts.
    changes_text = _text(build_report_pdf(cs, "changes")[0])
    assert "Total" in changes_text and "3" in changes_text


def test_the_executive_summary_leads_the_printed_ai_report():
    """A printed report is read top to bottom and rarely twice.

    Whatever answers "does this need me" has to be on page one, ahead of the
    per-change detail — and it has to survive the round trip, which is the whole
    premise of this file.
    """
    from app.changeset import AISummary, KeyFinding, Theme

    cs = _changeset()
    cs.changes = [
        Change(
            change_id="chg_0001",
            type=ChangeType.DELETE,
            before=Side(text="No vendor shall pay any fee to a State officer."),
            ai=AIEntry(
                change_description="The prohibition on paying fees is deleted.",
                risk_level="high",
                final_risk="high",
                rule_risk_floor="high",
                analysis_state="analysed",
                verification_status="grounded",
                evidence_change_ids=["chg_0001"],
            ),
        )
    ]
    cs.ai_summary = AISummary(
        headline="The prohibition on paying fees to State officers is deleted.",
        key_findings=[
            KeyFinding(
                finding="A core conflict-of-interest prohibition was withdrawn.",
                change_ids=["chg_0001"],
                risk="high",
            )
        ],
        themes=[Theme(theme="conflict of interest", net_effect="Restriction removed.")],
        overall_recommendation="Route to counsel before signature.",
        overall_risk="high",
        reviewer_effort="targeted_review",
        analysed_count=1,
        total_changes=1,
    )
    pdf, _filename = build_report_pdf(cs, "ai")
    text = _text(pdf)
    assert "Executive summary" in text
    assert "prohibition on paying fees" in text
    assert "Route to counsel" in text
    assert "Targeted review" in text
    # Ahead of the per-change detail, not appended after it.
    assert text.index("Executive summary") < text.index("chg_0001")
