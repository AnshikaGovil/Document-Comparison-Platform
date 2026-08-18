"""C24b — the executive summary, and the streaming contract that delivers it.

The summary is the part that makes this a report rather than a list, so the
tests are about the properties a reviewer relies on rather than about wording:
it cannot lower risk, it cannot cite a change that does not exist, and it never
blocks the rest of the report by failing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.ai.llm import Generation, LLMUnavailable
from app.ai.summary import build_summary, theme_counts
from app.changeset import (
    AIEntry,
    Change,
    ChangeSet,
    ChangeType,
    DocRef,
    Side,
    Similarity,
)


class FakeProvider:
    """Returns a canned generation. `name`/`available` match the protocol."""

    name = "fake"

    def __init__(self, payload: Any = None, *, ok: bool = True, raises=None):
        self.payload = payload
        self._ok = ok
        self.raises = raises
        self.calls: list[tuple[str, str]] = []

    def available(self) -> bool:
        return self._ok

    def generate_json(self, system, user, schema, *, max_tokens=1024):
        self.calls.append((system, user))
        if self.raises is not None:
            raise self.raises
        return Generation(text=json.dumps(self.payload), model=self.name)


def _change(cid: str, before: str, after: str, risk: str, **kw) -> Change:
    c = Change(
        change_id=cid,
        type=ChangeType.REPLACE,
        before=Side(text=before),
        after=Side(text=after),
        section_path=kw.get("section_path", []),
    )
    c.ai = AIEntry(
        change_description=kw.get("desc", f"{cid} changed"),
        impact_analysis="impact",
        risk_level=risk,
        final_risk=risk,
        rule_risk_floor=kw.get("floor", "low"),
        confidence=0.8,
        abstained=kw.get("abstained", False),
    )
    return c


def _changeset(*changes: Change) -> ChangeSet:
    return ChangeSet(
        changeset_id="cs",
        doc_a=DocRef(doc_id="a", filename="old.pdf"),
        doc_b=DocRef(doc_id="b", filename="new.pdf"),
        similarity=Similarity(overall=0.9, interpretation="Similar"),
        changes=list(changes),
    )


def _payload(**over) -> dict:
    base = {
        "headline": "Payment terms lengthen and the liability cap is removed.",
        "key_findings": [
            {
                "finding": "The liability cap was deleted entirely, removing the "
                "ceiling on exposure.",
                "change_ids": ["chg_0001"],
                "risk": "high",
            }
        ],
        "themes": [{"theme": "payment", "net_effect": "Net-30 becomes net-60."}],
        "overall_recommendation": "Route the liability change to counsel.",
        "overall_risk": "high",
        "reviewer_effort": "targeted_review",
    }
    base.update(over)
    return base


# --------------------------------------------------------------------------
# The properties that make the summary trustworthy
# --------------------------------------------------------------------------


def test_the_summary_cannot_lower_risk_below_the_entries():
    """Same rule as `apply_floor`, one level up.

    A summary reading "low risk overall" above a high-risk indemnity change is
    worse than no summary — it actively tells the reviewer to stop reading.
    """
    cs = _changeset(_change("chg_0001", "a", "b", "high"))
    provider = FakeProvider(_payload(overall_risk="low"))

    summary = build_summary(cs, provider)
    assert summary is not None
    assert summary.overall_risk == "high"


def test_the_summary_may_raise_risk_above_the_entries():
    cs = _changeset(_change("chg_0001", "a", "b", "low"))
    summary = build_summary(cs, FakeProvider(_payload(overall_risk="high")))
    assert summary is not None
    assert summary.overall_risk == "high"


def test_a_finding_citing_an_unknown_change_is_dropped():
    """An uncitable finding cannot be checked, and the evidence chain is the
    only reason this layer is trusted at all."""
    cs = _changeset(_change("chg_0001", "a", "b", "medium"))
    payload = _payload(
        key_findings=[
            {"finding": "A real one about a real change.", "change_ids": ["chg_0001"], "risk": "medium"},
            {"finding": "An invented one about nothing.", "change_ids": ["chg_9999"], "risk": "high"},
        ]
    )
    summary = build_summary(cs, FakeProvider(payload))
    assert summary is not None
    assert len(summary.key_findings) == 1
    assert summary.key_findings[0].change_ids == ["chg_0001"]


def test_partly_fabricated_citations_are_pruned_not_the_whole_finding():
    cs = _changeset(_change("chg_0001", "a", "b", "medium"))
    payload = _payload(
        key_findings=[
            {
                "finding": "Cites one real and one invented change.",
                "change_ids": ["chg_0001", "chg_9999"],
                "risk": "medium",
            }
        ]
    )
    summary = build_summary(cs, FakeProvider(payload))
    assert summary is not None
    assert summary.key_findings[0].change_ids == ["chg_0001"]


def test_no_verifiable_finding_yields_no_summary():
    """Better nothing than an unverifiable summary."""
    cs = _changeset(_change("chg_0001", "a", "b", "medium"))
    payload = _payload(
        key_findings=[
            {"finding": "Entirely invented.", "change_ids": ["nope"], "risk": "high"}
        ]
    )
    assert build_summary(cs, FakeProvider(payload)) is None


# --------------------------------------------------------------------------
# Never a gate on the rest of the report
# --------------------------------------------------------------------------


def test_no_provider_means_no_summary_not_an_error():
    cs = _changeset(_change("chg_0001", "a", "b", "low"))
    assert build_summary(cs, None) is None
    assert build_summary(cs, FakeProvider(None, ok=False)) is None


def test_a_failing_model_yields_no_summary_rather_than_raising():
    cs = _changeset(_change("chg_0001", "a", "b", "low"))
    assert build_summary(cs, FakeProvider(raises=LLMUnavailable("gone"))) is None


def test_unparseable_output_yields_no_summary():
    class Broken(FakeProvider):
        def generate_json(self, system, user, schema, *, max_tokens=1024):
            return Generation(text="{not json", model="broken")

    cs = _changeset(_change("chg_0001", "a", "b", "low"))
    assert build_summary(cs, Broken()) is None


def test_nothing_analysed_yields_no_summary():
    cs = _changeset()
    assert build_summary(cs, FakeProvider(_payload())) is None


def test_only_abstained_entries_yield_no_summary():
    """Abstentions carry no assessment to summarise."""
    cs = _changeset(_change("chg_0001", "a", "b", "low", abstained=True))
    assert build_summary(cs, FakeProvider(_payload())) is None


# --------------------------------------------------------------------------
# What the model is and is not asked to do
# --------------------------------------------------------------------------


def test_themes_are_counted_deterministically_not_by_the_model():
    """Grouping comes from `risk.classify_clause`, the same classifier the risk
    floor uses, so the summary's themes and the floor's reasoning agree."""
    changes = [
        _change("chg_0001", "Supplier shall indemnify the Buyer.", "x", "high"),
        _change("chg_0002", "Buyer shall pay all invoices.", "y", "low"),
        _change("chg_0003", "Payment of fees is due monthly.", "z", "low"),
    ]
    counts = theme_counts(changes)
    assert counts["indemnification"] == 1
    assert counts["payment"] == 2


def test_the_prompt_carries_the_deterministic_counts_and_no_document_text():
    """Layer 0 containment, one level up: the summariser sees the entries the
    per-change pass produced, never the documents."""
    cs = _changeset(
        _change(
            "chg_0001",
            "Supplier shall indemnify the Buyer against all claims.",
            "Supplier shall not indemnify.",
            "high",
            desc="Indemnity obligation removed.",
        )
    )
    provider = FakeProvider(_payload())
    build_summary(cs, provider)

    system, user = provider.calls[0]
    assert "CLAUSE THEMES" in user
    assert "indemnification 1" in user
    assert "Indemnity obligation removed." in user
    # The entry's description travels; the raw clause body does not.
    assert "against all claims" not in user

    # The counts are context for the model's judgement, and are labelled so they
    # do not come back out as prose: the rendered report states no counts, and a
    # headline reading "1 of 1 changes analysed" would put them back on the page.
    assert user.count("context only") >= 2
    assert "never state how many" in system.casefold()


def test_entries_are_offered_highest_risk_first():
    cs = _changeset(
        _change("chg_0001", "a", "b", "low"),
        _change("chg_0002", "c", "d", "high"),
        _change("chg_0003", "e", "f", "medium"),
    )
    provider = FakeProvider(
        _payload(
            key_findings=[
                {"finding": "Something real enough to keep.", "change_ids": ["chg_0002"], "risk": "high"}
            ]
        )
    )
    build_summary(cs, provider)
    _system, user = provider.calls[0]
    assert user.index("chg_0002") < user.index("chg_0003") < user.index("chg_0001")


def test_the_summary_records_how_much_it_covered():
    cs = _changeset(
        _change("chg_0001", "a", "b", "high"),
        _change("chg_0002", "c", "d", "low"),
    )
    cs.changes.append(
        Change(change_id="chg_0003", type=ChangeType.INSERT, after=Side(text="new"))
    )
    summary = build_summary(cs, FakeProvider(_payload()))
    assert summary is not None
    assert summary.analysed_count == 2
    assert summary.total_changes == 3


# --------------------------------------------------------------------------
# The streaming contract
#
# Generation is minutes long, so the stream is the difference between a report
# that fills in and a spinner. What has to hold is that a client which connects
# late, reloads, or reconnects sees the whole report — and that the stream always
# ends, including when generation fails.
# --------------------------------------------------------------------------


@pytest.fixture()
def streaming_job():
    from fastapi.testclient import TestClient

    from app.api import app
    from app.pipeline import JOB_STORE, Job, JobStatus

    job = Job(job_id="cmp_streamtest", path_a=Path("a.pdf"), path_b=Path("b.pdf"))
    job.status = JobStatus.ENRICHING
    job.deterministic_ready = True
    JOB_STORE._jobs[job.job_id] = job
    try:
        yield TestClient(app), job
    finally:
        JOB_STORE._jobs.pop(job.job_id, None)


def _sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into (event name, data) pairs, ignoring comments."""
    out = []
    for block in body.split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name is not None:
            out.append((name, data or {}))
    return out


def test_a_client_that_connects_after_the_work_is_done_still_gets_all_of_it():
    """Replay, not a queue.

    A queue would give a reviewer who reloaded the page an empty report of a
    comparison that had already finished analysing.
    """
    from app.pipeline import Job

    job = Job(job_id="j", path_a=Path("a"), path_b=Path("b"))
    for i in range(4):
        job.emit({"type": "entry", "entry": {"change_id": f"chg_{i}"}})
    assert len(job.events_since(0)) == 4
    assert len(job.events_since(2)) == 2
    assert job.events_since(99) == []


def test_the_stream_replays_from_the_beginning_and_terminates(streaming_job):
    client, job = streaming_job
    job.emit({"type": "start", "total": 2, "batches": 1, "deferred": 8})
    job.emit({"type": "entry", "entry": {"change_id": "chg_0001", "final_risk": "high"}})
    job.emit({"type": "entry", "entry": {"change_id": "chg_0002", "final_risk": "low"}})
    job.emit({"type": "summary", "summary": {"headline": "Two clauses changed."}})
    job.emit({"type": "done", "log": {"entries_generated": 2}})

    body = client.get(f"/v1/comparisons/{job.job_id}/report/stream").text
    events = _sse(body)
    assert [name for name, _ in events] == [
        "start", "entry", "entry", "summary", "done"
    ]
    assert events[1][1]["entry"]["change_id"] == "chg_0001"


def test_the_since_cursor_resumes_without_gaps_or_duplicates(streaming_job):
    client, job = streaming_job
    for i in range(3):
        job.emit({"type": "entry", "entry": {"change_id": f"chg_{i:04d}"}})
    job.emit({"type": "done", "log": {}})

    body = client.get(f"/v1/comparisons/{job.job_id}/report/stream?since=2").text
    events = _sse(body)
    assert [name for name, _ in events] == ["entry", "done"]
    assert events[0][1]["entry"]["change_id"] == "chg_0002"


def test_the_stream_carries_event_ids_so_a_browser_can_resume_by_itself(
    streaming_job,
):
    """`EventSource` sends `Last-Event-ID` on reconnect; without an `id:` line
    it has nothing to send and silently restarts from zero."""
    client, job = streaming_job
    job.emit({"type": "entry", "entry": {"change_id": "chg_0001"}})
    job.emit({"type": "done", "log": {}})
    body = client.get(f"/v1/comparisons/{job.job_id}/report/stream").text
    assert "id: 1\n" in body
    assert "retry:" in body  # the browser's reconnect delay


def test_a_failed_job_still_ends_the_stream(streaming_job):
    """Otherwise the UI waits forever on a stream that will never speak."""
    from app.pipeline import JobStatus

    client, job = streaming_job
    job.status = JobStatus.FAILED
    body = client.get(f"/v1/comparisons/{job.job_id}/report/stream").text
    events = _sse(body)
    assert [name for name, _ in events] == ["done"]
    assert events[0][1]["failed"] is True


def test_streaming_an_unknown_job_is_404_not_an_empty_stream(streaming_job):
    client, _job = streaming_job
    assert client.get("/v1/comparisons/cmp_nope/report/stream").status_code == 404


def test_enrichment_emits_a_terminal_done_even_when_generation_raises():
    """The `finally` in the pipeline is the only thing standing between a model
    crash and a progress bar that never completes."""
    from app.ai.report import enrich_changeset

    class Exploding(FakeProvider):
        def generate_json(self, system, user, schema, *, max_tokens=1024):
            raise RuntimeError("model went away")

    cs = _changeset(
        Change(
            change_id="chg_0001",
            type=ChangeType.REPLACE,
            before=Side(text="Supplier shall indemnify the Buyer."),
            after=Side(text="Supplier shall not indemnify the Buyer."),
        )
    )
    events: list[str] = []
    cs, _gl = enrich_changeset(
        cs, provider=Exploding(), on_event=lambda e: events.append(e["type"])
    )
    assert events[-1] == "done"
    # And the change still carries its deterministic floor rather than nothing.
    assert cs.changes[0].ai is not None
    assert cs.changes[0].ai.final_risk == "high"
    assert cs.changes[0].ai.analysis_state == "unavailable"


# --------------------------------------------------------------------------
# L6 — regeneration on a grounding failure
#
# The module docstring described this step for a long time before it existed,
# and `ValidationReport.feedback()` had no caller. These pin the two properties
# that make it safe to have: it costs one call per batch, and it can only make
# an entry better.
# --------------------------------------------------------------------------


_INDEMNITY = "The Supplier shall indemnify the Buyer against all third party claims."


def _batch_payload(quote: str, *, cid: str = "chg_0001") -> dict:
    return {
        "entries": [
            {
                "change_id": cid,
                "change_description": "The indemnity was withdrawn.",
                "impact_analysis": "The Buyer carries claims it was indemnified for.",
                "risk_level": "high",
                "risk_rationale": "An indemnity obligation was removed outright.",
                "recommendation": "Send to counsel.",
                "recommendation_type": "escalate",
                "evidence_change_ids": [cid],
                "evidence_quotes": [
                    {"change_id": cid, "side": "before", "quote": quote}
                ],
                "confidence": 0.9,
            }
        ]
    }


class ScriptedProvider(FakeProvider):
    """Returns a different payload on each call, so a retry can be observed."""

    def __init__(self, payloads):
        super().__init__(None)
        self.payloads = list(payloads)

    def generate_json(self, system, user, schema, *, max_tokens=1024):
        self.calls.append((system, user))
        payload = self.payloads[min(len(self.calls) - 1, len(self.payloads) - 1)]
        return Generation(text=json.dumps(payload), model=self.name)


def _one_change_set() -> ChangeSet:
    return _changeset(
        Change(
            change_id="chg_0001",
            type=ChangeType.DELETE,
            before=Side(text=_INDEMNITY),
            after=Side(text=""),
        )
    )


def test_a_grounding_failure_is_re_prompted_with_the_specific_complaint():
    from app.ai.report import enrich_changeset

    provider = ScriptedProvider(
        [
            _batch_payload("The Supplier shall pay a penalty of $50,000."),  # invented
            _batch_payload("shall indemnify the Buyer"),                     # verbatim
        ]
    )
    cs, gl = enrich_changeset(_one_change_set(), provider=provider)

    assert len(provider.calls) >= 2, "the failure must trigger exactly one re-prompt"
    retry_prompt = provider.calls[1][1]
    assert "CORRECTIONS" in retry_prompt
    # Actionable, not a verdict: the retry is told which quote and where.
    assert "not verbatim" in retry_prompt
    assert "chg_0001" in retry_prompt

    assert gl.validation_regenerations == 1
    assert gl.validation_recovered == 1
    assert cs.changes[0].ai is not None
    assert cs.changes[0].ai.verification_status == "grounded"
    assert cs.changes[0].ai.confidence > 0


def test_a_retry_that_also_fails_leaves_the_first_answer_standing():
    """A retry may only improve an entry.

    Keeping a second, differently-wrong answer would trade a near-miss for a
    worse one and change what the reviewer reads for no gain.
    """
    from app.ai.report import enrich_changeset

    provider = ScriptedProvider(
        [
            _batch_payload("The Supplier shall pay a penalty of $50,000."),
            _batch_payload("Nothing resembling the clause at all appears here."),
        ]
    )
    cs, gl = enrich_changeset(_one_change_set(), provider=provider)

    entry = cs.changes[0].ai
    assert entry is not None
    assert entry.verification_status == "failed"
    assert entry.confidence == 0.0
    assert gl.validation_recovered == 0
    # The first attempt's text, not the second's.
    assert entry.evidence_quotes[0].quote.startswith("The Supplier shall pay")


def test_a_clean_batch_is_never_re_prompted():
    from app.ai.report import enrich_changeset

    provider = ScriptedProvider([_batch_payload("shall indemnify the Buyer")])
    _cs, gl = enrich_changeset(_one_change_set(), provider=provider)

    assert len(provider.calls) == 2, "one analysis call plus the summary, no retry"
    assert gl.validation_regenerations == 0


def test_regeneration_can_be_turned_off():
    """Generation is the binding constraint on this hardware, so a deployment
    must be able to decline the extra call."""
    from app import config
    from app.ai.report import enrich_changeset

    provider = ScriptedProvider(
        [_batch_payload("The Supplier shall pay a penalty of $50,000.")]
    )
    original = config.LLM_REGENERATE_ON_FAILURE
    config.LLM_REGENERATE_ON_FAILURE = False
    try:
        _cs, gl = enrich_changeset(_one_change_set(), provider=provider)
    finally:
        config.LLM_REGENERATE_ON_FAILURE = original

    assert gl.validation_regenerations == 0
    assert gl.validation_failures == 1


def test_the_truncation_retry_and_the_grounding_retry_are_counted_apart():
    """`regenerations` counts a retry after a *truncated* response — a budget
    problem. Conflating it with a grounding retry hides both."""
    from app.ai.report import GenerationLog

    gl = GenerationLog()
    assert "regenerations" in gl.as_dict()
    assert "validation_regenerations" in gl.as_dict()
    assert "validation_recovered" in gl.as_dict()


# --------------------------------------------------------------------------
# VRAM lifecycle — the card is emptied on both sides of a report
# --------------------------------------------------------------------------


def test_the_gpu_is_released_before_and_after_a_report(monkeypatch):
    """Generation is the only GPU consumer that matters, and it wants the whole
    card: the 4B model with an 8192-token KV cache sits at 3444 MiB of 4095, so
    a few hundred megabytes still held by something else pushes layers back onto
    the CPU. That is a throughput cliff, not a gradient.

    Before, so the model gets the card. After, so an idle server holds nothing
    and the next stage — or the next comparison — starts clean.
    """
    from app.ai import report as report_mod

    calls: list[str] = []
    monkeypatch.setattr(
        report_mod,
        "free_vram",
        lambda keep=None: calls.append("keep" if keep is not None else "all"),
    )

    provider = ScriptedProvider([_batch_payload("shall indemnify the Buyer")])
    report_mod.enrich_changeset(_one_change_set(), provider=provider)

    assert calls[0] == "keep", "the report model must survive the sweep before it runs"
    assert calls[-1] == "all", "and be released once the report is written"


def test_the_gpu_is_released_even_when_the_run_explodes(monkeypatch):
    """A report that died holding 3.4 GB makes the *next* report slow too, which
    turns one bad run into a bad session. Hence the release is in a `finally`.

    The blast is staged after the model has been claimed: generation failures
    themselves are caught and degraded (§5.2), so the path that can actually
    leave VRAM held is an unexpected one further in.
    """
    from app.ai import report as report_mod

    calls: list[str] = []
    monkeypatch.setattr(
        report_mod,
        "free_vram",
        lambda keep=None: calls.append("keep" if keep is not None else "all"),
    )
    monkeypatch.setattr(
        report_mod,
        "_batch_by_section",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("driver fell over")),
    )

    provider = ScriptedProvider([_batch_payload("shall indemnify the Buyer")])
    with pytest.raises(RuntimeError):
        report_mod.enrich_changeset(_one_change_set(), provider=provider)

    assert calls[0] == "keep"
    assert calls[-1] == "all"


def test_no_model_means_no_sweep(monkeypatch):
    """The CPU-only profile has nothing to release, and sweeping anyway would
    evict the embedding model the next comparison is about to reload."""
    from app.ai import report as report_mod

    calls: list[str] = []
    monkeypatch.setattr(
        report_mod, "free_vram", lambda keep=None: calls.append("swept")
    )

    report_mod.enrich_changeset(
        _one_change_set(), provider=FakeProvider(None, ok=False)
    )
    assert calls == []
