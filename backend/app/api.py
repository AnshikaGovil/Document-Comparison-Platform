"""C29 - REST API.

Contract matches plan.md section 7.3 so the frontend can generate its types
from the OpenAPI schema and drift becomes a build failure.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .changeset import ChangeSet
from .pipeline import ERROR_CODES, JOB_STORE, Job, JobStatus, compare_documents
from .similarity import PROFILES

app = FastAPI(
    title="Document Comparison Platform API",
    version="0.4.0",
    description=(
        "Deterministic document comparison with an optional self-hosted AI "
        "interpretation layer.\n\n"
        "**Two-phase contract (design_document.md §5.2).** `deterministic_ready` "
        "fires seconds into a job and is what V1/V2/V3 render from. `ai_ready` "
        "fires much later and gates V4 only. The diff view must never block on "
        "the AI layer: if the model is unavailable, clients still receive a "
        "complete ChangeSet plus rule-based risk floors."
    ),
)

# Local dev only. A real deployment terminates CORS at the gateway.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(tempfile.gettempdir()) / "docdiff_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class JobProgress(BaseModel):
    stage: str
    pct: int


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: JobProgress
    deterministic_ready: bool
    ai_ready: bool
    error: dict[str, str] | None = None
    timings: dict[str, float] = {}
    changeset: ChangeSet | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    profiles: list[str]
    ai_layer: str
    llm_model: str | None = None
    embedding_model: str | None = None
    entailment: str


def _to_response(job: Job, include_changeset: bool = True) -> JobStatusResponse:
    changeset = job.changeset if include_changeset else None
    if changeset is not None and changeset.view is not None:
        # The view is served from /view, paginated. Inlining it here would make
        # every status poll re-transfer the whole document.
        changeset = changeset.model_copy(update={"view": None})
    return JobStatusResponse(
        job_id=job.job_id,
        status=job.status,
        progress=JobProgress(stage=job.stage, pct=job.pct),
        deterministic_ready=job.deterministic_ready,
        ai_ready=job.ai_ready,
        error=job.error,
        timings=job.timings,
        changeset=changeset,
    )


@app.get("/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Reports which optional layers are actually live.

    Deliberately honest rather than reassuring: an operator needs to know that
    the deployment is running deterministic-only before a user notices the
    report tab is empty.
    """
    from .ai.llm import get_provider as get_llm
    from .embeddings import get_provider as get_embed

    llm = get_llm()
    emb = get_embed()
    try:
        from .ai.entailment import available as nli_available

        nli = "available" if nli_available() else "unavailable"
    except Exception:  # pragma: no cover
        nli = "unavailable"

    return HealthResponse(
        status="ok",
        version="0.4.0",
        profiles=list(PROFILES),
        ai_layer="available" if llm.available() else "unavailable",
        llm_model=llm.name if llm.available() else None,
        embedding_model=emb.name if emb.available() else None,
        entailment=nli,
    )


@app.post("/v1/comparisons", response_model=JobStatusResponse, status_code=202)
async def create_comparison(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    profile: str = Form("balanced"),
) -> JobStatusResponse:
    if profile not in PROFILES:
        raise HTTPException(
            400, {"code": "INVALID_PROFILE", "message": f"unknown profile {profile!r}"}
        )

    dest_a = UPLOAD_DIR / f"a_{file_a.filename}"
    dest_b = UPLOAD_DIR / f"b_{file_b.filename}"
    for upload, dest in ((file_a, dest_a), (file_b, dest_b)):
        with dest.open("wb") as fh:
            shutil.copyfileobj(upload.file, fh)

    job = JOB_STORE.submit(dest_a, dest_b, profile)
    return _to_response(job, include_changeset=False)


@app.get("/v1/comparisons/{job_id}", response_model=JobStatusResponse)
def get_comparison(job_id: str) -> JobStatusResponse:
    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})
    return _to_response(job)


@app.get("/v1/comparisons/{job_id}/changes")
def get_changes(job_id: str, page: int = 1, page_size: int = 100) -> dict:
    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})
    if job.changeset is None:
        raise HTTPException(
            409, {"code": "NOT_READY", "message": "deterministic pass incomplete"}
        )
    changes = job.changeset.changes
    start = (page - 1) * page_size
    return {
        "changes": [c.model_dump() for c in changes[start : start + page_size]],
        "page": page,
        "page_size": page_size,
        "total": len(changes),
    }


@app.get("/v1/comparisons/{job_id}/view")
def get_view(job_id: str, offset: int = 0, limit: int = 400) -> dict:
    """V1 — the side-by-side document rendering.

    Returns aligned rows covering **both documents in full**, not only the
    changed parts. Each row carries `a` and `b` segment lists; concatenating a
    row's `equal`+`delete` segments reproduces document A exactly, and
    `equal`+`insert` reproduces document B (see `app/diff/render.py`).

    Paginated because a 500-page pair produces tens of thousands of rows, and
    the client virtualizes anyway. `changed_rows` is always returned in full so
    the viewer can offer next/previous-change navigation without having loaded
    every page.
    """
    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})
    if job.changeset is None or job.changeset.view is None:
        raise HTTPException(
            409, {"code": "NOT_READY", "message": "deterministic pass incomplete"}
        )

    view = job.changeset.view
    rows = view.get("rows", [])
    limit = max(1, min(limit, 5000))
    return {
        "rows": rows[offset : offset + limit],
        "offset": offset,
        "limit": limit,
        "total": len(rows),
        "changed_rows": view.get("changed_rows", []),
        "a_pages": view.get("a_pages", []),
        "b_pages": view.get("b_pages", []),
        "doc_a": job.changeset.doc_a.model_dump(),
        "doc_b": job.changeset.doc_b.model_dump(),
        # Whether the overlay view is possible at all: it needs the original
        # file and page geometry, which only the PDF path produces.
        "overlay_available": bool(view.get("a_pages")) and bool(view.get("b_pages")),
    }


@app.get("/v1/comparisons/{job_id}/source/{side}")
def get_source(side: str, job_id: str):
    """The original uploaded file, for the pdf.js overlay view.

    Served from the job's own upload paths rather than from any client-supplied
    path, so this cannot be turned into an arbitrary file read.
    """
    from fastapi.responses import FileResponse

    if side not in {"a", "b"}:
        raise HTTPException(400, {"code": "BAD_SIDE", "message": side})
    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})

    path = job.path_a if side == "a" else job.path_b
    if not path.exists():
        raise HTTPException(
            404, {"code": "NOT_FOUND", "message": "source file no longer available"}
        )
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{path.name}"'},
    )


@app.get("/v1/comparisons/{job_id}/report/stream")
def stream_report(job_id: str, since: int = 0):
    """C24 enrichment as a Server-Sent Events stream.

    Why this exists: enrichment on this hardware runs at ~16 tokens/s, so a
    40-change report takes minutes. Polling `ai_ready` gives the reviewer a
    spinner for all of it and then everything at once. This delivers each
    analysed change the moment it is validated, and the executive summary when
    it lands.

    The stream is a **replay**, not a queue: `since` is an event index and the
    job keeps every event, so a client that reconnects — which browsers do on
    their own — resumes without gaps and without duplicates. That is also why
    two open tabs both work.

    SSE rather than WebSockets deliberately: this is one-way, it is plain HTTP
    so it needs no protocol upgrade through the dev proxy, and `EventSource`
    reconnects by itself.
    """
    import json as _json

    from fastapi.responses import StreamingResponse

    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})

    def events():
        cursor = max(0, since)
        # Retry hint for the browser's own reconnect, and an immediate comment
        # so proxies flush the connection rather than buffering it.
        yield "retry: 3000\n\n"
        idle = 0.0
        while True:
            batch = job.events_since(cursor)
            if batch:
                idle = 0.0
                for event in batch:
                    cursor += 1
                    payload = _json.dumps(event, default=str)
                    yield f"id: {cursor}\nevent: {event.get('type', 'message')}\ndata: {payload}\n\n"
                    if event.get("type") == "done":
                        return
                continue
            if job.status in (JobStatus.FAILED,) and not job.ai_events:
                yield (
                    "event: done\n"
                    f"data: {_json.dumps({'log': job.ai_log, 'failed': True})}\n\n"
                )
                return
            time.sleep(0.25)
            idle += 0.25
            # A comment line keeps the connection alive through proxies that
            # close idle streams, and costs nothing to a client that ignores it.
            if idle >= 15.0:
                idle = 0.0
                yield ": keepalive\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # Nginx and similar buffer streaming responses by default, which
            # defeats the point of streaming entirely.
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/v1/comparisons/{job_id}/report.pdf")
def get_report_pdf(job_id: str, section: str = "changes"):
    """One of the four review surfaces as a PDF download.

    `section` is `changes` | `similarity` | `metadata` | `ai`, matching the
    frontend's tabs. Declared before `/report` so the literal `.pdf` path is
    unambiguous regardless of route-matching order.

    The `ai` section renders an explanatory page when no model entries exist
    rather than 404ing. A download button that returns an error for a state the
    UI already displays calmly ("AI analysis unavailable") reads as a broken
    button; a one-page PDF saying the same thing does not.
    """
    from fastapi.responses import Response

    from .reports import build_report_pdf

    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})
    if job.changeset is None:
        raise HTTPException(
            409, {"code": "NOT_READY", "message": "deterministic pass incomplete"}
        )
    try:
        pdf, filename = build_report_pdf(job.changeset, section)
    except ValueError as exc:
        raise HTTPException(
            400, {"code": "BAD_SECTION", "message": str(exc)}
        ) from exc

    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(pdf)),
        },
    )


@app.get("/v1/comparisons/{job_id}/report")
def get_report(job_id: str, risk: str | None = None) -> dict:
    """C24 AI report entries (plan.md §7.3).

    404 with `AI_UNAVAILABLE` when the model layer produced nothing — the
    frontend treats that as "V4 unavailable", never as "comparison failed",
    because V1–V3 are already rendering from the deterministic ChangeSet.
    """
    job = JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": job_id})
    if job.changeset is None:
        raise HTTPException(
            409, {"code": "NOT_READY", "message": "deterministic pass incomplete"}
        )

    order = {c.change_id: i for i, c in enumerate(job.changeset.changes)}
    entries = [
        {
            "change_id": c.change_id,
            "type": c.type.value,
            "section_path": c.section_path,
            "before": c.before.text,
            "after": c.after.text,
            **c.ai.model_dump(),
        }
        for c in job.changeset.changes
        if c.ai is not None
    ]
    # Highest risk first, document order within a level. A report whose default
    # order is document order asks the reviewer to find the important entries
    # themselves, which is the work this layer exists to remove — and §2.3 names
    # triage as the actual bottleneck.
    rank = {"high": 0, "medium": 1, "low": 2}
    entries.sort(key=lambda e: (rank.get(e["final_risk"], 3), order[e["change_id"]]))
    if risk:
        wanted = {r.strip() for r in risk.split(",")}
        entries = [e for e in entries if e["final_risk"] in wanted]

    if not entries:
        raise HTTPException(
            404,
            {
                "code": "AI_UNAVAILABLE",
                "message": (
                    "No AI entries were produced for this comparison. The "
                    "deterministic ChangeSet is available and complete."
                ),
            },
        )
    summary = job.changeset.ai_summary
    return {
        "entries": entries,
        "total": len(entries),
        "ai_ready": job.ai_ready,
        "summary": summary.model_dump() if summary is not None else None,
        "generation": job.ai_log,
    }


@app.post("/v1/compare-sync", response_model=ChangeSet)
def compare_sync(
    path_a: str = Form(...), path_b: str = Form(...), profile: str = Form("balanced")
) -> ChangeSet:
    """Local convenience endpoint: compare two files already on disk.

    Not part of the production contract - it exists so the CLI and the
    corpus benchmarks can reuse the same code path as the API.
    """
    try:
        return compare_documents(path_a, path_b, profile=profile)
    except Exception as exc:  # noqa: BLE001
        code, status = ERROR_CODES.get(type(exc), ("INTERNAL_ERROR", 500))
        raise HTTPException(status, {"code": code, "message": str(exc)}) from exc
