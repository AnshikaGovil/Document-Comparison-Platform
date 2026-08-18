"""C28 - Pipeline orchestrator.

In-process for local execution: plan.md excludes Docker/K8s/CI from this
implementation, so the Redis Streams consumer-group design in
design_document.md 8.2 is represented here by a thread-pool job runner with
the same stage boundaries and the same idempotency contract.

The two-phase emission from design_document.md 5.2 is preserved and is the
most important behaviour here: the deterministic ChangeSet is persisted and
made available BEFORE any AI enrichment begins, so an LLM outage degrades
the product rather than breaking it.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .changeset import ChangeSet, DocRef
from .detect import (
    CorruptDocumentError,
    EncryptedDocumentError,
    UnsupportedFormatError,
)
from .diff.engine import diff_documents
from .metadata import compare_metadata
from .ndm import NDM
from .parsers import parse
from .similarity import score as score_similarity

MAX_PAGES = 1000  # design_document.md assumption A2


class JobStatus(str, Enum):
    QUEUED = "queued"
    PARSING = "parsing"
    DIFFING = "diffing"
    SCORING = "scoring"
    ENRICHING = "enriching"
    COMPLETE = "complete"
    FAILED = "failed"
    PARTIAL = "partial"


@dataclass
class Job:
    job_id: str
    path_a: Path
    path_b: Path
    profile: str = "balanced"
    status: JobStatus = JobStatus.QUEUED
    stage: str = "queued"
    pct: int = 0
    deterministic_ready: bool = False
    ai_ready: bool = False
    changeset: ChangeSet | None = None
    error: dict[str, str] | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    timings: dict[str, float] = field(default_factory=dict)
    #: §4.5.4 Layer 8 observability — prompt hash, model, token counts,
    #: validation and entailment outcomes for this job's enrichment pass.
    ai_log: dict[str, Any] = field(default_factory=dict)
    #: Append-only log of enrichment events, for the streaming endpoint.
    #:
    #: A list with an index cursor rather than a queue, deliberately. Enrichment
    #: runs in a `ThreadPoolExecutor` worker and the HTTP response is served
    #: elsewhere, so a queue would have to bridge those two — and a queue is
    #: consumed, which means a client that connects late, reconnects, or opens a
    #: second tab gets nothing. Appending lets every reader replay from event 0
    #: and makes the stream idempotent, which is what an SSE client needs when
    #: the browser reconnects it.
    ai_events: list[dict[str, Any]] = field(default_factory=list)
    _events_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def emit(self, event: dict[str, Any]) -> None:
        with self._events_lock:
            self.ai_events.append(event)

    def events_since(self, index: int) -> list[dict[str, Any]]:
        with self._events_lock:
            return self.ai_events[index:]


class ScannedDocumentError(ValueError):
    """Maps to SCANNED_DOCUMENT (design_document.md Appendix B)."""


class DocumentTooLargeError(ValueError):
    """Maps to DOCUMENT_TOO_LARGE."""


ERROR_CODES = {
    ScannedDocumentError: ("SCANNED_DOCUMENT", 422),
    DocumentTooLargeError: ("DOCUMENT_TOO_LARGE", 413),
    UnsupportedFormatError: ("UNSUPPORTED_FORMAT", 415),
    CorruptDocumentError: ("CORRUPT_DOCUMENT", 422),
    EncryptedDocumentError: ("ENCRYPTED_DOCUMENT", 422),
    FileNotFoundError: ("CORRUPT_DOCUMENT", 422),
}


def compare_documents(
    path_a: str | Path,
    path_b: str | Path,
    *,
    profile: str = "balanced",
) -> ChangeSet:
    """Synchronous deterministic comparison. The unit under test."""
    path_a, path_b = Path(path_a), Path(path_b)

    doc_a: NDM = parse(path_a)
    doc_b: NDM = parse(path_b)

    for doc in (doc_a, doc_b):
        if doc.metadata.page_count and doc.metadata.page_count > MAX_PAGES:
            raise DocumentTooLargeError(
                f"{doc.metadata.filename}: {doc.metadata.page_count} pages "
                f"exceeds the {MAX_PAGES}-page limit"
            )

    # Short-circuit: identical content hashes cannot differ in CONTENT.
    # Metadata still can (filename, timestamps, custom properties), and it is
    # reported on its own channel - so the short-circuit skips diffing, not
    # metadata comparison.
    if doc_a.metadata.sha256 and doc_a.metadata.sha256 == doc_b.metadata.sha256:
        cs = ChangeSet(
            changeset_id=_changeset_id(doc_a, doc_b, profile),
            doc_a=_ref(doc_a),
            doc_b=_ref(doc_b),
            similarity=score_similarity(doc_a, doc_b, [], profile),
            metadata_diff=compare_metadata(doc_a, doc_b),
            changes=[],
        )
        # Still build V1. Skipping the diff is not a reason to skip the *view*:
        # without it `/view` answers 409 and the viewer reports "the side-by-side
        # view is not available for this comparison", which reads as a failure
        # rather than as the correct answer of zero changes. Every row comes back
        # `equal`, so both documents render in full with nothing highlighted.
        from .diff.render import build_document_view

        cs.view = build_document_view(doc_a, doc_b, []).as_dict()
        cs.recompute_stats()
        return cs

    changes = diff_documents(doc_a, doc_b)

    # Reconcile the change list against the word matching the viewer paints from,
    # *before* anything downstream reads it. The order matters in three ways:
    # the AI layer never analyses a change the viewer does not show, the
    # similarity score is not charged for a re-segmentation artifact, and the
    # enrichment pass — by far the most expensive stage — is given less to do.
    # See `diff/reconcile.py` for what is dropped and why it is safe.
    from .diff.reconcile import reconcile_changes

    changes, reconciled_out = reconcile_changes(doc_a, doc_b, changes)

    changes.extend(_image_changes(path_a, path_b, doc_a, doc_b, len(changes)))

    # C22b — the semantic component. Runs before scoring because E feeds the
    # composite. Degrades to "E omitted, weight redistributed" when no embedding
    # model is present; that is the documented CPU profile, not a failure.
    from .semantic import annotate_semantic_similarity

    _, semantic_warning = annotate_semantic_similarity(changes)

    # C20 runs in the deterministic phase, before the two-phase boundary: the
    # category and its calibrated confidence are available to V1 immediately and
    # do not wait on the model layer.
    from .classifier import classify_changeset

    classify_changeset(changes)

    similarity = score_similarity(doc_a, doc_b, changes, profile)
    meta_diff = compare_metadata(doc_a, doc_b)

    cs = ChangeSet(
        changeset_id=_changeset_id(doc_a, doc_b, profile),
        doc_a=_ref(doc_a),
        doc_b=_ref(doc_b),
        similarity=similarity,
        metadata_diff=meta_diff,
        changes=changes,
        warnings=doc_a.warnings + doc_b.warnings
        + ([semantic_warning] if semantic_warning else []),
    )

    # The side-by-side view (V1). Built here rather than on demand because it
    # needs the parsed NDMs, which do not outlive this function.
    from .diff.render import build_document_view

    cs.view = build_document_view(doc_a, doc_b, changes).as_dict()

    cs.recompute_stats()
    # Recorded after `recompute_stats`, which rebuilds the dict from the changes
    # that survived. Reported rather than silent: a reviewer comparing this
    # change count against a previous run deserves to know the difference is a
    # reconciliation, not a missed edit.
    if reconciled_out:
        cs.stats["reconciled_out"] = len(reconciled_out)
    return cs


def _image_changes(
    path_a: Path, path_b: Path, doc_a: NDM, doc_b: NDM, start: int
) -> list:
    """C17 — embedded-image comparison (design_document.md 4.3).

    PDF-only and best-effort. Never raises: an unreadable image stream must
    degrade the image panel, not fail the whole comparison.
    """
    from .changeset import Change, ChangeType, Side

    if doc_a.source_format.value != "pdf" or doc_b.source_format.value != "pdf":
        return []
    try:
        from .images import compare_documents_images

        findings = compare_documents_images(path_a, path_b)
    except Exception as exc:  # noqa: BLE001
        doc_a.warnings.append(f"image comparison unavailable: {exc}")
        return []

    out = []
    for n, f in enumerate(findings):
        out.append(
            Change(
                change_id=f"chg_{start + n:04d}",
                type=ChangeType.IMAGE_CHANGE,
                granularity="image",
                before=Side(
                    block_ids=[f["asset_a"]] if f.get("asset_a") else [],
                    text=(
                        f"{f['kind']}: image {f.get('asset_a', '-')} "
                        f"(page {f.get('page_a', '?')})"
                    ),
                ),
                after=Side(
                    block_ids=[f["asset_b"]] if f.get("asset_b") else [],
                    text=(
                        f"{f['kind']}: image {f.get('asset_b', '-')} "
                        f"(page {f.get('page_b', '?')})"
                    ),
                ),
            )
        )
    return out


def _ref(doc: NDM) -> DocRef:
    return DocRef(
        doc_id=doc.doc_id,
        filename=doc.metadata.filename,
        source_format=doc.source_format.value,
    )


def _changeset_id(doc_a: NDM, doc_b: NDM, profile: str) -> str:
    """Content-addressed (principle P3): re-submitting the same pair is free."""
    key = f"{doc_a.doc_id}:{doc_b.doc_id}:{profile}:0.1.0"
    return "cs_" + hashlib.sha256(key.encode()).hexdigest()[:24]


class JobStore:
    """In-memory job registry with a thread-pool runner."""

    def __init__(self, max_workers: int = 4) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._by_content: dict[str, str] = {}

    def submit(self, path_a: Path, path_b: Path, profile: str = "balanced") -> Job:
        job = Job(job_id="cmp_" + uuid.uuid4().hex[:20], path_a=path_a,
                  path_b=path_b, profile=profile)
        with self._lock:
            self._jobs[job.job_id] = job
        self._pool.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def _run(self, job: Job) -> None:
        t0 = time.time()
        try:
            job.status = JobStatus.PARSING
            job.stage, job.pct = "parsing", 15
            cs = compare_documents(job.path_a, job.path_b, profile=job.profile)
            job.timings["deterministic_s"] = round(time.time() - t0, 3)

            job.changeset = cs
            job.status = JobStatus.SCORING
            job.stage, job.pct = "scoring", 80

            # --- two-phase emission boundary -------------------------------
            # design_document.md 5.2. Everything above is deterministic and is
            # available to the user NOW. V1/V2/V3 render off this; only V4
            # waits. If enrichment below fails, dies, or is disabled, the user
            # still has a complete diff tool - that is the whole point of the
            # split, and it is why enrichment is wrapped in its own try.
            job.deterministic_ready = True
            job.status = JobStatus.ENRICHING
            job.stage, job.pct = "enriching", 85

            self._enrich(job, cs)

            job.status = JobStatus.COMPLETE
            job.stage, job.pct = "complete", 100
        except Exception as exc:  # noqa: BLE001 - surfaced as a structured error
            code, _ = ERROR_CODES.get(type(exc), ("INTERNAL_ERROR", 500))
            job.status = JobStatus.FAILED
            job.stage = "failed"
            job.error = {"code": code, "message": str(exc)}
        finally:
            job.finished_at = time.time()

    def _enrich(self, job: Job, cs: ChangeSet) -> None:
        """C24 enrichment. Isolated so that no failure here can lose the diff.

        design_document.md 5.2 and 4.5.4 L6: the user always sees what changed;
        they may lose the interpretation. An exception in this method must
        therefore never propagate to the job's failure path.
        """
        t0 = time.time()
        try:
            from .ai.report import enrich_changeset

            _, gen_log = enrich_changeset(cs, on_event=job.emit)
            job.ai_log = gen_log.as_dict()
            job.timings["enrichment_s"] = round(time.time() - t0, 3)
            # ai_ready is honest: true only when the model actually produced
            # interpretations, not merely when the stage ran. The frontend gates
            # V4 on this, and a badge that lies is worse than an absent one.
            job.ai_ready = gen_log.entries_generated > 0
        except Exception as exc:  # noqa: BLE001
            job.ai_ready = False
            job.ai_log = {"errors": [str(exc)]}
            cs.warnings.append(f"AI_UNAVAILABLE: enrichment failed ({exc})")
        finally:
            # The stream must always terminate, including on the failure path.
            # Without this an SSE client waits for a `done` that never arrives
            # and shows a spinner forever — the exact failure the streaming
            # endpoint exists to remove.
            if not any(e.get("type") == "done" for e in job.events_since(0)):
                job.emit({"type": "done", "log": job.ai_log})


JOB_STORE = JobStore()
