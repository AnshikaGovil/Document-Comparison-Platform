"""C24 — report generation flow (`design_document.md` §4.5.5).

    ChangeSet -> filter -> risk floor -> RAG -> batch -> LLM -> validate
              -> regenerate (max 1) -> entail (sampled) -> assemble

Two properties are non-negotiable and are enforced here rather than assumed:

* **The deterministic ChangeSet is never withheld.** Every failure path in this
  module returns the ChangeSet with `AI_UNAVAILABLE` or a `failed` verification
  badge attached — never an exception to the caller. §5.2, §4.5.4 L6.
* **`final_risk = max(rule_risk_floor, model_risk)`.** Computed after the model
  returns, in `_assemble`. The model can raise risk; it cannot lower it.
"""

from __future__ import annotations

import hashlib
import logging
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import config
from ..changeset import AIEntry, Change, ChangeSet, EvidenceQuote
from ..signals import compute_signals
from . import prompts
from .llm import (
    AnalysisProvider,
    Generation,
    LLMUnavailable,
    free_vram,
    get_provider,
)
from .risk import FloorDecision, apply_floor, risk_floor
from .validator import ValidationReport, repair_quote, validate_entry

log = logging.getLogger(__name__)


@dataclass
class GenerationLog:
    """§4.5.4 Layer 8 — observability. Aggregate groundedness is a tracked SLO,
    not an occasional audit."""

    prompt_version: str = prompts.PROMPT_VERSION
    system_prefix_hash: str = ""
    model: str = ""
    batches: int = 0
    entries_generated: int = 0
    regenerations: int = 0
    validation_failures: int = 0
    #: Quotes trimmed back to their verbatim prefix because the schema's
    #: `QUOTE_MAX_CHARS` cut them off mid-phrase. Counted rather than silent:
    #: a rising number means the cap is too tight for these documents.
    quotes_repaired: int = 0
    #: Entries re-prompted once with the validator's specific complaint
    #: (§4.5.4 L6), and how many of those the second attempt fixed. Kept apart
    #: from `regenerations`, which counts retries after a *truncated* response —
    #: a budget problem, not a grounding one, and conflating them hides both.
    validation_regenerations: int = 0
    validation_recovered: int = 0
    entailment_checked: int = 0
    entailment_failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    #: Size of the policy corpus consulted. 0 means cold start, which is a
    #: supported configuration rather than a degraded one (§4.5.3).
    policy_chunks: int = 0
    #: Material changes left with the deterministic floor because the model
    #: budget was exhausted (`config.LLM_MAX_ENRICHED`). Never silent.
    skipped_for_budget: int = 0
    #: Whether the document-level synthesis was produced (`summary.py`).
    summary_generated: bool = False
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_version": self.prompt_version,
            "system_prefix_hash": self.system_prefix_hash,
            "model": self.model,
            "batches": self.batches,
            "entries_generated": self.entries_generated,
            "regenerations": self.regenerations,
            "validation_failures": self.validation_failures,
            "quotes_repaired": self.quotes_repaired,
            "validation_regenerations": self.validation_regenerations,
            "validation_recovered": self.validation_recovered,
            "entailment_checked": self.entailment_checked,
            "entailment_failed": self.entailment_failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "policy_chunks": self.policy_chunks,
            "skipped_for_budget": self.skipped_for_budget,
            "summary_generated": self.summary_generated,
            "elapsed_s": round(self.elapsed_s, 2),
            "errors": self.errors,
        }


# --------------------------------------------------------------------------
# Filtering and batching
# --------------------------------------------------------------------------


def _batch_by_section(changes: list[Change], size: int) -> list[list[Change]]:
    """Group by section, ~`size` per request (§4.5.5 batching detail).

    Same-section changes share context, which improves coherence — the model
    sees that three changes to §4 are related — and reduces token cost. Groups
    are capped so one oversized section cannot blow the context budget.

    **Short groups are packed together.** A generation costs the same fixed
    overhead — model round trip, grammar compilation, chat template, JSON
    scaffolding — whether it carries one entry or six, so grouping alone turns a
    60-change budget spread over 40 sections into 40 generations where 10 would
    do. Packing merges only **adjacent** groups in document order, so a packed
    batch still holds neighbouring changes; it never merges past `size`, and it
    never splits a section it did not have to split.

    Measured honestly: this is **insurance, not a current speedup**. Every change
    in the present corpus carries an empty `section_path`, so all of them land in
    one group and the packing has nothing to do — `nj_terms_2019-10 → 2021-12`,
    `ca_gtc_2017-04 → 2025-02` and `21CFR11_2019 → 2023` produce identical batch
    layouts before and after it. It bites when section extraction starts
    populating paths, which is exactly when the fragmentation appears.
    """
    by_section: dict[str, list[Change]] = {}
    for c in changes:
        key = " > ".join(c.section_path) or "(no section)"
        by_section.setdefault(key, []).append(c)

    batches: list[list[Change]] = []
    for group in by_section.values():
        for i in range(0, len(group), size):
            chunk = group[i : i + size]
            if batches and len(batches[-1]) + len(chunk) <= size:
                batches[-1].extend(chunk)
            else:
                batches.append(chunk)
    return batches


_FLOOR_RANK = {"high": 0, "medium": 1, "low": 2}


def _apply_budget(
    material: list[Change], floors: dict[str, FloorDecision], budget: int
) -> tuple[list[Change], list[Change]]:
    """Split material changes into the ones the model analyses and the rest.

    Generation cost is linear in changes and this hardware runs at ~16 tok/s,
    so a heavily revised pair is measured in hours rather than minutes. An
    unbounded queue is the wrong default for an interactive tool.

    Selection is by **deterministic risk floor first**, then document order, so
    the budget is spent where the consequence of missing something is highest —
    the floor is computed for every change regardless, and is exactly the signal
    that says which ones matter. Ties keep document order so the result is
    stable across runs.

    Deferred changes are returned rather than discarded: the caller attaches the
    floor to them and records the count, so the report says how many were left
    and why instead of quietly presenting a partial analysis as a complete one.
    """
    if budget <= 0 or len(material) <= budget:
        return material, []

    order = {c.change_id: i for i, c in enumerate(material)}
    ranked = sorted(
        material,
        key=lambda c: (
            _FLOOR_RANK.get(floors[c.change_id].level, 3),
            order[c.change_id],
        ),
    )
    chosen = set(c.change_id for c in ranked[:budget])
    # Restore document order within each group so batching by section still
    # groups neighbours, which is what makes the prompt coherent.
    return (
        [c for c in material if c.change_id in chosen],
        [c for c in material if c.change_id not in chosen],
    )


def _for_prompt(text: str) -> str:
    """One side of a change, bounded for the prompt (`LLM_MAX_SIDE_CHARS`).

    Only the prompt is bounded. The change record, the side-by-side view and the
    validator's grounding pool all keep the full text, so a quote taken from the
    head of a truncated span is still verbatim in the change it cites and still
    validates — a prefix of a substring is a substring.

    The marker is an ellipsis because that is already the one elision the model is
    allowed to echo: `validator._quote_is_grounded` accepts a quote minus a
    trailing ellipsis, so a model that quotes up to the cut is not failed for our
    truncation.
    """
    limit = config.LLM_MAX_SIDE_CHARS
    if not text or limit <= 0 or len(text) <= limit:
        return text
    head = text[:limit]
    cut = head.rfind(" ")
    if cut > limit // 2:
        head = head[:cut]
    return head.rstrip() + " …"


def _serialize(change: Change, floor: FloorDecision) -> dict[str, Any]:
    from .risk import classify_clause

    text = " ".join(filter(None, [change.before.text, change.after.text]))
    return {
        "change_id": change.change_id,
        "type": change.type.value,
        "section_path": change.section_path,
        # The deterministic clause verdict the risk floor already computed.
        # Passing it costs a few tokens and stops the model re-deriving — badly —
        # something the pipeline knows exactly.
        "clause_types": [
            c.replace("_", " ") for c in classify_clause(text, change.section_path)
        ],
        "before_text": _for_prompt(change.before.text),
        "after_text": _for_prompt(change.after.text),
        "signals": change.signals.model_dump(),
        "rule_risk_floor": floor.level,
        "floor_reasons": floor.reasons,
    }


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def enrich_changeset(
    cs: ChangeSet,
    *,
    provider: AnalysisProvider | None = None,
    playbook: str | None = None,
    policy_chunks_for: Any = None,
    seed: int = 0,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[ChangeSet, GenerationLog]:
    """Populate `change.ai` for material changes. Never raises.

    `on_event` receives one dict per milestone — `start`, `entry`, `summary`,
    `done` — as soon as it happens, which is what lets the UI show analysis
    arriving rather than a spinner. Generation is the slow part of the whole
    pipeline, so a large report is minutes of work; the difference between
    watching it fill in and watching a spinner is the difference between a tool
    that feels alive and one that feels hung.

    The callback is best-effort and never allowed to break enrichment: a broken
    listener must not cost the user their analysis.

    The GPU is emptied on both sides of the run (`llm.free_vram`). The release on
    the way out is in a `finally` because it has to survive the failure paths
    too: a report that died holding 3.4 GB of VRAM would make the *next* one slow
    as well, which turns one bad run into a bad session. It is skipped entirely
    when no model ran — on the CPU-only profile there is nothing to release, and
    sweeping anyway would evict the embedding model that the next comparison is
    about to want.
    """
    ran: dict[str, bool] = {}
    try:
        return _enrich(
            cs,
            provider=provider,
            playbook=playbook,
            policy_chunks_for=policy_chunks_for,
            seed=seed,
            on_event=on_event,
            _ran=ran,
        )
    finally:
        if config.LLM_FREE_VRAM_AFTER and ran.get("generation"):
            free_vram()


def _enrich(
    cs: ChangeSet,
    *,
    provider: AnalysisProvider | None = None,
    playbook: str | None = None,
    policy_chunks_for: Any = None,
    seed: int = 0,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    _ran: dict[str, bool] | None = None,
) -> tuple[ChangeSet, GenerationLog]:
    _ran = {} if _ran is None else _ran
    t0 = time.time()
    gl = GenerationLog()

    def emit(event: dict[str, Any]) -> None:
        if on_event is None:
            return
        try:
            on_event(event)
        except Exception:  # noqa: BLE001 - a listener must not break generation
            log.debug("enrichment event listener failed", exc_info=True)
    provider = provider or get_provider()
    gl.model = getattr(provider, "name", "unknown")

    system = prompts.build_system_prompt(playbook)
    gl.system_prefix_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]

    # C23. Absent by default; `retrieve_for_changes` then returns [] and the
    # prompt says so explicitly rather than implying a corpus was consulted.
    if policy_chunks_for is None and config.RAG_ENABLED:
        try:
            from .rag import load_corpus

            retriever = load_corpus()
            if not retriever.is_empty:
                policy_chunks_for = retriever.retrieve_for_changes
                gl.policy_chunks = len(retriever.chunks)
        except Exception as exc:  # noqa: BLE001
            gl.errors.append(f"policy retrieval unavailable: {exc}")

    material = cs.material_changes()

    # --- deterministic signals + risk floor run REGARDLESS of the model -----
    # This is the ordering that makes plan.md R1 survivable: if the model is
    # unavailable, every material change still carries a computed floor, a
    # rationale for it, and a risk level the UI can filter on.
    floors: dict[str, FloorDecision] = {}
    for c in material:
        if c.signals.negation_changed is False and not c.signals.numeric_deltas:
            sig = compute_signals(c.before.text, c.after.text)
            c.signals.negation_changed = sig.negation_changed
            c.signals.numeric_changed = sig.numeric_changed
            c.signals.numeric_deltas = sig.numeric_deltas
            c.signals.max_abs_pct_change = sig.max_abs_pct_change
            c.signals.monetary_changed = sig.monetary_changed
            c.signals.obligation_modal_changed = sig.obligation_modal_changed
            c.signals.obligation_direction = sig.obligation_direction
            c.signals.entity_changed = sig.entity_changed
            c.signals.entity_deltas = sig.entity_deltas
            c.signals.entity_method = sig.entity_method
        else:
            sig = compute_signals(c.before.text, c.after.text)
        floors[c.change_id] = risk_floor(c, sig)

    if not material:
        cs.recompute_stats()
        gl.elapsed_s = time.time() - t0
        return cs, gl

    if not provider.available():
        _attach_floor_only(material, floors, "unavailable")
        cs.warnings.append(
            "AI_UNAVAILABLE: no LLM provider configured; deterministic change "
            "record and rule-based risk floors are complete and unaffected"
        )
        cs.recompute_stats()
        gl.elapsed_s = time.time() - t0
        gl.errors.append("provider unavailable")
        return cs, gl

    # Everything above this line is deterministic and needs no GPU; everything
    # below it is generation. This is the moment to hand the card over — the
    # parse, similarity and image stages have finished with whatever they held,
    # and the report model is about to ask for nearly all of it.
    _ran["generation"] = True
    if config.LLM_FREE_VRAM_BEFORE:
        free_vram(keep=provider)

    changes_by_id = cs.by_id()
    enriched, deferred = _apply_budget(material, floors, config.LLM_MAX_ENRICHED)
    if deferred:
        gl.skipped_for_budget = len(deferred)
        _attach_floor_only(deferred, floors, "deferred")
        # A bare count cannot be acted on. "210 changes were not analysed" and
        # "210 were not analysed, 3 of them floored high" call for very
        # different responses from the reviewer, and the floors are already
        # computed for every change, so naming them costs nothing.
        left = Counter(floors[c.change_id].level for c in deferred)
        unreached = ", ".join(
            f"{left[lvl]} {lvl}" for lvl in ("high", "medium", "low") if left[lvl]
        )
        cs.warnings.append(
            f"AI_BUDGET: {len(deferred)} of {len(material)} material changes "
            f"carry the deterministic risk floor only ({unreached} floor); the "
            f"model analysed the {len(enriched)} highest-risk. Raise "
            f"DOCDIFF_LLM_MAX_ENRICHED to analyse more."
        )

    batches = _batch_by_section(enriched, config.LLM_BATCH_CHANGES)
    gl.batches = len(batches)
    emit({
        "type": "start",
        "total": len(enriched),
        "batches": len(batches),
        "model": gl.model,
        "deferred": len(deferred),
    })
    done = 0

    for batch in batches:
        payload = [_serialize(c, floors[c.change_id]) for c in batch]
        policy = policy_chunks_for(batch) if policy_chunks_for else None
        user = prompts.render_change_batch(
            payload,
            doc_context=f"Comparing {cs.doc_a.filename} to {cs.doc_b.filename}.",
            policy_chunks=policy,
        )

        # Token budget must scale with the batch, or a full batch is truncated
        # mid-JSON and the whole group is lost. Observed with a fixed 1400-token
        # cap: five entries were cut at char 5340. ~460 tokens per entry covers
        # the six prose fields plus a verbatim quote, with a floor for the
        # single-change case.
        budget = min(
            max(config.LLM_MAX_TOKENS, 460 * len(batch) + 256),
            max(1024, config.LLM_N_CTX // 2),
        )
        entries, gen = _generate_with_retry(
            provider, system, user, gl, budget, n_entries=len(batch)
        )
        if entries is None:
            for c in batch:
                _attach_floor_only([c], floors, "unavailable")
            done += len(batch)
            emit({"type": "progress", "done": done, "total": len(enriched)})
            continue

        gl.prompt_tokens += gen.prompt_tokens if gen else 0
        gl.completion_tokens += gen.completion_tokens if gen else 0
        reports = _assemble(batch, entries, floors, changes_by_id, gl)

        _regenerate_failed(
            batch, reports, floors, changes_by_id, gl,
            provider=provider, system=system, doc_context=cs, policy=policy,
        )

        # Emit as soon as the batch is assembled and validated, so the reader
        # sees analysed changes at the pace they are produced.
        for c in batch:
            if c.ai is not None:
                emit({"type": "entry", "entry": _entry_payload(c)})
        done += len(batch)
        emit({"type": "progress", "done": done, "total": len(enriched)})

    # The document-level synthesis. Generated last of the *generated* work
    # because it reads the entries, not the documents — see `summary.py`.
    summary = None
    try:
        from .summary import build_summary

        summary = build_summary(cs, provider, playbook=playbook)
        if summary is not None:
            cs.ai_summary = summary
            gl.summary_generated = True
            emit({"type": "summary", "summary": summary.model_dump()})
    except Exception as exc:  # noqa: BLE001 - a summary is an addition, never a gate
        gl.errors.append(f"summary unavailable: {exc}")

    # The summary is the last thing the generative model is asked for, so this is
    # where the card comes back. Entailment (Layer 4) runs *after* the release
    # rather than before it: DeBERTa-large is a second model, and the two were
    # previously resident at the same time on a machine Step 0 measured at ~3 GB
    # free RAM. Nothing in the summary depends on entailment verdicts — it reads
    # `final_risk` and the descriptions — so the order is free to change.
    if config.LLM_FREE_VRAM_AFTER:
        free_vram()

    _run_entailment(material, changes_by_id, gl, seed=seed)

    cs.recompute_stats()
    gl.elapsed_s = time.time() - t0
    emit({"type": "done", "log": gl.as_dict()})
    return cs, gl


def _entry_payload(change: Change) -> dict[str, Any]:
    """One entry in the same shape `GET /report` returns, so a streaming client
    and a polling client parse identical objects."""
    return {
        "change_id": change.change_id,
        "type": change.type.value,
        "section_path": change.section_path,
        "before": change.before.text,
        "after": change.after.text,
        **change.ai.model_dump(),
    }


def _generate_with_retry(
    provider: AnalysisProvider,
    system: str,
    user: str,
    gl: GenerationLog,
    max_tokens: int,
    n_entries: int = 1,
) -> tuple[list[dict[str, Any]] | None, Generation | None]:
    """One generation plus, on truncation, one retry at a larger budget.

    A grammar-constrained generation cannot be *malformed*, but it can be
    *truncated* — the sampler is still bounded by max_tokens, and a cut-off
    document is unparseable JSON. That is a budget problem, not a model problem,
    so the retry raises the ceiling rather than re-prompting.
    """
    for attempt in range(2):
        budget = max_tokens if attempt == 0 else min(
            max_tokens * 2, max(1024, config.LLM_N_CTX - 1024)
        )
        try:
            gen = provider.generate_json(
                system, user, prompts.schema_for_batch(n_entries), max_tokens=budget
            )
            data = gen.parsed()
            return list(data.get("entries", [])), gen
        except LLMUnavailable as exc:
            gl.errors.append(str(exc))
            return None, None
        except Exception as exc:
            if attempt == 0:
                gl.regenerations += 1
                continue
            gl.errors.append(f"unparseable generation: {exc}")
            return None, None
    return None, None


def _assemble(
    batch: list[Change],
    raw_entries: list[dict[str, Any]],
    floors: dict[str, FloorDecision],
    changes_by_id: dict[str, Change],
    gl: GenerationLog,
    *,
    retry: bool = False,
) -> dict[str, ValidationReport]:
    """Attach one entry per change, and return the verdict for each.

    The verdicts are returned rather than discarded because L6 needs them: a
    regeneration prompt is only useful if it can say *what* was wrong, and
    `ValidationReport.feedback()` is that text.

    `retry=True` suppresses the counters so a second attempt does not re-count
    an entry the first attempt already counted.
    """
    by_change_id = {e.get("change_id"): e for e in raw_entries if e.get("change_id")}
    reports: dict[str, ValidationReport] = {}

    for change in batch:
        floor = floors[change.change_id]
        raw = by_change_id.get(change.change_id)
        if raw is None:
            _attach_floor_only([change], floors, "unavailable")
            continue

        entry = AIEntry(
            change_description=raw.get("change_description", ""),
            impact_analysis=raw.get("impact_analysis", ""),
            impact_dimensions=_real_dimensions(raw.get("impact_dimensions")),
            risk_level=str(raw.get("risk_level", "low")),
            risk_rationale=raw.get("risk_rationale", ""),
            recommendation=raw.get("recommendation", ""),
            recommendation_type=raw.get("recommendation_type", "no_action"),
            evidence_change_ids=list(raw.get("evidence_change_ids", [])),
            evidence_quotes=[
                EvidenceQuote(
                    change_id=q.get("change_id", change.change_id),
                    side=q.get("side", "after"),
                    quote=q.get("quote", ""),
                )
                for q in raw.get("evidence_quotes", [])
            ],
            policy_refs=list(raw.get("policy_refs", [])),
            confidence=float(raw.get("confidence", 0.0) or 0.0),
            abstained=bool(raw.get("abstained", False)),
            analysis_state=(
                "abstained" if bool(raw.get("abstained", False)) else "analysed"
            ),
            rule_risk_floor=floor.level,
            floor_reasons=floor.reasons,
        )

        _repair_quotes(entry, changes_by_id, gl)

        report: ValidationReport = validate_entry(entry, changes_by_id)
        reports[change.change_id] = report
        if not report.ok:
            if not retry:
                gl.validation_failures += 1
            entry.validation_failures = report.failures
            # §4.5.4 L6: ship with confidence 0 and a `failed` badge — and the
            # deterministic change record is still displayed. The user always
            # sees what changed; they may lose the interpretation.
            entry.confidence = 0.0
            entry.verification_status = "failed"
        else:
            # Every deterministic grounding check passed. Calling that
            # "unverified" throws away the only verification that actually ran:
            # entailment (Layer 4) needs an NLI model that is not configured
            # here, so on a real report *every* correct entry wore a grey
            # "Unverified" badge. `_run_entailment` still upgrades this to
            # `verified` or drops it to `failed` when the model is present.
            entry.verification_status = "grounded"

        # Layer 7. The model can raise; it cannot lower.
        entry.final_risk = apply_floor(entry.risk_level, floor)
        change.ai = entry
        if not retry:
            gl.entries_generated += 1

    return reports


#: A model asked for a list of affected dimensions sometimes answers the question
#: rather than leaving the list empty, and `["none"]` renders as a chip labelled
#: "none" on every entry — visual noise that says nothing. An empty list already
#: means "no dimension applies" and the UI omits the row entirely.
_EMPTY_DIMENSIONS = {"none", "n/a", "na", "not applicable", "-", ""}


def _real_dimensions(raw: Any) -> list[str]:
    return [
        d for d in (str(x).strip() for x in (raw or []))
        if d.casefold() not in _EMPTY_DIMENSIONS
    ]


def _regenerate_failed(
    batch: list[Change],
    reports: dict[str, ValidationReport],
    floors: dict[str, FloorDecision],
    changes_by_id: dict[str, Change],
    gl: GenerationLog,
    *,
    provider: AnalysisProvider,
    system: str,
    doc_context: ChangeSet,
    policy: list[dict[str, str]] | None,
) -> None:
    """§4.5.4 L6 — one re-prompt carrying the validator's specific complaint.

    The module docstring has always described this step; until now it did not
    exist, and `ValidationReport.feedback()` — written precisely to supply the
    text — had no caller. A failing entry went straight to `confidence 0.0`
    without ever being told what was wrong.

    Two properties keep it from being a cost or a correctness problem:

    * **One extra generation per batch, not per entry.** Every failed change in
      the batch is re-prompted together. Generation is the bottleneck at ~16
      tok/s, so a per-entry retry on a bad batch would double the report's
      runtime; this bounds it at one additional call.
    * **The retry can only improve an entry.** A regenerated entry replaces the
      original *only if it validates*. If the second attempt is also ungrounded
      the first is restored, so a retry never turns a near-miss into a worse
      answer, and never turns a `failed` badge into a false `grounded` one.
    """
    failed = [c for c in batch if not reports.get(c.change_id, ValidationReport()).ok]
    if not failed or not config.LLM_REGENERATE_ON_FAILURE:
        return

    corrections = {c.change_id: reports[c.change_id].failures for c in failed}
    user = prompts.render_change_batch(
        [_serialize(c, floors[c.change_id]) for c in failed],
        doc_context=(
            f"Comparing {doc_context.doc_a.filename} to {doc_context.doc_b.filename}."
        ),
        policy_chunks=policy,
        corrections=corrections,
    )
    budget = min(
        max(config.LLM_MAX_TOKENS, 460 * len(failed) + 256),
        max(1024, config.LLM_N_CTX // 2),
    )

    before = {c.change_id: c.ai for c in failed}
    gl.validation_regenerations += len(failed)
    entries, gen = _generate_with_retry(
        provider, system, user, gl, budget, n_entries=len(failed)
    )
    if entries is None:
        return

    gl.prompt_tokens += gen.prompt_tokens if gen else 0
    gl.completion_tokens += gen.completion_tokens if gen else 0
    second = _assemble(failed, entries, floors, changes_by_id, gl, retry=True)

    for c in failed:
        if second.get(c.change_id, ValidationReport(ok=False)).ok:
            gl.validation_recovered += 1
        else:
            c.ai = before[c.change_id]


def _repair_quotes(
    entry: AIEntry, changes_by_id: dict[str, Change], gl: GenerationLog
) -> None:
    """Trim quotes the length cap cut off mid-phrase (`validator.repair_quote`).

    Runs before validation, so what is validated is also what is displayed —
    repairing after the verdict would leave a `failed` badge above a quote that
    is now verbatim.
    """
    for q in entry.evidence_quotes:
        change = changes_by_id.get(q.change_id)
        if change is None:
            continue
        source = change.before.text if q.side == "before" else change.after.text
        fixed = repair_quote(q.quote, source)
        if fixed is not None and fixed != q.quote:
            q.quote = fixed
            gl.quotes_repaired += 1


def _attach_floor_only(
    changes: list[Change],
    floors: dict[str, FloorDecision],
    state: str = "unavailable",
) -> None:
    """The degraded entry: deterministic risk, no interpretation.

    Deliberately not left as `ai = None`. A UI that shows "no analysis" for a
    liability-cap change is worse than one that shows "high risk, from rule:
    limitation of liability clause touched" with no prose.
    """
    for c in changes:
        floor = floors.get(c.change_id)
        if floor is None:
            continue
        c.ai = AIEntry(
            change_description="",
            impact_analysis="",
            risk_level=floor.level,
            risk_rationale="; ".join(floor.reasons),
            recommendation_type="review" if floor.level != "low" else "no_action",
            evidence_change_ids=[c.change_id],
            confidence=0.0,
            abstained=True,
            analysis_state=state,
            rule_risk_floor=floor.level,
            floor_reasons=floor.reasons,
            final_risk=floor.level,
            verification_status="unverified",
        )


# --------------------------------------------------------------------------
# Layer 4 — entailment sampling
# --------------------------------------------------------------------------


def _run_entailment(
    material: list[Change],
    changes_by_id: dict[str, Change],
    gl: GenerationLog,
    *,
    seed: int = 0,
) -> None:
    """Sampling policy from §4.5.4: 100% high / 25% medium / 5% low.

    High-risk claims are what users act on, so they are never sampled out.
    """
    if not config.NLI_ENABLED:
        return
    try:
        from .entailment import verify_entry, available as nli_available
    except Exception:  # pragma: no cover
        return
    if not nli_available():
        return

    rng = random.Random(seed)
    rates = {
        "high": config.NLI_SAMPLE_HIGH,
        "medium": config.NLI_SAMPLE_MEDIUM,
        "low": config.NLI_SAMPLE_LOW,
    }

    for c in material:
        entry = c.ai
        if entry is None or entry.abstained or entry.verification_status == "failed":
            continue
        if rng.random() > rates.get(entry.final_risk, 0.05):
            continue
        gl.entailment_checked += 1
        verdict = verify_entry(entry, changes_by_id)
        entry.entailment_verdict = verdict
        if verdict in {"entailed", "partially_entailed"}:
            entry.verification_status = "verified"
        else:
            entry.verification_status = "failed"
            entry.confidence = min(entry.confidence, 0.3)
            gl.entailment_failed += 1
