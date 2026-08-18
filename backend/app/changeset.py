"""The ChangeSet output contract (design_document.md 4.2.7).

This is what the API returns and what the frontend renders. The `ai` field
is deliberately nullable: the ChangeSet is complete and useful without it,
so an LLM outage degrades the product to a very good deterministic diff tool
rather than breaking it.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChangeType(str, Enum):
    INSERT = "insert"
    DELETE = "delete"
    REPLACE = "replace"
    MOVE = "move"
    MOVE_WITH_EDIT = "move_with_edit"
    MOVE_UNCERTAIN = "move_uncertain"
    FORMAT_ONLY = "format_only"
    TABLE_CHANGE = "table_change"
    IMAGE_CHANGE = "image_change"
    STRUCTURE_CHANGE = "structure_change"
    CODE_SEMANTIC = "code_semantic"
    CODE_FORMAT_ONLY = "code_format_only"
    METADATA_CHANGE = "metadata_change"


class FormatSubtype(str, Enum):
    FONT = "font_change"
    SIZE = "size_change"
    EMPHASIS = "emphasis_change"
    COLOR = "color_change"
    ALIGNMENT = "alignment_change"
    SPACING = "spacing_change"
    LIST_MARKER = "list_marker_change"
    CASE = "case_change"


# Similarity cost per change type (design_document.md 4.7.1). Moves and
# format-only changes are deliberately cheap: a reordered document is not
# 50% different, and scoring it that way is how similarity loses user trust.
CHANGE_COST: dict[ChangeType, float] = {
    ChangeType.INSERT: 1.0,
    ChangeType.DELETE: 1.0,
    ChangeType.REPLACE: 1.0,
    ChangeType.MOVE: 0.15,
    ChangeType.MOVE_WITH_EDIT: 1.0,
    ChangeType.MOVE_UNCERTAIN: 0.15,
    ChangeType.FORMAT_ONLY: 0.05,
    ChangeType.TABLE_CHANGE: 1.0,
    ChangeType.IMAGE_CHANGE: 1.0,
    ChangeType.STRUCTURE_CHANGE: 0.5,
    ChangeType.CODE_SEMANTIC: 1.0,
    ChangeType.CODE_FORMAT_ONLY: 0.02,
    ChangeType.METADATA_CHANGE: 0.0,
}

#: Change types the AI layer never sees (§4.5.4 L7 — format-only is floor `low`
#: and the model is not invoked at all). Filtering here rather than in the prompt
#: is deliberate: it is a code-level guarantee, not an instruction the model
#: could ignore.
NON_MATERIAL_TYPES = frozenset(
    {
        ChangeType.FORMAT_ONLY,
        ChangeType.CODE_FORMAT_ONLY,
        ChangeType.METADATA_CHANGE,
    }
)


class Side(BaseModel):
    block_ids: list[str] = Field(default_factory=list)
    text: str = ""
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    order: int | None = None


class TokenOp(BaseModel):
    op: str  # equal | insert | delete
    text: str


class Signals(BaseModel):
    """Deterministic signals (C19). Populated in P3 for the semantic ones;
    the surface ones are available from P1."""

    surface_similarity: float | None = None
    semantic_similarity: float | None = None
    numeric_changed: bool = False
    numbers_before: list[float] = Field(default_factory=list)
    numbers_after: list[float] = Field(default_factory=list)
    negation_changed: bool = False
    obligation_modal_changed: bool = False
    entity_changed: bool = False
    provenance_a: str | None = None
    provenance_b: str | None = None
    # --- C19 detail (design_document.md §4.4.4) ---------------------------
    numeric_deltas: list[dict[str, Any]] = Field(default_factory=list)
    max_abs_pct_change: float | None = None
    monetary_changed: bool = False
    obligation_direction: str | None = None
    entity_deltas: list[dict[str, str]] = Field(default_factory=list)
    entity_method: str | None = None
    cross_producer: bool = False

    def divergence_quadrant(self) -> str | None:
        """§4.4.3. The high-surface / low-semantic quadrant is the one a
        character diff cannot surface and where reviewer time is most often
        lost — "shall" -> "shall not", "30" -> "45"."""
        if self.semantic_similarity is None or self.surface_similarity is None:
            return None
        hi_surface = self.surface_similarity >= 0.70
        hi_semantic = self.semantic_similarity >= 0.85
        if hi_surface and not hi_semantic:
            return "surgical_semantic_edit"
        if not hi_surface and hi_semantic:
            return "editorial_rewrite"
        if hi_surface and hi_semantic:
            return "trivial_edit"
        return "wholesale_replacement"


class EvidenceQuote(BaseModel):
    change_id: str
    side: str  # before | after
    quote: str


class AIEntry(BaseModel):
    """§4.5.1. Populated asynchronously by C24; nullable by design.

    `final_risk`, `rule_risk_floor` and `verification_status` are set by the
    deterministic layers, never by the model.
    """

    change_description: str = ""
    impact_analysis: str = ""
    impact_dimensions: list[str] = Field(default_factory=list)
    risk_level: str = "low"
    risk_rationale: str = ""
    recommendation: str = ""
    recommendation_type: str = "no_action"
    evidence_change_ids: list[str] = Field(default_factory=list)
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    # deterministic, not model-supplied
    rule_risk_floor: str = "low"
    floor_reasons: list[str] = Field(default_factory=list)
    final_risk: str = "low"
    #: verified   — quotes and numbers are grounded AND an NLI model entailed
    #:              the claims (Layer 4)
    #: grounded   — every deterministic grounding check passed; entailment did
    #:              not run, usually because no NLI model is configured
    #: unverified — nothing was checked (a floor-only entry makes no claims)
    #: failed     — a grounding or entailment check rejected the entry
    verification_status: str = "unverified"
    #: Why this entry has (or lacks) prose. `abstained` alone cannot express it:
    #: a change the model declined to assess and a change the model never saw
    #: both arrive with `abstained=True`, and the UI rendered both as
    #: "insufficient context to assess" — which reads as the tool failing on 265
    #: of 270 changes when the truth is that the budget stopped at 5.
    #:
    #: analysed    — the model wrote this entry
    #: abstained   — the model saw it and declined to assess it
    #: deferred    — not sent to the model; `LLM_MAX_ENRICHED` was reached
    #: unavailable — no model was configured, or generation failed
    analysis_state: str = "analysed"
    validation_failures: list[str] = Field(default_factory=list)
    entailment_verdict: str | None = None


class KeyFinding(BaseModel):
    finding: str = ""
    #: Always non-empty and always real ids — `summary.build_summary` drops a
    #: finding whose citations do not resolve, because an uncitable finding
    #: cannot be checked and the evidence chain is what makes this layer
    #: trustworthy at all.
    change_ids: list[str] = Field(default_factory=list)
    risk: str = "low"


class Theme(BaseModel):
    theme: str = ""
    net_effect: str = ""


class AISummary(BaseModel):
    """C24b — the document-level synthesis (`app/ai/summary.py`).

    Answers the three questions a per-change list structurally cannot: what is
    the single most important thing here, which few changes need a human, and
    can this be accepted. Generated from the per-change entries only — never the
    documents — so it inherits the same containment.
    """

    headline: str = ""
    key_findings: list[KeyFinding] = Field(default_factory=list)
    themes: list[Theme] = Field(default_factory=list)
    overall_recommendation: str = ""
    #: Clamped in code to at least the maximum `final_risk` of the entries it
    #: summarises. The model may raise it; it may not lower it.
    overall_risk: str = "low"
    reviewer_effort: str = "full_review"
    #: Deterministic clause-type counts from `risk.classify_clause`, not the
    #: model's own tally.
    theme_counts: dict[str, int] = Field(default_factory=dict)
    analysed_count: int = 0
    total_changes: int = 0


class Change(BaseModel):
    change_id: str
    type: ChangeType
    granularity: str = "block"
    before: Side = Field(default_factory=Side)
    after: Side = Field(default_factory=Side)
    token_ops: list[TokenOp] = Field(default_factory=list)
    format_subtypes: list[FormatSubtype] = Field(default_factory=list)
    section_path: list[str] = Field(default_factory=list)
    signals: Signals = Field(default_factory=Signals)
    #: C20 (design_document.md §4.2.7): {category, confidence, method}.
    #: Confidence is isotonically calibrated — see benchmarks/c20_classifier.md.
    classification: dict[str, Any] = Field(default_factory=dict)
    move_distance: int | None = None
    ai: AIEntry | None = None

    def cost(self) -> float:
        return CHANGE_COST[self.type]

    def is_material(self) -> bool:
        """Whether this change reaches the AI layer (§4.5.5 change filter)."""
        return self.type not in NON_MATERIAL_TYPES


class SimilarityComponents(BaseModel):
    textual: float | None = None
    structural: float | None = None
    semantic: float | None = None
    formatting: float | None = None


class Similarity(BaseModel):
    overall: float
    components: SimilarityComponents = Field(default_factory=SimilarityComponents)
    profile: str = "balanced"
    weights: dict[str, float] = Field(default_factory=dict)
    interpretation: str = ""


class MetadataDiff(BaseModel):
    field: str
    value_a: Any = None
    value_b: Any = None
    change_class: str = "notable"  # expected | notable | significant | forensic


class DocRef(BaseModel):
    doc_id: str
    filename: str | None = None
    source_format: str | None = None


class ChangeSet(BaseModel):
    changeset_id: str
    doc_a: DocRef
    doc_b: DocRef
    similarity: Similarity
    metadata_diff: list[MetadataDiff] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    changes: list[Change] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    complete: bool = True
    engine_version: str = "0.1.0"
    #: C24b executive summary. `None` until enrichment produces one, and `None`
    #: forever if no model is configured — a report without a summary is a
    #: complete report.
    ai_summary: AISummary | None = None
    #: The full side-by-side rendering (app/diff/render.py). Large — often far
    #: larger than the change list — so the API serves it from its own paginated
    #: endpoint and strips it from the job-status payload.
    view: dict[str, Any] | None = Field(default=None, repr=False)

    def recompute_stats(self) -> None:
        by_type: dict[str, int] = {}
        by_risk: dict[str, int] = {}
        for c in self.changes:
            by_type[c.type.value] = by_type.get(c.type.value, 0) + 1
            if c.ai is not None:
                by_risk[c.ai.final_risk] = by_risk.get(c.ai.final_risk, 0) + 1
        self.stats = {
            "total": len(self.changes),
            "material": sum(1 for c in self.changes if c.is_material()),
            "by_type": by_type,
            "by_risk": by_risk,
        }

    def material_changes(self) -> list[Change]:
        return [c for c in self.changes if c.is_material()]

    def by_id(self) -> dict[str, Change]:
        return {c.change_id: c for c in self.changes}
