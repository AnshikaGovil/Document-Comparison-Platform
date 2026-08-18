/**
 * Types mirroring the backend contract (plan.md §7.3, design_document.md §4.2.7).
 *
 * plan.md FE-API-1 calls for generating these from the OpenAPI spec via
 * `openapi-typescript` in CI so drift becomes a build failure. That belongs to
 * the CI setup which this execution phase excludes, so they are hand-written
 * here and `npm run typecheck` is the guard. `scripts/export_openapi.py` on the
 * backend emits the spec these must match.
 */

export type JobStatus =
  | 'queued'
  | 'parsing'
  | 'diffing'
  | 'scoring'
  | 'enriching'
  | 'complete'
  | 'failed'
  | 'partial'

export type ChangeType =
  | 'insert'
  | 'delete'
  | 'replace'
  | 'move'
  | 'move_with_edit'
  | 'move_uncertain'
  | 'format_only'
  | 'table_change'
  | 'image_change'
  | 'structure_change'
  | 'code_semantic'
  | 'code_format_only'
  | 'metadata_change'

export type RiskLevel = 'low' | 'medium' | 'high'
/**
 * `grounded` is not a weaker `verified` — it is what an entry earns when every
 * deterministic check passed and the entailment model (Layer 4) was not
 * configured to run. Without it, correct entries wore an "Unverified" badge on
 * every report this machine produces, which is how a badge stops being read.
 */
export type VerificationStatus =
  | 'verified'
  | 'grounded'
  | 'unverified'
  | 'failed'

export interface Side {
  block_ids: string[]
  text: string
  page: number | null
  bbox: [number, number, number, number] | null
  order: number | null
}

export interface TokenOp {
  op: 'equal' | 'insert' | 'delete'
  text: string
}

export interface Signals {
  surface_similarity: number | null
  semantic_similarity: number | null
  numeric_changed: boolean
  negation_changed: boolean
  obligation_modal_changed: boolean
  obligation_direction: string | null
  entity_changed: boolean
  monetary_changed: boolean
  max_abs_pct_change: number | null
  numeric_deltas: Array<{
    unit: string
    before: number | null
    after: number | null
    pct_change: number | null
  }>
  provenance_a: string | null
  provenance_b: string | null
}

export interface EvidenceQuote {
  change_id: string
  side: 'before' | 'after'
  quote: string
}

export interface AIEntry {
  change_description: string
  impact_analysis: string
  impact_dimensions: string[]
  risk_level: RiskLevel
  risk_rationale: string
  recommendation: string
  recommendation_type: string
  evidence_change_ids: string[]
  evidence_quotes: EvidenceQuote[]
  policy_refs: string[]
  confidence: number
  abstained: boolean
  rule_risk_floor: RiskLevel
  floor_reasons: string[]
  final_risk: RiskLevel
  verification_status: VerificationStatus
  /**
   * Why this entry has (or lacks) prose. `abstained` alone could not express it:
   * a change the model declined and a change the model never saw both arrive
   * with `abstained=true`, and both rendered as "insufficient context".
   */
  analysis_state: 'analysed' | 'abstained' | 'deferred' | 'unavailable'
  validation_failures: string[]
  entailment_verdict: string | null
}

export interface Change {
  change_id: string
  type: ChangeType
  granularity: string
  before: Side
  after: Side
  token_ops: TokenOp[]
  format_subtypes: string[]
  section_path: string[]
  signals: Signals
  move_distance: number | null
  ai: AIEntry | null
}

export interface Similarity {
  overall: number
  components: {
    textual: number | null
    structural: number | null
    semantic: number | null
    formatting: number | null
  }
  profile: string
  weights: Record<string, number>
  interpretation: string
}

/** design_document.md §4.6.2 — four classes, presented separately from content. */
export type MetadataClass = 'expected' | 'notable' | 'significant' | 'forensic'

export interface MetadataDiff {
  field: string
  value_a: unknown
  value_b: unknown
  change_class: MetadataClass
}

export interface DocRef {
  doc_id: string
  filename: string | null
  source_format: string | null
}

export interface ChangeSet {
  changeset_id: string
  doc_a: DocRef
  doc_b: DocRef
  similarity: Similarity
  metadata_diff: MetadataDiff[]
  stats: {
    total: number
    material?: number
    by_type: Record<string, number>
    by_risk?: Record<string, number>
    /**
     * Differences the block aligner reported that the word-level matching found
     * unchanged — a paragraph boundary moved rather than content changing. They
     * are excluded from `changes`, so this total agrees with the side-by-side
     * view and with the AI report. See `app/diff/reconcile.py`.
     */
    reconciled_out?: number
  }
  changes: Change[]
  warnings: string[]
  complete: boolean
  engine_version: string
}

export interface JobStatusResponse {
  job_id: string
  status: JobStatus
  progress: { stage: string; pct: number }
  /** V1/V2/V3 render as soon as this is true — they never wait on ai_ready. */
  deterministic_ready: boolean
  /** V4 gates on this alone. */
  ai_ready: boolean
  error: { code: string; message: string } | null
  timings: Record<string, number>
  changeset: ChangeSet | null
}

/** V1 side-by-side view (backend `app/diff/render.py`). */
/**
 * `moved` marks text that is present in *both* documents but in a different
 * place. It is neither unchanged nor an edit, and collapsing it into either one
 * loses something a reviewer needs: shown as unchanged, a relocated clause is
 * invisible; shown as a deletion beside an insertion, it reads as a rewrite.
 */
export type SegmentKind = 'equal' | 'insert' | 'delete' | 'moved'
export type RowKind =
  | 'equal'
  | 'replace'
  | 'insert'
  | 'delete'
  | 'move'
  | 'format_only'

export interface Segment {
  kind: SegmentKind
  text: string
  /** Character offsets into that side's block text. */
  start: number
  end: number
}

/** A highlight rectangle in PDF user-space points (origin bottom-left). */
export interface HighlightRect {
  page: number
  bbox: [number, number, number, number]
  kind: 'insert' | 'delete' | 'moved'
}

export interface PageGeom {
  page: number
  width: number
  height: number
}

export interface ViewRow {
  row_id: number
  kind: RowKind
  /** Left pane: `equal` + `delete` + `moved` segments reconstruct document A. */
  a: Segment[]
  /** Right pane: `equal` + `insert` + `moved` segments reconstruct document B. */
  b: Segment[]
  a_block_id: string | null
  b_block_id: string | null
  a_page: number | null
  b_page: number | null
  block_type: string
  level: number | null
  change_id: string | null
  section_path: string[]
  move_partner_row: number | null
  a_rects: HighlightRect[]
  b_rects: HighlightRect[]
  a_bbox: [number, number, number, number] | null
  b_bbox: [number, number, number, number] | null
}

export interface ViewResponse {
  rows: ViewRow[]
  offset: number
  limit: number
  total: number
  /** Every changed row id, always complete, so next/prev works unpaged. */
  changed_rows: number[]
  a_pages: PageGeom[]
  b_pages: PageGeom[]
  /** True when both sides have page geometry, i.e. the overlay mode is usable. */
  overlay_available: boolean
  doc_a: DocRef
  doc_b: DocRef
}

/**
 * The four review surfaces, as `GET /v1/comparisons/{id}/report.pdf?section=`
 * names them. Keyed to the backend's `reports.SECTIONS`, which is why the AI tab
 * is `ai` here while the tab state calls it `report`.
 */
export type ReportSection = 'changes' | 'similarity' | 'metadata' | 'ai'

/**
 * `GET /v1/health`, as much of it as the frontend is allowed to know.
 *
 * The response also carries `llm_model` and `embedding_model`. They are
 * deliberately **absent from this type**: the app must not display a model name
 * anywhere, and the surest way to keep that true is to make the name
 * unreachable from the client's type system rather than to rely on nobody
 * adding it back to a footer. Extra fields on the wire are ignored, so dropping
 * them here costs nothing and enforces the rule.
 */
export interface HealthResponse {
  status: string
  version: string
  profiles: string[]
  ai_layer: string
  entailment: string
}

export interface KeyFinding {
  finding: string
  /** Always resolvable change ids — the backend drops findings it cannot cite. */
  change_ids: string[]
  risk: RiskLevel
}

export interface Theme {
  theme: string
  net_effect: string
}

/**
 * C24b — the document-level synthesis (`app/ai/summary.py`).
 *
 * Answers what a per-change list cannot: the one thing that matters, the few
 * changes that need a human, and whether this can be accepted. `overall_risk`
 * is clamped server-side to at least the highest per-change risk.
 */
export interface AISummary {
  headline: string
  key_findings: KeyFinding[]
  themes: Theme[]
  overall_recommendation: string
  overall_risk: RiskLevel
  reviewer_effort: 'skim' | 'targeted_review' | 'full_review'
  /** Deterministic clause-type counts, not the model's own tally. */
  theme_counts: Record<string, number>
  analysed_count: number
  total_changes: number
}

export interface ReportResponse {
  summary: AISummary | null
  entries: Array<
    AIEntry & {
      change_id: string
      type: ChangeType
      section_path: string[]
      before: string
      after: string
    }
  >
  total: number
  ai_ready: boolean
  generation: Record<string, unknown>
}
