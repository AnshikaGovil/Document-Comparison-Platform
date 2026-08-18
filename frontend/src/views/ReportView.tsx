import { useMemo, useState } from 'react'
import clsx from 'clsx'
import type { AISummary, ReportResponse, RiskLevel } from '../api/types'
import type { ReportStreamState } from '../api/useReportStream'
import { Callout, RiskBadge, Segmented, VerificationBadge } from '../components/primitives'
import { IconArrowRight } from '../components/icons'

/**
 * V4 — AI report view (plan.md §7.2).
 *
 * Three properties from the plan are load-bearing here:
 *  - **Evidence quotes are clickable** and navigate V1 to the cited change.
 *    The provenance chain must be navigable, not decorative.
 *  - **Verification status is a first-class visual element**, not a footnote.
 *  - **Entries without prose render explicitly** rather than being hidden. A
 *    model with no visible way to say "I don't know" gets read as confident.
 *    Which kind of silence it is comes from `analysis_state`: the model
 *    declining, the budget stopping before this change, or no model at all are
 *    three different facts, and printing all three as "insufficient context to
 *    assess" made a 270-change comparison read as 265 failures.
 *
 * **This view states no counts and no percentages.** Not a style preference —
 * every number it used to print described the *queue*, not the documents:
 * entries shown of entries held, changes analysed of changes found, generation
 * progress. Each read as a coverage score for an analysis that is deliberately
 * a triage of the highest-risk changes rather than an exhaustive pass, so the
 * most prominent figures on the page were also the most misleading ones. The
 * tally belongs to the Changes tab, which is the surface that means it; this one
 * owes the reader a judgement. The underlying fields (`analysed_count`,
 * `total_changes`, `theme_counts`, the stream's `done`/`total`) are all still
 * carried by the API and are still used for logic here — presence, ordering,
 * phase — just not rendered.
 *
 * **Nor does it name the model.** Which weights produced a sentence is not a
 * fact a reviewer can act on; it is deployment trivia, and printing it beside an
 * analysis invites the reader to weigh the answer by the brand on it rather than
 * by the evidence and the verification badge sitting right next to it.
 */

interface Props {
  report: ReportResponse | undefined
  aiReady: boolean
  loading: boolean
  error: string | null
  onNavigateToChange: (changeId: string) => void
  /** Live analysis, if the stream is connected. See `useReportStream`. */
  stream?: ReportStreamState
}

const RISK_RANK: Record<string, number> = { high: 0, medium: 1, low: 2 }

export default function ReportView({
  report,
  aiReady,
  loading,
  error,
  onNavigateToChange,
  stream,
}: Props) {
  const [riskFilter, setRiskFilter] = useState<RiskLevel | 'all'>('all')

  // The completed report wins once it exists — it carries entailment verdicts
  // the streamed entries were emitted too early to have. Until then the live
  // entries are what there is to show, which is the whole point of streaming.
  const source = report?.entries?.length ? report.entries : (stream?.entries ?? [])
  const summary = report?.summary ?? stream?.summary ?? null
  const streaming = !!stream?.streaming && !report?.entries?.length

  const entries = useMemo(() => {
    const all = [...source].sort(
      (a, b) => (RISK_RANK[a.final_risk] ?? 3) - (RISK_RANK[b.final_risk] ?? 3),
    )
    return riskFilter === 'all' ? all : all.filter((e) => e.final_risk === riskFilter)
  }, [source, riskFilter])

  if (loading && source.length === 0 && !summary) {
    return (
      <div className="flex h-full items-center justify-center p-8">
        <div className="max-w-sm text-center">
          <div className="mx-auto mb-4 h-1 w-32 overflow-hidden rounded-full bg-surface-3">
            <div className="bar-indeterminate h-full rounded-full bg-accent" />
          </div>
          <p className="text-sm font-medium">Generating analysis</p>
          <p className="mt-1.5 text-xs leading-relaxed text-muted">
            The deterministic comparison is already complete and waiting in the
            Changes tab — this is the only view that waits. Entries appear here
            as they are written.
          </p>
        </div>
      </div>
    )
  }

  if ((!aiReady && source.length === 0 && !summary) || (error && source.length === 0)) {
    return (
      <div className="mx-auto max-w-2xl p-6">
        <Callout tone="warn" title="AI analysis unavailable">
          {error ?? 'No analysis layer is configured for this deployment.'}
          <p className="mt-2">
            This does not affect the comparison. The deterministic change record,
            similarity score, metadata comparison and rule-based risk floors are
            complete and unaffected — see the Changes tab.
          </p>
        </Callout>
      </div>
    )
  }

  // Which risk levels exist, so a filter that would empty the list can be
  // disabled — deliberately a set membership and not a tally. See the note on
  // counts at the head of this file.
  const present = new Set(source.map((e) => e.final_risk))

  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 flex-wrap items-center gap-3 border-b border-line bg-surface px-4 py-2">
        <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
          Risk
        </span>
        <Segmented
          value={riskFilter}
          onChange={setRiskFilter}
          options={[
            { value: 'all' as const, label: 'All' },
            { value: 'high' as const, label: 'High', disabled: !present.has('high') },
            { value: 'medium' as const, label: 'Medium', disabled: !present.has('medium') },
            { value: 'low' as const, label: 'Low', disabled: !present.has('low') },
          ]}
        />
      </div>

      <div className="min-h-0 flex-1 overflow-auto">
        <div className="mx-auto max-w-4xl space-y-3 p-4">
          {summary && (
            <SummaryCard summary={summary} onNavigateToChange={onNavigateToChange} />
          )}

          {streaming && <StreamProgress haveSummary={!!summary} />}

          {entries.map((e) => (
            <article
              key={e.change_id}
              className="rise overflow-hidden rounded-sharp border border-line bg-surface shadow-panel"
            >
              <header className="flex flex-wrap items-center gap-2 border-b border-line-soft bg-surface-2/50 px-3.5 py-2">
                <RiskBadge level={e.final_risk} floored={e.rule_risk_floor !== 'low'} />
                {/* Grounding and confidence describe a generation. On an entry
                    the model never produced, "unverified · confidence 0.00"
                    reads as the model being very unsure rather than absent. */}
                {e.analysis_state === 'analysed' && (
                  <VerificationBadge status={e.verification_status} />
                )}

                <button
                  onClick={() => onNavigateToChange(e.change_id)}
                  title="Show this change in the documents"
                  className="group inline-flex items-center gap-1 font-mono text-[11px] text-accent hover:underline"
                >
                  {e.change_id}
                  <IconArrowRight
                    size={11}
                    className="opacity-0 transition-opacity duration-100 group-hover:opacity-100"
                  />
                </button>

                {e.section_path.length > 0 && (
                  <span className="truncate text-[11px] text-muted" title={e.section_path.join(' › ')}>
                    {e.section_path.join(' › ')}
                  </span>
                )}

                {e.analysis_state !== 'analysed' && (
                  <span className="ml-auto text-[11px] text-muted">
                    rule-based risk only
                  </span>
                )}
              </header>

              <div className="px-3.5 py-3">
                {e.abstained ? (
                  <p className="text-[13px] leading-relaxed text-muted">
                    {e.analysis_state === 'deferred'
                      ? 'Not sent for analysis — the budget was reached before this change. The risk above is the deterministic floor, which is computed for every change'
                      : e.analysis_state === 'unavailable'
                        ? 'No analysis available for this change. The risk above is the deterministic floor, which is computed for every change'
                        : 'Declined to assess this change from the evidence available. The deterministic record is shown in the Changes tab'}
                    {e.floor_reasons.length > 0 && (
                      <>
                        ; the floor is{' '}
                        <strong className="font-semibold text-ink-2">
                          {e.rule_risk_floor}
                        </strong>{' '}
                        because {e.floor_reasons.join('; ')}
                      </>
                    )}
                    .
                  </p>
                ) : (
                  <div className="space-y-2.5">
                    <p className="text-[14px] font-medium leading-snug">
                      {e.change_description}
                    </p>
                    <Field label="Impact">{e.impact_analysis}</Field>
                    <Field label="Why this risk">{e.risk_rationale}</Field>
                    <Field label="Recommendation">
                      {e.recommendation}{' '}
                      <span className="ml-0.5 rounded-sharp bg-surface-3 px-1.5 py-px text-[10px] font-medium uppercase tracking-wide text-ink-2">
                        {e.recommendation_type.replace(/_/g, ' ')}
                      </span>
                    </Field>

                    {e.impact_dimensions.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {e.impact_dimensions.map((d) => (
                          <span
                            key={d}
                            className="rounded-sharp bg-surface-2 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide text-ink-2"
                          >
                            {d.replace(/_/g, ' ')}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {e.rule_risk_floor !== 'low' && (
                  <p className="mt-3 rounded-sharp border-l-2 border-line-strong bg-surface-2/70 py-1.5 pl-2.5 pr-2 text-[11px] leading-relaxed text-ink-2">
                    <strong className="font-semibold text-ink">
                      Deterministic floor: {e.rule_risk_floor}.
                    </strong>{' '}
                    {e.floor_reasons.join('; ')}. Risk cannot be lowered below
                    this level.
                  </p>
                )}

                {e.evidence_quotes.length > 0 && (
                  <div className="mt-3 border-t border-line-soft pt-2.5">
                    {/* No icon. The conventional quote mark renders as a pair
                        of filled commas, and at 12px beside the word "Evidence"
                        it reads as the digits 66. */}
                    <div className="text-[10px] font-semibold uppercase tracking-[0.08em] text-muted">
                      Evidence
                    </div>
                    <ul className="mt-1.5 space-y-1">
                      {e.evidence_quotes.map((q, i) => (
                        <li key={i}>
                          <button
                            onClick={() => onNavigateToChange(q.change_id)}
                            title="Show this quote in the documents"
                            className="block w-full rounded-sharp border-l-2 border-line-strong py-1 pl-2.5 pr-1 text-left text-[12px] leading-relaxed transition-colors duration-100 hover:border-accent hover:bg-surface-2"
                          >
                            <span className="text-ink-2">“{q.quote}”</span>{' '}
                            <span className="font-mono text-[10px] text-muted">
                              {q.change_id}.{q.side}
                            </span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {e.validation_failures.length > 0 && (
                  <div className="mt-3 rounded-sharp border-l-2 border-high bg-high-soft py-2 pl-2.5 pr-2 text-[11px] leading-relaxed">
                    <strong className="font-semibold text-high">
                      Grounding validation failed.
                    </strong>{' '}
                    Shown with confidence 0 so you can judge it yourself:
                    <ul className="ml-3.5 mt-1 list-disc text-ink-2">
                      {e.validation_failures.map((f, i) => (
                        <li key={i}>{f}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </article>
          ))}

          {entries.length === 0 && (
            <p className="p-8 text-center text-sm text-muted">
              No entries at this risk level.
            </p>
          )}
        </div>
      </div>
    </div>
  )
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  if (!children) return null
  return (
    <p className="text-[13px] leading-relaxed text-ink-2">
      <span className="mr-1 text-[10px] font-semibold uppercase tracking-[0.08em] text-muted">
        {label}
      </span>
      {children}
    </p>
  )
}

/**
 * The executive summary — the part that makes this a report rather than a list.
 *
 * Placed above the entries and never collapsed by default, because §2.3 of the
 * design document identifies triage as the actual bottleneck: a reviewer facing
 * forty analysed changes still has forty things to read unless something tells
 * them which few matter.
 */
function SummaryCard({
  summary,
  onNavigateToChange,
}: {
  summary: AISummary
  onNavigateToChange: (changeId: string) => void
}) {
  const EFFORT: Record<string, string> = {
    skim: 'Skim',
    targeted_review: 'Targeted review',
    full_review: 'Full review',
  }
  const accent =
    summary.overall_risk === 'high'
      ? 'bg-high'
      : summary.overall_risk === 'medium'
        ? 'bg-med'
        : 'bg-ins'

  return (
    <section
      className="overflow-hidden rounded-sharp border border-line bg-surface shadow-raised"
      aria-labelledby="ai-summary-heading"
    >
      <div className={clsx('h-0.5 w-full', accent)} aria-hidden="true" />
      <div className="p-4">
        <div className="flex flex-wrap items-center gap-2">
          <h2
            id="ai-summary-heading"
            className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted"
          >
            Executive summary
          </h2>
          <RiskBadge level={summary.overall_risk} />
          <span className="rounded-sharp bg-surface-2 px-1.5 py-0.5 text-[11px] font-medium text-ink-2">
            {EFFORT[summary.reviewer_effort] ?? summary.reviewer_effort}
          </span>
        </div>

        <p className="mt-2.5 text-[17px] font-semibold leading-snug tracking-[-0.01em]">
          {summary.headline}
        </p>

        {summary.key_findings.length > 0 && (
          <ol className="mt-4 space-y-2.5">
            {summary.key_findings.map((f, i) => (
              <li key={i} className="flex gap-2.5">
                <span className="mt-0.5 shrink-0">
                  <RiskBadge level={f.risk} />
                </span>
                <span className="text-[13px] leading-relaxed">
                  {f.finding}
                  <span className="ml-1 inline-flex flex-wrap gap-1 align-baseline">
                    {f.change_ids.map((id) => (
                      <button
                        key={id}
                        onClick={() => onNavigateToChange(id)}
                        title="Show this change in the documents"
                        className="rounded-sharp bg-accent-soft px-1 font-mono text-[10px] text-accent hover:underline"
                      >
                        {id}
                      </button>
                    ))}
                  </span>
                </span>
              </li>
            ))}
          </ol>
        )}

        {summary.themes.length > 0 && (
          // A lone theme in a two-column grid leaves a hole the eye reads as a
          // missing second theme, so one theme takes the full width.
          <dl
            className={clsx(
              'mt-4 grid gap-2',
              summary.themes.length > 1 && 'sm:grid-cols-2',
            )}
          >
            {summary.themes.map((t, i) => (
              <div
                key={i}
                className="rounded-sharp border border-line-soft bg-surface-2/60 px-2.5 py-2"
              >
                <dt className="text-[10px] font-semibold uppercase tracking-[0.08em] text-muted">
                  {t.theme}
                </dt>
                <dd className="mt-0.5 text-[12px] leading-relaxed text-ink-2">
                  {t.net_effect}
                </dd>
              </div>
            ))}
          </dl>
        )}

        {summary.overall_recommendation && (
          <p className="mt-4 flex gap-2 border-t border-line-soft pt-3 text-[13px] leading-relaxed">
            <span className="shrink-0 text-[10px] font-semibold uppercase tracking-[0.08em] text-muted">
              Next step
            </span>
            <span>{summary.overall_recommendation}</span>
          </p>
        )}
      </div>
    </section>
  )
}

/**
 * Live activity while entries are still being generated.
 *
 * Says *what* is happening, never how far through it is and never by what. The
 * counter, the percentage and the model name that used to live here were the
 * report's most prominent metadata, and none of them described the documents —
 * a reviewer learns nothing from "31 of 60" that the entries appearing
 * underneath do not already tell them.
 */
function StreamProgress({ haveSummary }: { haveSummary: boolean }) {
  return (
    <div
      className="flex items-center gap-3 rounded-sharp border border-line bg-surface-2/60 px-3.5 py-2.5"
      role="status"
      aria-live="polite"
    >
      <span className="relative flex h-2 w-2 shrink-0">
        <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-accent opacity-60" />
        <span className="relative inline-flex h-2 w-2 rounded-full bg-accent" />
      </span>
      <span className="text-[12px] text-ink-2">
        {haveSummary
          ? 'Analysing the remaining changes'
          : 'Analysing changes — entries appear as they are written'}
      </span>
      <div className="ml-auto h-1 w-24 overflow-hidden rounded-full bg-surface-3">
        <div className="bar-indeterminate h-full rounded-full bg-accent" />
      </div>
    </div>
  )
}
