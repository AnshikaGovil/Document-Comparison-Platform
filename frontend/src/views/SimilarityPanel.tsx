import type { Similarity } from '../api/types'

/**
 * V3 — similarity score display (plan.md §7.2).
 *
 * "Composite score with a component breakdown — **never the single number
 * alone**." A single number invites false precision; components let a user see
 * *why* a document scored 0.85 and disagree productively (§4.7.4).
 *
 * The bar chart this used to draw with Recharts is now four rules laid out on a
 * grid. It is not a chart: there are four categories on a fixed 0–1 domain and
 * no time axis, so an SVG charting library was contributing axes, ticks, a
 * tooltip and a 40 kB dependency to draw four rectangles — and it could not tint
 * them with the theme's own tokens, so the chart was the one part of the page
 * that did not follow the palette into dark mode. Reading the score off a rule
 * against a shared baseline is exactly as accurate and considerably quieter.
 */

const LABELS: Record<string, { name: string; letter: string; hint: string }> = {
  textual: {
    name: 'Textual',
    letter: 'T',
    hint: 'Word-level overlap between the two documents',
  },
  structural: {
    name: 'Structural',
    letter: 'R',
    hint: 'Headings, sections and nesting',
  },
  semantic: {
    name: 'Semantic',
    letter: 'E',
    hint: 'Meaning, from sentence embeddings',
  },
  formatting: {
    name: 'Formatting',
    letter: 'F',
    hint: 'Fonts, spacing and layout',
  },
}

const BAR: Record<string, string> = {
  textual: 'bg-accent',
  structural: 'bg-ins',
  semantic: 'bg-mov',
  formatting: 'bg-line-strong',
}

export default function SimilarityPanel({ similarity }: { similarity: Similarity }) {
  const rows = Object.entries(similarity.components)
    .filter(([, v]) => v !== null && v !== undefined)
    .map(([key, value]) => ({
      key,
      meta: LABELS[key] ?? { name: key, letter: '?', hint: '' },
      value: Number(value),
      weight: similarity.weights[key] ?? 0,
    }))

  const missing = Object.entries(similarity.components)
    .filter(([, v]) => v === null || v === undefined)
    .map(([k]) => LABELS[k]?.name ?? k)

  return (
    <div className="h-full overflow-auto">
      <section
        className="mx-auto max-w-3xl space-y-5 p-5"
        aria-labelledby="similarity-heading"
      >
        <h2
          id="similarity-heading"
          className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted"
        >
          Similarity
        </h2>

        {/* The headline score. Given room, because it is the one number a
            reviewer quotes, and paired immediately with the sentence that says
            what it means — a bare 0.998 reads as "identical" to one reader and
            "three changes I must find" to another. */}
        <div className="rounded-sharp border border-line bg-surface p-5 shadow-panel">
          <div className="flex flex-wrap items-end gap-x-4 gap-y-2">
            <span className="text-[44px] font-semibold leading-none tracking-[-0.02em] tabular-nums">
              {similarity.overall.toFixed(3)}
            </span>
            <div className="mb-1">
              <div className="text-[15px] font-medium">
                {similarity.interpretation}
              </div>
              <div className="text-xs text-muted">
                Weighted across {rows.length} component
                {rows.length === 1 ? '' : 's'} ·{' '}
                <span className="font-medium text-ink-2">{similarity.profile}</span>{' '}
                profile
              </div>
            </div>
          </div>

          <Scale value={similarity.overall} />
        </div>

        <div className="overflow-hidden rounded-sharp border border-line bg-surface shadow-panel">
          <header className="border-b border-line-soft px-3.5 py-2">
            <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
              Components
            </h3>
          </header>

          <table className="w-full border-collapse text-[13px]">
            <caption className="sr-only">
              Similarity components, their weights, and each one's contribution
              to the overall score
            </caption>
            <thead>
              <tr className="bg-surface-2/70 text-[11px] uppercase tracking-[0.06em] text-muted">
                <th scope="col" className="px-3.5 py-1.5 text-left font-semibold">
                  Component
                </th>
                <th scope="col" className="w-[38%] px-3 py-1.5 text-left font-semibold">
                  Score
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-semibold">
                  Weight
                </th>
                <th scope="col" className="px-3.5 py-1.5 text-right font-semibold">
                  Contribution
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr
                  key={r.key}
                  className="border-t border-line-soft hover:bg-surface-2/50"
                >
                  <th scope="row" className="px-3.5 py-2 text-left font-normal">
                    <span className="flex items-baseline gap-2">
                      <span className="font-medium">{r.meta.name}</span>
                      <span className="font-mono text-[10px] text-muted">
                        {r.meta.letter}
                      </span>
                    </span>
                    <span className="block text-[11px] text-muted">
                      {r.meta.hint}
                    </span>
                  </th>
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-3">
                        <div
                          className={`h-full rounded-full ${BAR[r.key] ?? 'bg-accent'}`}
                          style={{ width: `${Math.max(1, r.value * 100)}%` }}
                        />
                      </div>
                      <span className="w-11 shrink-0 text-right text-xs tabular-nums">
                        {r.value.toFixed(3)}
                      </span>
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right text-xs tabular-nums text-muted">
                    {r.weight.toFixed(2)}
                  </td>
                  <td className="px-3.5 py-2 text-right tabular-nums">
                    {(r.value * r.weight).toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {missing.length > 0 && (
          <p className="text-xs leading-relaxed text-muted">
            <span className="font-medium text-ink-2">
              Not applicable for this pair:
            </span>{' '}
            {missing.join(', ')}. Their weight is redistributed proportionally
            across the remaining components, so the score still runs 0 to 1 and
            stays comparable with a pair where every component applies.
          </p>
        )}
      </section>
    </div>
  )
}

/**
 * The score on its scale.
 *
 * A number between 0 and 1 means nothing without knowing where the interesting
 * part of the range is, and for document comparison it is all crowded above
 * 0.9 — two revisions of the same contract score 0.998, and two unrelated
 * documents score 0.4. The band labels say so, so nobody reads 0.95 as "a good
 * mark out of 100".
 */
function Scale({ value }: { value: number }) {
  const pct = Math.min(100, Math.max(0, value * 100))
  return (
    <div className="mt-5">
      <div className="relative h-1.5 rounded-full bg-surface-3">
        <div
          className="absolute inset-y-0 left-0 rounded-full bg-accent"
          style={{ width: `${pct}%` }}
        />
        <div
          className="absolute top-1/2 h-3.5 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink ring-2 ring-[var(--c-surface)]"
          style={{ left: `${pct}%` }}
          aria-hidden="true"
        />
      </div>
      <div className="mt-1.5 flex justify-between text-[10px] uppercase tracking-[0.06em] text-muted">
        <span>0 · unrelated</span>
        <span>0.5 · loosely related</span>
        <span>1 · identical</span>
      </div>
    </div>
  )
}
