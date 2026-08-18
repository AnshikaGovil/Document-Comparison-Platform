import { useMemo, useState } from 'react'
import clsx from 'clsx'
import type { MetadataClass, MetadataDiff } from '../api/types'
import { Callout } from '../components/primitives'
import { IconChevronDown } from '../components/icons'
import { docColumnNames, docNames } from '../lib/docNames'

/**
 * V2 — metadata comparison (plan.md §7.2, design_document.md §4.6.2).
 *
 * Presented **separately from content changes, never interleaved** — mixing
 * "the author changed" into a list of clause changes is noise. Four classes,
 * with `forensic` getting a warning banner: creation-after-modification
 * timestamps or an unexpected producer change are exactly what a document
 * reviewer wants surfaced, and they cost almost nothing to compute.
 *
 * The two value columns are headed with the **documents' own names**, not with
 * `A` and `B`. Scanning a column of producer strings and timestamps means asking
 * "which one is this" on every row, and a letter answers that only for a reader
 * who has memorised which file they uploaded first. When both uploads share a
 * filename there is nothing to distinguish, so the columns fall back to
 * `Original` / `Revised` (see `lib/docNames`).
 */

const CLASS_ORDER: MetadataClass[] = ['forensic', 'significant', 'notable', 'expected']

const CLASS_META: Record<
  MetadataClass,
  { label: string; dot: string; tint: string; defaultOpen: boolean }
> = {
  forensic: {
    label: 'Forensic',
    dot: 'bg-high',
    tint: 'text-high',
    defaultOpen: true,
  },
  significant: {
    label: 'Significant',
    dot: 'bg-med',
    tint: 'text-med',
    defaultOpen: true,
  },
  notable: {
    label: 'Notable',
    dot: 'bg-accent',
    tint: 'text-ink',
    defaultOpen: true,
  },
  expected: {
    label: 'Expected',
    dot: 'bg-line-strong',
    tint: 'text-ink-2',
    defaultOpen: false,
  },
}

const CLASS_NOTE: Partial<Record<MetadataClass, string>> = {
  expected: 'changes on any save',
}

export default function MetadataPanel({
  diffs,
  docA,
  docB,
}: {
  diffs: MetadataDiff[]
  docA?: string | null
  docB?: string | null
}) {
  const names = useMemo(() => docColumnNames(docA, docB), [docA, docB])

  const grouped = CLASS_ORDER.map((cls) => ({
    cls,
    items: diffs.filter((d) => d.change_class === cls),
  })).filter((g) => g.items.length > 0)

  const forensic = diffs.filter((d) => d.change_class === 'forensic')

  if (diffs.length === 0) {
    return (
      <div className="flex h-full items-center justify-center p-8">
        <p className="max-w-sm text-center text-sm text-muted">
          No metadata differences detected. Both documents report the same
          author, producer, timestamps and document properties.
        </p>
      </div>
    )
  }

  return (
    <div className="h-full overflow-auto">
      <section
        className="mx-auto max-w-5xl space-y-3 p-5"
        aria-labelledby="metadata-heading"
      >
        <div className="flex items-baseline gap-3">
          <h2
            id="metadata-heading"
            className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted"
          >
            Document metadata
          </h2>
          <span className="text-xs text-muted">
            Comparing <span className="font-medium text-ink-2">{names.a}</span>{' '}
            against <span className="font-medium text-ink-2">{names.b}</span>
          </span>
        </div>

        {forensic.length > 0 && (
          <Callout
            tone="error"
            title={`${forensic.length} forensic signal${forensic.length === 1 ? '' : 's'} detected`}
          >
            Timestamp, producer or signature inconsistencies. They do not prove
            tampering, but they are the kind of signal a reviewer should see
            before relying on this document.
          </Callout>
        )}

        {grouped.map(({ cls, items }) => (
          <MetadataGroup key={cls} cls={cls} items={items} names={names} />
        ))}
      </section>
    </div>
  )
}

function MetadataGroup({
  cls,
  items,
  names,
}: {
  cls: MetadataClass
  items: MetadataDiff[]
  names: { a: string; b: string }
}) {
  const meta = CLASS_META[cls]
  const [open, setOpen] = useState(meta.defaultOpen)

  return (
    <div className="overflow-hidden rounded-sharp border border-line bg-surface shadow-panel">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className={clsx(
          'flex w-full items-center gap-2.5 px-3.5 py-2.5 text-left transition-colors duration-100 hover:bg-surface-2',
          open && 'border-b border-line-soft',
        )}
      >
        <span className={clsx('h-2 w-2 shrink-0 rounded-full', meta.dot)} aria-hidden="true" />
        <span className={clsx('text-[13px] font-semibold', meta.tint)}>
          {meta.label}
        </span>
        {CLASS_NOTE[cls] && (
          <span className="text-xs text-muted">— {CLASS_NOTE[cls]}</span>
        )}
        <span className="rounded-full bg-surface-2 px-1.5 py-px text-[10px] font-medium tabular-nums text-muted">
          {items.length}
        </span>
        <IconChevronDown
          size={14}
          className={clsx(
            'ml-auto shrink-0 text-muted transition-transform duration-150',
            open && 'rotate-180',
          )}
        />
      </button>

      {open && (
        <table className="w-full table-fixed border-collapse text-[13px]">
          <colgroup>
            <col className="w-[26%]" />
            <col className="w-[37%]" />
            <col className="w-[37%]" />
          </colgroup>
          <thead>
            <tr className="bg-surface-2/70 text-left">
              <th
                scope="col"
                className="px-3.5 py-1.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-muted"
              >
                Field
              </th>
              <th
                scope="col"
                className="truncate px-3 py-1.5 text-[11px] font-semibold text-ink-2"
                title={names.a}
              >
                {names.a}
              </th>
              <th
                scope="col"
                className="truncate px-3 py-1.5 text-[11px] font-semibold text-ink-2"
                title={names.b}
              >
                {names.b}
              </th>
            </tr>
          </thead>
          <tbody>
            {items.map((d) => {
              // `filename` is the one metadata field whose *value* is also an
              // upload path, so it arrives carrying the same `a_`/`b_` prefix
              // the column headers just had stripped. Left alone it puts the
              // prefix back on screen two lines under the name that had it
              // removed, which reads as the tool contradicting itself.
              const raw = { a: render(d.value_a), b: render(d.value_b) }
              const { a, b } =
                d.field === 'filename' ? docNames(raw.a, raw.b) : raw
              return (
                <tr
                  key={d.field}
                  className="border-t border-line-soft align-top hover:bg-surface-2/50"
                >
                  <th
                    scope="row"
                    className="px-3.5 py-1.5 text-left font-mono text-[12px] font-normal text-ink-2"
                  >
                    {d.field}
                  </th>
                  <td className="px-3 py-1.5 break-words text-muted">{a}</td>
                  <td
                    className={clsx(
                      'px-3 py-1.5 break-words',
                      a === b ? 'text-muted' : 'font-medium text-ink',
                    )}
                  >
                    {b}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      )}
    </div>
  )
}

function render(v: unknown): string {
  if (v === null || v === undefined) return '—'
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}
