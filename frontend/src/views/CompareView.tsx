import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import clsx from 'clsx'
import type { ChangeSet, RowKind, Segment, ViewResponse, ViewRow } from '../api/types'
import { Check, IconButton, Segmented } from '../components/primitives'
import { IconArrowDown, IconArrowUp } from '../components/icons'
import type { DocNames } from '../lib/docNames'

/**
 * V1 — side-by-side document comparison (plan.md §7.2, design_document.md §6.2).
 *
 * Renders **both documents in full**, not a list of changes, with word-level
 * inline markup: deletions struck through on the left, insertions marked on the
 * right, unchanged text shown plainly on both.
 *
 * The alignment is exact rather than interpolated. The backend emits one row
 * list covering both documents (`app/diff/render.py`), and both columns are
 * rendered inside the *same* virtualized row. A row's height is therefore the
 * max of its two sides, and left and right can never drift — including the
 * 2-page vs 110-page case that defeats percentage-based scroll sync. There is
 * no sync code at all, because there are not two scrollers to synchronise.
 */

interface Props {
  changeset: ChangeSet
  view: ViewResponse | undefined
  /** Display names for the two documents — see `lib/docNames`. */
  names: DocNames
  loading: boolean
  selectedChangeId: string | null
  onSelectChange: (id: string | null) => void
}

type Density = 'comfortable' | 'compact'

export default function CompareView({
  changeset,
  view,
  names,
  loading,
  selectedChangeId,
  onSelectChange,
}: Props) {
  const [hideFormatOnly, setHideFormatOnly] = useState(true)
  const [hideUnchanged, setHideUnchanged] = useState(false)
  const [density, setDensity] = useState<Density>('comfortable')
  const [cursor, setCursor] = useState(0)

  const scrollRef = useRef<HTMLDivElement>(null)

  /**
   * "Hide formatting" demotes those rows to unchanged; it does not drop them.
   *
   * Dropping them is what the filter used to do, and it quietly broke the one
   * thing this view promises — that it shows **both documents in full**. A
   * format-only row is a paragraph whose *text* is identical in both documents,
   * so removing it deletes a paragraph of the document from the reading pane
   * (129 of them on the Patriot Act pair) under a label a reviewer reads as
   * "stop flagging formatting", not "stop showing this text".
   *
   * "Changes only" is the filter that genuinely removes rows, and it says so.
   */
  const rows = useMemo(() => {
    const all = view?.rows ?? []
    const demoted = hideFormatOnly
      ? all.map((r) => (r.kind === 'format_only' ? { ...r, kind: 'equal' as const } : r))
      : all
    return hideUnchanged ? demoted.filter((r) => r.kind !== 'equal') : demoted
  }, [view, hideFormatOnly, hideUnchanged])

  /** Indices *into the filtered list* that represent a change. */
  const changeIndices = useMemo(
    () => rows.map((r, i) => (r.kind === 'equal' ? -1 : i)).filter((i) => i >= 0),
    [rows],
  )

  const virt = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => (density === 'compact' ? 44 : 64),
    overscan: 12,
    measureElement: (el) => el.getBoundingClientRect().height,
  })

  const goTo = useCallback(
    (n: number) => {
      if (changeIndices.length === 0) return
      const wrapped = (n + changeIndices.length) % changeIndices.length
      setCursor(wrapped)
      const rowIndex = changeIndices[wrapped]
      virt.scrollToIndex(rowIndex, { align: 'center' })
      const row = rows[rowIndex]
      if (row?.change_id) onSelectChange(row.change_id)
    },
    [changeIndices, onSelectChange, rows, virt],
  )

  // Keyboard navigation — reviewers work by keyboard (plan.md §7.2 V1).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return
      if (e.key === 'n' || e.key === 'j' || e.key === 'ArrowDown') {
        if (e.key === 'ArrowDown' && !e.shiftKey) return
        e.preventDefault()
        goTo(cursor + 1)
      } else if (e.key === 'p' || e.key === 'k' || e.key === 'ArrowUp') {
        if (e.key === 'ArrowUp' && !e.shiftKey) return
        e.preventDefault()
        goTo(cursor - 1)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [cursor, goTo])

  // Follow a selection made elsewhere (change list, AI report evidence link).
  useEffect(() => {
    if (!selectedChangeId) return
    const idx = rows.findIndex((r) => r.change_id === selectedChangeId)
    if (idx < 0) return
    virt.scrollToIndex(idx, { align: 'center' })
    const c = changeIndices.indexOf(idx)
    if (c >= 0) setCursor(c)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedChangeId])

  if (loading && !view) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-sm text-muted">
        Rendering documents…
      </div>
    )
  }
  if (!view) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-sm text-muted">
        The side-by-side view is not available for this comparison.
      </div>
    )
  }

  const counts = changeset.stats.by_type ?? {}
  const truncated = view.total > view.rows.length

  return (
    <div className="flex h-full flex-col">
      <Toolbar
        docA={names.a}
        docB={names.b}
        cursor={cursor}
        total={changeIndices.length}
        onPrev={() => goTo(cursor - 1)}
        onNext={() => goTo(cursor + 1)}
        hideFormatOnly={hideFormatOnly}
        setHideFormatOnly={setHideFormatOnly}
        hideUnchanged={hideUnchanged}
        setHideUnchanged={setHideUnchanged}
        density={density}
        setDensity={setDensity}
        formatOnlyCount={counts['format_only'] ?? 0}
      />

      {truncated && (
        <div className="shrink-0 border-b border-med/30 bg-med-soft px-3 py-1 text-xs text-med">
          Showing the first {view.rows.length.toLocaleString()} of{' '}
          {view.total.toLocaleString()} rows.
        </div>
      )}

      <div
        ref={scrollRef}
        className="min-h-0 flex-1 overflow-auto bg-surface"
        tabIndex={0}
        aria-label="Side by side document comparison"
      >
        <div
          style={{ height: virt.getTotalSize(), position: 'relative' }}
          className="text-[13px] leading-relaxed"
        >
          {virt.getVirtualItems().map((item) => {
            const row = rows[item.index]
            return (
              <div
                key={row.row_id}
                ref={virt.measureElement}
                data-index={item.index}
                style={{
                  position: 'absolute',
                  top: 0,
                  left: 0,
                  width: '100%',
                  transform: `translateY(${item.start}px)`,
                }}
              >
                <Row
                  row={row}
                  density={density}
                  selected={
                    !!row.change_id && row.change_id === selectedChangeId
                  }
                  onSelect={() =>
                    onSelectChange(row.change_id ?? null)
                  }
                />
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ */

const ROW_META: Record<
  RowKind,
  { glyph: string; label: string; bar: string; tint: string }
> = {
  equal: { glyph: '', label: 'Unchanged', bar: 'bg-transparent', tint: '' },
  replace: {
    glyph: '±',
    label: 'Changed',
    bar: 'bg-rep',
    tint: 'bg-rep/[0.05]',
  },
  insert: {
    glyph: '+',
    label: 'Inserted',
    bar: 'bg-ins',
    tint: 'bg-ins/[0.05]',
  },
  delete: {
    glyph: '−',
    label: 'Deleted',
    bar: 'bg-del',
    tint: 'bg-del/[0.05]',
  },
  move: {
    glyph: '⇄',
    label: 'Moved',
    bar: 'bg-mov',
    tint: 'bg-mov/[0.05]',
  },
  format_only: {
    glyph: '¶',
    label: 'Formatting',
    bar: 'bg-line-strong',
    tint: 'bg-surface-2/50',
  },
}

function Row({
  row,
  density,
  selected,
  onSelect,
}: {
  row: ViewRow
  density: Density
  selected: boolean
  onSelect: () => void
}) {
  const meta = ROW_META[row.kind]
  const pad = density === 'compact' ? 'py-0.5' : 'py-1.5'
  const isHeading = row.block_type === 'heading'

  return (
    <div
      onClick={row.kind === 'equal' ? undefined : onSelect}
      className={clsx(
        'grid grid-cols-[2.5rem_1fr_1fr] border-b border-line-soft',
        meta.tint,
        selected && 'ring-2 ring-inset ring-accent',
        row.kind !== 'equal' && 'cursor-pointer hover:brightness-[0.99]',
      )}
    >
      {/* Gutter: change marker + page. Redundant with colour, per WCAG 2.1 AA
          (plan.md FE-4.6) — the glyph and the label carry the meaning too. */}
      <div className={clsx('flex items-start justify-between gap-1 px-1', pad)}>
        <span
          className={clsx('mt-1 h-full w-[3px] rounded-full', meta.bar)}
          aria-hidden="true"
        />
        <span
          className="font-mono text-[10px] text-muted"
          title={meta.label}
          aria-label={row.kind === 'equal' ? undefined : meta.label}
        >
          {meta.glyph}
        </span>
      </div>

      <Pane
        segments={row.a}
        side="a"
        pad={pad}
        heading={isHeading}
        level={row.level}
      />
      <Pane
        segments={row.b}
        side="b"
        pad={pad}
        heading={isHeading}
        level={row.level}
      />
    </div>
  )
}

function Pane({
  segments,
  side,
  pad,
  heading,
  level,
}: {
  segments: Segment[]
  side: 'a' | 'b'
  pad: string
  heading: boolean
  level: number | null
}) {
  const empty = segments.length === 0
  return (
    <div
      className={clsx(
        'whitespace-pre-wrap break-words px-3',
        pad,
        side === 'a' && 'border-r border-line',
        empty && 'bg-surface-2/60',
        heading && 'font-semibold',
        heading && level === 1 && 'text-[15px]',
      )}
    >
      {segments.map((seg, i) => (
        <SegmentSpan key={i} seg={seg} />
      ))}
      {empty && <span className="select-none text-muted">&nbsp;</span>}
    </div>
  )
}

function SegmentSpan({ seg }: { seg: Segment }) {
  if (seg.kind === 'equal') return <span>{seg.text}</span>
  if (seg.kind === 'moved') {
    // Present in both documents, in a different place. Marked, because the
    // reader would otherwise never learn it moved — but not in the
    // added/removed palette, because none of these words were edited.
    return (
      <span
        className="mark-mov"
        title="Moved — this text appears elsewhere in the other document"
      >
        {seg.text}
      </span>
    )
  }
  if (seg.kind === 'delete') return <del className="mark-del">{seg.text}</del>
  return <ins className="mark-ins">{seg.text}</ins>
}

/* ------------------------------------------------------------------ */

function Toolbar(props: {
  docA: string
  docB: string
  cursor: number
  total: number
  onPrev: () => void
  onNext: () => void
  hideFormatOnly: boolean
  setHideFormatOnly: (v: boolean) => void
  hideUnchanged: boolean
  setHideUnchanged: (v: boolean) => void
  density: Density
  setDensity: (d: Density) => void
  formatOnlyCount: number
}) {
  return (
    <div className="shrink-0 border-b border-line bg-surface">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2">
        <div className="flex items-center gap-1.5">
          <IconButton
            label="Previous change (p)"
            onClick={props.onPrev}
            disabled={props.total === 0}
          >
            <IconArrowUp size={13} />
          </IconButton>
          <IconButton
            label="Next change (n)"
            onClick={props.onNext}
            disabled={props.total === 0}
          >
            <IconArrowDown size={13} />
          </IconButton>
          <span className="ml-1 text-xs tabular-nums text-ink-2">
            {props.total === 0 ? (
              'No changes'
            ) : (
              <>
                <span className="font-semibold text-ink">{props.cursor + 1}</span>
                <span className="text-muted"> / {props.total}</span>
              </>
            )}
          </span>
        </div>

        <span className="h-4 w-px bg-line" aria-hidden="true" />

        <Check checked={props.hideFormatOnly} onChange={props.setHideFormatOnly}>
          Hide formatting
          {props.formatOnlyCount > 0 && (
            <span className="tabular-nums text-muted">
              ({props.formatOnlyCount})
            </span>
          )}
        </Check>
        <Check checked={props.hideUnchanged} onChange={props.setHideUnchanged}>
          Changes only
        </Check>

        <Segmented
          size="sm"
          value={props.density}
          onChange={props.setDensity}
          options={[
            { value: 'comfortable' as const, label: 'Comfortable' },
            { value: 'compact' as const, label: 'Compact' },
          ]}
        />

        <span className="ml-auto text-[11px] text-muted">
          <Kbd>n</Kbd> / <Kbd>p</Kbd> to move between changes
        </span>
      </div>

      {/* Sticky document titles, aligned to the two panes. Not uppercased —
          these are filenames, and `CONTRACT_V2.PDF` is not the name of the file
          anyone uploaded. */}
      <div className="grid grid-cols-[2.5rem_1fr_1fr] border-t border-line-soft bg-surface-2/70 text-[12px] font-semibold text-ink-2">
        <div />
        <div className="truncate border-r border-line px-3 py-1.5" title={props.docA}>
          {props.docA}
        </div>
        <div className="truncate px-3 py-1.5" title={props.docB}>
          {props.docB}
        </div>
      </div>
    </div>
  )
}

function Kbd({ children }: { children: React.ReactNode }) {
  return (
    <kbd className="rounded-[3px] border border-line bg-surface-2 px-1 py-px font-mono text-[10px] font-medium text-ink-2">
      {children}
    </kbd>
  )
}
