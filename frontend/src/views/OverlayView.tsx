import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import clsx from 'clsx'
import * as pdfjs from 'pdfjs-dist'
import PdfPane from './PdfPane'
import type { ViewResponse, ViewRow } from '../api/types'
import { Check, IconButton } from '../components/primitives'
import {
  IconArrowDown,
  IconArrowUp,
  IconZoomIn,
  IconZoomOut,
} from '../components/icons'
import type { DocNames } from '../lib/docNames'

/**
 * V1 overlay mode — the original documents rendered by pdf.js with highlight
 * rectangles drawn over exactly the words that changed (plan.md FE-3.1).
 *
 * This is the mode that preserves the document: columns, fonts, tables, figures
 * and pagination all stay as the author laid them out, because the page really
 * is the page. The text mode is the fallback for formats with no fixed layout
 * (DOCX, Markdown, code), where there is no page to overlay onto.
 *
 * Rectangles arrive in PDF user-space points from the backend
 * (`app/diff/render.py::highlight_rects`) and are scaled to whatever size the
 * page is rendered at, so zooming never desynchronises the highlight from the
 * glyphs underneath it.
 */

// pdf.js ships its worker as a separate module; Vite resolves it with ?url.
pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url,
).toString()

interface Rect {
  page: number
  bbox: [number, number, number, number]
  kind: 'insert' | 'delete' | 'moved'
}

interface PageGeom {
  page: number
  width: number
  height: number
}

interface Props {
  jobId: string
  view: ViewResponse
  /** Display names for the two documents — see `lib/docNames`. */
  names: DocNames
  selectedChangeId: string | null
  onSelectChange: (id: string | null) => void
}

export default function OverlayView({
  jobId,
  view,
  names,
  selectedChangeId,
  onSelectChange,
}: Props) {
  const [zoom, setZoom] = useState(1.15)
  const [scrollLock, setScrollLock] = useState(true)
  const [cursor, setCursor] = useState(0)

  const leftRef = useRef<HTMLDivElement>(null)
  const rightRef = useRef<HTMLDivElement>(null)
  /** Set while an explicit jump is animating, to hold off the scroll lock. */
  const navigating = useRef(false)

  /** Rows that carry a highlight on at least one side, in document order. */
  const changeRows = useMemo(
    () => view.rows.filter((r) => r.a_rects.length || r.b_rects.length),
    [view.rows],
  )

  const rectsByPage = useCallback(
    (side: 'a' | 'b') => {
      const map = new Map<number, Array<Rect & { row: ViewRow }>>()
      for (const row of view.rows) {
        const rects = (side === 'a' ? row.a_rects : row.b_rects) as Rect[]
        for (const r of rects) {
          const list = map.get(r.page) ?? []
          list.push({ ...r, row })
          map.set(r.page, list)
        }
      }
      return map
    },
    [view.rows],
  )

  const goTo = useCallback(
    (n: number) => {
      if (changeRows.length === 0) return
      const wrapped = (n + changeRows.length) % changeRows.length
      setCursor(wrapped)
      const row = changeRows[wrapped]
      onSelectChange(row.change_id ?? null)

      const aRects = row.a_rects as Rect[]
      const bRects = row.b_rects as Rect[]

      // When both sides have a precise target, explicit navigation outranks the
      // proportional scroll lock — otherwise each pane's scroll event drags the
      // other one straight back off the change. When only one side has a
      // highlight (a pure insert or delete), the lock is exactly what should
      // carry the opposite pane, so leave it engaged.
      if (aRects.length && bRects.length) {
        navigating.current = true
        window.setTimeout(() => {
          navigating.current = false
        }, 700)
      }

      scrollToRect(leftRef.current, aRects, view.a_pages, zoom)
      scrollToRect(rightRef.current, bRects, view.b_pages, zoom)
    },
    [changeRows, onSelectChange, view.a_pages, view.b_pages, zoom],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return
      if (e.key === 'n') {
        e.preventDefault()
        goTo(cursor + 1)
      } else if (e.key === 'p') {
        e.preventDefault()
        goTo(cursor - 1)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [cursor, goTo])

  // Proportional scroll lock between the two page stacks. Percentage sync is
  // the right model *here* — unlike the text view, both sides are continuous
  // page stacks of comparable length, and there are two real scrollers.
  const syncing = useRef<'a' | 'b' | null>(null)
  const onScroll = (from: 'a' | 'b') => () => {
    if (!scrollLock || navigating.current || syncing.current === from) return
    const src = from === 'a' ? leftRef.current : rightRef.current
    const dst = from === 'a' ? rightRef.current : leftRef.current
    if (!src || !dst) return
    const denom = src.scrollHeight - src.clientHeight
    if (denom <= 0) return
    const ratio = src.scrollTop / denom
    syncing.current = from === 'a' ? 'b' : 'a'
    dst.scrollTop = ratio * (dst.scrollHeight - dst.clientHeight)
    window.setTimeout(() => {
      syncing.current = null
    }, 60)
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-line bg-surface px-3 py-2">
        <div className="flex items-center gap-1.5">
          <IconButton
            label="Previous change (p)"
            onClick={() => goTo(cursor - 1)}
            disabled={!changeRows.length}
          >
            <IconArrowUp size={13} />
          </IconButton>
          <IconButton
            label="Next change (n)"
            onClick={() => goTo(cursor + 1)}
            disabled={!changeRows.length}
          >
            <IconArrowDown size={13} />
          </IconButton>
          <span className="ml-1 text-xs tabular-nums text-ink-2">
            {changeRows.length ? (
              <>
                <span className="font-semibold text-ink">{cursor + 1}</span>
                <span className="text-muted"> / {changeRows.length}</span>
              </>
            ) : (
              'No changes'
            )}
          </span>
        </div>

        <span className="h-4 w-px bg-line" aria-hidden="true" />

        <Check
          checked={scrollLock}
          onChange={setScrollLock}
          title="Keep both page stacks at the same relative position"
        >
          Scroll lock
        </Check>

        <div className="flex items-center gap-1">
          <IconButton
            label="Zoom out"
            size="sm"
            onClick={() => setZoom((z) => Math.max(0.5, z - 0.15))}
          >
            <IconZoomOut size={13} />
          </IconButton>
          <span className="w-10 text-center text-[11px] tabular-nums text-ink-2">
            {Math.round(zoom * 100)}%
          </span>
          <IconButton
            label="Zoom in"
            size="sm"
            onClick={() => setZoom((z) => Math.min(3, z + 0.15))}
          >
            <IconZoomIn size={13} />
          </IconButton>
        </div>

        <span className="ml-auto text-[11px] text-muted">
          <Kbd>n</Kbd> / <Kbd>p</Kbd> to move between changes
        </span>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-[1fr_2.25rem_1fr] gap-0 bg-canvas">
        <PdfPane
          ref={leftRef}
          label={names.a}
          src={`/v1/comparisons/${jobId}/source/a`}
          pages={view.a_pages}
          rects={rectsByPage('a')}
          zoom={zoom}
          selectedChangeId={selectedChangeId}
          onSelectChange={onSelectChange}
          onScroll={onScroll('a')}
        />

        <ChangeMap
          rows={view.rows}
          activeRow={changeRows[cursor]?.row_id ?? null}
          onPick={(rowId) => {
            const i = changeRows.findIndex((r) => r.row_id === rowId)
            if (i >= 0) goTo(i)
          }}
        />

        <PdfPane
          ref={rightRef}
          label={names.b}
          src={`/v1/comparisons/${jobId}/source/b`}
          pages={view.b_pages}
          rects={rectsByPage('b')}
          zoom={zoom}
          selectedChangeId={selectedChangeId}
          onSelectChange={onSelectChange}
          onScroll={onScroll('b')}
        />
      </div>
    </div>
  )
}

/**
 * Scroll a pane so the first highlight of a row sits a third of the way down.
 *
 * Positioned off the **page element** rather than off the highlight itself, for
 * two reasons. A highlight is absolutely positioned inside its page, so its
 * `offsetParent` is that page and `offsetTop` measures the offset *within* the
 * page — using it scrolls to the top of the stack no matter which page the
 * change is on. And pages raster lazily, so the highlight may not exist yet;
 * the page placeholder always does, and always has the right height.
 */
function scrollToRect(
  container: HTMLElement | null,
  rects: Rect[],
  pages: PageGeom[],
  zoom: number,
) {
  if (!container || rects.length === 0) return
  const target = rects[0]
  // Page divs are numbered from 1; rect pages are 0-based.
  const pageEl = container.querySelector<HTMLElement>(
    `[data-page="${target.page + 1}"]`,
  )
  if (!pageEl) return

  const pageTop =
    pageEl.getBoundingClientRect().top -
    container.getBoundingClientRect().top +
    container.scrollTop

  // Flip into CSS space, as PdfPane does, and scale by the render zoom.
  const pageHeight = pages.find((p) => p.page === target.page)?.height ?? 792
  const yInPage = (pageHeight - target.bbox[3]) * zoom

  const top = pageTop + yInPage - container.clientHeight / 3
  container.scrollTo({ top: Math.max(0, top), behavior: 'smooth' })
}

/* ------------------------------------------------------------------ */

/**
 * The change map — the vertical strip between the panes.
 *
 * Draftable's most useful navigational affordance: change density across the
 * *whole* document at a glance, so a reviewer can see that everything happened
 * in one section without scrolling to find out. Deletions read on the left half,
 * insertions on the right.
 */
function ChangeMap({
  rows,
  activeRow,
  onPick,
}: {
  rows: ViewRow[]
  activeRow: number | null
  onPick: (rowId: number) => void
}) {
  const total = Math.max(rows.length, 1)
  return (
    <div
      className="relative h-full border-x border-line bg-surface-2"
      aria-label="Change map"
    >
      {rows.map((row) => {
        if (!row.a_rects.length && !row.b_rects.length) return null
        const top = (row.row_id / total) * 100
        const active = row.row_id === activeRow
        return (
          <button
            key={row.row_id}
            onClick={() => onPick(row.row_id)}
            title={`${row.kind} — row ${row.row_id}`}
            className="absolute left-0 w-full"
            style={{ top: `${top}%`, height: '4px' }}
          >
            {!!row.a_rects.length && (
              <span
                className={clsx(
                  'absolute left-0 h-full w-1/2 rounded-l-full bg-del',
                  active ? 'opacity-100' : 'opacity-55',
                )}
              />
            )}
            {!!row.b_rects.length && (
              <span
                className={clsx(
                  'absolute right-0 h-full w-1/2 rounded-r-full bg-ins',
                  active ? 'opacity-100' : 'opacity-55',
                )}
              />
            )}
            {active && (
              <span
                className="absolute inset-x-0 -top-px h-[6px] ring-1 ring-inset ring-ink/40"
                aria-hidden="true"
              />
            )}
          </button>
        )
      })}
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
