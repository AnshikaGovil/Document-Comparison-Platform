import {
  forwardRef,
  useEffect,
  useRef,
  useState,
  type UIEventHandler,
} from 'react'
import clsx from 'clsx'
import * as pdfjs from 'pdfjs-dist'
import type { PDFDocumentProxy } from 'pdfjs-dist'
import type { HighlightRect, ViewRow } from '../api/types'

/** Overlay colours, keyed by what the rectangle is claiming about the text. */
const RECT_STYLE: Record<
  HighlightRect['kind'],
  { base: string; selected: string; label: string }
> = {
  delete: {
    base: 'bg-del/25 hover:bg-del/40',
    selected: 'bg-del/45 outline-del',
    label: 'Removed text',
  },
  insert: {
    base: 'bg-ins/25 hover:bg-ins/40',
    selected: 'bg-ins/45 outline-ins',
    label: 'Added text',
  },
  moved: {
    base: 'bg-mov/25 hover:bg-mov/40',
    selected: 'bg-mov/45 outline-mov',
    label: 'Moved text',
  },
}

interface PageGeom {
  page: number
  width: number
  height: number
}

interface PlacedRect extends HighlightRect {
  row: ViewRow
}

interface Props {
  label: string
  src: string
  pages: PageGeom[]
  rects: Map<number, PlacedRect[]>
  zoom: number
  selectedChangeId: string | null
  onSelectChange: (id: string | null) => void
  onScroll: UIEventHandler<HTMLDivElement>
}

/**
 * One document rendered as a stack of pdf.js canvases, with highlight
 * rectangles absolutely positioned over each page.
 *
 * Coordinate handling is the part that has to be exactly right. PDF user space
 * has its origin at the **bottom-left** and y increasing upwards; CSS has its
 * origin at the top-left with y increasing downwards. Every rectangle is
 * therefore flipped through the page height and scaled by the same factor
 * pdf.js used to raster the page, so highlights stay welded to their glyphs at
 * any zoom level.
 */
const PdfPane = forwardRef<HTMLDivElement, Props>(function PdfPane(
  { label, src, pages, rects, zoom, selectedChangeId, onSelectChange, onScroll },
  ref,
) {
  const [doc, setDoc] = useState<PDFDocumentProxy | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    setError(null)
    // Keep the loading task, not the document: destroying the *task* is what
    // tears down the worker and aborts an in-flight fetch.
    const task = pdfjs.getDocument({ url: src })
    task.promise
      .then((d) => {
        if (!cancelled) setDoc(d)
      })
      .catch((e) => {
        if (!cancelled) setError(String(e?.message ?? e))
      })
    return () => {
      cancelled = true
      task.destroy()
    }
  }, [src])

  return (
    <div className="flex min-h-0 flex-col bg-surface">
      <div className="flex shrink-0 items-baseline gap-2 border-b border-line-soft bg-surface-2/70 px-3 py-1.5">
        {/* Never uppercased: this is a filename, and `CA_GTC_2006-03.PDF` is
            not the name of the file the reviewer uploaded. The label reads as
            a heading through weight and colour instead. */}
        <span className="truncate text-[12px] font-semibold text-ink-2" title={label}>
          {label}
        </span>
        {doc && (
          <span className="shrink-0 text-[11px] tabular-nums text-muted">
            {doc.numPages} page{doc.numPages === 1 ? '' : 's'}
          </span>
        )}
      </div>

      <div
        ref={ref}
        onScroll={onScroll}
        className="min-h-0 flex-1 overflow-auto bg-canvas p-4"
      >
        {error && (
          <div className="rounded-sharp border-l-2 border-high bg-high-soft p-3 text-sm">
            Could not render this document: {error}
          </div>
        )}
        {!doc && !error && (
          <div className="p-6 text-sm text-muted">Loading document…</div>
        )}
        {doc &&
          Array.from({ length: doc.numPages }, (_, i) => (
            <PdfPage
              key={i}
              doc={doc}
              pageNumber={i + 1}
              geom={pages.find((p) => p.page === i)}
              rects={rects.get(i) ?? []}
              zoom={zoom}
              selectedChangeId={selectedChangeId}
              onSelectChange={onSelectChange}
            />
          ))}
      </div>
    </div>
  )
})

export default PdfPane

function PdfPage({
  doc,
  pageNumber,
  geom,
  rects,
  zoom,
  selectedChangeId,
  onSelectChange,
}: {
  doc: PDFDocumentProxy
  pageNumber: number
  geom: PageGeom | undefined
  rects: PlacedRect[]
  zoom: number
  selectedChangeId: string | null
  onSelectChange: (id: string | null) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const [visible, setVisible] = useState(pageNumber <= 2)
  const hostRef = useRef<HTMLDivElement>(null)

  // Render lazily: a 300-page document must not raster every page up front.
  useEffect(() => {
    const el = hostRef.current
    if (!el || visible) return
    const io = new IntersectionObserver(
      (entries) => entries.some((e) => e.isIntersecting) && setVisible(true),
      { rootMargin: '800px' },
    )
    io.observe(el)
    return () => io.disconnect()
  }, [visible])

  useEffect(() => {
    if (!visible) return
    let cancelled = false
    let task: { cancel: () => void } | null = null

    doc.getPage(pageNumber).then((page) => {
      if (cancelled) return
      const viewport = page.getViewport({ scale: zoom })
      const canvas = canvasRef.current
      if (!canvas) return
      const ratio = window.devicePixelRatio || 1
      canvas.width = Math.floor(viewport.width * ratio)
      canvas.height = Math.floor(viewport.height * ratio)
      canvas.style.width = `${viewport.width}px`
      canvas.style.height = `${viewport.height}px`
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.scale(ratio, ratio)
      setSize({ w: viewport.width, h: viewport.height })
      const render = page.render({ canvasContext: ctx, viewport, canvas })
      task = render
      render.promise.catch(() => undefined)
    })

    return () => {
      cancelled = true
      task?.cancel()
    }
  }, [doc, pageNumber, zoom, visible])

  // PDF points -> rendered CSS pixels. Falls back to the rendered size when the
  // backend did not report page geometry.
  const pw = geom?.width ?? 612
  const ph = geom?.height ?? 792
  const scaleX = size ? size.w / pw : 0
  const scaleY = size ? size.h / ph : 0

  return (
    <div
      ref={hostRef}
      className="relative mx-auto mb-4 w-fit rounded-[2px] bg-white shadow-page ring-1 ring-line"
      data-page={pageNumber}
    >
      <canvas ref={canvasRef} className="block rounded-[2px]" />
      {!visible && (
        <div
          style={{ width: pw * zoom, height: ph * zoom }}
          className="flex items-center justify-center text-xs tabular-nums text-muted"
        >
          Page {pageNumber}
        </div>
      )}

      {size &&
        rects.map((r, i) => {
          const [x0, y0, x1, y1] = r.bbox
          const selected =
            !!r.row.change_id && r.row.change_id === selectedChangeId
          return (
            <button
              key={i}
              data-block={
                r.kind === 'delete' ? r.row.a_block_id : r.row.b_block_id
              }
              aria-label={RECT_STYLE[r.kind].label}
              onClick={() => onSelectChange(r.row.change_id ?? null)}
              title={`${r.row.kind}${
                r.row.section_path.length
                  ? ' — ' + r.row.section_path.join(' › ')
                  : ''
              }`}
              className={clsx(
                'absolute rounded-[1px] transition-colors',
                RECT_STYLE[r.kind].base,
                selected && 'outline outline-2 outline-offset-1',
                selected && RECT_STYLE[r.kind].selected,
              )}
              style={{
                left: x0 * scaleX,
                // Flip the y axis: PDF origin is bottom-left, CSS is top-left.
                top: (ph - y1) * scaleY,
                width: Math.max((x1 - x0) * scaleX, 2),
                height: Math.max((y1 - y0) * scaleY, 2),
              }}
            />
          )
        })}
    </div>
  )
}
