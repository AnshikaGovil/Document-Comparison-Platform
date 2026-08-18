import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { ApiError, api, pollInterval } from './api/client'
import { useReportStream } from './api/useReportStream'
import type { JobStatusResponse, ReportSection } from './api/types'
import { Button, Callout, Segmented, Spinner } from './components/primitives'
import {
  IconAlert,
  IconArrowRight,
  IconChevronDown,
  IconChevronLeft,
  IconDocuments,
  IconDownload,
} from './components/icons'
import { docNames } from './lib/docNames'
import CompareView from './views/CompareView'
import OverlayView from './views/OverlayView'
import MetadataPanel from './views/MetadataPanel'
import ReportView from './views/ReportView'
import SimilarityPanel from './views/SimilarityPanel'
import UploadView from './views/UploadView'

type Tab = 'changes' | 'similarity' | 'metadata' | 'report'

/**
 * The comparison currently open, carried in the URL.
 *
 * Without this a reload dropped the reviewer back at the upload form with the
 * comparison still sitting complete on the server — an easy thing to do on a
 * report that has been generating for minutes, and unrecoverable, because the
 * job id existed only in React state. It also makes a comparison linkable: a
 * reviewer can send a colleague the exact analysis rather than the instruction
 * to upload the same two files.
 *
 * `replaceState` rather than `pushState`, because starting a new comparison is
 * not a navigation the back button should walk through.
 */
function jobIdFromUrl(): string | null {
  if (typeof window === 'undefined') return null
  return new URLSearchParams(window.location.search).get('c')
}

function setJobIdInUrl(id: string | null) {
  const url = new URL(window.location.href)
  if (id) url.searchParams.set('c', id)
  else url.searchParams.delete('c')
  window.history.replaceState(null, '', url.toString())
}

export default function App() {
  const [jobId, setJobIdState] = useState<string | null>(jobIdFromUrl)

  const setJobId = (id: string | null) => {
    setJobIdInUrl(id)
    setJobIdState(id)
  }
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [tab, setTab] = useState<Tab>('changes')
  /** V1 render mode: the original pages with overlays, or extracted text. */
  const [mode, setMode] = useState<'overlay' | 'text'>('overlay')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  const health = useQuery({ queryKey: ['health'], queryFn: api.health })

  const job = useQuery<JobStatusResponse>({
    queryKey: ['job', jobId],
    queryFn: () => api.job(jobId!),
    enabled: !!jobId,
    refetchInterval: (q) => {
      const next = pollInterval(q.state.data, attempt)
      return next === false ? false : next
    },
    // React Query suspends `refetchInterval` while the document is hidden, so
    // polling stops the moment the user switches tab. Enrichment on a local
    // model runs for minutes — switching away is the expected behaviour, not an
    // edge case — and on return the job had long since completed while the UI
    // still read "Generating analysis…", permanently, because nothing was left
    // to trigger a fetch. Observed with `document.visibilityState === 'hidden'`
    // against a backend already reporting `status: complete, ai_ready: true`.
    refetchIntervalInBackground: true,
  })

  useEffect(() => {
    if (job.isFetching) setAttempt((a) => a + 1)
  }, [job.isFetching])

  /**
   * V1's document rendering. Fetched as soon as `deterministic_ready` fires —
   * it is part of the deterministic phase and must never wait on the model.
   */
  const view = useQuery({
    queryKey: ['view', jobId],
    queryFn: () => api.view(jobId!),
    enabled: !!jobId && !!job.data?.deterministic_ready,
    retry: false,
    staleTime: Infinity,
  })

  /**
   * V4 is fetched only once `ai_ready` fires. This is the two-phase contract
   * (design_document.md §5.2) expressed in the client: V1/V2/V3 render off
   * `deterministic_ready` and never wait on the model.
   */
  const report = useQuery({
    queryKey: ['report', jobId],
    queryFn: () => api.report(jobId!),
    enabled: !!jobId && !!job.data?.ai_ready,
    retry: false,
  })

  /**
   * Live AI analysis. Started at the two-phase boundary rather than when the
   * report tab is opened, so a reviewer who switches over late finds the work
   * already done rather than starting it.
   */
  const reportStream = useReportStream(
    jobId,
    !!jobId && !!job.data?.deterministic_ready && !job.data?.ai_ready,
  )

  const submit = async (a: File, b: File, profile: string) => {
    setBusy(true)
    setSubmitError(null)
    try {
      const created = await api.submit(a, b, profile)
      setJobId(created.job_id)
      setAttempt(0)
      setTab('changes')
      setSelectedId(null)
    } catch (e) {
      setSubmitError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e))
    } finally {
      setBusy(false)
    }
  }

  const cs = job.data?.changeset ?? null
  const ready = !!job.data?.deterministic_ready && !!cs

  /** Upload prefixes off, or `old_`/`revised_` when both files share a name. */
  const names = useMemo(
    () => docNames(cs?.doc_a.filename, cs?.doc_b.filename),
    [cs?.doc_a.filename, cs?.doc_b.filename],
  )

  if (!jobId) {
    return (
      <div className="min-h-screen bg-canvas text-ink">
        <UploadView onSubmit={submit} busy={busy} error={submitError} />
        <BackendUnreachableNotice reachable={!!health.data} error={health.error} />
      </div>
    )
  }

  return (
    <div className="flex h-screen flex-col bg-canvas text-ink">
      <header className="flex h-12 shrink-0 items-center gap-3 border-b border-line bg-surface px-3">
        <Button variant="ghost" onClick={() => setJobId(null)} className="-ml-1">
          <IconChevronLeft size={14} />
          New comparison
        </Button>

        <span className="h-5 w-px bg-line" aria-hidden="true" />

        {cs && <DocumentPair a={names.a} b={names.b} />}

        <JobStatusPill
          status={job.data?.status}
          pct={job.data?.progress.pct ?? 0}
          stage={job.data?.progress.stage}
        />
      </header>

      {job.data?.error && (
        <div className="p-4">
          <Callout tone="error" title={job.data.error.code}>
            {job.data.error.message}
          </Callout>
        </div>
      )}

      {!ready && !job.data?.error && (
        <div className="flex flex-1 items-center justify-center">
          <div className="flex flex-col items-center gap-3">
            <Spinner label={`${job.data?.progress.stage ?? 'queued'}…`} />
            <p className="max-w-xs text-center text-xs text-muted">
              Parsing both documents, aligning their structure and scoring the
              difference.
            </p>
          </div>
        </div>
      )}

      {ready && cs && (
        <>
          <nav
            className="flex shrink-0 items-stretch gap-1 border-b border-line bg-surface px-2"
            role="tablist"
          >
            {(
              [
                ['changes', 'Changes', cs.stats.total],
                ['similarity', 'Similarity', null],
                ['metadata', 'Metadata', cs.metadata_diff.length],
                // No progress fraction: the AI report states no counts (see the
                // header of `ReportView`), and a tab reading "AI report (31/60)"
                // puts the number back in the most visible place on the page.
                ['report', 'AI report', null],
              ] as const
            ).map(([key, label, count]) => (
              <button
                key={key}
                role="tab"
                aria-selected={tab === key}
                onClick={() => setTab(key)}
                className={clsx(
                  'relative -mb-px flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-[13px] transition-colors duration-100',
                  tab === key
                    ? 'border-accent font-semibold text-ink'
                    : 'border-transparent text-muted hover:text-ink',
                )}
              >
                {label}
                {count !== null && count > 0 && (
                  <span
                    className={clsx(
                      'rounded-full px-1.5 py-px text-[10px] font-medium tabular-nums',
                      tab === key
                        ? 'bg-accent-soft text-accent'
                        : 'bg-surface-2 text-muted',
                    )}
                  >
                    {count.toLocaleString()}
                  </span>
                )}
                {key === 'report' && reportStream.streaming && (
                  <span
                    className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent"
                    title="Analysis in progress"
                  />
                )}
              </button>
            ))}

            <div className="ml-auto flex items-center gap-2 py-1.5">
              {tab === 'changes' && (
                <Segmented
                  value={mode}
                  onChange={setMode}
                  options={[
                    {
                      value: 'overlay',
                      label: 'Original',
                      title: 'Render the original pages with highlights',
                      disabled: !view.data?.overlay_available,
                    },
                    {
                      value: 'text',
                      label: 'Text',
                      title: 'Extracted text, side by side',
                    },
                  ]}
                />
              )}
              <DownloadPdfButton jobId={jobId} tab={tab} />
            </div>
          </nav>

          {cs.warnings.length > 0 && <WarningStrip warnings={cs.warnings} />}

          <main className="min-h-0 flex-1 overflow-hidden">
            {tab === 'changes' &&
              (mode === 'overlay' && view.data?.overlay_available ? (
                <OverlayView
                  jobId={jobId}
                  view={view.data}
                  names={names}
                  selectedChangeId={selectedId}
                  onSelectChange={setSelectedId}
                />
              ) : (
                <CompareView
                  changeset={cs}
                  view={view.data}
                  names={names}
                  loading={view.isLoading}
                  selectedChangeId={selectedId}
                  onSelectChange={setSelectedId}
                />
              ))}
            {tab === 'similarity' && <SimilarityPanel similarity={cs.similarity} />}
            {tab === 'metadata' && (
              <MetadataPanel
                diffs={cs.metadata_diff}
                docA={cs.doc_a.filename}
                docB={cs.doc_b.filename}
              />
            )}
            {tab === 'report' && (
              <ReportView
                report={report.data}
                aiReady={!!job.data?.ai_ready}
                loading={job.data?.status === 'enriching' || report.isLoading}
                error={report.error instanceof ApiError ? report.error.message : null}
                stream={reportStream}
                onNavigateToChange={(id) => {
                  setSelectedId(id)
                  setTab('changes')
                }}
              />
            )}
          </main>
        </>
      )}
    </div>
  )
}

/**
 * The two documents, in the header, as one object rather than two labels.
 *
 * The arrow between them is the whole point: it says which way the comparison
 * runs, which the old `A → B` never quite did once the letters were replaced by
 * real filenames. Long names truncate from the right and keep their tooltip.
 */
function DocumentPair({ a, b }: { a: string; b: string }) {
  return (
    <div className="flex min-w-0 items-center gap-2 text-[13px]">
      <IconDocuments size={15} className="shrink-0 text-muted" />
      <span className="max-w-[26ch] truncate font-medium" title={a}>
        {a}
      </span>
      <IconArrowRight size={13} className="shrink-0 text-muted" />
      <span className="max-w-[26ch] truncate font-medium" title={b}>
        {b}
      </span>
    </div>
  )
}

/**
 * Job state, as a pill rather than as `complete · 100%`.
 *
 * While work is outstanding it shows the stage and a determinate bar — this one
 * *is* a percentage the backend actually knows, and it describes the pipeline,
 * not the AI report, so it is not the figure `ReportView` refuses to print.
 * Once everything is done it collapses to a quiet "Complete" and stops drawing
 * attention to itself.
 */
function JobStatusPill({
  status,
  pct,
  stage,
}: {
  status: string | undefined
  pct: number
  stage: string | undefined
}) {
  const done = status === 'complete'
  const failed = status === 'failed'

  return (
    <div className="ml-auto flex shrink-0 items-center gap-2">
      {!done && !failed && (
        <div className="h-1 w-20 overflow-hidden rounded-full bg-surface-3">
          <div
            className="h-full rounded-full bg-accent transition-[width] duration-500"
            style={{ width: `${Math.min(100, Math.max(4, pct))}%` }}
          />
        </div>
      )}
      <span
        className={clsx(
          'inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-medium capitalize',
          failed && 'bg-high-soft text-high',
          done && 'bg-ins-soft text-ins',
          !done && !failed && 'bg-surface-2 text-ink-2',
        )}
      >
        {!done && !failed && (
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
        )}
        {failed ? 'Failed' : done ? 'Complete' : (stage ?? status ?? 'queued')}
      </span>
    </div>
  )
}

/** Tab state to the `section` name the report endpoint uses. */
const TAB_SECTION: Record<Tab, ReportSection> = {
  changes: 'changes',
  similarity: 'similarity',
  metadata: 'metadata',
  report: 'ai',
}

const TAB_LABEL: Record<Tab, string> = {
  changes: 'Changes',
  similarity: 'Similarity',
  metadata: 'Metadata',
  report: 'AI',
}

/**
 * Download the *currently shown* report as a PDF.
 *
 * One control rather than four, because it always exports what the reviewer is
 * looking at — every one of the four surfaces is reachable by opening its tab —
 * and because the tab strip is where the tab-scoped controls already live.
 *
 * A plain anchor, not a click handler: `download` on a same-origin link makes
 * the browser stream the response to disk under the filename the server sends,
 * with its own progress and its own error reporting. Nothing here has to
 * reimplement any of that.
 */
function DownloadPdfButton({ jobId, tab }: { jobId: string; tab: Tab }) {
  const label = TAB_LABEL[tab]
  return (
    <a
      href={api.reportPdfUrl(jobId, TAB_SECTION[tab])}
      download
      title={`Download the ${label} report as a PDF`}
      aria-label={`Download the ${label} report as a PDF`}
      className="inline-flex h-6 select-none items-center gap-1.5 rounded-sharp border border-line-strong bg-surface px-2 text-[11px] font-medium text-ink transition-colors duration-100 hover:bg-surface-2"
    >
      <IconDownload size={13} />
      PDF
    </a>
  )
}

/**
 * Parser notices, collapsed to one line.
 *
 * These are diagnostics about the *parse* ("joined 268 line-broken words"), not
 * about the comparison, and they are almost always the same three on a PDF pair.
 * Rendered as stacked callouts they took roughly 40% of the viewport above the
 * documents — on a 709px-tall window the page images started below the fold,
 * which is the one thing a side-by-side view cannot afford. Collapsed by
 * default, one click to read them.
 */
function WarningStrip({ warnings }: { warnings: string[] }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="shrink-0 border-b border-med/30 bg-med-soft px-3 text-xs">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 py-1.5 text-left text-med"
      >
        <IconAlert size={13} className="shrink-0" />
        <span className="font-medium">
          {warnings.length} parser notice{warnings.length === 1 ? '' : 's'}
        </span>
        <IconChevronDown
          size={13}
          className={clsx('transition-transform duration-150', open && 'rotate-180')}
        />
      </button>
      {open && (
        <ul className="space-y-1 pb-2.5 pl-[21px] text-ink-2">
          {warnings.map((w, i) => (
            <li key={i}>
              <span className="font-mono text-[11px] font-semibold text-med">
                {w.split(':')[0]}
              </span>{' '}
              {w.split(':').slice(1).join(':').trim()}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/**
 * Shown on the home page only when the backend cannot be reached.
 *
 * This used to be a footer reporting the backend version and which optional
 * layers were live on every visit. That is build information, not something a
 * reviewer arriving to compare two documents needs, so it is gone. What is kept
 * is the failure case: the health probe is the first request the app makes and
 * therefore the first thing to fail when the backend is not running, and saying
 * so here is what stops that arriving later as a bare "TypeError: Failed to
 * fetch" after the user has chosen two files.
 */
function BackendUnreachableNotice({
  reachable,
  error,
}: {
  reachable: boolean
  error?: unknown
}) {
  if (reachable) return null
  if (!(error instanceof ApiError) || error.code !== 'BACKEND_UNREACHABLE') {
    return null
  }
  return (
    <div className="mx-auto max-w-2xl px-6 pb-10">
      <Callout tone="error" title="Comparison backend unreachable">
        {error.message}
      </Callout>
    </div>
  )
}
