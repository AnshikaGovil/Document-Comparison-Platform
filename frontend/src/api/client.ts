import type {
  HealthResponse,
  JobStatusResponse,
  ReportResponse,
  ReportSection,
  ViewResponse,
} from './types'

const BASE = import.meta.env.VITE_API_BASE ?? ''

export class ApiError extends Error {
  code: string
  status: number
  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

/**
 * The backend is a separate process the user starts themselves, so "it is not
 * running" is a routine state rather than an exotic failure. It reaches the
 * browser in two different shapes, and neither one says what to do:
 *
 * 1. **Talking to the backend directly** (`VITE_API_BASE` set, or a built app
 *    served from another origin) — the connection is refused and `fetch` throws
 *    a bare `TypeError: Failed to fetch`.
 * 2. **Through the Vite dev proxy** — the *proxy* is alive, so the browser gets
 *    a reply: `HTTP 500` with `content-type: text/plain` and an **empty body**.
 *    Verified by fetching `/v1/health` with the backend stopped.
 *
 * The second is the one worth commenting on, because it is indistinguishable
 * from a real server error by status alone. A genuine FastAPI failure sends a
 * JSON body; the proxy's does not. An empty 5xx is therefore reported as
 * unreachable-or-crashed rather than as a plain HTTP 500, which is what a
 * reader can act on — and the message says "or crashed" because an empty body
 * cannot prove which.
 */
const UNREACHABLE = 'BACKEND_UNREACHABLE'

function unreachable(path: string, detail: string): ApiError {
  return new ApiError(
    0,
    UNREACHABLE,
    `Cannot reach the comparison backend at ${BASE || window.location.origin}` +
      `${path}. Start it with "uvicorn app.api:app --host 127.0.0.1 --port 8000"` +
      ` from the backend/ directory, then try again. (${detail})`,
  )
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch (cause) {
    throw unreachable(path, String(cause))
  }
  if (!res.ok) {
    let code = `HTTP_${res.status}`
    let message = res.statusText
    const raw = await res.text()
    try {
      const body = JSON.parse(raw)
      const detail = body?.detail ?? body
      if (detail && typeof detail === 'object') {
        code = detail.code ?? code
        message = detail.message ?? message
      }
    } catch {
      /* non-JSON error body; keep the status text */
    }
    // An empty 5xx is the dev proxy reporting that it could not reach the
    // backend — the API itself always sends a JSON body, even for a 500.
    if (res.status >= 500 && !raw.trim()) {
      throw unreachable(path, `the dev server returned an empty HTTP ${res.status}`)
    }
    throw new ApiError(res.status, code, message)
  }
  return (await res.json()) as T
}

export const api = {
  health: () => request<HealthResponse>('/v1/health'),

  submit: async (
    fileA: File,
    fileB: File,
    profile: string,
  ): Promise<JobStatusResponse> => {
    const form = new FormData()
    form.append('file_a', fileA)
    form.append('file_b', fileB)
    form.append('profile', profile)
    return request<JobStatusResponse>('/v1/comparisons', {
      method: 'POST',
      body: form,
    })
  },

  job: (jobId: string) => request<JobStatusResponse>(`/v1/comparisons/${jobId}`),

  report: (jobId: string) =>
    request<ReportResponse>(`/v1/comparisons/${jobId}/report`),

  view: (jobId: string, offset = 0, limit = 2000) =>
    request<ViewResponse>(
      `/v1/comparisons/${jobId}/view?offset=${offset}&limit=${limit}`,
    ),

  /**
   * URL of one report as a PDF. Not a `fetch` — the browser downloads it.
   *
   * Returning a URL rather than bytes lets an ordinary `<a download>` do the
   * work: the browser streams the response straight to disk, shows its own
   * progress, and uses the `Content-Disposition` filename the server chose. The
   * fetch-into-a-Blob-and-synthesise-an-anchor alternative buffers the whole
   * file in memory, loses that filename unless it is duplicated here, and needs
   * its own error path for a download the browser already knows how to report.
   */
  reportPdfUrl: (jobId: string, section: ReportSection) =>
    `${BASE}/v1/comparisons/${jobId}/report.pdf?section=${section}`,

  /**
   * SSE endpoint delivering AI entries as they are generated.
   *
   * A URL rather than a fetch, because `EventSource` owns the connection and
   * its reconnect behaviour. The server replays from event 0, so a reconnect
   * re-sends everything and the consumer de-duplicates — which is what makes
   * a dropped connection recover with no gap.
   */
  reportStreamUrl: (jobId: string) =>
    `${BASE}/v1/comparisons/${jobId}/report/stream`,
}

/**
 * Polling interval for job status.
 *
 * plan.md FE-1.5 asks for exponential backoff. The shape matters: the
 * deterministic phase completes in seconds and the user is watching it, so poll
 * fast early. Enrichment on a 4B local model can take minutes, so back off hard
 * once `deterministic_ready` has fired and the diff is already on screen.
 */
export function pollInterval(job: JobStatusResponse | undefined, attempt: number): number | false {
  if (!job) return 500
  if (job.status === 'complete' || job.status === 'failed') return false
  if (!job.deterministic_ready) return Math.min(500 * 1.4 ** attempt, 3000)
  return Math.min(2000 * 1.3 ** attempt, 15000)
}
