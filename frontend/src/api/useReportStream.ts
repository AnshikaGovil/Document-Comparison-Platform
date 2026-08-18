import { useEffect, useRef, useState } from 'react'
import { api } from './client'
import type { AIEntry, AISummary, ChangeType } from './types'

/**
 * Live AI analysis, delivered as it is generated.
 *
 * Generation is slow enough that a large report is minutes of work. Waiting for
 * `ai_ready` and then fetching everything gives the reviewer a spinner for all
 * of it; this shows each analysed change the moment the server validates it, and
 * the executive summary when it lands.
 *
 * Two properties worth knowing:
 *
 * - **The stream is a replay.** The server keeps every event and re-sends from
 *   the beginning on connect, so opening the tab late, reloading, or a browser
 *   reconnect all recover the full set. This hook de-duplicates by `change_id`,
 *   which is what makes that safe.
 * - **It is additive.** If the stream fails entirely, `ReportView` still renders
 *   from the ordinary `GET /report` fetch once `ai_ready` fires. Streaming is a
 *   better way to see the same data, never the only way.
 */

export interface StreamedEntry extends AIEntry {
  change_id: string
  type: ChangeType
  section_path: string[]
  before: string
  after: string
}

/**
 * Note what is **not** here: the `start` event carries the model's name, and
 * this hook deliberately drops it on the floor. Which weights produced a
 * sentence is deployment trivia rather than something a reviewer can act on, and
 * leaving it out of the state is what makes that stick — a field nothing holds
 * cannot be rendered by accident later.
 */
export interface ReportStreamState {
  entries: StreamedEntry[]
  summary: AISummary | null
  done: number
  total: number
  streaming: boolean
  finished: boolean
  /** Material changes left with the deterministic floor for budget reasons. */
  deferred: number
}

const EMPTY: ReportStreamState = {
  entries: [],
  summary: null,
  done: 0,
  total: 0,
  streaming: false,
  finished: false,
  deferred: 0,
}

export function useReportStream(
  jobId: string | null,
  enabled: boolean,
): ReportStreamState {
  const [state, setState] = useState<ReportStreamState>(EMPTY)
  // Ids already applied, so a replay after reconnect does not duplicate rows.
  const seen = useRef<Set<string>>(new Set())

  useEffect(() => {
    if (!jobId || !enabled) return
    seen.current = new Set()
    setState({ ...EMPTY, streaming: true })

    if (typeof EventSource === 'undefined') {
      setState((s) => ({ ...s, streaming: false }))
      return
    }

    const source = new EventSource(api.reportStreamUrl(jobId))
    let closed = false

    const close = () => {
      if (!closed) {
        closed = true
        source.close()
      }
    }

    const on = (name: string, fn: (data: any) => void) =>
      source.addEventListener(name, (ev) => {
        try {
          fn(JSON.parse((ev as MessageEvent).data))
        } catch {
          /* a malformed frame must not take the stream down */
        }
      })

    on('start', (d) =>
      setState((s) => ({
        ...s,
        total: d.total ?? 0,
        deferred: d.deferred ?? 0,
        streaming: true,
      })),
    )

    on('entry', (d) => {
      const entry = d.entry as StreamedEntry | undefined
      if (!entry?.change_id || seen.current.has(entry.change_id)) return
      seen.current.add(entry.change_id)
      setState((s) => ({ ...s, entries: [...s.entries, entry] }))
    })

    on('progress', (d) =>
      setState((s) => ({ ...s, done: d.done ?? s.done, total: d.total ?? s.total })),
    )

    on('summary', (d) =>
      setState((s) => ({ ...s, summary: (d.summary ?? null) as AISummary | null })),
    )

    on('done', () => {
      setState((s) => ({ ...s, streaming: false, finished: true }))
      close()
    })

    source.onerror = () => {
      // EventSource reconnects on its own and the server replays, so a transient
      // drop needs no handling. Only a closed connection is terminal.
      if (source.readyState === EventSource.CLOSED) {
        setState((s) => ({ ...s, streaming: false }))
      }
    }

    return close
  }, [jobId, enabled])

  return state
}
