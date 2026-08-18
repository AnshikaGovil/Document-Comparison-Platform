/**
 * FE-2.3 — the alignment-map scroll sync (plan.md §7.2 V1).
 *
 * "Two virtualized panes, **scroll-synced via the block alignment map**, not by
 * percentage." That distinction is the whole point. Percentage sync looks fine
 * on two 20-page documents and falls apart completely on the `118hr815` pair —
 * 2 pages against 110 — where the correct behaviour is that scrolling to the
 * one paragraph in A that survived should land on its counterpart deep in B,
 * not 2% of the way down.
 *
 * The map is built from matched change pairs plus unchanged anchors, giving a
 * piecewise-linear correspondence between the two panes' row indices. Between
 * known anchor pairs we interpolate; outside them we clamp.
 */

import type { Change } from '../api/types'

export interface AnchorPair {
  a: number
  b: number
}

/** A row rendered in one pane. */
export interface Row {
  key: string
  /** Index of the originating change, or null for context/unchanged rows. */
  changeIndex: number | null
  side: 'a' | 'b' | 'both'
}

/**
 * Build the correspondence from ordered changes.
 *
 * Both panes render the same ordered change list, so row i in A and row i in B
 * correspond by construction for matched changes. Pure inserts occupy a row in
 * B with no A counterpart and vice versa — those are exactly the points where a
 * percentage mapping drifts, and where interpolation between surrounding
 * anchors keeps the panes honest.
 */
export function buildAlignmentMap(changes: Change[]): AnchorPair[] {
  const pairs: AnchorPair[] = [{ a: 0, b: 0 }]
  let aRow = 0
  let bRow = 0

  for (const c of changes) {
    const hasA = c.before.text.length > 0 || c.before.block_ids.length > 0
    const hasB = c.after.text.length > 0 || c.after.block_ids.length > 0

    if (hasA) aRow += 1
    if (hasB) bRow += 1

    // Only a two-sided change is a reliable anchor: it pins a known position in
    // A to a known position in B.
    if (hasA && hasB) pairs.push({ a: aRow, b: bRow })
  }
  pairs.push({ a: aRow + 1, b: bRow + 1 })
  return pairs
}

/**
 * Map a row index in one pane to the corresponding row in the other,
 * interpolating linearly between the surrounding anchors.
 */
export function mapRow(
  map: AnchorPair[],
  row: number,
  from: 'a' | 'b',
): number {
  if (map.length === 0) return row
  const src = (p: AnchorPair) => (from === 'a' ? p.a : p.b)
  const dst = (p: AnchorPair) => (from === 'a' ? p.b : p.a)

  if (row <= src(map[0])) return dst(map[0])
  const last = map[map.length - 1]
  if (row >= src(last)) return dst(last)

  // Binary search for the bracketing anchor pair.
  let lo = 0
  let hi = map.length - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (src(map[mid]) <= row) lo = mid
    else hi = mid
  }

  const s0 = src(map[lo])
  const s1 = src(map[hi])
  const d0 = dst(map[lo])
  const d1 = dst(map[hi])
  if (s1 === s0) return d0
  const t = (row - s0) / (s1 - s0)
  return Math.round(d0 + t * (d1 - d0))
}

/** Guard against the feedback loop where each pane's scroll drives the other. */
export function makeScrollSync() {
  let suppressed: 'a' | 'b' | null = null
  let timer: number | undefined

  return {
    shouldHandle(side: 'a' | 'b'): boolean {
      return suppressed !== side
    },
    suppress(side: 'a' | 'b') {
      suppressed = side
      if (timer) window.clearTimeout(timer)
      timer = window.setTimeout(() => {
        suppressed = null
      }, 120)
    },
  }
}
