/**
 * Display names for the two documents.
 *
 * The backend writes uploads to `a_<name>` and `b_<name>` (`app/api.py`) so that
 * the two sides cannot collide on disk — which matters precisely because the
 * most common comparison of all is one file against another revision *of the
 * same name*. That prefix is a storage detail; it has no business on screen,
 * where it reads as part of the document's name.
 *
 * Two cases, and the distinction is the whole point:
 *
 * - **The names differ.** The names themselves already say which is which, so
 *   the prefixes are simply removed: `contract_2019.pdf` → `contract_2024.pdf`.
 * - **The names are the same.** Removing the prefixes would leave two identical
 *   labels and no way to tell the panes apart, so they become `old_` and
 *   `revised_` — which says what `a_`/`b_` was trying to say, in words a
 *   reviewer already uses.
 *
 * Comparison is case-insensitive because the platform this runs on is: a user
 * who uploads `Contract.pdf` and `contract.pdf` means them as the same name, and
 * showing two labels that differ only in a capital letter helps nobody.
 */

export interface DocNames {
  a: string
  b: string
  /** True when the uploads shared a filename, so the labels are synthesised. */
  synthesised: boolean
}

const FALLBACK_A = 'Document A'
const FALLBACK_B = 'Document B'

/** Strip one leading upload prefix, and only the one that belongs to this side. */
function unprefix(name: string, side: 'a' | 'b'): string {
  const prefix = `${side}_`
  return name.toLowerCase().startsWith(prefix) ? name.slice(prefix.length) : name
}

export function docNames(
  rawA: string | null | undefined,
  rawB: string | null | undefined,
): DocNames {
  const a = unprefix((rawA ?? '').trim(), 'a')
  const b = unprefix((rawB ?? '').trim(), 'b')

  if (!a || !b) {
    return { a: a || FALLBACK_A, b: b || FALLBACK_B, synthesised: !a && !b }
  }

  if (a.toLowerCase() === b.toLowerCase()) {
    return { a: `old_${a}`, b: `revised_${b}`, synthesised: true }
  }

  return { a, b, synthesised: false }
}

/**
 * The same pair, as column headers.
 *
 * A table column is read dozens of times while scanning down it, so it gets the
 * shortest label that still identifies the document — the extension carries no
 * information when both columns have the same one, and a long name in a narrow
 * column truncates to nothing useful.
 */
export function docColumnNames(
  rawA: string | null | undefined,
  rawB: string | null | undefined,
): DocNames {
  const names = docNames(rawA, rawB)
  if (names.synthesised) return { a: 'Original', b: 'Revised', synthesised: true }
  return { a: stem(names.a), b: stem(names.b), synthesised: false }
}

function stem(name: string): string {
  const cut = name.lastIndexOf('.')
  return cut > 0 ? name.slice(0, cut) : name
}
