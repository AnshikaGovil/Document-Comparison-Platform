"""Whole-document word matching — the model Draftable uses, and the single
source of truth for the side-by-side view.

The property this module exists to guarantee
--------------------------------------------

    Every word of A is either **matched to an identical word of B**, or it is
    **highlighted**. Symmetrically for B. There is no third outcome.

That one sentence is the whole difference between a viewer a reviewer can trust
and one they cannot. The previous display path did not have it: block alignment
decided the structure, a flat token diff was consulted only as a *veto*, and an
8-gram heuristic un-marked any run that reappeared anywhere else in the other
document. On `contracts/nj_terms_2019-10 → 2021-12` that silently swallowed
1,726 words — including a 214-word insertion and a whole deleted clause about
the Prevailing Wage Act — which the viewer then painted as unchanged. A
suppression rule can only ever remove highlights, so every bug it has is a
*missed difference*, which is the one class of error a diff tool must not make.

So nothing here suppresses. Matching is the only way a word becomes unmarked,
and a match requires the two words to be equal.

How the matching is built
-------------------------

1. **Histogram-anchored recursive matching** (`_match_region`) produces the
   order-preserving core. This is git's `--histogram` strategy: inside a region,
   find the common word with the *fewest* occurrences, extend it into the
   longest run of equal words around it, accept that run as an anchor, and
   recurse into the region on either side. Anchoring on rare words is what keeps
   boilerplate-heavy legal text from mis-aligning — "the", "shall" and "Contractor"
   appear hundreds of times and carry no positional information, while a
   citation like `19:44A-20.13` appears once and pins the region exactly.

   `difflib.SequenceMatcher` (what this replaces) instead anchors on the
   *longest* common run regardless of how common its words are, and its autojunk
   heuristic discards any element occurring in more than 1% of a long sequence —
   which in a contract is every function word holding the prose together.

2. **Move recovery** (`_recover_moves`) over what step 1 left unmatched. A
   sequential matching can only call text unchanged when it is unchanged *in
   the same order*, so a relocated section arrives as a whole-section deletion
   beside a whole-section insertion. This pass pairs those two halves by
   k-gram lookup and marks both as ``MOVED`` — visible in the viewer, and
   distinct from both "unchanged" and "rewritten". That is the honest form of
   what the old `_suppress_relocated` was reaching for: it un-marked the text
   instead, which loses the fact that it moved *and* mislabels genuinely
   deleted text that happens to repeat elsewhere.

Everything here works on integer symbol ids, not strings, so equality is a
machine word compare and the recursion stays cheap on 200-page documents.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

#: Per-word outcome. The three values are exhaustive by construction.
EQUAL = 0    #: matched in document order — unchanged text
MOVED = 1    #: matched out of document order — the same text, relocated
CHANGED = 2  #: not matched — inserted (in B) or deleted (from A)

#: A word occurring more often than this inside a region is not usable as an
#: anchor: the cost of probing every occurrence is not repaid by the positional
#: information it carries. git's histogram diff uses the same cap for the same
#: reason. Regions where *every* common word is this frequent fall through to
#: the sequential fallback below.
MAX_CHAIN = 64

#: Region size past which the recursion stops looking for a rare anchor and
#: hands the region to `difflib`. Only reachable when a region is both large and
#: made entirely of high-frequency words.
FALLBACK_REGION = 4_000

#: Guard on recursion depth. Each level consumes at least one anchor run, so
#: this is only reached by pathological input.
MAX_DEPTH = 200

#: Shortest run of words the move pass will pair. Eight consecutive words
#: matching verbatim is far past coincidence in prose; below that, "moved" is
#: not a claim the evidence supports, and the text is better reported as an
#: ordinary deletion plus insertion.
MIN_MOVE_WORDS = 8


@dataclass
class Matching:
    """A total, exact correspondence between two word streams.

    ``a_partner[i]`` is the index in B that A's word *i* matches, or -1. The two
    arrays are consistent: ``a_partner[i] == j`` implies ``b_partner[j] == i``.

    ``a_op[i]`` is one of `EQUAL` / `MOVED` / `CHANGED`, and is a function of
    ``a_partner`` — carried separately only so callers need not re-derive it.
    """

    a_partner: list[int] = field(default_factory=list)
    b_partner: list[int] = field(default_factory=list)
    a_op: list[int] = field(default_factory=list)
    b_op: list[int] = field(default_factory=list)

    def matched_count(self) -> int:
        return sum(1 for p in self.a_partner if p >= 0)


# --------------------------------------------------------------------------
# Symbol encoding
# --------------------------------------------------------------------------


def encode(a: Sequence[str], b: Sequence[str]) -> tuple[list[int], list[int]]:
    """Map both word sequences onto a shared integer alphabet.

    Word equality becomes integer equality, which is what makes the anchor
    search and the k-gram index affordable. Words appearing in only one document
    still get an id — they simply never match, which is the correct outcome.
    """
    table: dict[str, int] = {}
    out_a: list[int] = []
    out_b: list[int] = []
    for seq, out in ((a, out_a), (b, out_b)):
        for word in seq:
            sym = table.get(word)
            if sym is None:
                sym = len(table)
                table[word] = sym
            out.append(sym)
    return out_a, out_b


# --------------------------------------------------------------------------
# Histogram-anchored recursive matching
# --------------------------------------------------------------------------


def _best_anchor(
    a: list[int],
    b: list[int],
    alo: int,
    ahi: int,
    blo: int,
    bhi: int,
) -> tuple[int, int, int] | None:
    """The anchor run for a region, chosen the way git's histogram diff does.

    Returns ``(a_start, b_start, length)``, or None when the two sides share no
    word rare enough to anchor on.

    A candidate run replaces the incumbent when it is **either longer, or built
    of rarer words** — where "rarer" means the least frequent word *inside the
    run*, not the frequency of the word the search happened to start from. Both
    halves of that rule are load-bearing, and getting it wrong is not a subtle
    quality regression:

    * Length alone is `difflib`'s rule. In a contract the longest common run
      between two regions is usually boilerplate that occurs in both documents
      several times over, so anchoring on it drags everything after it out of
      alignment.
    * Rarity alone is worse still, and was this function's first bug. A word
      occurring exactly once whose neighbours all differ yields a run of length
      one, and under a rarity-first ordering that single word outranks a
      two-hundred-word verbatim run. Measured on an 80k-word pair differing in
      600 places, it matched 4% of the document instead of 99%.

    Words occurring more often than the incumbent's rarity score are skipped
    outright, so the search gets cheaper as it finds better anchors.
    """
    if alo >= ahi or blo >= bhi:
        return None

    # Occurrence lists for B, restricted to this region.
    b_index: dict[int, list[int]] = defaultdict(list)
    for j in range(blo, bhi):
        b_index[b[j]].append(j)

    a_counts: dict[int, int] = defaultdict(int)
    for i in range(alo, ahi):
        a_counts[a[i]] += 1

    def rarity_of(sym: int) -> int:
        """How safe this word is to anchor on: its frequency on the *busier*
        side. Counting only one side is what patience diff is careful not to do,
        and the reason is visible in the failure it causes — a word that happens
        to occur once in B but eight times in A gives no information about which
        of the eight A positions belongs at that B position, yet a one-sided
        count scores it as maximally rare and pins the region to whichever
        occurrence the scan reached first. A single wrong anchor is not a small
        error: it is a hard constraint, so everything on both sides of it is
        forced out of alignment."""
        return max(a_counts.get(sym, 0), len(b_index.get(sym, ())))

    best: tuple[int, int, int] | None = None
    best_len = 0
    best_count = MAX_CHAIN + 1

    i = alo
    while i < ahi:
        positions = b_index.get(a[i])
        if not positions:
            i += 1
            continue
        if rarity_of(a[i]) > best_count:
            # Too common to be worth probing, given what we have already found.
            i += 1
            continue

        next_i = i + 1
        for j in positions:
            s_i, s_j = i, j
            rarity = rarity_of(a[i])
            while s_i > alo and s_j > blo and a[s_i - 1] == b[s_j - 1]:
                s_i -= 1
                s_j -= 1
                rarity = min(rarity, rarity_of(a[s_i]))
            e_i, e_j = i, j
            while e_i + 1 < ahi and e_j + 1 < bhi and a[e_i + 1] == b[e_j + 1]:
                e_i += 1
                e_j += 1
                rarity = min(rarity, rarity_of(a[e_i]))
            length = e_i - s_i + 1
            if best is None or length > best_len or rarity < best_count:
                best = (s_i, s_j, length)
                best_len = length
                best_count = rarity
            if e_i + 1 > next_i:
                next_i = e_i + 1
        i = next_i

    return best


def _sequential_fallback(
    a: list[int],
    b: list[int],
    alo: int,
    ahi: int,
    blo: int,
    bhi: int,
    a_partner: list[int],
    b_partner: list[int],
) -> None:
    """Match a region `difflib` can still handle when no rare anchor exists.

    Reached only for large regions built entirely of very frequent words — a
    table of repeated headings, a page of dot leaders. `autojunk` is disabled
    because it discards exactly the frequent elements this region is made of.
    """
    import difflib

    sub_a = a[alo:ahi]
    sub_b = b[blo:bhi]
    matcher = difflib.SequenceMatcher(None, sub_a, sub_b, autojunk=False)
    for i, j, n in matcher.get_matching_blocks():
        for k in range(n):
            a_partner[alo + i + k] = blo + j + k
            b_partner[blo + j + k] = alo + i + k


def _match_region(
    a: list[int],
    b: list[int],
    alo: int,
    ahi: int,
    blo: int,
    bhi: int,
    a_partner: list[int],
    b_partner: list[int],
    depth: int = 0,
) -> None:
    """Recursively match ``a[alo:ahi]`` against ``b[blo:bhi]``, in order."""
    # Common prefix and suffix are matched directly. This is not only an
    # optimisation: it is what makes an unchanged document cost one pass.
    while alo < ahi and blo < bhi and a[alo] == b[blo]:
        a_partner[alo] = blo
        b_partner[blo] = alo
        alo += 1
        blo += 1
    while ahi > alo and bhi > blo and a[ahi - 1] == b[bhi - 1]:
        ahi -= 1
        bhi -= 1
        a_partner[ahi] = bhi
        b_partner[bhi] = ahi

    if alo >= ahi or blo >= bhi:
        return  # one side is exhausted: the rest is a pure insert or delete

    if depth >= MAX_DEPTH:
        _sequential_fallback(a, b, alo, ahi, blo, bhi, a_partner, b_partner)
        return

    anchor = _best_anchor(a, b, alo, ahi, blo, bhi)
    if anchor is None:
        if (ahi - alo) * (bhi - blo) > 0 and max(ahi - alo, bhi - blo) <= FALLBACK_REGION:
            _sequential_fallback(a, b, alo, ahi, blo, bhi, a_partner, b_partner)
        return

    s_i, s_j, length = anchor
    for k in range(length):
        a_partner[s_i + k] = s_j + k
        b_partner[s_j + k] = s_i + k

    _match_region(a, b, alo, s_i, blo, s_j, a_partner, b_partner, depth + 1)
    _match_region(
        a, b, s_i + length, ahi, s_j + length, bhi, a_partner, b_partner, depth + 1
    )


# --------------------------------------------------------------------------
# Move recovery
# --------------------------------------------------------------------------


def _unmatched_runs(partner: list[int]) -> list[tuple[int, int]]:
    """Maximal ``[start, end)`` runs of unmatched positions."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, p in enumerate(partner):
        if p < 0:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(partner)))
    return runs


def _recover_moves(
    a: list[int],
    b: list[int],
    a_partner: list[int],
    b_partner: list[int],
    min_words: int = MIN_MOVE_WORDS,
) -> set[int]:
    """Pair relocated text across the leftovers of the in-order pass.

    Returns the set of A indices matched here; their partners in B are implied
    by ``a_partner`` and are marked in the same call.

    Only unmatched positions on both sides participate, so this can never
    revisit or override an in-order match. A run must be at least `min_words`
    long to be claimed, which is what stops a repeated stock phrase from being
    reported as a move.
    """
    a_runs = _unmatched_runs(a_partner)
    b_runs = _unmatched_runs(b_partner)
    if not a_runs or not b_runs:
        return set()

    k = min_words
    # k-gram index over unmatched B positions only. A gram is admitted only when
    # all k of its positions are unmatched and inside one run, so a gram can
    # never straddle text the in-order pass already claimed.
    index: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for lo, hi in b_runs:
        if hi - lo < k:
            continue
        for j in range(lo, hi - k + 1):
            index[tuple(b[j : j + k])].append(j)

    if not index:
        return set()

    moved_a: set[int] = set()
    #: (a_start, b_start, a_end, b_end, run_lo, run_hi) per accepted run, so the
    #: seam pass below knows where each relocation begins and ends.
    seeds: list[tuple[int, int, int, int, int, int]] = []
    for lo, hi in a_runs:
        if hi - lo < k:
            continue
        i = lo
        while i <= hi - k:
            if a_partner[i] >= 0:
                i += 1
                continue
            candidates = index.get(tuple(a[i : i + k]))
            if not candidates:
                i += 1
                continue
            target = None
            for j in candidates:
                if all(b_partner[j + t] < 0 for t in range(k)):
                    target = j
                    break
            if target is None:
                i += 1
                continue

            # Extend the run in both directions, as far as the two sides stay
            # equal and unmatched. Extending backwards matters as much as
            # forwards: the k-gram can only be found where k consecutive words
            # are unclaimed on both sides, so the first few words of a relocated
            # paragraph routinely sit outside the seed and would otherwise be
            # reported as an ordinary edit at the seam of a move.
            start_a, start_b = i, target
            while (
                start_a > lo
                and start_b > 0
                and a[start_a - 1] == b[start_b - 1]
                and a_partner[start_a - 1] < 0
                and b_partner[start_b - 1] < 0
            ):
                start_a -= 1
                start_b -= 1
            end_a, end_b = i + k, target + k
            while (
                end_a < hi
                and end_b < len(b)
                and a[end_a] == b[end_b]
                and a_partner[end_a] < 0
                and b_partner[end_b] < 0
            ):
                end_a += 1
                end_b += 1
            for t in range(end_a - start_a):
                a_partner[start_a + t] = start_b + t
                b_partner[start_b + t] = start_a + t
                moved_a.add(start_a + t)
            seeds.append((start_a, start_b, end_a, end_b, lo, hi))
            i = end_a

    _refine_move_seams(a, b, a_partner, b_partner, seeds, moved_a)
    return moved_a


def _refine_move_seams(
    a: list[int],
    b: list[int],
    a_partner: list[int],
    b_partner: list[int],
    seeds: list[tuple[int, int, int, int, int, int]],
    moved_a: set[int],
) -> None:
    """Match what is left immediately around a recovered move.

    A relocated paragraph is rarely relocated *and untouched*. When a word is
    edited inside one, the verbatim run is cut in two, and either half shorter
    than `MIN_MOVE_WORDS` cannot seed a k-gram of its own — so a seven-word
    fragment of text that plainly moved gets reported as a deletion beside an
    insertion, at the seam of a paragraph the viewer has otherwise painted as
    moved. Measured on the synthetic ground-truth harness, this was the entire
    residual false-positive rate (2 words in 20 documents; recall was already
    exact).

    The seam regions are bounded on both sides by text that is already matched,
    so running the ordinary in-order matcher inside them is safe: it can only
    add matches, every match it adds is an exact word equality, and the
    monotonicity of the surrounding matching is untouched. Anything it finds is
    part of the relocation, so it is recorded as `MOVED` like the seed.
    """
    for start_a, start_b, end_a, end_b, run_lo, run_hi in seeds:
        for a_lo, a_hi, b_lo, b_hi in (
            (_back(a_partner, start_a, run_lo), start_a,
             _back(b_partner, start_b, 0), start_b),
            (end_a, _forward(a_partner, end_a, run_hi),
             end_b, _forward(b_partner, end_b, len(b))),
        ):
            if a_hi <= a_lo or b_hi <= b_lo:
                continue
            before = [i for i in range(a_lo, a_hi) if a_partner[i] < 0]
            _match_region(a, b, a_lo, a_hi, b_lo, b_hi, a_partner, b_partner)
            moved_a.update(i for i in before if a_partner[i] >= 0)


def _back(partner: list[int], pos: int, floor: int) -> int:
    """Start of the unmatched run ending just before `pos`."""
    i = pos
    while i > floor and partner[i - 1] < 0:
        i -= 1
    return i


def _forward(partner: list[int], pos: int, ceiling: int) -> int:
    """End of the unmatched run starting at `pos`."""
    i = pos
    while i < ceiling and partner[i] < 0:
        i += 1
    return i


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def match_words(
    a: Sequence[str],
    b: Sequence[str],
    *,
    detect_moves: bool = True,
    min_move_words: int = MIN_MOVE_WORDS,
) -> Matching:
    """Match two word streams, exactly and totally.

    Postconditions, all asserted by `tests/test_worddiff.py`:

    * ``a_partner[i] >= 0`` implies ``a[i] == b[a_partner[i]]`` — a match is
      never approximate.
    * the correspondence is a bijection between the matched positions;
    * the `EQUAL` positions of A, read in order, are the `EQUAL` positions of B
      read in order — the matching is monotone on everything not flagged
      `MOVED`;
    * identical inputs match completely, with no position left `CHANGED`.
    """
    sym_a, sym_b = encode(a, b)
    a_partner = [-1] * len(sym_a)
    b_partner = [-1] * len(sym_b)

    if sym_a and sym_b:
        _match_region(
            sym_a, sym_b, 0, len(sym_a), 0, len(sym_b), a_partner, b_partner
        )

    moved_a: set[int] = set()
    if detect_moves and sym_a and sym_b:
        moved_a = _recover_moves(
            sym_a, sym_b, a_partner, b_partner, min_words=min_move_words
        )

    a_op = [CHANGED] * len(sym_a)
    b_op = [CHANGED] * len(sym_b)
    for i, p in enumerate(a_partner):
        if p < 0:
            continue
        op = MOVED if i in moved_a else EQUAL
        a_op[i] = op
        b_op[p] = op

    return Matching(
        a_partner=a_partner, b_partner=b_partner, a_op=a_op, b_op=b_op
    )
