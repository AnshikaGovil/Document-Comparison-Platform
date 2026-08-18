"""C10 - Block alignment (tier 1 of the three-tier text diff).

Running Myers over the concatenated token stream of two 200-page documents
is both slow and semantically wrong - it will happily match a token in
chapter 2 to a token in chapter 9. So we establish a block correspondence
FIRST (design_document.md 4.2.2).

The alignment map produced here is reused by:
  - the token diff (C11)
  - move detection (C12)
  - the structural diff (C14)
  - intra-job sharding (P4.2)
  - frontend synchronised scroll (FE-2.3)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..ndm import Block
from ..tokenizer import normalized_token_strings

TAU_BLOCK = 0.55   # minimum similarity to accept a positional match
TAU_MOVE = 0.85    # higher bar for an out-of-position match (C12)
BAND_RADIUS = 60   # positional window; widened at anchor boundaries
#: Below this many (a,b) cells a segment is scored exhaustively and the band is
#: not applied at all. 250k cells is a 500x500 segment.
BAND_FREE_CELLS = 250_000
#: Ceiling on the unbanded global pass. 4M cells is a 2000x2000 leftover set.
GLOBAL_MAX_CELLS = 4_000_000

# --- n:m correspondence (C10b) --------------------------------------------
#: Most blocks on either side of one split/merge group. A paragraph broken in
#: two, three bibliography entries regrouped as two, a run-in heading absorbed
#: into its paragraph — real re-segmentation is small. Raising this widens the
#: DP quadratically for cases that do not occur.
MAX_GROUP_BLOCKS = 4
#: Sanity floor on a group once its members are pooled. The word-level evidence
#: has already decided the correspondence; this only rejects components held
#: together by a chain of weak links.
TAU_GROUP = 0.45
#: Share of the smaller block's tokens that must be common before two blocks are
#: joined, and an absolute floor for short blocks. Together these stop one
#: incidental word welding unrelated blocks into a component.
GROUP_SHARE = 0.30
MIN_GROUP_TOKENS = 4


@dataclass
class AlignmentPair:
    a_index: int | None
    b_index: int | None
    similarity: float
    is_anchor: bool = False


@dataclass
class AlignmentGroup:
    """One n:m correspondence — a split, a merge, or both at once.

    `a_indices` and `b_indices` are each contiguous and in document order, and
    at least one of the two has more than one member (a 1:1 result is recorded
    in `a_to_b` like any other pair, so existing consumers never have to learn
    about groups to keep working).
    """

    a_indices: list[int]
    b_indices: list[int]
    similarity: float


@dataclass
class Alignment:
    pairs: list[AlignmentPair] = field(default_factory=list)
    #: n:m correspondences the 1:1 map structurally cannot hold. Consumers that
    #: ignore this field see exactly the pre-C10b behaviour, minus the blocks
    #: these groups account for — which have been removed from `unmatched_*`
    #: precisely so they are not also reported as a delete plus an insert.
    groups: list[AlignmentGroup] = field(default_factory=list)
    a_to_b: dict[int, int] = field(default_factory=dict)
    b_to_a: dict[int, int] = field(default_factory=dict)
    unmatched_a: list[int] = field(default_factory=list)
    unmatched_b: list[int] = field(default_factory=list)
    anchors: list[tuple[int, int]] = field(default_factory=list)
    #: a-indices paired by the global pass rather than positionally. Their
    #: partner is somewhere else in the document, so an identical text is a
    #: *move*, not an absence of change, and the engine must still report it.
    relocated: set[int] = field(default_factory=set)


def token_set_similarity(a_tokens: list[str], b_tokens: list[str]) -> float:
    """Weighted Jaccard over token multisets, damped by length ratio.

    Cheap enough to run over a banded matrix; discriminative enough that
    the Hungarian solve gets sensible input.
    """
    if not a_tokens and not b_tokens:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    ca, cb = Counter(a_tokens), Counter(b_tokens)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    jaccard = inter / union if union else 0.0
    len_ratio = min(len(a_tokens), len(b_tokens)) / max(len(a_tokens), len(b_tokens))
    return jaccard * (0.7 + 0.3 * len_ratio)


#: At or below this many characters, token-set Jaccard stops being a usable
#: measure of whether two blocks correspond. Measured in characters rather than
#: tokens on purpose: `normalized_token_strings` emits punctuation as its own
#: token, so the 38-character arXiv stamp is already 13 tokens, and any
#: token-count bound that admits it would also admit real paragraphs.
SHORT_BLOCK_CHARS = 120


def block_similarity(
    a_tokens: list[str], b_tokens: list[str], a_text: str = "", b_text: str = ""
) -> float:
    """How alike two blocks are, with a character-level fallback for short ones.

    Token-set Jaccard is the right measure for paragraphs and a bad one for
    short strings, because a single differing token swings it enormously. The
    rotated arXiv stamp on page 1 is the clearest case: `arXiv:1810.04805v1
    [cs.CL] 11 Oct 2018` against `...v2 [cs.CL] 24 May 2019` tokenises to six
    tokens a side sharing only two, so Jaccard reads **0.53** — just under
    TAU_BLOCK — and the two stamps are reported as an unrelated deletion and
    insertion of the whole line. Character similarity reads ~0.68, which is
    what a reader sees: one version marker and one date changed.

    The fallback is limited to short blocks deliberately. On a paragraph,
    character similarity is dominated by shared function words and English
    letter frequency, and would happily pair two unrelated paragraphs.
    """
    sim = token_set_similarity(a_tokens, b_tokens)
    if not a_text or not b_text:
        return sim
    if max(len(a_text), len(b_text)) > SHORT_BLOCK_CHARS:
        return sim

    import difflib

    ratio = difflib.SequenceMatcher(None, a_text, b_text, autojunk=False).ratio()
    return max(sim, ratio)


def _find_anchors(a: list[Block], b: list[Block]) -> list[tuple[int, int]]:
    """Blocks whose normalised text hash is identical AND unique within each
    document. This is patience-diff's core insight applied at block
    granularity: unique lines make reliable anchors, repeated ones do not.
    """
    ha: dict[str, list[int]] = defaultdict(list)
    hb: dict[str, list[int]] = defaultdict(list)
    for i, blk in enumerate(a):
        if len(blk.text) >= 12:  # skip trivially short blocks
            ha[blk.text_hash()].append(i)
    for j, blk in enumerate(b):
        if len(blk.text) >= 12:
            hb[blk.text_hash()].append(j)

    candidates = [
        (ha[h][0], hb[h][0])
        for h in ha.keys() & hb.keys()
        if len(ha[h]) == 1 and len(hb[h]) == 1
    ]
    candidates.sort()

    # Keep only a strictly increasing subsequence so anchors never cross.
    # Longest increasing subsequence on the b-index.
    if not candidates:
        return []
    import bisect

    tails: list[int] = []
    tails_idx: list[int] = []
    prev = [-1] * len(candidates)
    for k, (_, bj) in enumerate(candidates):
        pos = bisect.bisect_left(tails, bj)
        if pos == len(tails):
            tails.append(bj)
            tails_idx.append(k)
        else:
            tails[pos] = bj
            tails_idx[pos] = k
        prev[k] = tails_idx[pos - 1] if pos > 0 else -1

    out: list[tuple[int, int]] = []
    k = tails_idx[-1] if tails_idx else -1
    while k != -1:
        out.append(candidates[k])
        k = prev[k]
    out.reverse()
    return out


def _match_segment(
    a: list[Block],
    b: list[Block],
    a_range: range,
    b_range: range,
    a_tokens: list[list[str]],
    b_tokens: list[list[str]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Hungarian assignment over one inter-anchor segment."""
    ai = list(a_range)
    bi = list(b_range)
    if not ai or not bi:
        return []

    # Guard against a pathological segment blowing up the solve.
    if len(ai) * len(bi) > 4_000_000:
        ai = ai[:2000]
        bi = bi[:2000]

    # The band is a *cost* guard, not a semantic one, so it is only applied
    # when the segment is actually large enough to need it. Applying it
    # unconditionally is what made a real revision fall apart: bert_v1 -> v2
    # relocates whole sections, so 51 blocks with a perfect counterpart sat at
    # offsets of +74 to +138 — outside a 60-block band — and were reported as a
    # delete plus an unrelated insert. Below the cutoff every pair is scored,
    # which for a 500x500 segment is a few hundred thousand Jaccards.
    banded = len(ai) * len(bi) > BAND_FREE_CELLS

    cost = np.ones((len(ai), len(bi)), dtype=np.float32)
    for x, i in enumerate(ai):
        for y, j in enumerate(bi):
            if banded and abs((i - ai[0]) - (j - bi[0])) > BAND_RADIUS:
                continue
            sim = block_similarity(a_tokens[i], b_tokens[j], a[i].text, b[j].text)
            if sim >= threshold:
                cost[x, y] = 1.0 - sim

    rows, cols = linear_sum_assignment(cost)
    out = []
    for x, y in zip(rows, cols):
        sim = 1.0 - float(cost[x, y])
        if sim >= threshold:
            out.append((ai[x], bi[y], sim))
    return out


def _match_global(
    ai: list[int],
    bi: list[int],
    a_tokens: list[list[str]],
    b_tokens: list[list[str]],
    threshold: float,
    a: list[Block] | None = None,
    b: list[Block] | None = None,
) -> list[tuple[int, int, float]]:
    """Unbanded assignment over two arbitrary index sets.

    Position carries no information here — these are the blocks the positional
    pass already failed on — so every pair is scored and the solve decides.
    """
    if not ai or not bi or len(ai) * len(bi) > GLOBAL_MAX_CELLS:
        return []

    cost = np.ones((len(ai), len(bi)), dtype=np.float32)
    for x, i in enumerate(ai):
        if not a_tokens[i]:
            continue
        for y, j in enumerate(bi):
            sim = block_similarity(
                a_tokens[i],
                b_tokens[j],
                a[i].text if a else "",
                b[j].text if b else "",
            )
            if sim >= threshold:
                cost[x, y] = 1.0 - sim

    rows, cols = linear_sum_assignment(cost)
    out = []
    for x, y in zip(rows, cols):
        sim = 1.0 - float(cost[x, y])
        if sim >= threshold:
            out.append((ai[x], bi[y], sim))
    return out


def _counter_similarity(
    ca: Counter, cb: Counter, la: int, lb: int
) -> float:
    """`token_set_similarity` over pre-pooled counters.

    The DP scores every (run of A) against every (run of B), so the counters are
    built once per run and reused across the row rather than rebuilt per cell.
    """
    if not la and not lb:
        return 1.0
    if not la or not lb:
        return 0.0
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    jaccard = inter / union if union else 0.0
    len_ratio = min(la, lb) / max(la, lb)
    return jaccard * (0.7 + 0.3 * len_ratio)


def _run_counters(
    idx: list[int], tokens: list[list[str]], max_span: int
) -> dict[tuple[int, int], tuple[Counter, int]]:
    """Pooled counter and token count for every contiguous run of `idx`.

    Keyed by (end position exclusive, span). Built incrementally so a span of 4
    costs one counter update over the span of 3, not four fresh passes.
    """
    out: dict[tuple[int, int], tuple[Counter, int]] = {}
    for end in range(1, len(idx) + 1):
        acc: Counter = Counter()
        total = 0
        for span in range(1, min(max_span, end) + 1):
            toks = tokens[idx[end - span]]
            acc = acc + Counter(toks)
            total += len(toks)
            out[(end, span)] = (acc, total)
    return out


def _close_gaps(idx: list[int], unmatched: set[int]) -> list[int] | None:
    """Make a component contiguous, or reject it.

    A group renders as a single row and is reported as a single change, so its
    blocks have to be adjacent. Components usually come back one block short of
    contiguous — B splits a paragraph into three and the aligner already claimed
    the middle one, or a caption sits between two halves of a table. Absorbing
    an intervening block is right when that block is itself unmatched (it was
    going to be reported as a lone delete or insert anyway); it is wrong when
    the block belongs to some other pair, because that would silently steal it.
    """
    if not idx:
        return None
    lo, hi = idx[0], idx[-1]
    if hi - lo == len(idx) - 1:
        return idx
    filled = list(range(lo, hi + 1))
    if len(filled) > MAX_GROUP_BLOCKS:
        return None
    if any(i not in unmatched for i in filled):
        return None
    return filled


def _match_nm(
    result: Alignment,
    a: list[Block],
    b: list[Block],
    a_tokens: list[list[str]],
    b_tokens: list[list[str]],
) -> None:
    """C10b — recover split/merge correspondences the 1:1 passes had to drop.

    Hungarian matching answers "which single B block is this single A block?".
    When v2 splits a paragraph in two, the honest answer is "neither, it is
    both", so the solve drops all three and the engine reports a wholesale
    delete plus two insertions. Trying to repair that with a block-level search
    does not work, and it is worth recording why: measured on the BERT pair, the
    best achievable pooled token-set similarity across the unmatched gaps was
    below 0.55 in twelve of fourteen gaps, because a split block shares only
    part of its vocabulary with each half. The signal is simply not there at
    block granularity.

    It is there at *word* granularity. `stream.token_correspondence` already
    computes which A words are which B words; this pass reads that mapping and
    asks which blocks those words fall in. A block correspondence induced from
    word correspondence is boundary-agnostic by construction — it does not care
    whether the two sides agree on where paragraphs start, which is the entire
    problem.

    Purely additive: only blocks both 1:1 passes left unmatched participate, so
    an existing pair is never revisited and a block this pass cannot explain is
    still reported as a plain delete or insert.
    """
    unmatched_a = {i for i in range(len(a)) if i not in result.a_to_b}
    unmatched_b = {j for j in range(len(b)) if j not in result.b_to_a}
    if not unmatched_a or not unmatched_b:
        return

    from .stream import build_block_token_stream, token_correspondence

    try:
        a_stream = build_block_token_stream(a)
        b_stream = build_block_token_stream(b)
        runs = token_correspondence(a_stream, b_stream)
    except Exception:  # pragma: no cover - defensive; alignment must not fail
        return

    # How many words each unmatched A block shares with each unmatched B block.
    weight: dict[tuple[int, int], int] = defaultdict(int)
    for i0, j0, length in runs:
        for k in range(length):
            ai = a_stream[i0 + k].block_idx
            bj = b_stream[j0 + k].block_idx
            if ai in unmatched_a and bj in unmatched_b:
                weight[(ai, bj)] += 1
    if not weight:
        return

    a_len = [len(t) for t in a_tokens]
    b_len = [len(t) for t in b_tokens]

    # An edge counts only when the shared text is a real share of the smaller
    # block. Without the floor, one incidental word joins two unrelated blocks
    # and the components chain into nonsense.
    edges = [
        (ai, bj)
        for (ai, bj), w in weight.items()
        if w >= max(MIN_GROUP_TOKENS, GROUP_SHARE * min(a_len[ai], b_len[bj]))
    ]
    if not edges:
        return

    # Connected components over the bipartite graph: a paragraph split in two
    # gives one A node joined to two B nodes, a merge the reverse, and a region
    # that was both re-cut and rewritten gives a genuine n:m component.
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for ai, bj in edges:
        union(("a", ai), ("b", bj))

    comps: dict[tuple[str, int], tuple[set[int], set[int]]] = defaultdict(
        lambda: (set(), set())
    )
    for ai, bj in edges:
        root = find(("a", ai))
        comps[root][0].add(ai)
        comps[root][1].add(bj)

    # Largest first: a strong component gets to claim its blocks before a weaker
    # one can absorb them as gap filler.
    ordered = sorted(
        comps.values(), key=lambda c: -(len(c[0]) + len(c[1]))
    )
    for a_set, b_set in ordered:
        a_idx = sorted(i for i in a_set if i in unmatched_a)
        b_idx = sorted(j for j in b_set if j in unmatched_b)
        if not a_idx or not b_idx:
            continue
        if len(a_idx) == 1 and len(b_idx) == 1:
            # An ordinary pair. Record it the ordinary way so every existing
            # consumer picks it up without knowing groups exist.
            ai, bj = a_idx[0], b_idx[0]
            sim = token_set_similarity(a_tokens[ai], b_tokens[bj])
            result.a_to_b[ai] = bj
            result.b_to_a[bj] = ai
            result.pairs.append(AlignmentPair(ai, bj, sim))
            unmatched_a.discard(ai)
            unmatched_b.discard(bj)
            continue

        # A component that sprawls is a chain of weak links, not a split.
        if len(a_idx) > MAX_GROUP_BLOCKS or len(b_idx) > MAX_GROUP_BLOCKS:
            continue
        a_filled = _close_gaps(a_idx, unmatched_a)
        b_filled = _close_gaps(b_idx, unmatched_b)
        if a_filled is None or b_filled is None:
            continue
        a_idx, b_idx = a_filled, b_filled

        ca: Counter = Counter()
        cb: Counter = Counter()
        for i in a_idx:
            ca.update(a_tokens[i])
        for j in b_idx:
            cb.update(b_tokens[j])
        sim = _counter_similarity(
            ca, cb, sum(a_len[i] for i in a_idx), sum(b_len[j] for j in b_idx)
        )
        if sim < TAU_GROUP:
            continue
        result.groups.append(AlignmentGroup(a_idx, b_idx, sim))
        unmatched_a.difference_update(a_idx)
        unmatched_b.difference_update(b_idx)


def align_blocks(a: list[Block], b: list[Block]) -> Alignment:
    """Anchor pass, then Hungarian assignment within each segment."""
    result = Alignment()
    a_tokens = [normalized_token_strings(blk.text) for blk in a]
    b_tokens = [normalized_token_strings(blk.text) for blk in b]

    anchors = _find_anchors(a, b)
    result.anchors = anchors

    for ai, bj in anchors:
        result.a_to_b[ai] = bj
        result.b_to_a[bj] = ai
        result.pairs.append(AlignmentPair(ai, bj, 1.0, is_anchor=True))

    # Segments between consecutive anchors (plus head and tail).
    bounds: list[tuple[range, range]] = []
    prev_a, prev_b = 0, 0
    for ai, bj in anchors:
        bounds.append((range(prev_a, ai), range(prev_b, bj)))
        prev_a, prev_b = ai + 1, bj + 1
    bounds.append((range(prev_a, len(a)), range(prev_b, len(b))))

    for a_range, b_range in bounds:
        for ai, bj, sim in _match_segment(
            a, b, a_range, b_range, a_tokens, b_tokens, TAU_BLOCK
        ):
            result.a_to_b[ai] = bj
            result.b_to_a[bj] = ai
            result.pairs.append(AlignmentPair(ai, bj, sim))

    # --- global pass over what the anchored segments could not reach ------
    # Anchors are monotonic by construction, so a block that moved *across* an
    # anchor can never meet its partner inside a segment — the segmentation is a
    # search heuristic, not a statement about the document. Relocating a section
    # to an appendix is an ordinary revision (bert_v1 -> v2 moves ~40 blocks by
    # +104 to +206 positions), and without this pass every one of them is
    # reported as an unrelated delete plus insert.
    #
    # The acceptance bar is unchanged: the same TAU_BLOCK a segment match must
    # clear, decided by the same globally-optimal assignment.
    leftover_a = [i for i in range(len(a)) if i not in result.a_to_b]
    leftover_b = [j for j in range(len(b)) if j not in result.b_to_a]
    if leftover_a and leftover_b:
        for ai, bj, sim in _match_global(
            leftover_a, leftover_b, a_tokens, b_tokens, TAU_BLOCK, a, b
        ):
            result.a_to_b[ai] = bj
            result.b_to_a[bj] = ai
            result.relocated.add(ai)
            result.pairs.append(AlignmentPair(ai, bj, sim))

    # --- n:m pass over what is still unmatched (C10b) ---------------------
    _match_nm(result, a, b, a_tokens, b_tokens)

    # Blocks accounted for by a group are matched, just not 1:1. Leaving them in
    # `unmatched_*` would have the engine report the same text as a delete *and*
    # an insert on top of the group's own replace.
    grouped_a = {i for g in result.groups for i in g.a_indices}
    grouped_b = {j for g in result.groups for j in g.b_indices}

    result.unmatched_a = [
        i for i in range(len(a)) if i not in result.a_to_b and i not in grouped_a
    ]
    result.unmatched_b = [
        j for j in range(len(b)) if j not in result.b_to_a and j not in grouped_b
    ]
    result.pairs.sort(key=lambda p: (p.a_index if p.a_index is not None else 1 << 30))
    result.groups.sort(key=lambda g: g.a_indices[0])
    return result
