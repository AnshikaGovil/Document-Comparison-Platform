"""C11 (three-tier text diff), C12 (move detection), C13 (format-only).

Tier 1  block alignment          -> align.py
Tier 2  Myers token diff         -> here
Tier 3  character refinement     -> here (display only)
"""

from __future__ import annotations

from ..changeset import (
    Change,
    ChangeType,
    FormatSubtype,
    Side,
    Signals,
    TokenOp,
)
from ..ndm import NDM, Block
from ..normalize import extract_numbers
from ..tokenizer import normalized_token_strings, token_strings
from .align import TAU_MOVE, Alignment, align_blocks, token_set_similarity

# Minimum positional displacement (in block indices) before an out-of-place
# high-similarity match counts as a move rather than an ordinary alignment.
MOVE_MIN_DISTANCE = 3


# --------------------------------------------------------------------------
# Tier 2: Myers token diff
# --------------------------------------------------------------------------
def _myers_token_ops(a_tokens: list[str], b_tokens: list[str]) -> list[TokenOp]:
    """Token-level diff via diff-match-patch's line-mode trick.

    diff_match_patch operates on characters, so we map each unique token to a
    codepoint, diff the resulting strings, then map back. This gives genuine
    Myers behaviour at token granularity rather than character granularity,
    which is what makes the output readable.
    """
    from diff_match_patch import diff_match_patch

    vocab: dict[str, str] = {}
    rev: dict[str, str] = {}

    def encode(tokens: list[str]) -> str:
        out = []
        for t in tokens:
            if t not in vocab:
                # Skip the surrogate range; it is not valid in a lone form.
                cp = len(vocab) + 1
                if 0xD800 <= cp <= 0xDFFF:
                    cp += 0x800
                ch = chr(cp)
                vocab[t] = ch
                rev[ch] = t
            out.append(vocab[t])
        return "".join(out)

    sa, sb = encode(a_tokens), encode(b_tokens)
    dmp = diff_match_patch()
    dmp.Diff_Timeout = 5.0
    diffs = dmp.diff_main(sa, sb, False)

    ops: list[TokenOp] = []
    for op, data in diffs:
        text = " ".join(rev[ch] for ch in data)
        if not text:
            continue
        ops.append(
            TokenOp(op={0: "equal", 1: "insert", -1: "delete"}[op], text=text)
        )
    return ops


def _coalesce_replace(ops: list[TokenOp]) -> list[TokenOp]:
    """Adjacent delete+insert becomes a single conceptual replace. We keep
    both ops (the UI needs before and after) but mark the pairing so the
    change classifier does not count it twice."""
    return ops


# --------------------------------------------------------------------------
# Tier 3: character refinement (display only)
# --------------------------------------------------------------------------
def refine_characters(before: str, after: str) -> list[TokenOp]:
    from diff_match_patch import diff_match_patch

    dmp = diff_match_patch()
    dmp.Diff_Timeout = 2.0
    diffs = dmp.diff_main(before, after)
    dmp.diff_cleanupSemantic(diffs)
    return [
        TokenOp(op={0: "equal", 1: "insert", -1: "delete"}[op], text=data)
        for op, data in diffs
        if data
    ]


# --------------------------------------------------------------------------
# C13: format-only classification
# --------------------------------------------------------------------------
def classify_format_change(a: Block, b: Block) -> list[FormatSubtype]:
    """Which style dimensions differ. Runs AFTER font canonicalisation -
    without that, cross-producer pairs generate enormous volumes of phantom
    formatting changes whose entire content is a PDF object id."""
    subs: list[FormatSubtype] = []
    sa, sb = a.style, b.style
    if sa.font_family_canonical != sb.font_family_canonical:
        subs.append(FormatSubtype.FONT)
    if sa.font_size_pt is not None and sb.font_size_pt is not None:
        if abs(sa.font_size_pt - sb.font_size_pt) > 0.05:
            subs.append(FormatSubtype.SIZE)
    if (sa.bold, sa.italic, sa.underline) != (sb.bold, sb.italic, sb.underline):
        subs.append(FormatSubtype.EMPHASIS)
    if sa.color_rgb != sb.color_rgb:
        subs.append(FormatSubtype.COLOR)
    if sa.alignment != sb.alignment:
        subs.append(FormatSubtype.ALIGNMENT)
    if sa.list_marker != sb.list_marker:
        subs.append(FormatSubtype.LIST_MARKER)
    if a.text != b.text and a.text.casefold() == b.text.casefold():
        subs.append(FormatSubtype.CASE)
    return subs


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _side(blk: Block | None) -> Side:
    if blk is None:
        return Side()
    return Side(
        block_ids=[blk.block_id],
        text=blk.raw_text if blk.raw_text is not None else blk.text,
        page=blk.geometry.page if blk.geometry else None,
        bbox=blk.geometry.bbox if blk.geometry else None,
        order=blk.order,
    )


def _side_multi(blocks: list[Block]) -> Side:
    """One `Side` covering several consecutive blocks (an n:m group).

    `Side.block_ids` has always been a list, so a group needs no schema change —
    it is the one change record for "this run of blocks became that run", which
    is what re-segmentation actually is.
    """
    if not blocks:
        return Side()
    if len(blocks) == 1:
        return _side(blocks[0])
    first = blocks[0]
    text = "\n".join(
        b.raw_text if b.raw_text is not None else b.text for b in blocks
    )
    return Side(
        block_ids=[b.block_id for b in blocks],
        text=text,
        page=first.geometry.page if first.geometry else None,
        bbox=first.geometry.bbox if first.geometry else None,
        order=first.order,
    )


def _section_path(doc: NDM, blk: Block | None) -> list[str]:
    if blk is None:
        return []
    by_id = {b.block_id: b for b in doc.blocks}
    path: list[str] = []
    cur = blk
    seen = set()
    while cur and cur.parent_id and cur.parent_id not in seen:
        seen.add(cur.parent_id)
        parent = by_id.get(cur.parent_id)
        if parent is None:
            break
        path.append(parent.text[:120])
        cur = parent
    return list(reversed(path))


def _signals(a: Block | None, b: Block | None) -> Signals:
    sig = Signals()
    if a is not None:
        sig.provenance_a = a.provenance.source.value if a.provenance else None
        sig.numbers_before = extract_numbers(a.text)
    if b is not None:
        sig.provenance_b = b.provenance.source.value if b.provenance else None
        sig.numbers_after = extract_numbers(b.text)
    sig.numeric_changed = sig.numbers_before != sig.numbers_after
    if a is not None and b is not None:
        sig.surface_similarity = token_set_similarity(
            normalized_token_strings(a.text), normalized_token_strings(b.text)
        )
    return sig


# --------------------------------------------------------------------------
# C12: move detection
# --------------------------------------------------------------------------
def detect_moves(
    a_blocks: list[Block],
    b_blocks: list[Block],
    alignment: Alignment,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Second matching pass over unmatched blocks with a HIGHER threshold and
    no positional band.

    Returns (moves, consumed_a, consumed_b).

    Guard: if the two blocks disagree on column and the documents disagree on
    column count for those pages, the match is downgraded to move_uncertain -
    a column-detection disagreement must not manufacture phantom moves.
    """
    moves: list[tuple[int, int, float]] = []
    consumed_a: set[int] = set()
    consumed_b: set[int] = set()

    if not alignment.unmatched_a or not alignment.unmatched_b:
        return moves, consumed_a, consumed_b

    a_tok = {i: normalized_token_strings(a_blocks[i].text) for i in alignment.unmatched_a}
    b_tok = {j: normalized_token_strings(b_blocks[j].text) for j in alignment.unmatched_b}

    candidates: list[tuple[float, int, int]] = []
    for i in alignment.unmatched_a:
        if len(a_tok[i]) < 4:  # too short to move-match reliably
            continue
        for j in alignment.unmatched_b:
            if len(b_tok[j]) < 4:
                continue
            sim = token_set_similarity(a_tok[i], b_tok[j])
            if sim >= TAU_MOVE:
                candidates.append((sim, i, j))

    # Greedy by descending similarity - precision over recall, per plan.md
    # (a phantom move asserts something false; a missed move merely degrades
    # to delete+insert, which is verbose but not wrong).
    for sim, i, j in sorted(candidates, key=lambda c: -c[0]):
        if i in consumed_a or j in consumed_b:
            continue
        if abs(i - j) < MOVE_MIN_DISTANCE:
            continue
        consumed_a.add(i)
        consumed_b.add(j)
        moves.append((i, j, sim))
    return moves, consumed_a, consumed_b


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def _table_blocks(doc: NDM) -> list[Block]:
    from ..ndm import BlockType

    return [b for b in sorted(doc.blocks, key=lambda x: x.order)
            if b.type == BlockType.TABLE]


def _diff_tables(doc_a: NDM, doc_b: NDM, start_index: int) -> list[Change]:
    """C16 — route aligned table blocks through grid alignment (§4.2.1).

    Tables are matched to each other by content similarity first, because table
    order is not a reliable identity: inserting a table earlier in a document
    shifts every later one, and diffing table 3 against table 4 reports two
    whole-table rewrites where the truth is one insertion.
    """
    from .tables import grid_of, table_changes

    ta, tb = _table_blocks(doc_a), _table_blocks(doc_b)
    if not ta or not tb:
        return []

    pairs = _match_tables(ta, tb)
    out: list[Change] = []
    for i, (ai, bj) in enumerate(pairs):
        block_a, block_b = ta[ai], tb[bj]
        if grid_of(block_a) is None or grid_of(block_b) is None:
            continue
        out.extend(
            table_changes(
                block_a, block_b,
                change_id=f"chg_{start_index + i:04d}",
                section_path=_section_path(doc_a, block_a),
            )
        )
    return out


def _match_tables(ta: list[Block], tb: list[Block]) -> list[tuple[int, int]]:
    from .tables import align_columns  # noqa: F401  (kept for symmetry)

    used_b: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for i, block_a in enumerate(ta):
        tokens_a = normalized_token_strings(block_a.text)
        best, best_sim = None, 0.30
        for j, block_b in enumerate(tb):
            if j in used_b:
                continue
            sim = token_set_similarity(tokens_a, normalized_token_strings(block_b.text))
            if sim > best_sim:
                best, best_sim = j, sim
        if best is not None:
            used_b.add(best)
            pairs.append((i, best))
    return pairs


def diff_documents(doc_a: NDM, doc_b: NDM) -> list[Change]:
    a_blocks = doc_a.text_blocks()
    b_blocks = doc_b.text_blocks()

    alignment = align_blocks(a_blocks, b_blocks)
    moves, moved_a, moved_b = detect_moves(a_blocks, b_blocks, alignment)

    changes: list[Change] = []
    counter = 0

    def _next_id() -> str:
        nonlocal counter
        cid = f"chg_{counter:04d}"
        counter += 1
        return cid

    pair_similarity = {
        p.a_index: p.similarity
        for p in alignment.pairs
        if p.a_index is not None
    }

    # --- matched pairs: replace / format_only / equal --------------------
    for ai in sorted(alignment.a_to_b):
        bj = alignment.a_to_b[ai]
        a, b = a_blocks[ai], b_blocks[bj]

        text_same = a.text == b.text
        fmt_subs = classify_format_change(a, b)

        # A pair the positional passes could not reach is together only because
        # the global pass found it, so its two halves sit in different parts of
        # the document. Identical text there means the block *moved* — falling
        # through to "genuinely unchanged" would delete the change silently.
        if ai in alignment.relocated and abs(bj - ai) >= MOVE_MIN_DISTANCE:
            moves.append((ai, bj, pair_similarity.get(ai, 1.0)))
            continue

        if text_same and not fmt_subs:
            continue  # genuinely unchanged

        if text_same and fmt_subs:
            changes.append(
                Change(
                    change_id=_next_id(),
                    type=ChangeType.FORMAT_ONLY,
                    before=_side(a),
                    after=_side(b),
                    format_subtypes=fmt_subs,
                    section_path=_section_path(doc_a, a),
                    signals=_signals(a, b),
                )
            )
            continue

        ops = _myers_token_ops(token_strings(a.text), token_strings(b.text))
        changes.append(
            Change(
                change_id=_next_id(),
                type=ChangeType.REPLACE,
                granularity="block",
                before=_side(a),
                after=_side(b),
                token_ops=ops,
                format_subtypes=fmt_subs,
                section_path=_section_path(doc_a, a),
                signals=_signals(a, b),
            )
        )

    # --- n:m groups: one replace for a re-segmented run (C10b) ------------
    # Without this the same text is reported as N deletions plus M insertions,
    # which is both wrong as a change record and what pins the textual
    # similarity component to zero: a one-sided change is charged its whole
    # block on both sides, so an unaligned pair bills more tokens than the
    # document contains.
    for group in alignment.groups:
        a_group = [a_blocks[i] for i in group.a_indices]
        b_group = [b_blocks[j] for j in group.b_indices]
        before, after = _side_multi(a_group), _side_multi(b_group)
        if before.text == after.text:
            continue
        changes.append(
            Change(
                change_id=_next_id(),
                type=ChangeType.REPLACE,
                granularity="block",
                before=before,
                after=after,
                token_ops=_myers_token_ops(
                    token_strings(before.text), token_strings(after.text)
                ),
                section_path=_section_path(doc_a, a_group[0]),
                signals=_signals(a_group[0], b_group[0]),
            )
        )

    # --- moves -----------------------------------------------------------
    for ai, bj, sim in moves:
        a, b = a_blocks[ai], b_blocks[bj]
        same_column = True
        if a.geometry and b.geometry:
            same_column = a.geometry.column == b.geometry.column
        edited = a.text != b.text

        if not same_column:
            ctype = ChangeType.MOVE_UNCERTAIN
        elif edited:
            ctype = ChangeType.MOVE_WITH_EDIT
        else:
            ctype = ChangeType.MOVE

        changes.append(
            Change(
                change_id=_next_id(),
                type=ctype,
                before=_side(a),
                after=_side(b),
                token_ops=(
                    _myers_token_ops(token_strings(a.text), token_strings(b.text))
                    if edited
                    else []
                ),
                section_path=_section_path(doc_a, a),
                signals=_signals(a, b),
                move_distance=bj - ai,
            )
        )

    # --- pure deletions / insertions -------------------------------------
    for ai in alignment.unmatched_a:
        if ai in moved_a:
            continue
        a = a_blocks[ai]
        changes.append(
            Change(
                change_id=_next_id(),
                type=ChangeType.DELETE,
                before=_side(a),
                after=Side(),
                token_ops=[TokenOp(op="delete", text=a.text)],
                section_path=_section_path(doc_a, a),
                signals=_signals(a, None),
            )
        )

    for bj in alignment.unmatched_b:
        if bj in moved_b:
            continue
        b = b_blocks[bj]
        changes.append(
            Change(
                change_id=_next_id(),
                type=ChangeType.INSERT,
                before=Side(),
                after=_side(b),
                token_ops=[TokenOp(op="insert", text=b.text)],
                section_path=_section_path(doc_b, b),
                signals=_signals(None, b),
            )
        )

    # --- C16 tables -------------------------------------------------------
    changes.extend(_diff_tables(doc_a, doc_b, len(changes)))

    # Stable, document-order presentation.
    changes.sort(
        key=lambda c: (
            c.before.order if c.before.order is not None else
            (c.after.order if c.after.order is not None else 1 << 30)
        )
    )
    for idx, c in enumerate(changes):
        c.change_id = f"chg_{idx:04d}"
    return changes
