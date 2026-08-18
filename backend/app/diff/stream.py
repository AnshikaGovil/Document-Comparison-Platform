"""Flat token-stream diff for the side-by-side display layer (plan.md §7.2 V1).

Block alignment (`align.py`) is a strictly 1:1 assignment: every A block matches
at most one B block. That is the right model for the *ChangeSet* — a reviewer
asking "what changed" wants one record per edit, anchored to a block. It is the
wrong model for *display*, and the failure is structural rather than a tuning
problem.

When two revisions segment the same region into a different number of blocks —
a paragraph split in two, three bibliography entries regrouped as two, a table
row absorbed into its neighbour — no 1:1 pairing exists. The Hungarian solve
then leaves both sides unmatched, and the viewer renders each as a whole-block
insert or delete. Measured on `research_papers/bert_v1.pdf` vs `_v2.pdf`, that
put 346 of 466 rows into a single undifferentiated highlight run and reported
56 blocks as changed whose text is present *verbatim* in the other document.

This module sidesteps the block boundary entirely. Both documents are flattened
into one ordered stream of words carrying their page coordinates, and
`worddiff.match_words` matches the two streams once, end to end. The resulting
correspondence is projected back onto whichever block each word came from, so
highlight granularity is uniform across the document instead of a function of
how lucky the block alignment was. This is the model Draftable uses.

The correspondence is *exact*: a word is left unmarked only when it is matched
to an identical word in the other document. Words matched out of order are
reported as moved rather than as unchanged, which is the distinction the viewer
needs and the previous n-gram suppression rule erased.

What this module deliberately does **not** do: it does not touch the ChangeSet,
move detection, or the block alignment those rest on. It is a display-layer
projection consumed by `render.py`, nothing more.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..ndm import NDM, Block

if TYPE_CHECKING:  # pragma: no cover
    from .worddiff import Matching

#: Above this many tokens a side, skip the flat diff and let the caller fall
#: back to block-level rendering. difflib is worst-case quadratic; 250k tokens
#: is roughly a 500-page document, well past the point where the overlay is a
#: usable review surface anyway.
MAX_STREAM_TOKENS = 250_000

#: Window, in words, for the relocation pass. A sequential diff can only call a
#: word unchanged if it is unchanged *in the same order*, so text that moved
#: between revisions comes back as a full delete plus a full insert. Eight
#: consecutive words matching verbatim somewhere in the other document is far
#: past coincidence in prose, and short enough to catch a moved sentence.
RELOCATION_NGRAM = 8

#: A word, or a single punctuation mark standing on its own.
#:
#: Splitting punctuation off the word it touches is what lets a word match when
#: only the punctuation around it moved. `token-level.` against `token level`
#: is one unmatchable token against two under `\S+`, so the whole phrase reads
#: as rewritten; as `token` `-` `level` `.` against `token` `level` only the
#: hyphen and the full stop differ. Draftable tokenises the same way — its
#: change list carries standalone `INSERTED "-"` and `DELETED "-"` entries.
_WORD_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class Token:
    """One word of one document, with everything needed to paint it.

    `start`/`end` are offsets into the *display* text of the owning block (the
    same coordinate space `Segment.start/end` and `attrs["words"]` use), so a
    changed token maps straight onto a highlight rectangle.
    """

    text: str
    block_idx: int
    block_id: str
    start: int
    end: int
    page: int | None = None
    bbox: list[float] | None = None


def _display_text(block: Block) -> str:
    """Mirror of `render._display_text` — what the user wrote, not what the
    engine diffed. Kept local so this module does not import from render and
    create a cycle."""
    return block.raw_text if block.raw_text is not None else block.text


def comparison_key(block: Block) -> str:
    """The normalised form the *viewer* compares on.

    Deliberately not `Block.text`. The engine's comparison key additionally runs
    `canonicalize_numbers`, which rewrites `thirty (30) days` to `30 days` so a
    numeral and its spelled-out twin classify as one numeric reformat rather
    than as a content change. That is the right key for the ChangeSet and the
    wrong one for a viewer, because it makes a *visible* word disappear from the
    comparison: `thirty (30) days` against `forty-five (45) days` reduces to `30`
    against `45`, so the digits are highlighted and the words `thirty` and
    `forty-five` are painted as unchanged text sitting right beside them.

    Everything else in the chain is kept, because everything else folds
    something the reader cannot see anyway — a line-break hyphen, a ligature, a
    run of spaces, a soft hyphen, an unmapped control character. Those must stay
    folded or every reflowed line becomes a phantom change.
    """
    from ..normalize import normalize_block_text

    raw = _display_text(block)
    if not raw:
        return ""
    text, _ = normalize_block_text(
        raw,
        preserve_indent=block.type.value == "code_block",
        fold_numbers=False,
    )
    return text or raw


def norm_to_raw_map(raw: str, norm: str) -> list[int]:
    """For each index of `norm`, the index of `raw` it came from.

    `Block.text` is the normalised form — hyphenation joined, whitespace
    collapsed, typography folded — and `Block.raw_text` is what the author
    actually wrote. Everything here compares the first and renders the second,
    so it needs the correspondence between them. Normalisation is recorded as
    reversible (§4.1.6) but not as an index map, and recovering it by aligning
    the two strings is exact and cheap at block scale.
    """
    if raw == norm:
        return list(range(len(norm)))

    import difflib

    out: list[int] = [0] * len(norm)
    matcher = difflib.SequenceMatcher(None, raw, norm, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                out[j1 + k] = i1 + k
        elif tag == "replace":
            # A character normalisation *substituted*: the curly quote that
            # became straight, the en dash that became a hyphen. Walking the
            # substituted run in step with the raw run is what points the token
            # at the character it came from.
            #
            # The predecessor collapsed every non-matching position onto the
            # *previous* matched raw index, which is off by one for exactly
            # these — so the token for `'` claimed the space before the `’` and
            # the `’` itself fell into an unclaimed gap, where the viewer paints
            # it as unchanged text. On `regulations/21cfr11_2019 → 2023` that
            # left seven stray glyphs (`’`, `–`, `—`) unmarked, each of them
            # present in one document and absent from the other.
            span = i2 - i1
            for k in range(j2 - j1):
                out[j1 + k] = i1 + min(k, span - 1) if span else i1
        elif tag == "insert":
            # Characters normalisation introduced rather than kept — the space
            # that replaced a newline, the second `f` of a folded ligature. They
            # have no raw counterpart of their own and belong to the raw
            # position the run starts at.
            for j in range(j1, j2):
                out[j] = i1
        # `delete`: raw characters normalisation dropped. They have no norm
        # position to map from and are absorbed by whichever run surrounds them.
    return out


def build_token_stream(doc: NDM) -> list[Token]:
    """Flatten a document into one ordered word stream."""
    return build_block_token_stream(doc.text_blocks())


def build_block_token_stream(blocks: list[Block]) -> list[Token]:
    """Flatten an ordered block list into one word stream.

    Prefers the parser's per-word boxes (`attrs["words"]`), which are what the
    PDF overlay needs. Formats with no fixed layout — DOCX, Markdown, code —
    carry no boxes; those still produce tokens (so the text view benefits) but
    with `bbox` left as None, and the overlay simply has nothing to draw.

    `Token.block_idx` indexes into `blocks`, which is what lets the aligner map
    a token correspondence back onto a block correspondence.

    Words are taken from the **normalised** text and their offsets mapped back
    onto the raw text. That split is the whole point. Tokenising the raw text
    means `repre-` and `sentation` are two words in one revision and
    `representation` is one word in the other, so a word that never changed
    cannot match: measured on `bert_v1 → bert_v2`, 320 of A's words were
    line-broken halves and **62% of them came back marked as changed**, against
    37% for words generally. The same break also defeats the relocation n-gram,
    so a moved section reads as deleted. Offsets stay in raw coordinates because
    that is what the word boxes and the displayed text use.
    """
    key = _blocks_key(blocks)
    hit = _STREAM_CACHE.get(key)
    if hit is not None:
        return hit
    tokens = _build_block_token_stream(blocks)
    _STREAM_CACHE[key] = tokens
    while len(_STREAM_CACHE) > _STREAM_CACHE_MAX:
        _STREAM_CACHE.pop(next(iter(_STREAM_CACHE)))
    return tokens


#: Token streams are rebuilt at every call site that wants a matching — the
#: viewer, the similarity score, the ChangeSet reconciliation and the n:m block
#: pass — and building them is where the time actually goes. Measured on
#: `contracts/nj_terms_2019-10 → 2021-12`: **4.00s to build the two streams
#: against 0.28s to match them.** Four call sites therefore cost ~16s of stream
#: building for 0.28s of useful work.
#:
#: The cost is per block: `comparison_key` runs the whole normalisation chain,
#: and `norm_to_raw_map` aligns the raw and normalised forms of the block with
#: `difflib`, which is superlinear in the block's length. Paragraph-level blocks
#: (§9.16) made each one bigger, so this got slower exactly when the blocks got
#: better. Computing the index map directly from the normalisation operations
#: instead of recovering it by alignment would remove the cost rather than cache
#: it; that is a change to `normalize.py`'s contract and is not attempted here.
#:
#: Keyed on content, so it cannot go stale: two documents cannot collide and the
#: same document cannot miss.
_STREAM_CACHE: dict[tuple, list[Token]] = {}
#: Four: document A and document B, each possibly requested as a full list and
#: as some subset by a future caller.
_STREAM_CACHE_MAX = 4


def _blocks_key(blocks: list[Block]) -> tuple:
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    for block in blocks:
        h.update(block.block_id.encode("utf-8", "replace"))
        h.update(b"\x1f")
        h.update(_display_text(block).encode("utf-8", "replace"))
        h.update(b"\x1e")
    return (len(blocks), h.hexdigest())


def _build_block_token_stream(blocks: list[Block]) -> list[Token]:
    tokens: list[Token] = []
    for block_idx, block in enumerate(blocks):
        raw = _display_text(block)
        if not raw:
            continue
        norm = comparison_key(block)
        nmap = norm_to_raw_map(raw, norm)
        page = block.geometry.page if block.geometry else None

        for m in _WORD_RE.finditer(norm):
            s, e = m.start(), m.end()
            raw_s = nmap[s] if s < len(nmap) else len(raw)
            raw_e = nmap[e - 1] + 1 if e - 1 < len(nmap) else len(raw)
            if raw_e <= raw_s:
                continue
            raw_e = min(raw_e, len(raw))
            for text, sub_s, sub_e in _split_on_raw_hyphens(
                m.group(), raw, raw_s, raw_e
            ):
                tokens.append(
                    Token(
                        text=text,
                        block_idx=block_idx,
                        block_id=block.block_id,
                        start=sub_s,
                        end=sub_e,
                        page=page,
                    )
                )
    return tokens


def _split_on_raw_hyphens(
    text: str, raw: str, raw_s: int, raw_e: int
) -> list[tuple[str, int, int]]:
    """Split a normalised word at hyphens the raw text still has.

    Normalisation *deletes* an intra-word hyphen (`fold_intraword_hyphens`), so
    `token-level` arrives here as the single token `tokenlevel` — which can
    never match `token level` on the other side, and the whole phrase reads as
    rewritten. Splitting on the hyphen makes a hyphen equivalent to a space for
    matching, which is what Draftable does and what a reader expects.

    A hyphen followed by whitespace is the *line-break* hyphen of a word broken
    across lines. That one is not a separator — the halves are one word, already
    correctly joined by normalisation — so it is left alone.
    """
    span = raw[raw_s:raw_e]
    cuts = [
        i
        for i, ch in enumerate(span)
        if ch == "-" and i + 1 < len(span) and not span[i + 1].isspace()
    ]
    if not cuts:
        return [(text, raw_s, raw_e)]

    out: list[tuple[str, int, int]] = []
    pos = 0
    for cut in [*cuts, len(span)]:
        piece = span[pos:cut]
        cleaned = "".join(c for c in piece if not c.isspace() and c != "-")
        if cleaned:
            out.append((cleaned, raw_s + pos, raw_s + cut))
        pos = cut + 1
    return out or [(text, raw_s, raw_e)]


def token_correspondence(
    a: list[Token], b: list[Token]
) -> list[tuple[int, int, int]]:
    """Matching `(a_start, b_start, length)` runs between two token streams.

    The same comparison `diff_streams` runs, but returning *where* each matched
    word went rather than only whether it moved. That is what turns a word-level
    result into a block-level one: a run tells the aligner that these A words
    and those B words are the same text, and the blocks they fall in are
    therefore in correspondence — however the block boundaries were drawn on
    either side. See `align._match_nm`.
    """
    if not a or not b:
        return []

    matching = pair_streams(a, b)

    # Contiguous stretches where the correspondence advances one-for-one. Both
    # in-order and relocated matches contribute: for the aligner's purposes a
    # block correspondence induced by moved text is exactly as informative as
    # one induced by text that stayed put.
    runs: list[tuple[int, int, int]] = []
    start_i = start_j = -1
    length = 0
    for i, j in enumerate(matching.a_partner):
        if j >= 0 and length and j == start_j + length and i == start_i + length:
            length += 1
            continue
        if length:
            runs.append((start_i, start_j, length))
        if j >= 0:
            start_i, start_j, length = i, j, 1
        else:
            length = 0
    if length:
        runs.append((start_i, start_j, length))
    return runs


def pair_streams(
    a: list[Token], b: list[Token], *, detect_moves: bool | None = None
) -> "Matching":
    """The exact word-level correspondence between two token streams.

    This is the single source of truth for the side-by-side view. Everything the
    viewer paints is derived from it, so the guarantee `worddiff.match_words`
    provides — a word is unmarked *only* when it is matched to an identical word
    in the other document — is the guarantee the viewer inherits.

    The predecessor of this function reached the opposite arrangement: a
    block-pairwise diff decided the highlights and a stream pass was allowed to
    *veto* them, on top of an n-gram rule that un-marked any run reappearing
    elsewhere in the other document. Both are subtractive, so both can only ever
    produce missed differences, and on
    `contracts/nj_terms_2019-10 → 2021-12` they jointly hid 1,726 words —
    including a 214-word insertion and a deleted clause on the Prevailing Wage
    Act — behind "unchanged" styling.

    `detect_moves` defaults to True — relocated text counts as present, which is
    what the similarity score needs. The viewer passes False, because Draftable
    reports a relocation as a deletion plus an insertion and matching it is the
    viewer's specification (`config.VIEW_DETECT_MOVES`).
    """
    from .worddiff import match_words

    if len(a) > MAX_STREAM_TOKENS or len(b) > MAX_STREAM_TOKENS:
        raise ValueError("token stream too large for the flat diff")

    a_words = [t.text for t in a]
    b_words = [t.text for t in b]
    moves = True if detect_moves is None else detect_moves

    key = _cache_key(a_words, b_words, moves)
    hit = _MATCH_CACHE.get(key)
    if hit is not None:
        return hit

    result = match_words(
        a_words, b_words, detect_moves=moves, min_move_words=RELOCATION_NGRAM
    )
    _MATCH_CACHE[key] = result
    while len(_MATCH_CACHE) > _MATCH_CACHE_MAX:
        _MATCH_CACHE.pop(next(iter(_MATCH_CACHE)))
    return result


#: One comparison asks for the same matching four times — the viewer, the
#: similarity score (`similarity` → `diff_streams`), the ChangeSet reconciliation
#: (`reconcile`) and the n:m block pass (`align._match_nm` →
#: `token_correspondence`). Each is a separate call site with its own freshly
#: built token stream, so there is no object identity to key on; §9.15 recorded
#: the redundancy as needing a pipeline change to thread one matching through.
#:
#: Content-keying removes the need for that. The key is a digest of both word
#: streams, which cannot go stale by construction — different documents cannot
#: collide on it, and the same documents cannot miss. Hashing 12k words costs
#: microseconds against seconds for the matching itself.
_MATCH_CACHE: dict[tuple, "Matching"] = {}
#: Two entries, because a request may hold a matching with moves on and one with
#: moves off. Each is a pair of int lists the length of the document.
_MATCH_CACHE_MAX = 2


def _cache_key(a_words: list[str], b_words: list[str], moves: bool) -> tuple:
    import hashlib

    def digest(words: list[str]) -> str:
        h = hashlib.blake2b(digest_size=16)
        for word in words:
            h.update(word.encode("utf-8", "replace"))
            h.update(b"\x00")
        return h.hexdigest()

    return (len(a_words), len(b_words), moves, digest(a_words), digest(b_words))


def diff_streams(
    a: list[Token], b: list[Token]
) -> tuple[list[int], list[int]]:
    """Diff two token streams.

    Returns `(a_ops, b_ops)`, one entry per token: 0 for a token present in both
    documents, -1 for a token only in A, +1 for a token only in B.

    Relocated text counts as present. That is right for this function's one
    consumer — the similarity score, which is asking how much of the document
    survived, not where it ended up — and it is why the score does not collapse
    when a revision moves a section. The viewer needs the sharper answer and
    calls `pair_streams` instead, which distinguishes *moved* from *unchanged*
    rather than merging them.
    """
    if not a and not b:
        return [], []
    if not a:
        return [], [1] * len(b)
    if not b:
        return [-1] * len(a), []

    matching = pair_streams(a, b)
    a_ops = [0 if p >= 0 else -1 for p in matching.a_partner]
    b_ops = [0 if p >= 0 else 1 for p in matching.b_partner]
    return a_ops, b_ops


def changed_fraction_by_block(
    tokens: list[Token], ops: list[int]
) -> dict[str, float]:
    """Per block, the share of its words the flat diff marked changed.

    Used by the similarity score rather than the viewer. A block the aligner
    could not pair is charged its *whole* length as an insertion or a deletion,
    which is right only if the text is really gone. When v2 merely re-cut or
    relocated it, the same text is billed twice — once as a delete, once as an
    insert — and the numerator can exceed the document. This is the discount:
    charge the block for the fraction of it that genuinely differs.
    """
    seen: dict[str, list[int]] = {}
    for tok, op in zip(tokens, ops):
        counts = seen.setdefault(tok.block_id, [0, 0])
        counts[1] += 1
        if op != 0:
            counts[0] += 1
    return {
        block_id: (changed / total if total else 0.0)
        for block_id, (changed, total) in seen.items()
    }


def changed_ranges_by_block(
    tokens: list[Token], ops: list[int]
) -> dict[str, list[tuple[int, int]]]:
    """Project the edit script back onto blocks.

    Returns, per block id, the character ranges of that block's display text
    that the flat diff marked as changed. Adjacent changed tokens are coalesced
    so that a rewritten clause is one range rather than one range per word;
    the intervening space is absorbed, which is what makes the highlight read as
    a continuous band.
    """
    out: dict[str, list[tuple[int, int]]] = {}
    for tok, op in zip(tokens, ops):
        if op == 0:
            continue
        runs = out.setdefault(tok.block_id, [])
        if runs and tok.start <= runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], max(runs[-1][1], tok.end))
        else:
            runs.append((tok.start, tok.end))
    return out
