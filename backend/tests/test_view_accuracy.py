"""Word-level highlight accuracy against **exact** ground truth.

Every other measurement of this viewer is indirect. The corpus carries no change
annotations (`real_world_corpus/README.md` is explicit that it measures input
diversity, not accuracy), and the completeness check in `test_render.py` proves
the two panes agree without knowing what the right answer *is*. This file knows:
the documents are built here, so the edits are recorded rather than inferred.

Two design choices are what make the numbers exact rather than approximate.

**Every edit is anchored on a token unique in both documents.** Real prose makes
scoring ambiguous — delete one of three identical `the`s and any of the three is
a defensible thing to highlight — so the ground truth is carried by tokens that
occur exactly once, and only those tokens are scored. Filler words are present
(the documents have to look like documents, and repeated boilerplate is what
broke the previous implementation) but they are never asked about.

**The edits include the cases block alignment cannot express.** A harness of
word substitutions alone scores the old block-pairwise renderer at 1.0 as well;
it is paragraph splits and merges that separate them, so those are generated
too, and a split or a merge must produce *no* highlight at all.

A relocation is generated as well but is **not** scored, because there is no
single right answer to score against: moving section X down is the same document
change as moving everything else up, and the viewer reports whichever is the
smaller edit. Its words are excluded from both expectation sets rather than
asserted either way.
"""

from __future__ import annotations

import random
import re

import pytest

from app.diff.engine import diff_documents
from app.diff.render import build_document_view
from app.ndm import NDM, Block, BlockType, SourceFormat, Style, make_block_id

#: Deliberately repetitive, and drawn from contract language. The boilerplate is
#: the point: an 8-gram of it recurs many times per document, which is exactly
#: the condition under which the previous suppression rule un-marked real edits.
FILLER = (
    "the contractor shall comply with all applicable laws and regulations of "
    "this state in accordance with the terms set forth herein provided that "
    "any such notice is given to the department within a reasonable period"
).split()

WORD = re.compile(r"\w+|[^\w\s]")

EDITS_PER_KIND = 6


def _doc(paragraphs: list[list[str]], doc_id: str) -> NDM:
    blocks = []
    for i, words in enumerate(paragraphs):
        text = " ".join(words)
        blocks.append(
            Block(
                block_id=make_block_id(i),
                type=BlockType.PARAGRAPH,
                order=i,
                text=text,
                raw_text=text,
                style=Style(),
            )
        )
    return NDM(doc_id=doc_id, source_format=SourceFormat.TXT, blocks=blocks)


def _highlight_map(view, side: str) -> tuple[str, list[bool]]:
    """One side's whole document text, plus a per-character highlight flag.

    Scoring cannot compare whole words any more, and the reason is the point of
    the exercise: highlighting is character-level, so changing `u0x10` to
    `u0x17` marks only the `0`. A harness that asks "does a highlighted segment
    equal this token" reads that as *nothing highlighted* and reports a missed
    deletion that never happened — which is exactly what it did. Asking whether
    any character of the token is highlighted is the question that survives the
    granularity change.
    """
    parts: list[str] = []
    flags: list[bool] = []
    keep = ("equal", "delete") if side == "a" else ("equal", "insert")
    for row in view.rows:
        for seg in row.a_segments if side == "a" else row.b_segments:
            if seg.kind in keep:
                parts.append(seg.text)
                flags.extend([seg.kind != "equal"] * len(seg.text))
        parts.append("\n")
        flags.append(False)
    return "".join(parts), flags


def _marked(view, side: str, tokens: set[str]) -> set[str]:
    """Of `tokens`, those with at least one highlighted character."""
    text, flags = _highlight_map(view, side)
    out: set[str] = set()
    for tok in tokens:
        start = text.find(tok)
        while start >= 0:
            if any(flags[start : start + len(tok)]):
                out.add(tok)
                break
            start = text.find(tok, start + 1)
    return out


def _build_pair(seed: int, n_paragraphs: int = 40):
    """A document pair with a recorded edit log.

    Returns `(doc_a, doc_b, expected_deleted, expected_inserted)` where the two
    expectation sets contain only unique tokens.
    """
    rnd = random.Random(seed)
    counter = [0]
    tag = f"u{seed}x"

    def unique() -> str:
        # Zero-padded so no marker is a prefix of another: scoring locates a
        # token by substring search, and `u0x1` inside `u0x10` would score the
        # wrong one.
        counter[0] += 1
        return f"{tag}{counter[0]:04d}"

    a_paras: list[list[str]] = []
    for _ in range(n_paragraphs):
        n = rnd.randint(30, 70)
        words = [rnd.choice(FILLER) for _ in range(n)]
        for k in range(0, n, 7):
            words[k] = unique()
        a_paras.append(words)

    b_paras: list = [list(p) for p in a_paras]
    expect_del: set[str] = set()
    expect_ins: set[str] = set()
    used: set[int] = set()

    def uniques(p: list[str]) -> list[int]:
        return [k for k, w in enumerate(p) if w.startswith(tag)]

    def pick() -> int:
        while True:
            i = rnd.randrange(len(b_paras))
            if i not in used and isinstance(b_paras[i], list) and len(uniques(b_paras[i])) > 3:
                used.add(i)
                return i

    for _ in range(EDITS_PER_KIND):  # word replaced
        i = pick()
        k = rnd.choice(uniques(b_paras[i]))
        expect_del.add(b_paras[i][k])
        new = unique()
        expect_ins.add(new)
        b_paras[i][k] = new

    for _ in range(EDITS_PER_KIND):  # word deleted
        i = pick()
        k = rnd.choice(uniques(b_paras[i]))
        expect_del.add(b_paras[i][k])
        del b_paras[i][k]

    for _ in range(EDITS_PER_KIND):  # word inserted
        i = pick()
        new = unique()
        expect_ins.add(new)
        b_paras[i].insert(rnd.randrange(len(b_paras[i])), new)

    for _ in range(EDITS_PER_KIND):  # sentence-sized insertion
        i = pick()
        run = [unique() for _ in range(8)]
        expect_ins.update(run)
        k = rnd.randrange(len(b_paras[i]))
        b_paras[i][k:k] = run

    for _ in range(2):  # whole paragraph deleted
        i = pick()
        expect_del.update(w for w in b_paras[i] if w.startswith(tag))
        b_paras[i] = None

    for _ in range(2):  # paragraph split in two — must produce no highlight
        i = pick()
        cut = len(b_paras[i]) // 2
        b_paras[i] = (b_paras[i][:cut], b_paras[i][cut:])

    for _ in range(2):  # two paragraphs merged — must produce no highlight
        i = pick()
        j = i + 1 if i + 1 < len(b_paras) else i - 1
        if j in used or not isinstance(b_paras[j], list):
            continue
        used.add(j)
        b_paras[i] = b_paras[i] + b_paras[j]
        b_paras[j] = None

    flat: list[list[str]] = []
    for p in b_paras:
        if p is None:
            continue
        flat.extend(p) if isinstance(p, tuple) else flat.append(p)

    unscored: set[str] = set()
    if len(flat) > 4:  # a paragraph relocates to the end
        moved = flat.pop(rnd.randrange(len(flat) - 1))
        flat.append(moved)
        # Not scored: see the module docstring. Either side of the transposition
        # is a correct answer, so neither can be asserted. The paragraphs it was
        # moved past are excluded for the same reason — reporting *them* as
        # moved is the other correct answer.
        unscored.update(w for w in moved if w.startswith(tag))

    all_a = {w for p in a_paras for w in p if w.startswith(tag)} - unscored
    all_b = {w for p in flat for w in p if w.startswith(tag)} - unscored
    return (
        _doc(a_paras, "a"),
        _doc(flat, "b"),
        expect_del - unscored,
        expect_ins - unscored,
        all_a,
        all_b,
    )


@pytest.mark.parametrize("seed", range(8))
def test_every_edit_is_highlighted_and_nothing_else_is(seed):
    """Recall and precision must both be exactly 1.

    Recall is the property the rewrite exists for: a missed difference is the
    one error a diff viewer must not make, so there is no tolerance for it here.
    Precision is held to the same bar because the harness only scores tokens
    whose correct treatment is unambiguous — a spurious mark on one of them is a
    real false positive, not a judgement call. It caught one: the seam of a
    paragraph that was relocated *and* edited, where the verbatim run either side
    of the edit was too short to seed the move pass
    (`worddiff._refine_move_seams`).
    """
    doc_a, doc_b, expect_del, expect_ins, all_a, all_b = _build_pair(seed)
    view = build_document_view(doc_a, doc_b, diff_documents(doc_a, doc_b))

    got_del = _marked(view, "a", all_a)
    got_ins = _marked(view, "b", all_b)

    assert not (expect_del - got_del), (
        f"deletions not highlighted: {sorted(expect_del - got_del)[:8]}"
    )
    assert not (expect_ins - got_ins), (
        f"insertions not highlighted: {sorted(expect_ins - got_ins)[:8]}"
    )
    assert not (got_del - expect_del), (
        f"unchanged text highlighted as deleted: {sorted(got_del - expect_del)[:8]}"
    )
    assert not (got_ins - expect_ins), (
        f"unchanged text highlighted as inserted: {sorted(got_ins - expect_ins)[:8]}"
    )


def test_the_harness_would_notice_a_viewer_that_marks_nothing():
    """A guard on the guard.

    Every assertion above is of the form "this set is empty", and a harness that
    silently generated no expectations would satisfy all four. This checks the
    ground truth is actually populated and that the two sides are distinct.
    """
    _, _, expect_del, expect_ins, _all_a, _all_b = _build_pair(0)
    assert len(expect_del) >= 20
    assert len(expect_ins) >= 20
    assert not (expect_del & expect_ins)
