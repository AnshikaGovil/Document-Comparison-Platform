"""Whole-document word matching.

The module has one contract, and every test here is an aspect of it:

    a word is left unmarked **only** when it is matched to an identical word in
    the other document.

That is what makes the side-by-side view trustworthy, because the view paints
nothing the matching did not decide. The tests are therefore written as
properties of the matching rather than as expected outputs for particular
inputs — an expected-output test would pass a matcher that quietly stops
matching anything, and the failure mode this module exists to prevent is
exactly a matcher that silently gives up.
"""

from __future__ import annotations

import random

import pytest

from app.diff.worddiff import (
    CHANGED,
    EQUAL,
    MOVED,
    Matching,
    match_words,
)

PROSE = (
    "the contractor shall comply with all applicable laws and regulations of "
    "this state in accordance with the terms set forth in the agreement"
).split()


# --------------------------------------------------------------------------
# The invariants
# --------------------------------------------------------------------------


def assert_sound(a: list[str], b: list[str], m: Matching) -> None:
    """Every property the rest of the system is allowed to rely on."""
    assert len(m.a_partner) == len(a) and len(m.b_partner) == len(b)
    assert len(m.a_op) == len(a) and len(m.b_op) == len(b)

    for i, p in enumerate(m.a_partner):
        if p < 0:
            assert m.a_op[i] == CHANGED
            continue
        # A match is never approximate.
        assert a[i] == b[p], f"matched {a[i]!r} to {b[p]!r}"
        # ...and it is a bijection.
        assert m.b_partner[p] == i
        assert m.a_op[i] == m.b_op[p] != CHANGED
    for j, p in enumerate(m.b_partner):
        if p < 0:
            assert m.b_op[j] == CHANGED
        else:
            assert m.a_partner[p] == j

    # Everything not flagged MOVED is in document order on both sides, so the
    # two panes of a side-by-side view can be read straight down.
    equal_a = [a[i] for i, op in enumerate(m.a_op) if op == EQUAL]
    equal_b = [b[j] for j, op in enumerate(m.b_op) if op == EQUAL]
    assert equal_a == equal_b

    # Moved text is accounted for on both sides, not just the side it left.
    moved_a = sorted(
        (m.a_partner[i], a[i]) for i, op in enumerate(m.a_op) if op == MOVED
    )
    moved_b = sorted((j, b[j]) for j, op in enumerate(m.b_op) if op == MOVED)
    assert moved_a == moved_b


def test_identical_documents_match_completely():
    m = match_words(PROSE, PROSE)
    assert_sound(PROSE, PROSE, m)
    assert all(op == EQUAL for op in m.a_op)


def test_empty_inputs():
    assert match_words([], []).a_partner == []
    m = match_words(PROSE, [])
    assert_sound(PROSE, [], m)
    assert all(op == CHANGED for op in m.a_op)
    m = match_words([], PROSE)
    assert_sound([], PROSE, m)
    assert all(op == CHANGED for op in m.b_op)


def test_a_single_replaced_word_is_the_only_one_marked():
    b = list(PROSE)
    b[9] = "provinces"
    m = match_words(PROSE, b)
    assert_sound(PROSE, b, m)
    assert [i for i, op in enumerate(m.a_op) if op != EQUAL] == [9]
    assert [j for j, op in enumerate(m.b_op) if op != EQUAL] == [9]


def test_a_single_inserted_word_is_the_only_one_marked():
    b = PROSE[:5] + ["promptly"] + PROSE[5:]
    m = match_words(PROSE, b)
    assert_sound(PROSE, b, m)
    assert all(op == EQUAL for op in m.a_op)
    assert [j for j, op in enumerate(m.b_op) if op != EQUAL] == [5]


def test_relocated_text_is_reported_as_moved_not_as_unchanged():
    """The distinction the previous n-gram suppression rule erased.

    Un-marking relocated text makes a move invisible; reporting it as a delete
    plus an insert makes it look like a rewrite. `MOVED` is the only answer that
    is both complete and true.
    """
    first = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    second = "one two three four five six seven eight nine ten".split()
    tail = "closing words of the document".split()
    a = first + second + tail
    b = second + first + tail

    m = match_words(a, b)
    assert_sound(a, b, m)
    assert not [i for i, op in enumerate(m.a_op) if op == CHANGED]
    assert sum(1 for op in m.a_op if op == MOVED) == len(first)


def test_a_deletion_inside_repeated_boilerplate_is_still_found():
    """The failure that motivated the rewrite.

    A rule that un-marks any run reappearing elsewhere in the other document
    cannot tell a relocated clause from a deleted one when the surrounding text
    repeats — and contracts repeat. Here the boilerplate occurs ten times and
    the deleted clause occurs once.
    """
    boiler = "the contractor shall comply with all applicable laws .".split()
    special = "special clause concerning prevailing wage acts .".split()
    a = boiler * 5 + special + boiler * 5
    b = boiler * 10

    m = match_words(a, b)
    assert_sound(a, b, m)
    marked = {a[i] for i, op in enumerate(m.a_op) if op != EQUAL}
    assert "prevailing" in marked and "wage" in marked


def test_a_moved_paragraph_that_was_also_edited_keeps_its_seams():
    """A relocation with an edit inside it must still read as one relocation.

    The edit cuts the verbatim run in two, and a half shorter than
    `MIN_MOVE_WORDS` cannot seed a k-gram of its own — so without the seam pass
    the short half is reported as a deletion beside an insertion, at the edge of
    a paragraph the viewer has otherwise painted as moved.
    """
    head = "alpha beta gamma delta epsilon zeta".split()          # six words
    tail = "eta theta iota kappa lambda mu nu xi omicron pi".split()
    rest = "the remainder of the document stays exactly where it was".split()

    a = head + ["ORIGINAL"] + tail + rest
    b = rest + head + ["REVISED"] + tail

    m = match_words(a, b)
    assert_sound(a, b, m)

    # Only the edited word is a change. Which *side* of the swap the matcher
    # calls relocated is not fixed — either description of a swap is true — so
    # the assertion is on what must never happen: text that is present in both
    # documents being reported as an edit.
    assert [a[i] for i, op in enumerate(m.a_op) if op == CHANGED] == ["ORIGINAL"]
    assert [b[j] for j, op in enumerate(m.b_op) if op == CHANGED] == ["REVISED"]
    assert any(op == MOVED for op in m.a_op)


def test_a_short_repeated_phrase_is_not_reported_as_a_move():
    """`MIN_MOVE_WORDS` is what keeps `MOVED` a claim the evidence supports."""
    a = "one two three shall be deleted entirely from the document".split()
    b = "one two three".split()
    m = match_words(a, b)
    assert_sound(a, b, m)
    assert not any(op == MOVED for op in m.a_op)


def test_moves_can_be_switched_off():
    a = "alpha beta gamma delta epsilon zeta eta theta iota".split() + ["tail"]
    b = ["tail"] + "alpha beta gamma delta epsilon zeta eta theta iota".split()
    m = match_words(a, b, detect_moves=False)
    assert_sound(a, b, m)
    assert not any(op == MOVED for op in m.a_op)


# --------------------------------------------------------------------------
# Anchor quality
# --------------------------------------------------------------------------


def test_a_rare_word_anchors_a_region_its_neighbours_cannot():
    """Two regions of identical boilerplate, told apart only by a citation.

    Without rarity-aware anchoring the matcher pairs the wrong copy of the
    boilerplate and everything after the mistake falls out of alignment.
    """
    filler = "the party shall provide notice as required".split()
    a = filler + ["N.J.S.A.", "19:44A-20.13"] + filler + ["N.J.S.A.", "54:49-4.1"] + filler
    b = filler + ["N.J.S.A.", "19:44A-20.13"] + filler + ["N.J.S.A.", "54:49-4.1"] + filler
    b[len(filler) + 1] = "19:44A-20.14"

    m = match_words(a, b)
    assert_sound(a, b, m)
    changed = [i for i, op in enumerate(m.a_op) if op != EQUAL]
    assert changed == [len(filler) + 1]


def test_a_uniquely_occurring_word_does_not_outrank_a_long_run():
    """Regression: rarity-first ordering picked length-1 anchors.

    A word that happens to occur once in a region is a perfect anchor only if
    the pairing is also positionally right. Scoring rarity ahead of length made
    a single coincidentally-unique word outrank a two-hundred-word verbatim run,
    which pinned the region to the wrong place; on an 80k-word pair differing in
    600 places it matched 4% of the document.
    """
    rnd = random.Random(7)
    vocab = [f"w{i}" for i in range(300)]
    a = [rnd.choice(vocab) for _ in range(3000)]
    b = list(a)
    for _ in range(10):
        b[rnd.randrange(len(b))] = "zzz-unique-token"

    m = match_words(a, b)
    assert_sound(a, b, m)
    unmatched = sum(1 for op in m.a_op if op == CHANGED)
    assert unmatched <= 40, f"{unmatched} of {len(a)} words left unmatched"


@pytest.mark.parametrize("seed", range(6))
def test_random_edits_are_matched_almost_everywhere(seed):
    """A property test over documents with a known number of edits.

    The matcher is not required to be minimal, but it must not be far off:
    anything much above the edit count means it is failing to find alignment
    that exists, which in the viewer reads as a wall of false highlights.
    """
    rnd = random.Random(seed)
    vocab = [f"w{i}" for i in range(800)]
    a = [rnd.choice(vocab) for _ in range(6000)]
    b = list(a)
    edits = 60
    for _ in range(edits):
        p = rnd.randrange(len(b))
        if rnd.random() < 0.5:
            b[p] = rnd.choice(vocab)
        else:
            b.insert(p, rnd.choice(vocab))

    m = match_words(a, b)
    assert_sound(a, b, m)
    unmatched = sum(1 for op in m.a_op if op == CHANGED)
    assert unmatched <= edits * 3


def test_documents_sharing_nothing_match_nothing():
    a = "alpha beta gamma delta".split()
    b = "one two three four".split()
    m = match_words(a, b)
    assert_sound(a, b, m)
    assert all(op == CHANGED for op in m.a_op)
    assert all(op == CHANGED for op in m.b_op)
