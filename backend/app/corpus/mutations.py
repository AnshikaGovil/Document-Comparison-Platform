"""C31 / CORP-1 — the synthetic mutation engine.

`plan.md` §6.1 T1: 5,000 pairs generated from corpus seeds, **ground truth exact,
from the mutation log, at zero labelling cost.**

The design rule that makes this useful rather than circular: a mutator records
*what it did* in terms the diff engine must independently rediscover. It writes
`(kind, block_index, before_text, after_text)`; it does not write change ids or
token offsets. Scoring then asks whether the engine found the same edits, not
whether it agrees with itself.

Two failure modes this engine is deliberately built to avoid, both called out in
`design_document.md` §4.1.5-4.1.6 as invisible on naive synthetic data:

* **Generous gutters.** Synthetic documents do not reflow, so `reflow` is a
  first-class mutator: it re-wraps paragraphs at a different width, which is what
  turns hyphenation and line-break handling into a measurable property.
* **Stable fonts.** Real cross-producer pairs churn font names. `producer_change`
  rewrites font identifiers without touching a character of content, so a
  format-only classifier that keys on raw font names fails loudly here.
"""

from __future__ import annotations

import copy
import json
import random
import re
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from app.ndm import NDM, Block, BlockType, Style, make_block_id

# --------------------------------------------------------------------------
# The log — this IS the ground truth
# --------------------------------------------------------------------------


@dataclass
class MutationRecord:
    """One applied edit, expressed the way a reviewer would describe it.

    ``kind`` uses the ChangeType vocabulary so scoring can compare like with
    like. ``a_index`` / ``b_index`` are positions in the *text block* sequence of
    each side, which is the granularity the block aligner works at.
    """

    kind: str
    a_index: int | None
    b_index: int | None
    before_text: str = ""
    after_text: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class MutationLog:
    seed_name: str
    seed: int
    records: list[MutationRecord] = field(default_factory=list)

    def add(self, rec: MutationRecord) -> None:
        self.records.append(rec)

    def expected_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.records:
            out[r.kind] = out.get(r.kind, 0) + 1
        return out

    def content_changes(self) -> list[MutationRecord]:
        """Records that must appear as *content* changes.

        `format_only` and `producer_change` are excluded: they must appear as
        format-only changes, and are scored on a separate axis.
        """
        return [r for r in self.records if r.kind not in {"format_only"}]


@dataclass
class MutatedPair:
    name: str
    doc_a: NDM
    doc_b: NDM
    log: MutationLog

    def expected_content_count(self) -> int:
        return len(self.log.content_changes())


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


#: Block types the text diff path does not compare. Mutating one produces a
#: change the engine is *designed* never to report, which scores as a false
#: negative and slanders a correct implementation. Kept in sync with
#: ``NDM.text_blocks()`` — when C16 started emitting TABLE blocks from
#: pdfplumber, mutations began landing in them and T1's `replace` recall fell
#: from 0.96 to 0.90 for no reason at all.
_NON_TEXT_TYPES = (BlockType.PAGE_BREAK, BlockType.IMAGE, BlockType.TABLE)


def _text_block_indices(doc: NDM) -> list[int]:
    """Indices into ``doc.blocks`` of blocks carrying comparable prose."""
    return [
        i
        for i, b in enumerate(doc.blocks)
        if b.type not in _NON_TEXT_TYPES and len(b.text.strip()) >= 40
    ]


def _reindex(doc: NDM) -> NDM:
    """Restore the dense reading-order invariant after structural edits."""
    for order, block in enumerate(doc.blocks):
        block.order = order
    return doc


def _text_position(doc: NDM, block_index: int) -> int | None:
    """Position of a block within the *text block* sequence, which is what the
    aligner indexes and therefore what scoring must compare against."""
    seq = [
        i
        for i, b in enumerate(doc.blocks)
        if b.type not in _NON_TEXT_TYPES and b.text.strip()
    ]
    try:
        return seq.index(block_index)
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Mutators
# --------------------------------------------------------------------------
#
# Every mutator has the signature (doc_b, log, rng, doc_a) -> bool, mutates
# doc_b in place, appends to the log, and returns whether it fired. Returning
# False rather than raising keeps suite generation robust to seeds that happen
# to lack a suitable target (a document with no numbers cannot take a numeric
# mutation, and that is not an error).

Mutator = Callable[[NDM, MutationLog, random.Random, NDM], bool]

_FILLER_SENTENCES = [
    "The Parties shall review this Section annually and confirm continued compliance.",
    "Any waiver of this provision must be in writing and signed by both Parties.",
    "This Section survives termination or expiration of this Agreement.",
    "Each Party shall bear its own costs incurred in connection with this Section.",
    "Notice under this Section is effective upon receipt by the designated contact.",
]


def mutate_insert(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    idx = _text_block_indices(doc)
    if not idx:
        return False
    at = rng.choice(idx)
    template = doc.blocks[at]
    text = rng.choice(_FILLER_SENTENCES)
    new = Block(
        block_id=make_block_id(10_000 + len(doc.blocks)),
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        raw_text=text,
        style=template.style.model_copy(),
        parent_id=template.parent_id,
    )
    doc.blocks.insert(at + 1, new)
    _reindex(doc)
    log.add(
        MutationRecord(
            kind="insert",
            a_index=None,
            b_index=_text_position(doc, at + 1),
            after_text=text,
            detail="inserted filler sentence",
        )
    )
    return True


def mutate_delete(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    idx = _text_block_indices(doc)
    if len(idx) < 3:
        return False
    at = rng.choice(idx)
    removed = doc.blocks[at]
    a_pos = _text_position(doc, at)
    del doc.blocks[at]
    _reindex(doc)
    log.add(
        MutationRecord(
            kind="delete",
            a_index=a_pos,
            b_index=None,
            before_text=removed.text,
            detail="deleted a paragraph",
        )
    )
    return True


_REPLACEMENTS = [
    (r"\bshall\b", "may"),
    (r"\bmust\b", "should"),
    (r"\bwill\b", "may"),
    (r"\ball\b", "certain"),
    (r"\bpromptly\b", "within a reasonable time"),
    (r"\bwritten\b", "electronic"),
]


def mutate_replace(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    idx = _text_block_indices(doc)
    rng.shuffle(idx)
    for at in idx:
        block = doc.blocks[at]
        before = block.text
        for pattern, sub in rng.sample(_REPLACEMENTS, len(_REPLACEMENTS)):
            if re.search(pattern, before, re.IGNORECASE):
                after = re.sub(pattern, sub, before, count=1, flags=re.IGNORECASE)
                block.text = after
                block.raw_text = after
                log.add(
                    MutationRecord(
                        kind="replace",
                        a_index=_text_position(doc, at),
                        b_index=_text_position(doc, at),
                        before_text=before,
                        after_text=after,
                        detail=f"{pattern} -> {sub}",
                    )
                )
                return True
    return False


def mutate_move(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    """Relocate a block far enough that it is unambiguously a move.

    The distance floor matters: C12 requires a *materially* different position,
    and a one-slot shift is an alignment wobble, not a move.
    """
    idx = _text_block_indices(doc)
    if len(idx) < 8:
        return False
    src = rng.choice(idx[: len(idx) // 2])
    dst = rng.choice(idx[len(idx) // 2 :])
    if abs(src - dst) < 5:
        return False
    a_pos = _text_position(doc, src)
    block = doc.blocks.pop(src)
    doc.blocks.insert(dst, block)
    _reindex(doc)
    log.add(
        MutationRecord(
            kind="move",
            a_index=a_pos,
            b_index=_text_position(doc, dst),
            before_text=block.text,
            after_text=block.text,
            detail=f"moved {src} -> {dst}",
        )
    )
    return True


def mutate_format_only(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    """Change style without touching a character of normalized text.

    This is the mutator that keeps C13's precision honest: any reported *content*
    change here is a false positive by construction.
    """
    idx = _text_block_indices(doc)
    if not idx:
        return False
    at = rng.choice(idx)
    block = doc.blocks[at]
    style = block.style
    choice = rng.choice(["bold", "italic", "size", "alignment"])
    if choice == "bold":
        style.bold = not style.bold
    elif choice == "italic":
        style.italic = not style.italic
    elif choice == "size":
        style.font_size_pt = (style.font_size_pt or 11.0) + rng.choice([-1.0, 1.0, 2.0])
    else:
        style.alignment = "justify" if style.alignment != "justify" else "left"
    log.add(
        MutationRecord(
            kind="format_only",
            a_index=_text_position(doc, at),
            b_index=_text_position(doc, at),
            before_text=block.text,
            after_text=block.text,
            detail=f"style: {choice}",
        )
    )
    return True


def mutate_numeric(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    idx = _text_block_indices(doc)
    rng.shuffle(idx)
    for at in idx:
        block = doc.blocks[at]
        before = block.text
        m = re.search(r"\b(\d{1,6})\b", before)
        if not m:
            continue
        old = int(m.group(1))
        new = max(1, int(old * rng.choice([0.5, 0.75, 1.5, 2.0])) or old + 5)
        if new == old:
            new = old + 7
        after = before[: m.start(1)] + str(new) + before[m.end(1) :]
        block.text = after
        block.raw_text = after
        log.add(
            MutationRecord(
                kind="replace",
                a_index=_text_position(doc, at),
                b_index=_text_position(doc, at),
                before_text=before,
                after_text=after,
                detail=f"numeric {old} -> {new}",
            )
        )
        return True
    return False


def mutate_negation(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    """Insert or remove a negation. The highest-severity semantic mutation, and
    the one C19 must catch with recall 1.00."""
    idx = _text_block_indices(doc)
    rng.shuffle(idx)
    for at in idx:
        block = doc.blocks[at]
        before = block.text
        if re.search(r"\b(shall|must|will|may)\s+not\b", before, re.IGNORECASE):
            after = re.sub(
                r"\b(shall|must|will|may)\s+not\b", r"\1", before, count=1,
                flags=re.IGNORECASE,
            )
        elif re.search(r"\b(shall|must|will|may)\b", before, re.IGNORECASE):
            after = re.sub(
                r"\b(shall|must|will|may)\b", r"\1 not", before, count=1,
                flags=re.IGNORECASE,
            )
        else:
            continue
        block.text = after
        block.raw_text = after
        log.add(
            MutationRecord(
                kind="replace",
                a_index=_text_position(doc, at),
                b_index=_text_position(doc, at),
                before_text=before,
                after_text=after,
                detail="negation flip",
            )
        )
        return True
    return False


def mutate_reflow(doc: NDM, log: MutationLog, rng: random.Random, _a: NDM) -> bool:
    """Re-wrap every paragraph at a different width, introducing line breaks and
    hyphenation in different places.

    **Emits no mutation records** — reflow changes no content, so the correct
    number of reported changes is zero. This is the mutator that makes
    hyphenation repair and whitespace normalisation measurable; without it a
    synthetic corpus silently rewards an implementation that has neither.
    """
    width = rng.choice([56, 64, 72, 88])
    touched = 0
    for block in doc.blocks:
        if block.type in _NON_TEXT_TYPES:
            continue
        if len(block.text) < 60:
            continue
        wrapped = "\n".join(textwrap.wrap(block.text, width=width))
        wrapped = _hyphenate_line_ends(wrapped, rng)
        block.text = wrapped
        block.raw_text = wrapped
        touched += 1
    return touched > 0


def _hyphenate_line_ends(text: str, rng: random.Random) -> str:
    """Break a word across a line end with a hyphen, as real typesetters do.

    A five-page regulation contains 130-170 line-broken words, and every one
    becomes a phantom word-level change once the revision reflows
    (`design_document.md` §4.1.6). Synthetic documents that never hyphenate hide
    that entire failure class.
    """
    lines = text.split("\n")
    out: list[str] = []
    for i, line in enumerate(lines):
        if i == len(lines) - 1 or rng.random() > 0.35:
            out.append(line)
            continue
        words = line.split(" ")
        if len(words) < 2:
            out.append(line)
            continue

        word = words[-1]
        # Only break a *word*: purely alphabetic, long enough to split, and
        # split between two letters. Typesetters do not hyphenate "1122.9890"
        # into "1122-" / ".9890", nor "and/or" into "and-" / "/or". Generating
        # such breaks would fabricate false positives that no real document
        # produces and would make the null-pair gate measure the mutator rather
        # than the engine.
        if not word.isalpha() or len(word) < 6:
            out.append(line)
            continue

        cut = len(word) // 2
        head, tail = word[:cut], word[cut:]
        if not (head.isalpha() and tail.isalpha() and tail[0].islower()):
            out.append(line)
            continue

        words[-1] = head + "-"
        nxt = lines[i + 1]
        lines[i + 1] = tail + (" " + nxt if nxt else "")
        out.append(" ".join(words))
    return "\n".join(out)


#: Vendor spellings of the *same* typeface. Each pair must canonicalize to one
#: family — these are alternative names for one design, not different designs.
#: A Times -> Helvetica swap is a genuine format change and does NOT belong here;
#: putting it here would make the null pair unsatisfiable and the benchmark a
#: liar.
_FONT_ALIASES = [
    ("TimesNewRoman", "NimbusRoman"),
    ("TimesNewRoman", "LiberationSerif"),
    ("Arial", "Helvetica"),
    ("Arial", "LiberationSans"),
    ("CourierNew", "NimbusMono"),
]


def mutate_producer_change(
    doc: NDM, log: MutationLog, rng: random.Random, _a: NDM
) -> bool:
    """Churn font *identifiers* without changing the typeface or one character
    of content.

    Reproduces the documented cross-producer failure: a new subset prefix
    (`ABCDEF+`), a new PDF object number (`Type3 (1767 0 R)` ->
    `Type3 (1847 0 R)`), and a vendor's alternative spelling of the same design.

    The correct number of reported changes is **zero**. `design_document.md`
    §4.2.6 records 645 phantom formatting changes on a content-identical statute
    pair from exactly this cause, and a canonicalizer that keys on raw font names
    fails here loudly — which is the point.

    Blocks with no font recorded are left alone: inventing one where the parser
    found none would manufacture a difference rather than churn an identifier.
    """
    old_alias, new_alias = rng.choice(_FONT_ALIASES)
    prefix = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(6))
    obj = rng.randint(1000, 9000)

    touched = 0
    for block in doc.blocks:
        raw = block.style.font_family_raw
        if not raw:
            continue
        base = raw
        # Strip any existing subset prefix / object id before re-decorating.
        base = re.sub(r"^[A-Z]{6}\+", "", base)
        base = re.sub(r"\s*\(\d+\s+\d+\s+R\)\s*$", "", base).strip()
        if old_alias.lower() in base.lower():
            base = re.sub(re.escape(old_alias), new_alias, base, flags=re.IGNORECASE)
        block.style.font_family_raw = f"{prefix}+{base} ({obj} 0 R)"
        # Cleared so the run exercises canonicalization rather than a stale value.
        block.style.font_family_canonical = None
        touched += 1

    doc.metadata.extra["producer"] = f"synthetic-producer-{obj}"
    return touched > 0


MUTATORS: dict[str, Mutator] = {
    "insert": mutate_insert,
    "delete": mutate_delete,
    "replace": mutate_replace,
    "move": mutate_move,
    "format_only": mutate_format_only,
    "numeric": mutate_numeric,
    "negation": mutate_negation,
    "reflow": mutate_reflow,
    "producer_change": mutate_producer_change,
}

#: Mutators that must produce **zero** reported changes. They are the precision
#: half of the corpus and cost nothing to label.
NULL_MUTATORS = frozenset({"reflow", "producer_change"})


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


def generate_pair(
    seed_doc: NDM,
    *,
    name: str,
    seed: int,
    kinds: Iterable[str] | None = None,
    n_mutations: int = 3,
) -> MutatedPair:
    """Apply `n_mutations` composable mutations to a copy of `seed_doc`."""
    rng = random.Random(seed)
    doc_a = copy.deepcopy(seed_doc)
    doc_b = copy.deepcopy(seed_doc)
    doc_b.doc_id = f"{seed_doc.doc_id}:mut{seed}"
    log = MutationLog(seed_name=name, seed=seed)

    pool = list(kinds) if kinds else [k for k in MUTATORS if k not in NULL_MUTATORS]
    attempts = 0
    applied = 0
    while applied < n_mutations and attempts < n_mutations * 6:
        attempts += 1
        kind = rng.choice(pool)
        if MUTATORS[kind](doc_b, log, rng, doc_a):
            applied += 1

    _reindex(doc_a)
    _reindex(doc_b)
    return MutatedPair(name=f"{name}#{seed}", doc_a=doc_a, doc_b=doc_b, log=log)


def generate_suite(
    seeds: list[tuple[str, NDM]],
    *,
    n_pairs: int,
    start_seed: int = 0,
    max_mutations: int = 4,
) -> list[MutatedPair]:
    """A mixed suite: content mutations, plus null pairs that must report zero.

    Roughly one pair in five is a null pair. That ratio is deliberate — precision
    on unchanged content is the property real users notice first, and a suite
    made only of edits cannot measure it at all.
    """
    if not seeds:
        return []
    out: list[MutatedPair] = []
    rng = random.Random(start_seed)
    for i in range(n_pairs):
        # Seed rotation is deliberately co-prime-ish with the null-pair stride.
        # Using `i % len(seeds)` alongside a `i % 5` null selector puts them in
        # lockstep whenever there are five seeds, so every null pair comes from
        # one document and the precision gate is measured on a fifth of the
        # corpus while appearing to cover all of it. Observed exactly that.
        name, doc = seeds[(i * 3 + i // len(seeds)) % len(seeds)]
        seed = start_seed + i
        if i % 5 == 4:
            kind = rng.choice(sorted(NULL_MUTATORS))
            out.append(
                generate_pair(doc, name=f"{name}-null-{kind}", seed=seed,
                              kinds=[kind], n_mutations=1)
            )
        else:
            out.append(
                generate_pair(
                    doc, name=name, seed=seed,
                    n_mutations=rng.randint(1, max_mutations),
                )
            )
    return out


def write_log(pair: MutatedPair, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            {
                "name": pair.name,
                "seed": pair.log.seed,
                "seed_name": pair.log.seed_name,
                "expected_by_kind": pair.log.expected_by_kind(),
                "records": [r.as_dict() for r in pair.log.records],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
