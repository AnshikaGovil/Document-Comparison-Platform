"""C8 - Normalisation.

Runs after parsing, before diffing. Every rule here exists because NOT
having it generates false positives at scale (design_document.md 4.1.6).

Every normalisation is recorded and reversible: NDM.Block keeps `raw_text`
so the UI shows the user's document while the engine diffs the normalised one.
"""

from __future__ import annotations

import unicodedata

import regex as re

from . import config
from .ndm import NDM, Block

# --- Font canonicalisation ------------------------------------------------
# Raw font names are unstable identifiers across producers. Subset prefixes
# (ABCDEF+), PDF object ids, and vendor spellings all vary for what is
# visually the same typeface. Canonicalising kills the single largest source
# of phantom formatting changes.

_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
_PDF_OBJ_ID = re.compile(r"\s*\(\d+\s+\d+\s+R\)\s*$")  # e.g. "Type3 (1767 0 R)"
_STYLE_SUFFIX = re.compile(
    r"[-,_ ]?(bold|italic|oblique|regular|roman|medium|light|book|"
    r"semibold|demibold|black|heavy|condensed|narrow|mt|ms|psmt|ps)+$",
    re.IGNORECASE,
)

_FAMILY_MAP = {
    # serif
    "times": "serif-times", "timesnewroman": "serif-times",
    "timesroman": "serif-times", "nimbusroman": "serif-times",
    "nimbusromno9l": "serif-times", "nimbusserif": "serif-times",
    "timesnew": "serif-times", "freeserif": "serif-times",
    "liberationserif": "serif-times", "tinos": "serif-times",
    "georgia": "serif-georgia", "garamond": "serif-garamond",
    "book": "serif-bookman", "bookman": "serif-bookman",
    "palatino": "serif-palatino", "century": "serif-century",
    "centuryschoolbook": "serif-century", "cambria": "serif-cambria",
    "computermodern": "serif-cm", "cmr": "serif-cm", "cmss": "sans-cm",
    "cmmi": "math-cm", "cmex": "math-cm", "cmsy": "math-cm",
    "cmbsy": "math-cm", "msam": "math-cm", "msbm": "math-cm",
    "dejavuserif": "serif-dejavu", "cheltenham": "serif-cheltenham",
    "devinne": "serif-devinne", "bodoni": "serif-bodoni",
    # sans
    "helvetica": "sans-helvetica", "arial": "sans-helvetica",
    "arialmt": "sans-helvetica", "nimbussans": "sans-helvetica",
    "liberationsans": "sans-helvetica", "arimo": "sans-helvetica",
    "helveticaneue": "sans-helvetica", "calibri": "sans-calibri",
    "verdana": "sans-verdana", "tahoma": "sans-tahoma",
    "segoeui": "sans-segoe", "dejavusans": "sans-dejavu",
    "roboto": "sans-roboto", "opensans": "sans-open",
    # mono
    "courier": "mono-courier", "couriernew": "mono-courier",
    "nimbusmono": "mono-courier", "liberationmono": "mono-courier",
    "consolas": "mono-consolas", "dejavusansmono": "mono-dejavu",
    "menlo": "mono-menlo", "monaco": "mono-monaco",
}


def canonicalize_font(raw: str | None) -> str | None:
    """Map a raw font name to a canonical family class.

    'ABCDEF+TimesNewRoman-BoldMT'  -> 'serif-times'
    'Type3 (1767 0 R)'             -> 'type3'   (object id discarded)
    """
    if not raw:
        return None
    name = _PDF_OBJ_ID.sub("", raw.strip())
    name = _SUBSET_PREFIX.sub("", name)
    name = name.split(",")[0]
    key = re.sub(r"[^A-Za-z0-9]", "", name).lower()

    # Look the family up BEFORE stripping style suffixes, and again after.
    #
    # Order matters because several style words are also parts of family names.
    # `roman` is the clearest: stripping it from `nimbusromanpsmt` leaves
    # `nimbus`, which matches nothing, so `NimbusRoman` and `TimesNewRoman` —
    # two vendor names for one typeface — canonicalize differently and every
    # block in a cross-producer pair reports a phantom font change. Measured on
    # T1: 284 false positives from this single ordering bug.
    hit = _lookup_family(key)
    if hit:
        return hit

    stripped = _STYLE_SUFFIX.sub("", key)
    hit = _lookup_family(stripped)
    if hit:
        return hit
    return stripped or key or None


def _lookup_family(key: str) -> str | None:
    """Exact match, then **longest** prefix match.

    Longest-prefix rather than first-match: `nimbusmono` and `nimbusroman` share
    a prefix, and dict iteration order deciding which one wins is not a property
    anyone should depend on.
    """
    if not key:
        return None
    if key in _FAMILY_MAP:
        return _FAMILY_MAP[key]
    best: tuple[int, str] | None = None
    for prefix, canon in _FAMILY_MAP.items():
        if key.startswith(prefix) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), canon)
    return best[1] if best else None


# --- Unicode --------------------------------------------------------------

_LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
}
_QUOTES = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "′": "'", "″": '"',
}
_DASHES = {"‐": "-", "‑": "-", "‒": "-", "–": "-",
           "—": "-", "―": "-", "−": "-"}
_SPACES = {" ": " ", " ": " ", " ": " ", " ": " ",
           " ": " ", " ": " ", " ": " ", "　": " "}
_INVISIBLE = {"­": "", "​": "", "‌": "", "‍": "",
              "﻿": ""}

#: C0/C1 control characters, which are never document content. Real PDFs emit
#: them where a soft hyphen or a private-use glyph failed to map — `\x02` shows
#: up mid-word in `real_world_corpus/statutes/` and `regulations/`, and left in
#: place it makes a reflowed but content-identical pair report a change.
#: Tab, newline and carriage return are excluded; whitespace handling owns those.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def normalize_unicode(text: str, fold_typography: bool = True) -> str:
    """NFKC plus a targeted typographic map.

    fold_typography=False keeps smart quotes/dashes distinct, for use cases
    where a straight-to-curly change is itself worth reporting.
    """
    out = _CONTROL_CHARS.sub("", unicodedata.normalize("NFKC", text))
    table = dict(_LIGATURES)
    table.update(_INVISIBLE)
    table.update(_SPACES)
    if fold_typography:
        table.update(_QUOTES)
        table.update(_DASHES)
    return "".join(table.get(ch, ch) for ch in out)


def normalize_whitespace(text: str, preserve_indent: bool = False) -> str:
    if preserve_indent:
        lines = [re.sub(r"[ \t]+$", "", ln) for ln in text.split("\n")]
        return "\n".join(lines)
    return re.sub(r"\s+", " ", text).strip()


# --- Hyphenation repair ---------------------------------------------------
# Real documents hyphenate at line breaks; generated ones do not. A five-page
# regulation can carry 130-170 line-broken words, and every one becomes a
# phantom word-level change the moment the revision reflows.

#: What a line-breaking hyphen can arrive as. `\x02` is not a typo: pdfTeX-built
#: PDFs — every file in `real_world_corpus/research_papers/` — encode the
#: discretionary hyphen through a font slot that maps to no Unicode character,
#: and PDFium surfaces it as U+0002. Repair runs *before* control characters are
#: stripped precisely so this case is still recoverable; strip first and
#: `representa\x02\ntion` degrades to `representa tion`, which is a phantom
#: two-word change on every hyphenated line break in the document.
_HYPHEN_BREAK = re.compile(r"(\p{Ll})[-­‐‑\x02]\s*\n\s*(\p{Ll})")


def repair_hyphenation(text: str) -> tuple[str, int]:
    """Join words broken across a line break. Returns (text, join_count).

    Conservative by construction: only fires when a lowercase letter precedes
    the hyphen AND a lowercase letter follows the break. That keeps genuine
    compounds ('cost-effective') and proper nouns intact.
    """
    joined = 0

    def _join(m: re.Match) -> str:
        nonlocal joined
        joined += 1
        return m.group(1) + m.group(2)

    return _HYPHEN_BREAK.sub(_join, text), joined


#: An intra-word hyphen between two lowercase letters, e.g. `time-stamped`.
_INTRAWORD_HYPHEN = re.compile(r"(?<=[a-z])-(?=[a-z])")


def fold_intraword_hyphens(text: str) -> str:
    """Drop hyphens inside words for the **comparison key only**.

    This exists because soft and hard hyphens are not distinguishable from text
    alone. When a revision reflows, a line can wrap at a *pre-existing* hyphen:
    `time-stamped` becomes `time-\\nstamped`. Hyphenation repair then joins it to
    `timestamped`, while the unreflowed side still reads `time-stamped` — and a
    content-identical pair reports a false change. Measured on the T1
    `reflow` null pairs before this rule existed.

    Folding both sides makes the two forms compare equal. The cost is that
    `re-sign` and `resign` also compare equal, which is a genuine (if rare)
    meaning difference. That trade is deliberate: line-broken compounds are
    common in real documents and the alternative is a phantom change on every
    one of them. The surface form is preserved in `raw_text` for display, so the
    user always sees their own hyphenation.

    Disable with `DOCDIFF_FOLD_HYPHENS=0` when the corpus makes the opposite
    trade preferable.
    """
    return _INTRAWORD_HYPHEN.sub("", text)


# --- Numbers --------------------------------------------------------------
# Parse to a canonical form for the *comparison key* while preserving the
# surface form for display, so 'thirty (30)' and '30' can be classified as a
# surface-only numeric reformat rather than a content change.

_SPELLED = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000, "million": 1_000_000,
}
_SPELLED_PAREN = re.compile(
    r"\b(" + "|".join(_SPELLED) + r")(?:[- ](" + "|".join(_SPELLED) + r"))?"
    r"\s*\((\d[\d,]*)\)",
    re.IGNORECASE,
)


def canonicalize_numbers(text: str) -> str:
    """'thirty (30) days' -> '30 days'. Comparison key only."""
    return _SPELLED_PAREN.sub(lambda m: m.group(3).replace(",", ""), text)


_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_numbers(text: str) -> list[float]:
    out = []
    for m in _NUMBER_RE.finditer(text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


# --- Block / document level ----------------------------------------------


def normalize_block_text(
    text: str,
    *,
    preserve_indent: bool = False,
    fold_typography: bool = True,
    fold_numbers: bool = True,
) -> tuple[str, int]:
    """Full normalisation chain for one block. Returns (text, hyphen_joins)."""
    out, joins = repair_hyphenation(text)
    out = normalize_unicode(out, fold_typography=fold_typography)
    out = normalize_whitespace(out, preserve_indent=preserve_indent)
    if fold_numbers:
        out = canonicalize_numbers(out)
    # After repair, so that a line-break hyphen and a lexical one converge on
    # the same key regardless of which side happened to wrap. Never applied to
    # code, where `foo-bar` is two tokens and an operator.
    if not preserve_indent and config.FOLD_HYPHENS:
        out = fold_intraword_hyphens(out)
    return out, joins


def normalize_ndm(doc: NDM, *, fold_typography: bool = True) -> NDM:
    """Normalise every block in place, preserving raw text and canonical fonts.

    Idempotent: safe to call twice.
    """
    total_joins = 0
    for block in doc.blocks:
        if block.raw_text is None:
            block.raw_text = block.text
        preserve = block.type.value == "code_block"
        normalized, joins = normalize_block_text(
            block.raw_text,
            preserve_indent=preserve,
            fold_typography=fold_typography,
            fold_numbers=not preserve,
        )
        block.text = normalized
        total_joins += joins
        if block.style.font_family_canonical is None:
            block.style.font_family_canonical = canonicalize_font(
                block.style.font_family_raw
            )
    if total_joins:
        doc.warnings.append(f"hyphenation: joined {total_joins} line-broken words")
    return doc


def detect_list_renumbering(blocks_a: list[Block], blocks_b: list[Block]) -> bool:
    """True when list markers shifted uniformly - i.e. an item was inserted
    earlier in the list and everything after it renumbered. Prevents an
    18-change report for a single insertion."""
    ma = [b.style.list_marker for b in blocks_a if b.style.list_marker]
    mb = [b.style.list_marker for b in blocks_b if b.style.list_marker]
    if len(ma) < 3 or len(mb) < 3 or len(ma) == len(mb):
        return False

    def nums(ms):
        out = []
        for m in ms:
            d = re.search(r"\d+", m or "")
            if d:
                out.append(int(d.group()))
        return out

    na, nb = nums(ma), nums(mb)
    if len(na) < 3 or len(nb) < 3:
        return False
    return nb[: len(na)] != na and sorted(nb) == list(
        range(min(nb), min(nb) + len(nb))
    )
