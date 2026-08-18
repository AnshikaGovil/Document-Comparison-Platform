"""C19 — deterministic semantic signals (`design_document.md` §4.4.4).

Embedding models have a documented weakness precisely where legal text needs
strength: **negation and numeric magnitude**. `"Supplier shall indemnify"` and
`"Supplier shall not indemnify"` can sit at cosine ~0.95. Relying on cosine alone
there would be a serious defect.

So these four signals are **deterministic overrides of the model, not hints to
it**. They are cheap, testable, and cover exactly the failure modes embeddings
are worst at:

1. Negation-cue polarity flips
2. Numeric / currency / percentage / duration deltas
3. Modal obligation-strength movement
4. Named-entity changes

spaCy is `plan.md` §4.8's pick for (4). It is an optional dependency here: when
the model is absent, entity diffing falls back to a capitalised-span heuristic
and says so, rather than making the whole signal set unavailable. Signals 1-3
have no model dependency at all and always run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

from . import config

# --------------------------------------------------------------------------
# 1. Negation
# --------------------------------------------------------------------------

#: §4.4.4. `unless` and `except` are included deliberately: in contract prose
#: they introduce carve-outs that invert an obligation just as surely as `not`.
NEGATION_CUES = frozenset(
    {
        "not", "no", "never", "neither", "nor", "none", "nothing",
        "unless", "except", "without", "cannot", "shall not", "may not",
        "must not", "will not", "fail to", "fails to", "failure to",
        "exclude", "excludes", "excluded", "excluding", "exclusive of",
        "in no event", "disclaims", "disclaim", "refrain from",
    }
)

_MULTIWORD_CUES = tuple(c for c in NEGATION_CUES if " " in c)
_SINGLE_CUES = frozenset(c for c in NEGATION_CUES if " " not in c)

_CONTRACTED = {
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "don't": "do not", "doesn't": "does not",
    "didn't": "did not", "won't": "will not", "wouldn't": "would not",
    "shan't": "shall not", "shouldn't": "should not", "can't": "cannot",
    "couldn't": "could not", "mustn't": "must not",
}


def _expand_contractions(text: str) -> str:
    out = text
    for k, v in _CONTRACTED.items():
        out = re.sub(rf"\b{re.escape(k)}\b", v, out, flags=re.IGNORECASE)
    return out


def negation_cues(text: str) -> list[str]:
    """Every negation cue present, multi-word cues counted first."""
    lowered = _expand_contractions(text).lower()
    found: list[str] = []
    for cue in _MULTIWORD_CUES:
        n = len(re.findall(rf"\b{re.escape(cue)}\b", lowered))
        found.extend([cue] * n)
        lowered = re.sub(rf"\b{re.escape(cue)}\b", " ", lowered)
    for word in re.findall(r"[a-z']+", lowered):
        if word in _SINGLE_CUES:
            found.append(word)
    return found


def negation_changed(before: str, after: str) -> bool:
    """True when negation *polarity* differs — not merely when cue counts do.

    Parity rather than count: rewording "shall not fail to deliver" into
    "shall deliver" removes two cues but preserves meaning, and flagging that as
    a polarity flip would be a false positive on exactly the sort of editorial
    cleanup lawyers do constantly.
    """
    ca, cb = negation_cues(before), negation_cues(after)
    if len(ca) % 2 != len(cb) % 2:
        return True
    # Same parity but a materially different cue set still deserves a flag when
    # one side has none at all.
    return (len(ca) == 0) != (len(cb) == 0)


# --------------------------------------------------------------------------
# 2. Numbers, currency, percentages, durations
# --------------------------------------------------------------------------

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000, "million": 1_000_000,
}

_CURRENCY_SYMBOLS = {"$": "USD", "£": "GBP", "€": "EUR", "¥": "JPY", "₹": "INR"}

#: The `[)\]]?` between number and suffix is load-bearing. Legal drafting writes
#: durations as `thirty (30) days`, and without it the digit form parses as a
#: bare number while the spelled form parses as a duration — so the two never
#: collapse, and a 30->45 day change is reported as two unrelated edits.
_NUM_RE = re.compile(
    r"(?P<cur>[$£€¥₹]|\b(?:USD|GBP|EUR|JPY|INR)\b)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*[)\]]?\s*"
    r"(?P<suffix>%|percent|per\s?cent|business\s+days?|days?|months?|years?|"
    r"weeks?|hours?|million|billion|thousand)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumericValue:
    value: float
    unit: str  # "", "%", "days", "months", "USD", ...
    surface: str

    def key(self) -> tuple[str, float]:
        return (self.unit, self.value)


_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def extract_numeric_values(text: str) -> list[NumericValue]:
    """Parse numbers with their units. Words and digits normalise to the same
    value so `thirty (30) days` yields one duration, not two (§4.1.6)."""
    out: list[NumericValue] = []
    for m in _NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:  # pragma: no cover
            continue
        suffix = (m.group("suffix") or "").strip().lower()
        cur = m.group("cur")

        unit = ""
        if cur:
            unit = _CURRENCY_SYMBOLS.get(cur, cur.upper())
        if suffix in _SCALE:
            value *= _SCALE[suffix]
        elif suffix in {"%", "percent", "per cent", "percent"}:
            unit = "%"
        elif suffix:
            unit = re.sub(r"s$", "", suffix.replace("business ", "business_"))
        out.append(NumericValue(value=value, unit=unit, surface=m.group(0).strip()))

    # Spelled-out numbers, so `thirty days` is comparable to `30 days`.
    for m in re.finditer(
        r"\b(" + "|".join(_WORD_NUMBERS) + r")(?:[-\s]+(" + "|".join(_WORD_NUMBERS) + r"))?"
        r"\s*(days?|months?|years?|weeks?)?\b",
        text,
        re.IGNORECASE,
    ):
        first = _WORD_NUMBERS[m.group(1).lower()]
        second = _WORD_NUMBERS[m.group(2).lower()] if m.group(2) else 0
        value = float(first + second if first >= 20 else first)
        suffix = (m.group(3) or "").lower()
        unit = re.sub(r"s$", "", suffix) if suffix else ""
        candidate = NumericValue(value=value, unit=unit, surface=m.group(0).strip())
        # Skip if a digit form of the same (value, unit) was already captured —
        # `thirty (30) days` must not produce two entries.
        if not any(v.key() == candidate.key() for v in out):
            out.append(candidate)
    return out


@dataclass
class NumericDelta:
    unit: str
    before: float | None
    after: float | None
    pct_change: float | None

    def as_dict(self) -> dict:
        return {
            "unit": self.unit,
            "before": self.before,
            "after": self.after,
            "pct_change": self.pct_change,
        }


def numeric_deltas(before: str, after: str) -> list[NumericDelta]:
    """Pair numbers by unit and report magnitude change.

    §4.5.4 L7 gates on this: "monetary amount changed by > 10%" is a hard `high`
    risk floor, so the percentage has to be computed, not merely detected.
    """
    va = extract_numeric_values(before)
    vb = extract_numeric_values(after)

    by_unit_a: dict[str, list[float]] = {}
    by_unit_b: dict[str, list[float]] = {}
    for v in va:
        by_unit_a.setdefault(v.unit, []).append(v.value)
    for v in vb:
        by_unit_b.setdefault(v.unit, []).append(v.value)

    deltas: list[NumericDelta] = []
    for unit in sorted(set(by_unit_a) | set(by_unit_b)):
        la = sorted(by_unit_a.get(unit, []))
        lb = sorted(by_unit_b.get(unit, []))
        if la == lb:
            continue
        for i in range(max(len(la), len(lb))):
            x = la[i] if i < len(la) else None
            y = lb[i] if i < len(lb) else None
            if x == y:
                continue
            pct = None
            if x not in (None, 0) and y is not None:
                pct = (y - x) / abs(x) * 100.0
            deltas.append(NumericDelta(unit=unit, before=x, after=y, pct_change=pct))
    return deltas


# --------------------------------------------------------------------------
# 3. Modal obligation lattice
# --------------------------------------------------------------------------

#: §4.4.4 — an obligation-strength lattice. Higher binds harder.
MODAL_STRENGTH: dict[str, int] = {
    "must": 5,
    "shall": 5,
    "is required to": 5,
    "will": 4,
    "agrees to": 4,
    "undertakes to": 4,
    "should": 3,
    "shall use best efforts": 3,
    "best efforts": 3,
    "shall use commercially reasonable efforts": 2,
    "commercially reasonable efforts": 2,
    "reasonable efforts": 2,
    "may": 1,
    "is entitled to": 1,
    "at its discretion": 1,
}

_MODAL_PATTERNS = sorted(MODAL_STRENGTH, key=len, reverse=True)


def modal_strength(text: str) -> int | None:
    """Strongest obligation modal present, or None.

    **Longest match wins, and consumed spans are masked.** "shall use
    commercially reasonable efforts" is a *weak* obligation (2) even though it
    literally contains "shall" (5). Taking a plain max over all matches would
    score it 5 and silently miss the single most common way a contract
    obligation gets watered down in negotiation.
    """
    lowered = text.lower()
    strengths: list[int] = []
    for phrase in _MODAL_PATTERNS:  # already sorted longest-first
        pattern = rf"\b{re.escape(phrase)}\b"
        if re.search(pattern, lowered):
            strengths.extend([MODAL_STRENGTH[phrase]] * len(re.findall(pattern, lowered)))
            # Mask so an inner modal is not counted a second time.
            lowered = re.sub(pattern, " \x00 ", lowered)
    return max(strengths) if strengths else None


def modal_shift(before: str, after: str) -> tuple[bool, str | None]:
    """(changed, direction) where direction is weakened|strengthened|lateral."""
    sa, sb = modal_strength(before), modal_strength(after)
    if sa is None and sb is None:
        return False, None
    if sa == sb:
        return False, None
    if sa is None or sb is None:
        return True, "lateral"
    if sb < sa:
        return True, "weakened"
    return True, "strengthened"


# --------------------------------------------------------------------------
# 4. Named entities
# --------------------------------------------------------------------------

_SPACY_MODEL = "en_core_web_sm"
_ENTITY_LABELS = {"ORG", "PERSON", "DATE", "MONEY", "GPE", "LAW", "PERCENT"}


@lru_cache(maxsize=1)
def _load_spacy():
    """Returns (nlp, available). Never raises — spaCy is optional here."""
    try:
        import spacy  # type: ignore

        return spacy.load(_SPACY_MODEL, disable=["lemmatizer"]), True
    except Exception:
        return None, False


def _heuristic_entities(text: str) -> set[tuple[str, str]]:
    """Fallback when spaCy's model is not installed.

    Capitalised multi-word spans plus money/date patterns. Materially weaker than
    NER — the caller records `entity_method` so a downstream reader is never
    misled about which one produced the signal.
    """
    ents: set[tuple[str, str]] = set()
    for m in re.finditer(r"\b(?:[A-Z][\w&.\-]+)(?:\s+(?:of|and|the)?\s*[A-Z][\w&.\-]+)*\b", text):
        span = m.group(0).strip()
        if len(span) > 2 and span.lower() not in {"the", "this", "that"}:
            ents.add(("PROPN", span))
    for m in re.finditer(r"[$£€¥₹]\s?\d[\d,]*(?:\.\d+)?", text):
        ents.add(("MONEY", m.group(0).strip()))
    return ents


def extract_entities(text: str) -> tuple[set[tuple[str, str]], str]:
    nlp, ok = _load_spacy()
    if ok and nlp is not None:
        doc = nlp(text)
        return (
            {(e.label_, e.text.strip()) for e in doc.ents if e.label_ in _ENTITY_LABELS},
            "spacy",
        )
    return _heuristic_entities(text), "heuristic"


def entity_deltas(before: str, after: str) -> tuple[list[dict[str, str]], str]:
    ea, method = extract_entities(before)
    eb, _ = extract_entities(after)
    deltas: list[dict[str, str]] = []
    for label, text in sorted(ea - eb):
        deltas.append({"change": "removed", "label": label, "text": text})
    for label, text in sorted(eb - ea):
        deltas.append({"change": "added", "label": label, "text": text})
    return deltas, method


# --------------------------------------------------------------------------
# Aggregate
# --------------------------------------------------------------------------


@dataclass
class SignalSet:
    negation_changed: bool = False
    numeric_changed: bool = False
    numeric_deltas: list[dict] = field(default_factory=list)
    max_abs_pct_change: float | None = None
    monetary_changed: bool = False
    obligation_modal_changed: bool = False
    obligation_direction: str | None = None
    entity_changed: bool = False
    entity_deltas: list[dict[str, str]] = field(default_factory=list)
    entity_method: str = "heuristic"

    def semantic_cap(self) -> float | None:
        """Deterministic ceiling on `semantic_similarity` for this pair.

        §4.4.4: "If negation polarity flips, force `semantic_similarity` to a
        capped low value." The encoder does not get a vote.
        """
        caps: list[float] = []
        if self.negation_changed:
            caps.append(config.NEGATION_FLIP_SEMANTIC_CAP)
        if self.numeric_changed:
            caps.append(config.NUMERIC_CHANGE_SEMANTIC_CAP)
        return min(caps) if caps else None


_CURRENCY_UNITS = set(_CURRENCY_SYMBOLS.values())


def compute_signals(before: str, after: str) -> SignalSet:
    """All four §4.4.4 signals for one deterministically matched span pair."""
    sig = SignalSet()

    sig.negation_changed = negation_changed(before, after)

    deltas = numeric_deltas(before, after)
    sig.numeric_changed = bool(deltas)
    sig.numeric_deltas = [d.as_dict() for d in deltas]
    pcts = [abs(d.pct_change) for d in deltas if d.pct_change is not None]
    sig.max_abs_pct_change = max(pcts) if pcts else None
    sig.monetary_changed = any(d.unit in _CURRENCY_UNITS for d in deltas)

    changed, direction = modal_shift(before, after)
    sig.obligation_modal_changed = changed
    sig.obligation_direction = direction

    ents, method = entity_deltas(before, after)
    sig.entity_changed = bool(ents)
    sig.entity_deltas = ents
    sig.entity_method = method

    return sig
