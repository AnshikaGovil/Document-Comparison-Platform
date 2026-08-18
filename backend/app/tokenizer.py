"""C9 - Tokenisation and sentence segmentation.

One tokeniser across every text path, or diff granularity becomes
inconsistent between formats (design_document.md section 4.1.7).
"""

from __future__ import annotations

from dataclasses import dataclass

import regex as re

# Domain overrides: things that must stay a single token even though UAX #29
# would split them. Order matters - longest/most specific first.
_DOMAIN_PATTERNS = [
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",       # email
    r"https?://[^\s]+",                                        # URL
    r"§+\s?\d+(?:\.\d+)*(?:\([a-z0-9]+\))*",                  # section symbol
    r"(?:Section|Article|Clause|Exhibit|Schedule)\s+"
    r"\d+(?:\.\d+)*(?:\([a-z0-9]+\))*",                       # Section 3.2(a)
    r"(?:USD|EUR|GBP|\$|€|£)\s?\d[\d,]*(?:\.\d+)?",           # money
    r"\d[\d,]*(?:\.\d+)?\s?(?:%|percent)",                    # percentage
    r"\d[\d,]*(?:\.\d+)?\s+(?:days?|months?|years?|weeks?|hours?)",  # duration
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",                         # date
]

_WORD = r"[\p{L}\p{N}]+(?:[''\-][\p{L}\p{N}]+)*"
_PUNCT = r"[^\s\p{L}\p{N}]"

_TOKEN_RE = re.compile(
    "|".join(f"(?:{p})" for p in _DOMAIN_PATTERNS)
    + f"|(?:{_WORD})|(?:{_PUNCT})",
    re.UNICODE,
)


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int

    @property
    def is_word(self) -> bool:
        return bool(re.match(r"^[\p{L}\p{N}]", self.text))


def tokenize(text: str) -> list[Token]:
    """Word-level tokens with character offsets into `text`."""
    return [Token(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def token_strings(text: str) -> list[str]:
    return [t.text for t in tokenize(text)]


def normalized_token_strings(text: str) -> list[str]:
    """Case-folded tokens - the comparison key for alignment similarity.

    Surface form is preserved separately for display; only the *matching*
    key is folded.
    """
    return [t.text.casefold() for t in tokenize(text)]


# --- Sentence segmentation ------------------------------------------------
# pysbd handles legal abbreviations (v., Inc., No., et al.) far better than a
# naive split on [.!?]. Import is lazy: pysbd builds sizeable regexes at
# construction and most P1 paths never need sentences.
_SEGMENTER = None


def _get_segmenter():
    global _SEGMENTER
    if _SEGMENTER is None:
        import pysbd

        _SEGMENTER = pysbd.Segmenter(language="en", clean=False)
    return _SEGMENTER


def sentences(text: str) -> list[str]:
    if not text.strip():
        return []
    try:
        return [s for s in _get_segmenter().segment(text) if s.strip()]
    except Exception:
        # Never let segmentation failure take down a comparison.
        return [text]
