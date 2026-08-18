"""Comparison engine (C10-C16)."""

from .align import Alignment, align_blocks, token_set_similarity
from .engine import classify_format_change, detect_moves, diff_documents

__all__ = [
    "Alignment",
    "align_blocks",
    "token_set_similarity",
    "diff_documents",
    "detect_moves",
    "classify_format_change",
]
