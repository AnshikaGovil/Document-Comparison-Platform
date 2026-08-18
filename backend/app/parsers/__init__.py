"""Parsing layer. Every parser emits an NDM (C1); the diff engine never
learns what a .docx is."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..detect import detect_format
from ..ndm import NDM, SourceFormat


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(path: str | Path, *, normalize: bool = True) -> NDM:
    """Detect format, dispatch to the right parser, normalise."""
    from ..normalize import normalize_ndm

    path = Path(path)
    fmt, lang = detect_format(path)

    if fmt in (SourceFormat.TXT, SourceFormat.MD, SourceFormat.CODE):
        from .text import parse_text

        doc = parse_text(path, fmt, language=lang)
    elif fmt == SourceFormat.DOCX:
        from .docx import parse_docx

        doc = parse_docx(path)
    elif fmt == SourceFormat.PDF:
        from .pdf import parse_pdf

        doc = parse_pdf(path)
    else:  # pragma: no cover - detect_format raises before this
        raise NotImplementedError(fmt)

    return normalize_ndm(doc) if normalize else doc


__all__ = ["parse", "file_sha256"]
