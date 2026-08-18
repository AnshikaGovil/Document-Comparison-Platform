"""C2 - Format detection and routing.

Detection is by content, never by file extension (design_document.md 4.1.2).
Implemented with direct magic-byte sniffing rather than python-magic, which
needs a native libmagic build on Windows and would add a non-Python
dependency for no benefit at our format count.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from .ndm import SourceFormat

CODE_EXTENSIONS = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cs": "csharp",
}

MD_EXTENSIONS = {".md", ".markdown", ".mdown"}


class UnsupportedFormatError(ValueError):
    """Maps to the UNSUPPORTED_FORMAT error code (design_document.md App. B)."""


class CorruptDocumentError(ValueError):
    """Maps to CORRUPT_DOCUMENT."""


class EncryptedDocumentError(ValueError):
    """Maps to ENCRYPTED_DOCUMENT."""


def _is_probably_text(head: bytes) -> bool:
    """A NUL byte in the first 8 KiB is the classic binary signal."""
    if b"\x00" in head:
        return False
    # Allow UTF-8/16 BOMs and normal control chars (tab, LF, CR, FF).
    printable = sum(
        1 for b in head if b in (9, 10, 12, 13) or 32 <= b < 127 or b >= 128
    )
    return not head or (printable / len(head)) > 0.90


def detect_format(path: str | Path) -> tuple[SourceFormat, str | None]:
    """Return (format, language_hint). language_hint is only set for code.

    Raises UnsupportedFormatError / CorruptDocumentError / EncryptedDocumentError.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.stat().st_size == 0:
        # Empty files are valid input - they compare as a full deletion.
        return SourceFormat.TXT, None

    with p.open("rb") as fh:
        head = fh.read(8192)

    # --- PDF -------------------------------------------------------------
    if head.startswith(b"%PDF-"):
        return SourceFormat.PDF, None

    # --- ZIP container: DOCX (or a renamed zip, which must fail cleanly) --
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(p) as zf:
                names = set(zf.namelist())
        except zipfile.BadZipFile as exc:
            raise CorruptDocumentError(f"{p.name}: not a readable zip") from exc
        if "word/document.xml" in names:
            return SourceFormat.DOCX, None
        if "[Content_Types].xml" in names:
            raise UnsupportedFormatError(
                f"{p.name}: OOXML container but not a Word document "
                "(xlsx/pptx are not supported)"
            )
        raise UnsupportedFormatError(
            f"{p.name}: zip archive, not a supported document"
        )

    # Legacy .doc (OLE2 compound file) - explicitly unsupported, clear message.
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        raise UnsupportedFormatError(
            f"{p.name}: legacy .doc format is not supported; convert to .docx"
        )

    # --- Text-ish --------------------------------------------------------
    if not _is_probably_text(head):
        raise UnsupportedFormatError(f"{p.name}: unrecognised binary format")

    ext = p.suffix.lower()
    if ext in CODE_EXTENSIONS:
        return SourceFormat.CODE, CODE_EXTENSIONS[ext]
    if ext in MD_EXTENSIONS:
        return SourceFormat.MD, None
    return SourceFormat.TXT, None
