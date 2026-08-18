"""C1 - Normalized Document Model.

The contract between the parsing layer and the comparison engine
(design_document.md section 4.1.1). Every parser emits an NDM; every
diff engine consumes one. Adding a format is parser work, not engine work.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    TABLE_CELL = "table_cell"
    IMAGE = "image"
    CODE_BLOCK = "code_block"
    FORMULA = "formula"
    PAGE_BREAK = "page_break"


class SourceFormat(str, Enum):
    DOCX = "docx"
    PDF = "pdf"
    TXT = "txt"
    MD = "md"
    CODE = "code"


class TextProvenance(str, Enum):
    """design_document.md section 4.1.4 - a scan's text layer is somebody
    else's OCR, and downstream consumers must be told so."""

    NATIVE = "native"
    OCR_EMBEDDED = "ocr_embedded"


class PageClass(str, Enum):
    """Scan-gate per-page classification (C3)."""

    NATIVE = "native"
    HYBRID = "hybrid"
    SCANNED = "scanned"
    SPARSE = "sparse"


class Style(BaseModel):
    """Canonicalised style. font_family_canonical is deliberately NOT the raw
    font name - raw names are unstable identifiers across PDF producers and
    generate phantom formatting changes (design_document.md section 4.2.6)."""

    font_family_canonical: str | None = None
    font_family_raw: str | None = None
    font_size_pt: float | None = None
    bold: bool = False
    italic: bool = False
    underline: bool = False
    alignment: str | None = None
    color_rgb: str | None = None
    list_marker: str | None = None

    def style_key(self) -> tuple:
        """Tuple used by the format-only classifier (C13) and the F component
        of the similarity score (C22). Uses canonical font, never raw."""
        return (
            self.font_family_canonical,
            round(self.font_size_pt, 1) if self.font_size_pt else None,
            self.bold,
            self.italic,
            self.underline,
            self.alignment,
            self.color_rgb,
        )


class Geometry(BaseModel):
    page: int
    bbox: tuple[float, float, float, float] | None = None
    column: int = 0


class Provenance(BaseModel):
    extractor: str
    source: TextProvenance = TextProvenance.NATIVE
    confidence: float = 1.0


class Block(BaseModel):
    block_id: str
    type: BlockType
    order: int  # reading order after normalisation, NOT extraction order
    text: str = ""
    level: int | None = None
    style: Style = Field(default_factory=Style)
    geometry: Geometry | None = None
    provenance: Provenance | None = None
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    # Set by the normaliser; the raw pre-normalisation text is kept so the UI
    # can display what the user actually wrote (design_document.md 4.1.6).
    raw_text: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)

    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


class Asset(BaseModel):
    asset_id: str
    sha256: str
    type: Literal["image"] = "image"
    bbox: tuple[float, float, float, float] | None = None
    page: int | None = None
    width: int | None = None
    height: int | None = None


class DocumentMetadata(BaseModel):
    """C21. Universal fields plus a format-specific bag. Explicit field list
    is in design_document.md section 4.6.1."""

    filename: str | None = None
    file_size_bytes: int | None = None
    sha256: str | None = None
    mime_type: str | None = None
    page_count: int | None = None
    word_count: int | None = None
    character_count: int | None = None
    paragraph_count: int | None = None
    table_count: int | None = None
    image_count: int | None = None
    language_detected: str | None = None
    encoding: str | None = None
    line_ending_style: str | None = None
    # format-specific: pdf_producer, docx_revision, custom_properties, ...
    extra: dict[str, Any] = Field(default_factory=dict)


class NDM(BaseModel):
    """A parsed, normalised document."""

    doc_id: str
    source_format: SourceFormat
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    blocks: list[Block] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    # Populated by the scan gate (C3) for PDFs.
    page_classes: list[PageClass] = Field(default_factory=list)
    unanalyzable_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def text_blocks(self) -> list[Block]:
        """Blocks carrying comparable text, in reading order."""
        return [
            b
            for b in sorted(self.blocks, key=lambda x: x.order)
            if b.type
            not in (BlockType.PAGE_BREAK, BlockType.IMAGE, BlockType.TABLE)
            and b.text.strip()
        ]

    def full_text(self) -> str:
        return "\n".join(b.text for b in self.text_blocks())


def make_block_id(index: int) -> str:
    return f"b_{index:05d}"
