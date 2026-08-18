"""C21 - Metadata extraction and comparison (design_document.md 4.6).

Metadata differences are presented SEPARATELY from content changes - mixing
"the author changed" into a list of clause changes is noise.

Also feeds the content pipeline: a detected producer mismatch sets
cross_producer=True on the job, which raises font-canonicalisation
aggressiveness and suppresses low-confidence formatting changes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .changeset import MetadataDiff
from .ndm import NDM

# Four-class surfacing model. `expected` collapses by default in the UI,
# `forensic` raises a warning banner.
EXPECTED = {
    "modified", "total_editing_time", "file_size_bytes", "sha256",
    "app_word_count", "app_page_count",
}
SIGNIFICANT = {
    "custom_properties", "page_count", "has_tracked_changes",
    "has_form_fields", "is_encrypted", "protection_settings",
    "revision_number", "comment_count",
}
FORENSIC_FIELDS = {"signature_present", "creation_after_modification"}


def _classify(field: str, a: Any, b: Any) -> str:
    if field in FORENSIC_FIELDS:
        return "forensic"
    if field in SIGNIFICANT:
        return "significant"
    if field in EXPECTED:
        return "expected"
    return "notable"


def _parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value.replace("+00:00", "Z"), fmt)
        except ValueError:
            continue
    return None


def _forensic_checks(doc: NDM, side: str) -> list[MetadataDiff]:
    """Creation-after-modification and producer/creator inconsistency are
    cheap to compute and disproportionately valuable to a reviewer."""
    out: list[MetadataDiff] = []
    created = _parse_dt(doc.metadata.extra.get("created"))
    modified = _parse_dt(doc.metadata.extra.get("modified"))
    if created and modified and created > modified:
        out.append(
            MetadataDiff(
                field=f"creation_after_modification[{side}]",
                value_a=doc.metadata.extra.get("created"),
                value_b=doc.metadata.extra.get("modified"),
                change_class="forensic",
            )
        )
    return out


def compare_metadata(doc_a: NDM, doc_b: NDM) -> list[MetadataDiff]:
    diffs: list[MetadataDiff] = []

    base_fields = [
        "filename", "file_size_bytes", "mime_type", "page_count",
        "word_count", "character_count", "paragraph_count", "table_count",
        "image_count", "language_detected", "encoding", "line_ending_style",
    ]
    for field in base_fields:
        va = getattr(doc_a.metadata, field, None)
        vb = getattr(doc_b.metadata, field, None)
        if va != vb and (va is not None or vb is not None):
            diffs.append(
                MetadataDiff(
                    field=field, value_a=va, value_b=vb,
                    change_class=_classify(field, va, vb),
                )
            )

    keys = set(doc_a.metadata.extra) | set(doc_b.metadata.extra)
    for key in sorted(keys):
        va = doc_a.metadata.extra.get(key)
        vb = doc_b.metadata.extra.get(key)
        if va != vb:
            diffs.append(
                MetadataDiff(
                    field=key, value_a=va, value_b=vb,
                    change_class=_classify(key, va, vb),
                )
            )

    diffs.extend(_forensic_checks(doc_a, "a"))
    diffs.extend(_forensic_checks(doc_b, "b"))
    return diffs


def is_cross_producer(doc_a: NDM, doc_b: NDM) -> bool:
    """Producer mismatch signal, consumed by the format-only classifier."""
    pa = doc_a.metadata.extra.get("producer") or doc_a.metadata.extra.get(
        "application_name"
    )
    pb = doc_b.metadata.extra.get("producer") or doc_b.metadata.extra.get(
        "application_name"
    )
    return bool(pa and pb and pa != pb)
