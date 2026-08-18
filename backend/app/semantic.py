"""C22b — the semantic component E (`design_document.md` §4.4.3, §4.7.1).

    E = sum_i (len_i * cos(emb(a_i), emb(b_i))) / sum_i len_i

Length-weighted mean cosine over **deterministically aligned** block pairs. This
layer does not detect changes — detection is §4.2 and stays deterministic. It
quantifies how much the *meaning* moved in pairs the diff engine already matched.

**The §4.4.4 overrides are applied here, and they are overrides, not hints.**
Embedding models are documented to be weakest exactly where legal text needs
them strongest: `"Supplier shall indemnify"` and `"Supplier shall not
indemnify"` sit at cosine ~0.95 — measured at 0.905 for Qwen3-Embedding-0.6B and
0.853 for BGE-M3 on this corpus (`benchmarks/c18_embeddings.md`). A negation flip
therefore *caps* the reported similarity regardless of what the encoder says.
Without that cap the highest-severity change in the taxonomy would score as
near-identical.
"""

from __future__ import annotations

import logging

from .changeset import Change, ChangeType
from .signals import compute_signals

log = logging.getLogger(__name__)

#: Change types with two comparable sides. An insert has nothing to compare
#: against, and giving it cosine 0 is handled by the scorer, not here.
_TWO_SIDED = {
    ChangeType.REPLACE,
    ChangeType.MOVE_WITH_EDIT,
    ChangeType.MOVE,
    ChangeType.MOVE_UNCERTAIN,
    ChangeType.FORMAT_ONLY,
}


def annotate_semantic_similarity(
    changes: list[Change], *, provider=None
) -> tuple[int, str | None]:
    """Populate `signals.semantic_similarity` in place.

    Returns `(annotated_count, warning)`. A missing or failed embedding provider
    is not an error: E is dropped and its weight redistributed (§4.7.1), which
    is the documented degraded profile rather than a failure.
    """
    from .embeddings import EmbeddingUnavailable, cosine, get_provider

    pairs = [
        c
        for c in changes
        if c.type in _TWO_SIDED and c.before.text.strip() and c.after.text.strip()
    ]
    if not pairs:
        return 0, None

    provider = provider or get_provider()
    if not provider.available():
        return 0, (
            "SEMANTICS_UNAVAILABLE: no embedding model configured; the semantic "
            "component E is omitted and its weight redistributed"
        )

    texts = [c.before.text for c in pairs] + [c.after.text for c in pairs]
    try:
        vectors = provider.embed(texts)
    except EmbeddingUnavailable as exc:
        return 0, f"SEMANTICS_UNAVAILABLE: {exc}"
    except Exception as exc:  # noqa: BLE001
        log.warning("embedding failed: %s", exc)
        return 0, f"SEMANTICS_UNAVAILABLE: embedding failed ({exc})"

    n = len(pairs)
    annotated = 0
    for i, change in enumerate(pairs):
        raw = cosine(vectors[i], vectors[n + i])

        # §4.4.4 deterministic overrides. Computed from the text, never from the
        # encoder, and they only ever push similarity DOWN.
        sig = compute_signals(change.before.text, change.after.text)
        cap = sig.semantic_cap()
        value = min(raw, cap) if cap is not None else raw

        change.signals.semantic_similarity = float(max(0.0, min(1.0, value)))
        annotated += 1

    return annotated, None
