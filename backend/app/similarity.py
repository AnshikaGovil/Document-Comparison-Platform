"""C22 - Similarity scoring engine (design_document.md 4.7).

    S = w_t*T + w_s*R + w_e*E + w_f*F      sum(w) = 1, all w >= 0

Never report the composite alone: the API returns per-component values so a
user can see WHY a document scored 0.85 and disagree productively.

P1 ships T, R (structural placeholder) and F. E (semantic) arrives in P3
with the embedding service; until then its weight is redistributed
proportionally across the available components rather than silently
defaulting to zero, which would depress every score.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher

from .changeset import (
    CHANGE_COST,
    Change,
    ChangeType,
    Similarity,
    SimilarityComponents,
)
from .ndm import NDM
from .tokenizer import token_strings

PROFILES: dict[str, dict[str, float]] = {
    "balanced": {"textual": 0.40, "structural": 0.20, "semantic": 0.30, "formatting": 0.10},
    "legal": {"textual": 0.35, "structural": 0.15, "semantic": 0.45, "formatting": 0.05},
    "technical": {"textual": 0.45, "structural": 0.30, "semantic": 0.20, "formatting": 0.05},
    "code": {"textual": 0.30, "structural": 0.55, "semantic": 0.10, "formatting": 0.05},
    "visual": {"textual": 0.30, "structural": 0.15, "semantic": 0.20, "formatting": 0.35},
}


def _edited_token_span(before: str, after: str) -> int:
    """Tokens actually added or removed between two versions of one block.

    For a two-sided change the affected span is the token-level edit distance,
    **not** the length of the block that contains it. Charging the whole block
    is what made two revisions of the same paper score 0.13: the parser groups a
    journal column into one block, so a single reworded sentence billed ~300
    tokens against a ~9 900-token document, and thirty such edits drove the
    numerator past the denominator and clamped T to zero.
    """
    a_toks = token_strings(before)
    b_toks = token_strings(after)
    if not a_toks and not b_toks:
        return 0
    if not a_toks or not b_toks:
        return max(len(a_toks), len(b_toks))

    matcher = SequenceMatcher(None, a_toks, b_toks, autojunk=False)
    return sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )


def _residual_fractions(doc_a: NDM, doc_b: NDM) -> dict[str, float]:
    """Per block id, the share of its words that genuinely differs.

    One-sided changes are charged their whole block, which is correct only when
    the text is really gone. Alignment recall is never 100% on a heavily
    restructured pair, so re-segmented and relocated text is billed twice — once
    as a delete and once as an insert — and the numerator can exceed the whole
    document. On `bert_v1 → bert_v2` it did: 12 770 charged against a 12 728-token
    document, pinning T to zero for two revisions of one paper.

    The flat token stream already knows which words survived, wherever they
    ended up. Returning an empty map disables the discount, so a failure here
    costs accuracy in the score and never the score itself.
    """
    try:
        from .diff.stream import (
            build_token_stream,
            changed_fraction_by_block,
            diff_streams,
        )

        a_tokens = build_token_stream(doc_a)
        b_tokens = build_token_stream(doc_b)
        if not a_tokens or not b_tokens:
            return {}
        a_ops, b_ops = diff_streams(a_tokens, b_tokens)
        out = changed_fraction_by_block(a_tokens, a_ops)
        out.update(changed_fraction_by_block(b_tokens, b_ops))
        return out
    except Exception:  # pragma: no cover - defensive, see docstring
        return {}


def textual_component(doc_a: NDM, doc_b: NDM, changes: list[Change]) -> float:
    """T = 1 - (sum of weighted op costs / max token count)."""
    tokens_a = sum(len(token_strings(b.text)) for b in doc_a.text_blocks())
    tokens_b = sum(len(token_strings(b.text)) for b in doc_b.text_blocks())
    denom = max(tokens_a, tokens_b)
    if denom == 0:
        return 1.0 if tokens_a == tokens_b else 0.0

    residual = _residual_fractions(doc_a, doc_b)

    cost = 0.0
    for c in changes:
        weight = CHANGE_COST.get(c.type, 1.0)
        # Scale by the size of the affected span so a one-word edit in a long
        # paragraph does not cost the same as replacing the whole paragraph.
        if c.before.text and c.after.text:
            span = _edited_token_span(c.before.text, c.after.text)
        else:
            side = c.before if c.before.text else c.after
            span = float(
                max(
                    len(token_strings(c.before.text)),
                    len(token_strings(c.after.text)),
                )
            )
            # Discount the part of this block that survived elsewhere. Only the
            # one-sided case needs it; a two-sided change already measures its
            # own edit distance.
            if residual and side.block_ids:
                shares = [residual[b] for b in side.block_ids if b in residual]
                if shares:
                    span *= sum(shares) / len(shares)
        cost += weight * max(span, 1 if weight else 0)
    return max(0.0, min(1.0, 1.0 - cost / denom))


def structural_component(doc_a: NDM, doc_b: NDM) -> float | None:
    """R = 1 - TED(tree_A, tree_B) / max(|nodes_A|, |nodes_B|)  (§4.7.1).

    Uses the C14 anchored tree edit distance. Falls back to a block-type profile
    proxy only if the TED path is unavailable — that proxy cannot distinguish
    "section 4.2 moved under section 7" from "nothing changed", which is the
    whole reason the design specifies TED here.

    Returns None for formats without meaningful structure (TXT), so the weight
    is redistributed across the remaining components.
    """
    if doc_a.source_format.value in ("txt",):
        return None

    try:
        from .diff.structure import structure_diff

        result = structure_diff(doc_a, doc_b)
        value = result.normalized_similarity()
        if value is not None:
            return value
    except Exception:  # noqa: BLE001 - never fail scoring on a structural edge case
        pass

    def profile(doc: NDM) -> Counter:
        return Counter(
            (b.type.value, b.level) for b in doc.blocks if b.text.strip()
        )

    pa, pb = profile(doc_a), profile(doc_b)
    if not pa and not pb:
        return 1.0
    inter = sum((pa & pb).values())
    union = sum((pa | pb).values())
    return inter / union if union else 0.0


def formatting_component(doc_a: NDM, doc_b: NDM) -> float | None:
    """F = weighted Jaccard over canonicalised style profiles.

    Uses canonical fonts. With raw fonts this would measure PDF producer
    identity rather than document appearance.
    """
    def profile(doc: NDM) -> Counter:
        c: Counter = Counter()
        for b in doc.blocks:
            if not b.text.strip():
                continue
            c[b.style.style_key()] += len(b.text)
        return c

    pa, pb = profile(doc_a), profile(doc_b)
    if not pa and not pb:
        return None
    if not pa or not pb:
        return 0.0
    inter = sum((pa & pb).values())
    union = sum((pa | pb).values())
    return inter / union if union else 0.0


def semantic_component(doc_a: NDM, doc_b: NDM, changes: list[Change]) -> float | None:
    """E = sum_i (len_i * cos(a_i, b_i)) / sum_i len_i   (§4.7.1).

    **Length-weighted mean cosine over every aligned block pair**, not over the
    changed ones. The distinction is not pedantic: averaging only changed pairs
    answers "how different are the parts that differ", which is near-constant
    across documents and tanks the score of a document with one heavily-reworded
    clause. §4.7.1 asks how much of the *document's meaning* is preserved.

    Three contributions, per §4.7.1:
      * changed but aligned pairs -> their measured cosine
      * aligned and unchanged     -> cosine 1.0 (identical text)
      * unmatched (insert/delete) -> cosine 0, **with their own length in the
        denominator**, so wholesale insertions correctly depress E

    Returns None when no embedding model ran, so the weight is redistributed.
    """
    measured = [
        c for c in changes if c.signals.semantic_similarity is not None
    ]
    if not measured:
        return None

    weighted_sum = 0.0
    total_len = 0.0
    accounted = 0.0

    for c in measured:
        length = float(max(len(c.before.text), len(c.after.text)))
        weighted_sum += length * float(c.signals.semantic_similarity)
        total_len += length
        accounted += length

    # Unmatched content contributes cosine 0 with its own length.
    for c in changes:
        if c.signals.semantic_similarity is not None:
            continue
        if c.type in (ChangeType.INSERT, ChangeType.DELETE):
            length = float(max(len(c.before.text), len(c.after.text)))
            total_len += length
            accounted += length

    # Everything the diff did not report is unchanged, and unchanged text is
    # cosine 1.0 by construction. Without this term E measures only the edited
    # fraction of the document.
    corpus_len = float(
        max(
            sum(len(b.text) for b in doc_a.text_blocks()),
            sum(len(b.text) for b in doc_b.text_blocks()),
        )
    )
    unchanged_len = max(corpus_len - accounted, 0.0)
    weighted_sum += unchanged_len * 1.0
    total_len += unchanged_len

    if total_len <= 0:
        return None
    return max(0.0, min(1.0, weighted_sum / total_len))


def interpret(score: float) -> str:
    if score >= 0.995:
        return "Essentially identical"
    if score >= 0.95:
        return "Highly similar with minor modifications"
    if score >= 0.80:
        return "Substantially similar with material modifications"
    if score >= 0.50:
        return "Significantly revised"
    if score >= 0.15:
        return "Extensively rewritten"
    return "Substantially different documents"


def score(
    doc_a: NDM,
    doc_b: NDM,
    changes: list[Change],
    profile: str = "balanced",
) -> Similarity:
    weights = dict(PROFILES.get(profile, PROFILES["balanced"]))

    comps = SimilarityComponents(
        textual=textual_component(doc_a, doc_b, changes),
        structural=structural_component(doc_a, doc_b),
        semantic=semantic_component(doc_a, doc_b, changes),
        formatting=formatting_component(doc_a, doc_b),
    )

    available = {
        k: v
        for k, v in comps.model_dump().items()
        if v is not None
    }
    if not available:
        return Similarity(
            overall=1.0, components=comps, profile=profile, weights={},
            interpretation=interpret(1.0),
        )

    # Redistribute the weight of unavailable components proportionally.
    total_w = sum(weights[k] for k in available)
    effective = {k: weights[k] / total_w for k in available} if total_w else {
        k: 1 / len(available) for k in available
    }

    overall = sum(effective[k] * available[k] for k in available)
    overall = max(0.0, min(1.0, overall))

    return Similarity(
        overall=round(overall, 4),
        components=comps,
        profile=profile,
        weights={k: round(v, 4) for k, v in effective.items()},
        interpretation=interpret(overall),
    )
