"""C26 — entailment verification (`design_document.md` §4.5.4 Layer 4).

A second, cheap model receives *only* the generated claim and its cited
evidence, and answers: does the evidence entail this claim?

`plan.md` §4.7 picks **DeBERTa-v3-large-mnli-fever-anli-ling-wanli** (MIT,
0.4B, MNLI-m 91.2%) over using a generative model as judge, on the grounds that
groundedness checking is 3-class classification over (evidence, claim) pairs and
a purpose-built NLI encoder is both cheaper and better calibrated than a
generative model asked the same question. That reasoning holds here.

**Optional dependency.** torch + transformers are in `requirements-ml.txt`, not
the core set, because Step 0 measured ~3 GB free RAM on this machine and
DeBERTa-large needs ~1.6 GB resident. The model is loaded lazily and can be
unloaded. When the dependency is absent, `available()` returns False and
`report.py` simply skips Layer 4 — entries stay `unverified` rather than being
marked verified on no evidence. **Silence is never reported as verification.**
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Any

from .. import config
from ..changeset import AIEntry, Change

log = logging.getLogger(__name__)

#: MoritzLaurer's models order labels entailment / neutral / contradiction.
_LABEL_ORDER = ("entailment", "neutral", "contradiction")

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load() -> tuple[Any, Any, bool]:
    """(tokenizer, model, ok). Never raises."""
    try:
        import torch  # noqa: F401
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
    except Exception as exc:
        log.info("C26 entailment unavailable (optional deps missing): %s", exc)
        return None, None, False

    try:
        tok = AutoTokenizer.from_pretrained(config.NLI_MODEL)
        mdl = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)
        mdl.eval()
        return tok, mdl, True
    except Exception as exc:  # pragma: no cover - network/disk dependent
        log.warning("C26 entailment model failed to load: %s", exc)
        return None, None, False


def available() -> bool:
    if not config.NLI_ENABLED:
        return False
    _, _, ok = _load()
    return ok


def classify(premise: str, hypothesis: str) -> tuple[str, float]:
    """Three-class NLI verdict with its probability."""
    tok, mdl, ok = _load()
    if not ok:
        return "unavailable", 0.0

    import torch

    with _lock:
        inputs = tok(
            premise, hypothesis, truncation=True, max_length=512, return_tensors="pt"
        )
        with torch.no_grad():
            logits = mdl(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).tolist()

    id2label = getattr(mdl.config, "id2label", None) or {}
    labels = [str(id2label.get(i, _LABEL_ORDER[i] if i < 3 else str(i))).lower()
              for i in range(len(probs))]
    best = max(range(len(probs)), key=lambda i: probs[i])
    return labels[best], float(probs[best])


def _claim_text(entry: AIEntry) -> str:
    """The claim under test. Deliberately the *analysis*, not the description:
    a restatement of the diff is trivially entailed and checking it proves
    nothing. The risk rationale is where fabrication actually lands."""
    parts = [entry.impact_analysis.strip(), entry.risk_rationale.strip()]
    return " ".join(p for p in parts if p)


def _evidence_text(entry: AIEntry, changes_by_id: dict[str, Change]) -> str:
    chunks: list[str] = []
    for cid in entry.evidence_change_ids:
        change = changes_by_id.get(cid)
        if change is None:
            continue
        if change.before.text:
            chunks.append(f"Before: {change.before.text}")
        if change.after.text:
            chunks.append(f"After: {change.after.text}")
    return "\n".join(chunks)


def verify_entry(entry: AIEntry, changes_by_id: dict[str, Change]) -> str:
    """`entailed` | `partially_entailed` | `not_entailed` | `contradicted`."""
    claim = _claim_text(entry)
    evidence = _evidence_text(entry, changes_by_id)
    if not claim or not evidence:
        return "not_entailed"

    label, prob = classify(evidence, claim)
    if label == "unavailable":
        return "unavailable"
    if label.startswith("entail"):
        return "entailed" if prob >= 0.75 else "partially_entailed"
    if label.startswith("contradict"):
        return "contradicted"
    # neutral — the claim is not supported by the cited evidence. For a
    # groundedness check that is a failure, not a pass.
    return "partially_entailed" if prob < 0.60 else "not_entailed"
