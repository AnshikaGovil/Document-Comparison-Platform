"""C23 — hybrid policy retrieval (`design_document.md` §4.5.3).

**Retrieval is over a customer-specific policy corpus** — contract playbooks,
clause libraries, risk registers, prior negotiated positions. It is *not*
retrieval over the documents being compared; the model already has the relevant
spans, and re-retrieving them would be both redundant and a containment leak.

Design points implemented literally:

* **Chunking** is clause-level, ~200-400 tokens, with the heading path preserved
  as metadata.
* **Retrieval is hybrid**: BM25 + dense, fused with Reciprocal Rank Fusion.
  Hybrid materially outperforms either alone on legal text, where exact term
  matches ("indemnification", "force majeure") carry heavy signal that dense
  retrieval smears.
* **Query construction** comes from the change's section path, detected clause
  type and entities — **not** from the raw changed text, which is noisy.
* **top-k = 5**, each chunk carrying a stable `policy_ref_id` the model must
  cite when it relies on one.
* **Cold start is a hard requirement.** With no customer corpus, retrieval is a
  no-op and the system falls back to the general playbook. "A design that only
  works after a customer uploads a playbook will never get adopted."

`plan.md` §4.8 specifies Postgres FTS for BM25 and pgvector for dense. Neither
is available in this execution phase (see `execution_steps.md` §8.2), so BM25 is
implemented directly and dense search is exact over a few thousand vectors —
which is what `design_document.md` §4.4.5 argues pgvector would be doing anyway
at this corpus size.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")

#: English + legal-boilerplate stopwords. Keeping "shall"/"party" would make
#: every clause in a contract playbook look like every other one.
_STOPWORDS = frozenset(
    """a an the and or of to in for on at by with from as is are be been being
    that this these those it its shall will may must should would could not no
    such any all each other than then there here where which who whom whose
    party parties agreement section clause hereby herein hereof thereto
    pursuant provided including without""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------


@dataclass
class PolicyChunk:
    policy_ref_id: str
    text: str
    heading_path: list[str] = field(default_factory=list)
    clause_types: list[str] = field(default_factory=list)
    source: str = ""

    def as_prompt_dict(self) -> dict[str, str]:
        return {"policy_ref_id": self.policy_ref_id, "text": self.text}


def _stable_ref_id(source: str, index: int, text: str) -> str:
    """Stable across runs so a citation stays valid between generations."""
    digest = hashlib.sha256(f"{source}:{index}:{text}".encode()).hexdigest()[:8]
    return f"pol_{digest}"


def chunk_policy_text(
    text: str, *, source: str = "playbook", target_tokens: int = 300
) -> list[PolicyChunk]:
    """Split on headings, then pack paragraphs to ~`target_tokens`.

    Clause-level rather than fixed-window: splitting mid-clause produces chunks
    that cite half a rule, and a model that quotes half a rule is worse than one
    that quotes none.
    """
    chunks: list[PolicyChunk] = []
    heading_path: list[str] = []
    buffer: list[str] = []
    buffer_tokens = 0

    def flush() -> None:
        nonlocal buffer, buffer_tokens
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        if body:
            chunks.append(
                PolicyChunk(
                    policy_ref_id=_stable_ref_id(source, len(chunks), body),
                    text=body,
                    heading_path=list(heading_path),
                    clause_types=_detect_clause_types(
                        " ".join([*heading_path, body])
                    ),
                    source=source,
                )
            )
        buffer = []
        buffer_tokens = 0

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            flush()
            depth = len(heading.group(1))
            heading_path = heading_path[: depth - 1] + [heading.group(2).strip()]
            continue
        if not line.strip():
            if buffer_tokens >= target_tokens:
                flush()
            elif buffer:
                buffer.append("")
            continue
        buffer.append(line)
        buffer_tokens += len(tokenize(line))
    flush()
    return chunks


def _detect_clause_types(text: str) -> list[str]:
    from .risk import classify_clause

    return classify_clause(text)


# --------------------------------------------------------------------------
# BM25
# --------------------------------------------------------------------------


class Bm25Index:
    """Okapi BM25 over the policy corpus.

    Present because dense retrieval alone smears exact legal terms: a query for
    "indemnification" must not return "limitation of liability" merely because
    they are semantically adjacent in embedding space.
    """

    def __init__(self, chunks: list[PolicyChunk], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(f"{' '.join(c.heading_path)} {c.text}") for c in chunks]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.docs else 0.0
        self.freqs = [Counter(d) for d in self.docs]

        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = max(len(self.docs), 1)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        terms = tokenize(query)
        if not terms or not self.docs:
            return []
        scores = np.zeros(len(self.docs), dtype=float)
        for i, freq in enumerate(self.freqs):
            length = self.doc_len[i] or 1
            total = 0.0
            for term in terms:
                tf = freq.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (
                    1 - self.b + self.b * length / (self.avg_len or 1)
                )
                total += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            scores[i] = total
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


# --------------------------------------------------------------------------
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------


def reciprocal_rank_fusion(
    rankings: list[list[int]], *, k: int = 60
) -> list[tuple[int, float]]:
    """RRF over several ranked id lists.

    Rank-based rather than score-based: BM25 scores and cosine similarities live
    on incomparable scales, and normalising them into agreement is a tuning
    exercise with no principled stopping point. RRF needs no calibration.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# --------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------


class PolicyRetriever:
    """Hybrid BM25 + dense retrieval with RRF fusion.

    Constructing one with an empty corpus is valid and is the **default**: the
    cold-start requirement is that the system be useful at zero policy corpus
    and better with one.
    """

    def __init__(self, chunks: list[PolicyChunk] | None = None, *, provider=None):
        self.chunks = chunks or []
        self.bm25 = Bm25Index(self.chunks) if self.chunks else None
        self._provider = provider
        self._vectors: np.ndarray | None = None
        self._dense_ready = False

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def _ensure_dense(self) -> bool:
        if self._dense_ready:
            return self._vectors is not None
        self._dense_ready = True
        if not self.chunks:
            return False
        try:
            from ..embeddings import get_provider

            provider = self._provider or get_provider()
            if not provider.available():
                return False
            texts = [f"{' '.join(c.heading_path)}\n{c.text}" for c in self.chunks]
            self._vectors = provider.embed(texts)
            self._provider = provider
        except Exception as exc:  # noqa: BLE001
            log.info("C23 dense retrieval unavailable: %s", exc)
            self._vectors = None
        return self._vectors is not None

    def _dense_search(self, query: str, top_k: int) -> list[int]:
        if not self._ensure_dense() or self._vectors is None:
            return []
        try:
            qv = self._provider.embed([query])[0]  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            return []
        sims = self._vectors @ qv
        return [int(i) for i in np.argsort(-sims)[:top_k]]

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[PolicyChunk]:
        """Top-k policy chunks for a query. Empty list at cold start."""
        top_k = top_k or config.RAG_TOP_K
        if self.is_empty or not query.strip():
            return []

        pool = max(top_k * 3, 10)
        lexical = [i for i, _ in (self.bm25.search(query, pool) if self.bm25 else [])]
        dense = self._dense_search(query, pool)

        rankings = [r for r in (lexical, dense) if r]
        if not rankings:
            return []
        fused = reciprocal_rank_fusion(rankings)
        return [self.chunks[i] for i, _ in fused[:top_k]]

    # -- query construction ------------------------------------------------

    @staticmethod
    def build_query(change) -> str:
        """From section path, clause type and entities — **not** raw changed text.

        §4.5.3 is explicit that the raw text is noisy. A clause that changed
        "thirty" to "forty-five" would otherwise retrieve playbook entries about
        numbers.
        """
        from .risk import classify_clause

        text = " ".join(filter(None, [change.before.text, change.after.text]))
        clause_types = classify_clause(text, change.section_path)

        parts: list[str] = []
        parts.extend(change.section_path)
        parts.extend(t.replace("_", " ") for t in clause_types)
        for delta in (change.signals.entity_deltas or [])[:5]:
            parts.append(delta.get("text", ""))
        if not parts:
            # Nothing structured to go on: fall back to the most contentful
            # words of the change rather than returning nothing at all.
            parts = tokenize(text)[:12]
        return " ".join(p for p in parts if p)

    def retrieve_for_changes(self, changes) -> list[dict[str, str]]:
        """Union of chunks relevant to a batch, deduplicated by ref id."""
        if self.is_empty:
            return []
        seen: dict[str, PolicyChunk] = {}
        for change in changes:
            for chunk in self.retrieve(self.build_query(change)):
                seen.setdefault(chunk.policy_ref_id, chunk)
        return [c.as_prompt_dict() for c in seen.values()]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_corpus(path: Path | None = None) -> PolicyRetriever:
    """Load a policy corpus from a directory of .md/.txt files, or return empty.

    An absent corpus directory is the expected default, not an error.
    """
    root = path or config.POLICY_CORPUS_DIR
    if not root or not Path(root).is_dir():
        return PolicyRetriever([])

    chunks: list[PolicyChunk] = []
    for file in sorted(Path(root).rglob("*")):
        if file.suffix.lower() not in {".md", ".markdown", ".txt"}:
            continue
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        chunks.extend(chunk_policy_text(text, source=file.name))
    log.info("C23 policy corpus: %d chunks from %s", len(chunks), root)
    return PolicyRetriever(chunks)


def save_index_manifest(retriever: PolicyRetriever, dest: Path) -> None:
    """Write the ref-id -> source map, so a citation can be traced by a human."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            [
                {
                    "policy_ref_id": c.policy_ref_id,
                    "source": c.source,
                    "heading_path": c.heading_path,
                    "clause_types": c.clause_types,
                    "preview": c.text[:160],
                }
                for c in retriever.chunks
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
