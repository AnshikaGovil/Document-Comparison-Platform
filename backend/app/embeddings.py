"""C18 — embedding service (`design_document.md` §4.4.2, `plan.md` §4.4).

Models sit behind an `EmbeddingProvider` interface with a **version identifier
stamped into every vector**, because changing models requires a re-embed and the
schema must make that routine rather than an outage (§4.4.2).

Step 2 fitting (`docs/system_profile.md`): the plan's GPU tier
(Qwen3-Embedding-4B) cannot co-reside with the C24 report model in 4 GB of VRAM,
so the shipped default is the plan's **own** CPU tier, Qwen3-Embedding-0.6B, run
through llama.cpp on CPU. BGE-M3 is loaded through the same interface as the
plan's named fallback, and `scripts/eval_embeddings.py` picks between them on our
numbers rather than on leaderboard rank — §4.4.2's benchmark caveat is explicit
that MTEB position is a shortlist input, not a decision.

**Pooling matters and is model-specific.** Qwen3-Embedding is a decoder and
requires *last-token* pooling with an appended EOS; BGE-M3 is an encoder and uses
CLS/mean. Getting this wrong silently degrades quality rather than erroring, so
each provider declares its own pooling.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from . import config

log = logging.getLogger(__name__)


class EmbeddingUnavailable(RuntimeError):
    """Maps to the `SEMANTICS_UNAVAILABLE` warning. The E component of the
    similarity score is dropped and its weight redistributed (§4.7.1)."""


class EmbeddingProvider(Protocol):
    name: str
    version: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...
    def available(self) -> bool: ...


# --------------------------------------------------------------------------
# llama.cpp GGUF provider
# --------------------------------------------------------------------------


@dataclass
class GgufEmbeddingProvider:
    """GGUF embedding model via llama.cpp.

    Runs on **CPU by default**: the 4 GB card is reserved for the C24 report
    model, and a 0.6B embedding model at Q8_0 is ~650 MB and fast enough on
    8 cores for the block counts a document comparison produces.
    """

    model_path: Path
    name: str = ""
    pooling: str = "last"          # "last" for Qwen3-Embedding, "mean" for BGE-M3
    append_eos: bool = True        # Qwen3-Embedding requires a trailing <|endoftext|>
    n_ctx: int = config.EMBEDDING_N_CTX
    n_gpu_layers: int = 0
    _llm: object = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _dim: int = field(default=0, repr=False)
    _load_error: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        if not self.name:
            self.name = self.model_path.stem

    @property
    def version(self) -> str:
        """Stamped into every stored vector so a re-embed migration is detectable."""
        return f"{self.name}@{self.pooling}"

    @property
    def dim(self) -> int:
        if not self._dim:
            self._ensure_loaded()
        return self._dim

    def available(self) -> bool:
        return self.model_path.exists() and self._load_error is None

    def _ensure_loaded(self):
        if self._llm is not None:
            return self._llm
        with self._lock:
            if self._llm is not None:
                return self._llm
            if not self.model_path.exists():
                self._load_error = f"model not found: {self.model_path}"
                raise EmbeddingUnavailable(self._load_error)
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                self._load_error = f"llama-cpp-python not installed: {exc}"
                raise EmbeddingUnavailable(self._load_error) from exc
            try:
                self._llm = Llama(
                    model_path=str(self.model_path),
                    embedding=True,
                    n_ctx=self.n_ctx,
                    n_gpu_layers=self.n_gpu_layers,
                    pooling_type=_POOLING_IDS.get(self.pooling, 3),
                    verbose=False,
                )
            except Exception as exc:  # pragma: no cover
                self._load_error = f"failed to load {self.model_path.name}: {exc}"
                raise EmbeddingUnavailable(self._load_error) from exc
            probe = self._raw_embed(["dimension probe"])
            self._dim = int(probe.shape[1])
            return self._llm

    def _raw_embed(self, texts: Sequence[str]) -> np.ndarray:
        llm = self._llm
        out: list[list[float]] = []
        for t in texts:
            payload = t if not self.append_eos else f"{t}<|endoftext|>"
            res = llm.create_embedding(payload)  # type: ignore[union-attr]
            vec = res["data"][0]["embedding"]
            # llama.cpp returns [[...]] when pooling is disabled for a model;
            # collapse defensively so a model-side default cannot corrupt output.
            if vec and isinstance(vec[0], list):
                vec = np.mean(np.asarray(vec, dtype=np.float32), axis=0).tolist()
            out.append(vec)
        return np.asarray(out, dtype=np.float32)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        self._ensure_loaded()
        with self._lock:
            vecs = self._raw_embed(texts)

        # Matryoshka truncation (plan.md §4.4): a free knob for trading index
        # size against accuracy without swapping models. Truncate BEFORE
        # normalizing, or the vectors are no longer unit length.
        if config.EMBEDDING_DIM and config.EMBEDDING_DIM < vecs.shape[1]:
            vecs = vecs[:, : config.EMBEDDING_DIM]

        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def unload(self) -> None:
        """Release the model. `close()` rather than a bare reference drop, for
        the reason `ai.llm.LlamaCppProvider.unload` records: the buffers come
        back when the context is closed, not when the name goes out of scope.

        `_dim` is kept — it is a property of the model, and re-probing it costs a
        full load — so a later `embed()` transparently reloads.
        """
        with self._lock:
            llm, self._llm = self._llm, None
        if llm is None:
            return
        close = getattr(llm, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - unloading must never raise
                log.debug("embedding model close() failed", exc_info=True)
        del llm
        gc.collect()


#: llama.cpp LLAMA_POOLING_TYPE_* values.
_POOLING_IDS = {"none": 0, "mean": 1, "cls": 2, "last": 3}


@dataclass
class NullEmbeddingProvider:
    name: str = "null"
    version: str = "null"
    dim: int = 0

    def available(self) -> bool:
        return False

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raise EmbeddingUnavailable("no embedding provider configured")


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

#: The candidate set `plan.md` §4.4 requires to be standable behind one
#: interface, so the C18 selection eval picks on our numbers.
CANDIDATES: dict[str, dict] = {
    "qwen3-0.6b": {
        "filename": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "pooling": "last",
        "append_eos": True,
        "license": "Apache-2.0",
        "role": "selected",
    },
    "bge-m3": {
        "filename": "bge-m3-Q8_0.gguf",
        "pooling": "cls",
        "append_eos": False,
        "license": "MIT",
        "role": "fallback",
    },
}

_cache: dict[str, EmbeddingProvider] = {}


def get_provider(key: str | None = None) -> EmbeddingProvider:
    key = key or config.EMBEDDING_PROVIDER
    if key in _cache:
        return _cache[key]

    spec = CANDIDATES.get(key)
    if spec is None:
        return NullEmbeddingProvider()
    path = config.MODELS_DIR / spec["filename"]
    if not path.exists():
        return NullEmbeddingProvider()

    provider = GgufEmbeddingProvider(
        model_path=path,
        name=key,
        pooling=spec["pooling"],
        append_eos=spec["append_eos"],
    )
    _cache[key] = provider
    return provider


def free_providers() -> None:
    """Unload every cached embedding model, keeping the cache entries.

    Called by `ai.llm.free_vram` before the report model loads. The providers
    stay registered and reload on next use, so this is a memory release, not a
    reconfiguration — nothing downstream has to know it happened.
    """
    for provider in _cache.values():
        unload = getattr(provider, "unload", None)
        if callable(unload):
            try:
                unload()
            except Exception:  # noqa: BLE001
                log.debug("unloading embedding provider failed", exc_info=True)


# --------------------------------------------------------------------------
# Comparison-scoped use
# --------------------------------------------------------------------------


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine on L2-normalized vectors — the standard, and how these models are
    trained (§4.4.3)."""
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def embed_texts(
    texts: Sequence[str], provider: EmbeddingProvider | None = None
) -> tuple[np.ndarray, str]:
    """Returns (matrix, version_stamp). Raises `EmbeddingUnavailable` if the
    provider is not usable — callers degrade, they do not fabricate."""
    provider = provider or get_provider()
    if not provider.available():
        raise EmbeddingUnavailable(f"provider {provider.name!r} unavailable")
    capped = list(texts)[: config.EMBEDDING_MAX_BLOCKS]
    return provider.embed(capped), provider.version


def text_key(text: str) -> str:
    """Content-addressed cache key (design principle P3)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
