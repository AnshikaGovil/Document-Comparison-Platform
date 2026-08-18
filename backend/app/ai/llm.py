"""C24 serving layer — self-hosted LLM behind an `AnalysisProvider` interface.

**Deviation from `plan.md` §4.6, forced by Step 0** (`docs/system_profile.md`):

| plan.md | here | why |
|---|---|---|
| Qwen3-32B AWQ-4bit | Qwen3-4B-Instruct-2507 Q4_K_M GGUF | 32B AWQ needs ~20 GB VRAM; this machine has 4 GB |
| vLLM | llama.cpp (`llama-cpp-python`) | vLLM has no Windows build and needs a CUDA toolkit |
| XGrammar `guided_json` | llama.cpp **GBNF grammar** compiled from the same JSON Schema | identical guarantee: the grammar constrains *decoding*, so malformed output is unrepresentable rather than merely discouraged |
| vLLM automatic prefix caching | llama.cpp's native KV prefix reuse | same idea, same constraint — the stable system prefix must be byte-identical and first. It is automatic: `Llama.generate` diffs the incoming tokens against the live KV cache and evaluates only the divergent suffix. An explicit `LlamaRAMCache` on top of it measured *slower* — `execution_steps.md` §9.20 |
| vLLM continuous batching | sequential generation | throughput only; single-GPU, single-user machine |

The interface is deliberately narrow and swappable (`plan.md` R6): every model
choice here is pinned by SHA in `models/REGISTRY.toml`, and moving back to vLLM
+ Qwen3-32B on real hardware is a provider swap, not an engine change.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .. import config

log = logging.getLogger(__name__)

#: ggml type ids, by the names `config.LLM_KV_CACHE_TYPE` accepts. Spelled out
#: rather than imported so this module still imports with no llama_cpp present —
#: the null-provider path must not depend on the engine being installed.
_GGML_TYPES = {"f32": 0, "f16": 1, "q8_0": 8, "q5_1": 7, "q5_0": 6, "q4_0": 2}


def _register_cuda_dll_dirs() -> None:
    """Put the pip-installed CUDA runtime DLLs on the Windows DLL search path.

    The `llama-cpp-python` CUDA wheels bundle `ggml-cuda.dll` but **not** the
    CUDA runtime itself, so `llama.dll` fails to load with a bare "could not
    find module" unless `cudart64_12.dll` / `cublas64_12.dll` are reachable.
    On a machine with no CUDA toolkit — which is this one, see
    `docs/system_profile.md` — the `nvidia-*-cu12` PyPI packages supply them,
    but Python 3.8+ ignores PATH for extension-module dependencies, so the
    directories must be registered explicitly.

    Best-effort and silent: if this does not work the provider falls back to
    reporting itself unavailable, and the deterministic pipeline is unaffected.
    """
    if os.name != "nt":
        return
    try:
        import nvidia  # type: ignore
    except ImportError:
        return
    for root in getattr(nvidia, "__path__", []):
        base = Path(root)
        for sub in ("cuda_runtime", "cublas", "cuda_nvrtc"):
            bindir = base / sub / "bin"
            if bindir.is_dir():
                try:
                    os.add_dll_directory(str(bindir))
                except OSError:  # pragma: no cover
                    pass


class LLMUnavailable(RuntimeError):
    """Maps to the `AI_UNAVAILABLE` warning (Appendix B) — HTTP 200 with the
    deterministic ChangeSet intact. The diff tool never blocks on the model."""


@dataclass
class Generation:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    elapsed_s: float = 0.0
    model: str = ""

    def parsed(self) -> Any:
        return json.loads(self.text)


class AnalysisProvider(Protocol):
    """What the report generator depends on. Nothing wider."""

    name: str

    def generate_json(
        self, system: str, user: str, schema: dict[str, Any], *, max_tokens: int = 1024
    ) -> Generation: ...

    def available(self) -> bool: ...


# --------------------------------------------------------------------------
# llama.cpp provider
# --------------------------------------------------------------------------


@dataclass
class LlamaCppProvider:
    """GGUF model served in-process via llama.cpp.

    The model is loaded lazily and held behind a lock. On a 4 GB card with a 4B
    Q4_K_M model there is room for exactly one resident model, so the embedding
    provider and this one must not both be GPU-resident — `embeddings.py` runs on
    CPU for that reason.
    """

    model_path: Path
    n_ctx: int = config.LLM_N_CTX
    n_gpu_layers: int = config.LLM_N_GPU_LAYERS
    temperature: float = config.LLM_TEMPERATURE
    name: str = ""
    _llm: Any = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _load_error: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        if not self.name:
            self.name = self.model_path.stem

    def available(self) -> bool:
        return self.model_path.exists() and self._load_error is None

    def _ensure_loaded(self):
        if self._llm is not None:
            return self._llm
        with self._lock:
            if self._llm is not None:
                return self._llm
            if not self.model_path.exists():
                self._load_error = f"model file not found: {self.model_path}"
                raise LLMUnavailable(self._load_error)
            _register_cuda_dll_dirs()
            try:
                from llama_cpp import Llama
            except (ImportError, OSError) as exc:
                self._load_error = f"llama-cpp-python unusable: {exc}"
                raise LLMUnavailable(self._load_error) from exc

            t0 = time.time()
            try:
                # Prefix reuse — the llama.cpp counterpart to vLLM's automatic
                # prefix caching (see the module header) — is *native* and needs
                # no cache object: `Llama.generate` diffs the incoming tokens
                # against the live KV cache and evaluates only the divergent
                # suffix. Every request here repeats the same ~880-token system
                # prompt back to back, which is exactly the case that covers.
                #
                # An explicit `LlamaRAMCache` was worse, not better. It saves the
                # whole llama state after *every* completion — a full read-back
                # of the KV cache out of VRAM, three buffer copies deep — to
                # serve a hit that the live KV cache already serves for free.
                # Measured on this machine, three sequential 2-change batches:
                # 35.9 s per generation with the cache, 33.3 s without, for
                # byte-identical output. It is gone for that reason; do not add
                # it back without measuring both sides.
                kv_type = _GGML_TYPES.get(config.LLM_KV_CACHE_TYPE.lower())
                if kv_type is None:  # pragma: no cover - misconfiguration
                    log.warning(
                        "unknown LLM_KV_CACHE_TYPE %r; using f16",
                        config.LLM_KV_CACHE_TYPE,
                    )
                    kv_type = _GGML_TYPES["f16"]
                self._llm = Llama(
                    model_path=str(self.model_path),
                    n_ctx=self.n_ctx,
                    n_gpu_layers=self.n_gpu_layers,
                    n_threads=max(1, (config.WORKER_THREADS or 1) * 4),
                    n_batch=config.LLM_N_BATCH,
                    logits_all=False,
                    # A quantized V cache requires flash attention in llama.cpp,
                    # and llama.cpp defaults flash attention off.
                    flash_attn=config.LLM_FLASH_ATTENTION,
                    type_k=kv_type,
                    type_v=kv_type,
                    verbose=False,
                )
            except Exception as exc:  # pragma: no cover - hardware dependent
                self._load_error = f"failed to load {self.model_path.name}: {exc}"
                raise LLMUnavailable(self._load_error) from exc
            log.info("loaded %s in %.1fs (n_gpu_layers=%s)",
                     self.model_path.name, time.time() - t0, self.n_gpu_layers)
            return self._llm

    def generate_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        *,
        max_tokens: int = config.LLM_MAX_TOKENS,
    ) -> Generation:
        """Grammar-constrained JSON generation.

        `response_format={"type": "json_object", "schema": ...}` makes
        llama.cpp compile the JSON Schema to a GBNF grammar and constrain
        sampling to it. The model *cannot* emit prose where a risk level belongs,
        cannot invent a field, and cannot return unparseable output — this is
        §4.5.4 Layer 1, enforced at decode time.
        """
        llm = self._ensure_loaded()
        t0 = time.time()
        with self._lock:
            try:
                resp = llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    response_format={"type": "json_object", "schema": schema},
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:  # pragma: no cover
                raise LLMUnavailable(f"generation failed: {exc}") from exc

        usage = resp.get("usage", {}) or {}
        return Generation(
            text=resp["choices"][0]["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            elapsed_s=time.time() - t0,
            model=self.name,
        )

    def unload(self) -> None:
        """Free VRAM. Called between head-to-head eval runs — two 4B models will
        not co-reside on a 4 GB card — and around every report (`free_vram`).

        Dropping the reference is not enough on its own. `Llama` frees its CUDA
        buffers from `__del__`, so the memory comes back only once the object is
        actually collected, and llama_cpp keeps internal references that a
        refcount drop does not clear. `close()` runs the exit stack that owns the
        context and the model explicitly; the collection afterwards is what makes
        "the VRAM is free when this returns" true rather than eventual.
        """
        with self._lock:
            llm, self._llm = self._llm, None
        if llm is None:
            return
        try:
            llm.close()
        except Exception:  # noqa: BLE001 - unloading must never raise
            log.debug("llama close() failed", exc_info=True)
        del llm
        gc.collect()


# --------------------------------------------------------------------------
# Null provider — the degraded path, and the default when no model is present
# --------------------------------------------------------------------------


@dataclass
class NullProvider:
    """No model. `available()` is False, so `report.py` emits `AI_UNAVAILABLE`
    and the deterministic ChangeSet ships unchanged.

    This is the configuration `plan.md` §4.4/§4.7 calls the CPU-only degraded
    profile, and `design_document.md` §5.2 requires it to be a *shippable*
    product rather than a failure state.
    """

    name: str = "null"

    def available(self) -> bool:
        return False

    def generate_json(self, system, user, schema, *, max_tokens=0) -> Generation:
        raise LLMUnavailable("no LLM provider configured")


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------

_DEFAULT_LLM_FILENAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
_provider_cache: dict[str, AnalysisProvider] = {}


def resolve_model_path(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    if config.LLM_MODEL_PATH:
        p = Path(config.LLM_MODEL_PATH)
        if p.exists():
            return p
    candidate = config.MODELS_DIR / _DEFAULT_LLM_FILENAME
    if candidate.exists():
        return candidate
    # Any Qwen3 instruct GGUF in models/ is an acceptable stand-in.
    for p in sorted(config.MODELS_DIR.glob("*.gguf")):
        if "embedding" not in p.name.lower() and "bge" not in p.name.lower():
            return p
    return None


def free_vram(keep: AnalysisProvider | None = None) -> None:
    """Release GPU memory held by everything except `keep`. Never raises.

    Called on both sides of a report (`report.enrich_changeset`), which is not
    housekeeping on this hardware — it is what keeps generation fast. The 4B
    model with an 8192-token KV cache occupies 3444 MiB of a 4095 MiB card, so a
    few hundred megabytes still held by an image encoder or a previous model is
    the difference between all 37 layers running on the GPU and some of them
    running on the CPU. That is a throughput cliff, not a gradient: a spilled
    layer costs far more than reloading the model ever does.

    Freeing *after* is the same argument pointed at whatever runs next — a second
    comparison, an image cascade, an embedding pass — and it means an idle server
    holds no VRAM at all.
    """
    for key, provider in list(_provider_cache.items()):
        if provider is keep:
            continue
        unload = getattr(provider, "unload", None)
        if callable(unload):
            try:
                unload()
            except Exception:  # noqa: BLE001
                log.debug("unloading %s failed", key, exc_info=True)

    # The embedding provider is CPU-resident by default (`embeddings.py` says
    # why), but it is the same engine and honours DOCDIFF_EMBEDDING_N_GPU_LAYERS
    # in a deployment with a bigger card, so it is swept too.
    try:
        from .. import embeddings

        embeddings.free_providers()
    except Exception:  # noqa: BLE001 - best effort by construction
        log.debug("embedding provider sweep failed", exc_info=True)

    gc.collect()

    # Only if torch is already imported: importing it here to empty a cache it
    # does not have would cost seconds and allocate a CUDA context of its own.
    torch = sys.modules.get("torch")
    if torch is not None:  # pragma: no cover - depends on optional deps
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:  # noqa: BLE001
            log.debug("torch cuda cache release failed", exc_info=True)


def get_provider(model_path: str | None = None) -> AnalysisProvider:
    if not config.LLM_ENABLED:
        return NullProvider()
    path = resolve_model_path(model_path)
    if path is None:
        return NullProvider()
    key = str(path)
    if key not in _provider_cache:
        _provider_cache[key] = LlamaCppProvider(model_path=path)
    return _provider_cache[key]
