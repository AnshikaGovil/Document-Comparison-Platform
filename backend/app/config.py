"""Tunable parameters — the single source of truth for the optimization loop.

`plan.md` §6.4 requires that every tuning activity change *configuration*, not
code, and that the accepted value be recorded with its before/after metric. Every
tunable named in that section's table appears here with its plan default.

Environment overrides use the ``DOCDIFF_`` prefix, e.g. ``DOCDIFF_TAU_BLOCK=0.6``.

Two deviations from `plan.md` §4.8 are recorded here rather than discovered later.
Both are forced by Step 0 (`docs/system_profile.md`) and by this execution
phase's exclusion of packaging/deployment tooling:

* **PostgreSQL + pgvector → in-process storage.** No database server may be
  provisioned. `design_document.md` §4.4.5 argues the vector store need only do
  exact search over a few thousand comparison-scoped, ephemeral vectors — numpy
  does that directly, and no design property depends on ANN.
* **Redis/Valkey Streams → ThreadPoolExecutor.** Same reason. The stage
  boundaries and idempotency contract of §8.2 are preserved in `pipeline.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _f(name: str, default: float) -> float:
    return float(os.environ.get(f"DOCDIFF_{name}", default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get(f"DOCDIFF_{name}", default))


def _s(name: str, default: str) -> str:
    return os.environ.get(f"DOCDIFF_{name}", default)


def _b(name: str, default: bool) -> bool:
    return _s(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


# --- paths -----------------------------------------------------------------
REPO_ROOT = _REPO_ROOT
MODELS_DIR = Path(_s("MODELS_DIR", str(_REPO_ROOT / "models")))
CORPUS_DIR = Path(_s("CORPUS_DIR", str(_REPO_ROOT / "real_world_corpus")))
VAR_DIR = Path(_s("VAR_DIR", str(_REPO_ROOT / "backend" / "var")))

# --- ingest limits (design_document.md A2) ---------------------------------
MAX_PAGES = _i("MAX_PAGES", 1000)
MAX_UPLOAD_BYTES = _i("MAX_UPLOAD_BYTES", 200 * 1024 * 1024)

# --- C3 scan gate (§4.1.4) -------------------------------------------------
SCAN_MIN_TEXT_CHARS = _i("SCAN_MIN_TEXT_CHARS", 100)
SCAN_IMAGE_AREA_THRESHOLD = _f("SCAN_IMAGE_AREA_THRESHOLD", 0.60)
SCAN_REJECT_RATIO = _f("SCAN_REJECT_RATIO", 0.20)

# --- C4b multi-column reading order (§4.1.5) -------------------------------
#: Deliberately low. govinfo sets two-column layouts with gutters as narrow as
#: 9 pt; a 12.2 pt threshold silently reads every statute/CFR page as
#: single-column and turns the scrambled block order into "moves".
COLUMN_GUTTER_PT = _f("COLUMN_GUTTER_PT", 6.0)
COLUMN_MAX_K = _i("COLUMN_MAX_K", 3)

# --- C8 normalizer (§4.1.6) ------------------------------------------------
#: Fold hyphens inside words in the comparison key, so a compound that wraps at
#: its own hyphen (`time-\nstamped`) compares equal to the unwrapped form.
#: Measured cause of false positives on reflowed content-identical pairs.
#: Set 0 to keep `re-sign` distinct from `resign` at the cost of those FPs.
FOLD_HYPHENS = _b("FOLD_HYPHENS", True)

# --- C10 block aligner (§4.2.2 Tier 1) -------------------------------------
TAU_BLOCK = _f("TAU_BLOCK", 0.55)
ALIGN_BAND_WIDTH = _i("ALIGN_BAND_WIDTH", 40)

# --- C12 move detector -----------------------------------------------------
TAU_MOVE = _f("TAU_MOVE", 0.85)
MOVE_MIN_DISTANCE = _i("MOVE_MIN_DISTANCE", 3)

#: Whether the **side-by-side view** marks relocated text as `moved` rather than
#: as a deletion plus an insertion.
#:
#: Off by default because Draftable does not do it, and matching Draftable is
#: the viewer's specification. Verified directly against its `changes.json`: a
#: section moved to the end of the document comes back as `delete` spans where
#: it was and `insert` spans where it went, with no relocation marker of any
#: kind. Set 1 to mark moves instead — strictly more informative, and strictly
#: not what Draftable shows.
#:
#: The ChangeSet's own move detection (`engine.detect_moves`, C12) is separate
#: and unaffected; it answers "what changed", where a move is a real answer.
VIEW_DETECT_MOVES = _b("VIEW_DETECT_MOVES", False)

# --- C14 structure diff (§4.2.3) -------------------------------------------
#: `design_document.md` §4.2.3 proposes 500. **Measured down to 100** by
#: `scripts/bench_ted.py` on this machine: zss p95 is 495 ms at 100 nodes and
#: 14.1 s at 500, against the 500 ms gate. The bound counts nodes across *both*
#: sides of a segment pair, so 100 here is ~50 nodes per side (~110 ms p95),
#: leaving headroom for the many segments a real document decomposes into.
#: See `benchmarks/c14_structure_diff.md` for the decision and why the plan's
#: prescribed APTED-sidecar remedy was not taken.
MAX_TED_NODES = _i("MAX_TED_NODES", 100)
TED_COST_RENAME = _f("TED_COST_RENAME", 0.5)
TED_COST_LEAF = _f("TED_COST_LEAF", 1.0)
TED_COST_INTERNAL = _f("TED_COST_INTERNAL", 1.5)
#: P2.7 decision gate (plan.md §4.3): build the APTED sidecar only if measured
#: p95 exceeds this at 500 nodes. Until then zss stays.
TED_P95_BUDGET_MS = _f("TED_P95_BUDGET_MS", 500.0)

# --- C15 AST diff (§4.2.5) -------------------------------------------------
AST_BOTTOM_UP_MIN_CHILD_MATCH = _f("AST_BOTTOM_UP_MIN_CHILD_MATCH", 0.50)
CODE_ERROR_NODE_RATIO_MAX = _f("CODE_ERROR_NODE_RATIO_MAX", 0.05)

# --- C16 table diff --------------------------------------------------------
TABLE_HEADER_MATCH_MIN = _f("TABLE_HEADER_MATCH_MIN", 0.50)
TABLE_ROWKEY_MATCH_MIN = _f("TABLE_ROWKEY_MATCH_MIN", 0.50)
#: pdfplumber is ~10x slower than pypdfium2 (plan.md §4.1), so PDF table
#: extraction is opt-in and page-bounded. A 300-page statute with no tables
#: should not pay for it.
PDF_TABLES_ENABLED = _b("PDF_TABLES_ENABLED", True)
TABLE_MAX_PAGES = _i("TABLE_MAX_PAGES", 40)

# --- C17 image cascade (§4.3) ----------------------------------------------
#: Stage 1 short-circuits **only the near-exact case**, deliberately tight.
#: Measured: JPEG re-encodes land at Hamming 4-5, and a genuine edit (a chart
#: bar collapsed to a stub) can land at 6. Those ranges overlap, so a stage-1
#: threshold generous enough to absorb recompression also swallows real edits —
#: it silently cost 20% of edit recall. Stage 1 therefore answers only
#: "byte-for-byte the same picture"; stage 3 decides everything else on
#: amplitude, where the two classes separate cleanly.
IMAGE_PHASH_IDENTICAL_MAX_HAMMING = _i("IMAGE_PHASH_IDENTICAL_MAX_HAMMING", 3)
IMAGE_PHASH_SIMILAR_MAX_HAMMING = _i("IMAGE_PHASH_SIMILAR_MAX_HAMMING", 24)
#: Stage 2 (DINOv2). Below this cosine the two are different pictures, not one
#: picture edited.
IMAGE_EMBED_DIFFERENT_MAX_COSINE = _f("IMAGE_EMBED_DIFFERENT_MAX_COSINE", 0.60)
IMAGE_EMBED_ENABLED = _b("IMAGE_EMBED_ENABLED", True)
IMAGE_EMBED_MODEL = _s("IMAGE_EMBED_MODEL", "facebook/dinov2-base")
#: Stage 3. The decision is made on region *amplitude* and extent, not on the
#: global SSIM score — a heavy re-encode can score worse globally than a real
#: edit, so thresholding the score alone trades one failure mode for the other.
IMAGE_SSIM_UNCHANGED_MIN = _f("IMAGE_SSIM_UNCHANGED_MIN", 0.97)
IMAGE_SSIM_REGION_THRESHOLD = _f("IMAGE_SSIM_REGION_THRESHOLD", 0.55)
#: Mean absolute 0-255 grey difference inside a differing region. This is the
#: threshold the whole cascade rests on, and it is set from measurement rather
#: than taste: across JPEG q=85..35, recompression peaks at **30.4**; across
#: collapsed-bar edits it sits at **79-82**. 50 is the midpoint of a wide,
#: empty gap. See `benchmarks/c17_images.md`.
IMAGE_REGION_MIN_AMPLITUDE = _f("IMAGE_REGION_MIN_AMPLITUDE", 50.0)
#: And it must cover a non-trivial share of the frame.
IMAGE_REGION_MIN_AREA_FRACTION = _f("IMAGE_REGION_MIN_AREA_FRACTION", 0.002)
#: Fraction of a region's bounding box that actually differs. An edited area is
#: densely filled (~0.7+); whole-frame compression damage contours at ~0.2.
IMAGE_REGION_MIN_FILL = _f("IMAGE_REGION_MIN_FILL", 0.35)
#: Hungarian matching across documents.
IMAGE_MATCH_MAX_HAMMING = _i("IMAGE_MATCH_MAX_HAMMING", 24)
IMAGE_MIN_PX = _i("IMAGE_MIN_PX", 24)
IMAGE_MAX_PER_DOC = _i("IMAGE_MAX_PER_DOC", 200)

# --- C18 embeddings --------------------------------------------------------
EMBEDDING_PROVIDER = _s("EMBEDDING_PROVIDER", "qwen3-0.6b")
EMBEDDING_DIM = _i("EMBEDDING_DIM", 0) or None  # Matryoshka truncation; 0 = native
EMBEDDING_BATCH_SIZE = _i("EMBEDDING_BATCH_SIZE", 8)
EMBEDDING_MAX_BLOCKS = _i("EMBEDDING_MAX_BLOCKS", 4000)
EMBEDDING_N_CTX = _i("EMBEDDING_N_CTX", 1024)

# --- C19 semantic guardrails (§4.4.4) --------------------------------------
#: A negation flip caps the pair's contribution regardless of what the encoder
#: reports. "shall indemnify" vs "shall not indemnify" sits at cosine ~0.95;
#: this is a deterministic override of the model, not a hint to it.
NEGATION_FLIP_SEMANTIC_CAP = _f("NEGATION_FLIP_SEMANTIC_CAP", 0.30)
NUMERIC_CHANGE_SEMANTIC_CAP = _f("NUMERIC_CHANGE_SEMANTIC_CAP", 0.85)

# --- C22 similarity (§4.7.2) -----------------------------------------------
SIMILARITY_PROFILE = _s("SIMILARITY_PROFILE", "balanced")
SIMILARITY_BOOTSTRAP_SAMPLES = _i("SIMILARITY_BOOTSTRAP_SAMPLES", 200)

# --- C24 report LLM --------------------------------------------------------
#: Step 2 deviation, forced by Step 0. plan.md §4.6 picks Qwen3-32B AWQ served
#: on vLLM (~20 GB VRAM, Linux+CUDA). This machine has 4 GB VRAM and no
#: vLLM-capable platform, so the runtime is llama.cpp over a GGUF quantization
#: and XGrammar's `guided_json` is replaced by llama.cpp GBNF grammar — the same
#: hard, grammar-level schema enforcement, not a softer prompt-level one.
LLM_ENABLED = _b("LLM_ENABLED", True)
LLM_MODEL_PATH = _s("LLM_MODEL_PATH", "")
LLM_N_CTX = _i("LLM_N_CTX", 8192)
LLM_N_GPU_LAYERS = _i("LLM_N_GPU_LAYERS", -1)
LLM_MAX_TOKENS = _i("LLM_MAX_TOKENS", 1400)
#: Prompt-evaluation batch size. Raising it from llama.cpp's default of 512
#: measured within noise here (14.7 vs 14.8 tok/s on a 883-token prompt) —
#: generation, not prefill, is the bottleneck at this prompt size. Kept because
#: it costs nothing and matters more as prompts grow with a policy corpus.
LLM_N_BATCH = _i("LLM_N_BATCH", 1024)
LLM_TEMPERATURE = _f("LLM_TEMPERATURE", 0.2)
LLM_BATCH_CHANGES = _i("LLM_BATCH_CHANGES", 6)

#: KV cache element type, as a ggml type name. `q8_0` halves the KV cache against
#: `f16`, which is **memory, not speed**: measured on this machine
#: (`Qwen3-4B-Instruct-2507-Q4_K_M`, 8192 context, all 37 layers offloaded) it
#: takes the resident set from 3926 MiB to 3380 MiB of a 4095 MiB card, turning a
#: 169 MiB margin into 715 MiB. Grammar-constrained generation measured the same
#: either way — 16.0 vs 16.5 tok/s against 14.9–16.9 run-to-run spread — because
#: the bottleneck is the sampler, not attention (`execution_steps.md` §9.20).
#: The margin is what stops a layer spilling to the CPU, which is a cliff.
#: Set `f16` to restore the previous behaviour.
LLM_KV_CACHE_TYPE = _s("LLM_KV_CACHE_TYPE", "q8_0")
#: llama.cpp defaults flash attention **off**. Required for a quantized V cache,
#: and it costs nothing: same generation rate, slightly smaller resident set.
LLM_FLASH_ATTENTION = _b("LLM_FLASH_ATTENTION", True)

#: Longest before/after span handed to the model per side of a change. The whole
#: text is still what the validator grounds quotes against and what the UI shows;
#: this bounds only the prompt. A section-length rewrite otherwise pushes one
#: batch past the context window, and the model has to *read* every token of it
#: before writing anything. 0 disables the cut.
LLM_MAX_SIDE_CHARS = _i("LLM_MAX_SIDE_CHARS", 1200)

#: Release VRAM held by other components before the report model loads, and
#: release the report model when the report is finished. Both matter here
#: because the model plus an 8192-token KV cache leaves only a few hundred MiB
#: free: anything else resident pushes layers back to the CPU, which costs far
#: more than the reload it saves. See `llm.free_vram`.
LLM_FREE_VRAM_BEFORE = _b("LLM_FREE_VRAM_BEFORE", True)
LLM_FREE_VRAM_AFTER = _b("LLM_FREE_VRAM_AFTER", True)

#: §4.5.4 L6 — re-prompt once, with the validator's specific complaint, when an
#: entry fails deterministic grounding. Costs at most one extra generation per
#: batch, and a regenerated entry replaces the original only if it validates.
#: Off is a supported configuration for a machine where generation time is the
#: binding constraint; the report is then exactly what it was before.
LLM_REGENERATE_ON_FAILURE = _b("LLM_REGENERATE_ON_FAILURE", True)
#: Most changes sent to the model in one comparison. Generation is linear in
#: changes and measured at 35-50s each on this GPU, so an uncapped run is hours:
#: `bert_v1 -> bert_v2`'s 314 material changes extrapolate to ~88 minutes.
#:
#: 60 is chosen from the risk distribution rather than from the clock. On
#: `nj_terms_2021-12 -> 2023-06` the 58 material changes score 4 high, 6 medium,
#: 48 low, and that shape holds across the corpus — a budget in the tens covers
#: every high- and medium-floor change with headroom, and what it defers is
#: low-floor prose. Changes past the budget keep their deterministic floor, are
#: counted in `generation.skipped_for_budget`, and raise an `AI_BUDGET` warning.
#: They are never dropped silently. 0 disables the cap.
LLM_MAX_ENRICHED = _i("LLM_MAX_ENRICHED", 60)
LLM_MAX_REGENERATIONS = _i("LLM_MAX_REGENERATIONS", 1)

# --- C26 entailment (§4.5.4 L4) --------------------------------------------
NLI_ENABLED = _b("NLI_ENABLED", True)
NLI_MODEL = _s("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
NLI_SAMPLE_HIGH = _f("NLI_SAMPLE_HIGH", 1.00)
NLI_SAMPLE_MEDIUM = _f("NLI_SAMPLE_MEDIUM", 0.25)
NLI_SAMPLE_LOW = _f("NLI_SAMPLE_LOW", 0.05)

# --- C23 RAG ---------------------------------------------------------------
RAG_ENABLED = _b("RAG_ENABLED", True)
RAG_TOP_K = _i("RAG_TOP_K", 5)
#: Customer-supplied playbooks / clause libraries. Absent by default, and that
#: is a supported state: §4.5.3 makes zero-corpus usefulness a hard requirement,
#: because a design that only works after a customer uploads a playbook never
#: gets adopted.
POLICY_CORPUS_DIR = Path(_s("POLICY_CORPUS_DIR", str(_REPO_ROOT / "policy_corpus")))

# --- orchestrator ----------------------------------------------------------
WORKER_THREADS = _i("WORKER_THREADS", 2)
JOB_TIMEOUT_SECONDS = _i("JOB_TIMEOUT_SECONDS", 1800)


def ensure_dirs() -> None:
    for p in (VAR_DIR, MODELS_DIR):
        p.mkdir(parents=True, exist_ok=True)


def snapshot() -> dict[str, object]:
    """Every tunable and its live value — written into benchmark records so a
    number can always be traced back to the configuration that produced it."""
    return {
        k: v
        for k, v in globals().items()
        if k.isupper() and not k.startswith("_") and isinstance(v, (int, float, str, bool, type(None)))
    }
