# execution_steps.md — running the Document Comparison Platform

Companion to `plan.md` (implementation plan) and `design_document.md`
(architecture). This file covers **how to run what was built**, and records
every place where a real-system constraint forced a deviation from `plan.md`.

Everything here was executed and verified on the machine profiled in
`docs/system_profile.md` on **2026-08-12**.

---

## 1. System prerequisites

### 1.1 Hardware assumptions

Taken from the Step 0 measurement (`docs/system_profile.md`), which is what
drove the model tier selection:

| | Measured on the reference machine | Practical minimum |
|---|---|---|
| OS | Windows 11 (10.0.26200), 64-bit | Windows 10+, Linux, or macOS |
| CPU | AMD Ryzen 7 5800H, 8C/16T | 4 cores |
| RAM | 13.9 GB installed, **~3 GB free at run time** | 8 GB installed |
| GPU | NVIDIA RTX 3050 Ti Laptop, **4 GB VRAM**, CC 8.6, driver 546.30 | none required — CPU fallback documented in §8 |
| Disk | 64 GB free on the project drive | **~12 GB** (5 GB models + 4 GB Python deps + workspace) |

The deterministic comparison engine — which is the entire accuracy claim — needs
**no GPU at all**. The GPU is used only by the optional C24 report layer.

### 1.2 Software prerequisites

| Tool | Verified version | Notes |
|---|---|---|
| Python | **3.12.3** | 3.10+ should work; 3.12 is what was tested |
| Node.js | **24.19.0** | 20+ should work |
| npm | 11.17.0 | |
| git | 2.33.0 | only needed to clone |

**No CMake, no CUDA Toolkit, and no C++ compiler are required.** Every native
dependency installs from a prebuilt wheel. This is a deliberate constraint —
the reference machine has none of them.

---

## 2. Dependency installation

### 2.1 Backend

```bash
cd backend
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

`requirements.txt` is fully pinned and every entry is annotated with its
licence. All are **green tier** per `plan.md` §2.1 (MIT / Apache-2.0 / BSD /
PSF). There is no copyleft in the linked dependency graph.

### 2.2 Backend — optional model layer

The LLM report layer (C24) and embeddings (C18) need `llama-cpp-python`. PyPI
ships only an sdist, which requires CMake + MSVC; use the **prebuilt wheel
index** instead.

**With an NVIDIA GPU (recommended):**

```bash
pip install llama-cpp-python --only-binary=llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

# The CUDA wheels bundle ggml-cuda.dll but NOT the CUDA runtime itself.
# On a machine with no CUDA Toolkit, supply it from PyPI:
pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

> ⚠️ **Windows DLL search path.** Python 3.8+ ignores `PATH` when resolving an
> extension module's dependencies, so `llama.dll` will not find
> `cudart64_12.dll` even once the packages above are installed.
> `app/ai/llm.py` registers the `nvidia/*/bin` directories via
> `os.add_dll_directory()`, which is enough on most systems. On the reference
> machine it was **not**, and the reliable fix was to copy three DLLs next to
> `llama.dll`:
>
> ```powershell
> $lib = ".\.venv\Lib\site-packages\llama_cpp\lib"
> $nv  = ".\.venv\Lib\site-packages\nvidia"
> Get-ChildItem $nv -Recurse -Filter *.dll |
>   Where-Object { $_.Name -match "cudart64_12|cublas64_12|cublasLt64_12" } |
>   ForEach-Object { Copy-Item $_.FullName $lib -Force }
> ```
>
> Verify with `python -c "import llama_cpp; print(llama_cpp.__version__)"`.

**CPU only** (slower, and it competes with the ~3 GB of free RAM — see §8):

```bash
pip install llama-cpp-python --only-binary=llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

**Optional — C26 entailment verification** (adds ~2 GB of disk, ~1.6 GB RAM
while loaded):

```bash
pip install -r requirements-ml.txt   # torch (CPU) + transformers
```

Skipping it is safe: `app/ai/entailment.py` reports itself unavailable and
`report.py` leaves entries `unverified`. **Silence is never reported as
verification.**

### 2.3 Frontend

```bash
cd frontend
npm install
```

---

## 3. Model download & setup

```bash
cd backend
python scripts/download_models.py --list   # show the plan, download nothing
python scripts/download_models.py --all    # ~4.9 GB
```

Omit `--all` to fetch only the two selected models (~3.1 GB) and skip the
eval-only fallbacks.

The script writes `models/REGISTRY.toml` with the model-card URL, SHA-256, size
and retrieval date for each file, as `plan.md` §2.4 requires.

| Component | File | Source | Licence | Size |
|---|---|---|---|---|
| C24 report LLM | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | [unsloth/Qwen3-4B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) · card: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache-2.0 | 2.50 GB |
| C24 fallback | `Qwen3-1.7B-Q4_K_M.gguf` | [unsloth/Qwen3-1.7B-GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) | Apache-2.0 | 1.11 GB |
| C18 embeddings | `Qwen3-Embedding-0.6B-Q8_0.gguf` | [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | Apache-2.0 | 0.64 GB |
| C18 fallback | `bge-m3-Q8_0.gguf` | [gpustack/bge-m3-GGUF](https://huggingface.co/gpustack/bge-m3-GGUF) · card: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | 0.61 GB |
| C26 entailment | downloaded on first use by `transformers` | [MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | MIT | ~1.7 GB |

Verify the model loads and generates schema-valid JSON:

```bash
python scripts/smoke_llm.py          # add --cpu to force CPU
```

Expected on the reference machine: load in ~6 s, generation at **~12 tok/s**,
and `schema enforcement: OK`.

---

## 4. Configuration

All settings live in `backend/app/config.py` with `DOCDIFF_`-prefixed
environment overrides. Nothing must be set for the system to run — the defaults
are the plan's defaults. The ones you are most likely to change:

| Variable | Default | Purpose |
|---|---|---|
| `DOCDIFF_LLM_ENABLED` | `1` | Set `0` for deterministic-only operation |
| `DOCDIFF_LLM_MODEL_PATH` | auto-discovered in `models/` | Explicit GGUF path |
| `DOCDIFF_LLM_N_GPU_LAYERS` | `-1` (offload everything) | `0` forces CPU |
| `DOCDIFF_LLM_N_CTX` | `8192` | Lower to `4096` if VRAM is tight |
| `DOCDIFF_LLM_BATCH_CHANGES` | `6` | Changes per generation request |
| `DOCDIFF_NLI_ENABLED` | `1` | Set `0` to skip C26 even if torch is present |
| `DOCDIFF_EMBEDDING_PROVIDER` | `qwen3-0.6b` | or `bge-m3` |
| `DOCDIFF_MODELS_DIR` | `<repo>/models` | |
| `DOCDIFF_CORPUS_DIR` | `<repo>/real_world_corpus` | |
| `DOCDIFF_MAX_PAGES` | `1000` | Over-limit ⇒ `DOCUMENT_TOO_LARGE` |
| `DOCDIFF_TAU_BLOCK` / `DOCDIFF_TAU_MOVE` | `0.55` / `0.85` | Aligner and move thresholds |
| `DOCDIFF_COLUMN_GUTTER_PT` | `6.0` | See `plan.md` §4.1.5 — must stay low |
| `DOCDIFF_MAX_TED_NODES` | `100` | **Lowered from the design's 500 — see §7.2** |
| `DOCDIFF_FOLD_HYPHENS` | `1` | Fold intra-word hyphens in the comparison key (§9.3 item 2) |
| `DOCDIFF_PDF_TABLES_ENABLED` | `1` | C16 pdfplumber table extraction; ~10× slower than the text path |
| `DOCDIFF_TABLE_MAX_PAGES` | `40` | Page bound for table extraction |
| `DOCDIFF_IMAGE_EMBED_ENABLED` | `1` | C17 stage 2 (DINOv2); needs `requirements-ml.txt` |
| `DOCDIFF_IMAGE_REGION_MIN_AMPLITUDE` | `50.0` | C17 edit-vs-recompression threshold (§9.3 item 7) |
| `DOCDIFF_POLICY_CORPUS_DIR` | `<repo>/policy_corpus` | C23 playbooks; absent by default and that is supported |
| `DOCDIFF_RAG_TOP_K` | `5` | Policy chunks retrieved per change |

Frontend: `VITE_API_BASE` (default empty; the Vite dev server proxies `/v1` to
`http://127.0.0.1:8000`).

---

## 5. Starting the system

**Terminal 1 — backend:**

```bash
cd backend
.\.venv\Scripts\Activate.ps1          # or source .venv/bin/activate
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

- API: <http://127.0.0.1:8000/v1/health>
- OpenAPI docs: <http://127.0.0.1:8000/docs>

**Terminal 2 — frontend:**

```bash
cd frontend
npm run dev
```

- UI: <http://localhost:5173>

`GET /v1/health` reports which optional layers are actually live, deliberately
rather than reassuringly:

```json
{
  "status": "ok", "version": "0.4.0",
  "profiles": ["balanced", "legal", "technical", "code", "visual"],
  "ai_layer": "available",
  "llm_model": "Qwen3-4B-Instruct-2507-Q4_K_M",
  "embedding_model": "qwen3-0.6b",
  "entailment": "unavailable"
}
```

---

## 6. Verifying it works

### 6.1 The sample comparison run

```bash
cd backend
python scripts/verify_end_to_end.py
```

This compares the corpus's highest-value graded pair — `contracts/ca_gtc_2006-03.pdf`
→ `ca_gtc_2007-03.pdf`, which the corpus README records as differing by a
handful of hand-verifiable changes.

**Expected output** (actual run, 2026-08-12):

```
A: ca_gtc_2006-03.pdf
B: ca_gtc_2007-03.pdf
profile: legal

--- deterministic pass (0.2s) ---
changeset_id: cs_e62b334ef3b4cf33ab8ef4ac
similarity:   0.9847  (Highly similar with minor modifications)
  components: T=0.976 R=1.000 E=n/a F=1.000
changes:      5 total, 5 material
  by type:    {'delete': 1, 'insert': 1, 'replace': 3}
metadata:     5 field differences

first 3 changes:
  [chg_0000] delete    before: GTC 306
  [chg_0001] insert    after:  GTC 307
  [chg_0002] replace
    before: contained in the document CCC 1 005 are hereby incorporated by reference...
    after:  contained in the document CCC 3 07 are hereby incorporated by reference...

--- AI enrichment ---
model: Qwen3-4B-Instruct-2507-Q4_K_M   elapsed: 96.5s
entries: 5  batches: 1  validation failures: 1
risk distribution: {'medium': 4, 'low': 1}
```

What to check:

- **Similarity ≈ 0.98** — two adjacent editions of the same standing contract.
- **5 changes**, all real: the form-number bump (306→307) and the incorporated
  document reference (CCC 1005 → CCC 307). No phantom formatting churn.
- **`E=n/a`** — the semantic component is only computed when embeddings run; its
  weight is redistributed (`design_document.md` §4.7.1).
- **The deterministic pass finished in 0.2 s, before enrichment started.** That
  ordering is the two-phase contract, and it is the property to check first if
  anything looks wrong.

Run `--no-ai` to skip the model layer, or `--pair A B` for any other pair.

### 6.2 Through the UI

1. Open <http://localhost:5173>
2. Upload `real_world_corpus/contracts/ca_gtc_2006-03.pdf` and `ca_gtc_2007-03.pdf`
3. Choose the **legal** profile → Compare

The **Changes**, **Similarity** and **Metadata** tabs populate within a second.
The **AI report** tab shows a spinner and fills in ~90 s later. If the model
layer is off, that tab explains itself and the other three are unaffected —
that is the designed behaviour, not a failure.

### 6.3 The overlay view (FE-3.1)

The **Original / Text** toggle at the top right of the results screen switches
between the two diff presentations. **Original** is the overlay: both PDFs
rendered by pdf.js at their real layout, with highlight rectangles drawn over
exactly the words that changed — deletions red on the left, insertions blue on
the right. **Text** is the reflowed side-by-side view, and it is the only option
for formats with no fixed layout (DOCX, Markdown, code).

The overlay is the mode that preserves the document: columns, fonts, tables and
pagination stay as the author laid them out, because the page really is the page.

Rectangles are computed by `app/diff/render.py::highlight_rects`, which projects
a changed character range onto the per-word boxes the PDF parser records
(`attrs["words"]`). They are emitted in **PDF user space** — origin bottom-left —
and the viewer flips and scales them by the same factor pdf.js used to raster the
page, so a highlight stays welded to its glyphs at any zoom.

Two deliberate properties, both tested in `tests/test_render.py`:

- **One rectangle per word, then merged per line.** A changed run that wraps a
  line — or crosses a column — is not a rectangle; its bounding box would paint
  over text that did not change. Runs merge into a continuous band only along a
  single line, and only across gaps no wider than a space.
- **No word boxes ⇒ no rectangles.** DOCX, Markdown and code have no page to
  overlay onto; the viewer falls back to text mode rather than receiving
  fabricated coordinates.

Verify on the graded pair (§6.2 steps 1–3, then leave the toggle on
**Original**). Expected, and confirmed by an actual run on 2026-08-13:

```
4 pages each · 5 changes · 8 highlight rectangles (4 per side)

  1 of 5   p1  GTC 306            -> GTC 307            (header)
  3 of 5   p2  "CCC 1005"         -> "CCC 307"          + inserted "this"
  5 of 5   p4  S:\...\GTC-306.doc -> GTC-307.doc        (footer)
```

`n` / `p` step through changes; both panes jump to the change and the selected
highlight gains an outline. The strip between the panes is the **change map** —
change density across the whole document, so a reviewer can see that everything
happened in one section without scrolling to find out. **Scroll lock** ties the
two page stacks proportionally; an explicit `n`/`p` jump overrides it while the
jump animates (see §9.4 item 2).

### 6.4 API smoke test

```bash
curl http://127.0.0.1:8000/v1/health

curl -X POST http://127.0.0.1:8000/v1/comparisons \
  -F "file_a=@real_world_corpus/contracts/ca_gtc_2006-03.pdf" \
  -F "file_b=@real_world_corpus/contracts/ca_gtc_2007-03.pdf" \
  -F "profile=legal"
# -> 202 { "job_id": "cmp_...", "status": "queued", ... }

curl http://127.0.0.1:8000/v1/comparisons/<job_id>
curl http://127.0.0.1:8000/v1/comparisons/<job_id>/report
```

---

## 7. Running the test suite

```bash
cd backend
python -m pytest tests -q                    # full suite — 233 tests, all passing
python -m pytest tests -q -m "not slow"      # skip the TED latency gate
python -m pytest tests/test_ai_layer.py -v   # hallucination controls only
python -m pytest tests/test_corpus_mutations.py tests/test_table_diff.py \
                tests/test_images.py tests/test_classifier.py \
                tests/test_weights.py tests/test_rag.py -q   # the six new components
```

Corpus-dependent tests skip cleanly when `real_world_corpus/` is absent.

### 7.1 Benchmarks and evaluations against `real_world_corpus/`

```bash
python scripts/bench_t1.py           # C31 T1 suite     -> benchmarks/t1_synthetic.md
python scripts/eval_embeddings.py    # C18 head-to-head -> benchmarks/c18_embeddings.md
python scripts/bench_ted.py          # C14 latency gate -> benchmarks/c14_structure_diff.md
python scripts/train_classifier.py   # C20 fit+calibrate-> benchmarks/c20_classifier.md
python scripts/fit_weights.py        # C22c weights     -> benchmarks/c22_weights.md
python scripts/diag_align.py         # parser/aligner diagnostic on 4 corpus pairs
python scripts/diag_nullpairs.py     # prints every false positive on null pairs
python scripts/verify_end_to_end.py  # full pipeline
```

**T1 result (150 pairs generated from 5 corpus seeds):**

| change type | precision | recall | F1 |
|---|---|---|---|
| insert | 1.000 | 1.000 | 1.000 |
| delete | 1.000 | 1.000 | 1.000 |
| move | 1.000 | 1.000 | 1.000 |
| format_only | 1.000 | 0.980 | 0.990 |
| replace | 1.000 | 0.962 | 0.980 |

| gate (`plan.md` §6.2) | target | measured | verdict |
|---|---|---|---|
| system micro-F1 | ≥ 0.99 | **0.9910** | PASS |
| worst per-type F1 | ≥ 0.95 | **0.9804** (replace) | PASS |
| false positives on null pairs | **0** | **0** across 30 | PASS |

Read §9.2 before quoting these: they are measured against a synthetic edit
vocabulary, and they are not the T2-based accuracy claim `plan.md` G2 asks for.

**C18 result (measured, 60 aligned clause pairs from the CA GTC edition ladder):**

| model | dim | cos (equivalent) | cos (unrelated) | separation | negation cos | embed/s |
|---|---|---|---|---|---|---|
| **qwen3-0.6b** | 1024 | 0.9250 | 0.4162 | **0.5089** | 0.9051 | 7.7 |
| bge-m3 | 1024 | 0.9187 | 0.4827 | 0.4360 | 0.8526 | 23.8 |

**Winner: Qwen3-Embedding-0.6B**, confirming `plan.md` §4.4's desk selection on
our own numbers. BGE-M3 is ~3× faster and remains the fallback.

> **These are not accuracy numbers.** `plan.md` §6.2 gates C18 on Spearman ρ ≥
> 0.80 over a **T2** clause-similarity set. T2 does not exist — no file in the
> corpus carries change annotations, which `plan.md` §6.1 already records as a
> gap, and building it needs 500 pairs × 2 annotators. What is reported above is
> a zero-labelling-cost *discrimination* proxy. **The C18 gate is unmeasured,
> not met.**
>
> The `negation cos` column is the useful finding: both models place
> "shall indemnify" and "shall **not** indemnify" at ~0.85–0.91 cosine. That is
> the documented §4.4.4 weakness, measured, and it is the evidence that C19's
> deterministic negation override is load-bearing rather than belt-and-braces.

### 7.2 C14 result — a decision gate that fired

`scripts/bench_ted.py` measured `zss` against the `plan.md` §4.3 budget
(p95 < 500 ms):

| nodes/side | p50 | p95 | within budget |
|---|---|---|---|
| 100 | 434 ms | 495 ms | yes |
| 250 | 2 621 ms | 2 676 ms | **no** |
| 500 | 13 435 ms | 14 118 ms | **no (28× over)** |

The gate's literal trigger was met at the design's proposed 500-node bound.
`plan.md`'s prescribed remedy is an **APTED JVM sidecar over gRPC**, which this
execution phase cannot take: deployment tooling is out of scope, no JVM is
installed, and `plan.md` A5 assumes no JVM expertise.

**Resolution: `MAX_TED_NODES` lowered 500 → 100.** This is the design's own
mechanism, not a workaround — `design_document.md` §4.2.3 step 3 already
specifies bounding each subtree pair and degrading to a greedy label match with
`structure_diff_degraded: true`. It trades exactness on unusually large
*unanchored* segments for a hard latency ceiling, and it degrades loudly.
APTED stays on the roadmap. Recorded in `benchmarks/c14_structure_diff.md`.

---

## 8. Deviations from `plan.md`

Every substitution, with its reason. Nothing here was changed silently.

### 8.1 Forced by hardware (Step 0 → `docs/system_profile.md`)

| `plan.md` | Implemented | Why |
|---|---|---|
| **Qwen3-32B AWQ-4bit** (C24) | **Qwen3-4B-Instruct-2507 Q4_K_M** | 32B AWQ needs ~20 GB VRAM; this machine has **4 GB**. Q4_K_M is the largest quantization holding weights *and* an 8K KV cache on-device. |
| **vLLM** | **llama.cpp** (`llama-cpp-python` 0.3.34) | vLLM has no Windows build and requires a CUDA Toolkit. |
| **XGrammar `guided_json`** | **llama.cpp GBNF grammar** compiled from the same JSON Schema | Identical guarantee — the grammar constrains *decoding*, so malformed output is unrepresentable, not merely discouraged. |
| vLLM automatic prefix caching | llama.cpp prompt-prefix reuse | Same idea, same constraint: the system prefix must be byte-identical and first. `report.py` logs its hash so a silent invalidation is visible. |
| vLLM continuous batching | sequential generation | Throughput only; single-GPU, single-user machine. |
| **Qwen3-Embedding-4B** (C18 GPU tier) | **Qwen3-Embedding-0.6B** (the plan's own **CPU tier**) | The 4B tier cannot co-reside with C24 in 4 GB. `plan.md` §4.4/§4.7 already specifies this degraded profile; this machine *is* it. |
| Qwen3-8B for C26 verification | DeBERTa-v3-large-MNLI (the plan's own C26 pick), optional | 8B does not fit; the plan's own reasoning — a purpose-built NLI encoder beats a generative judge for a 3-class decision — applies unchanged. |

### 8.2 Forced by the "no packaging/deployment tooling" scope

| `plan.md` | Implemented | Why |
|---|---|---|
| **PostgreSQL + pgvector** | in-process storage, numpy exact search | No DB server may be provisioned. `design_document.md` §4.4.5 argues the vector store need only do exact search over a few thousand comparison-scoped, ephemeral vectors — nothing depends on ANN. |
| **Redis / Valkey Streams** (C28) | `ThreadPoolExecutor` job runner | Same reason. Stage boundaries and the idempotency contract of §8.2 are preserved in `pipeline.py`. |
| Docker, Helm, K8s, CI, SBOM | not built | Explicitly excluded from this phase. The licence *policy* is still enforced by hand in `requirements.txt`, which annotates every entry. |
| TanStack Router, MSW, Playwright, i18next | not used | The UI is two screens; a router was overhead. `openapi-typescript` generation (FE-API-1) needs the CI this phase excludes, so `src/api/types.ts` is hand-written and `npm run typecheck` is the guard. |

### 8.3 Resolved open questions

- **OQ-1 — does pypdfium2 expose per-span font name and size?** `plan.md` marks
  this **blocking**, and R2 as schedule-critical. **Answer: yes.**
  `backend/probe_oq1.py` returns font name, size, weight and flags per character
  via `FPDFText_GetFontInfo` / `GetFontSize` / `GetFontWeight`. No fallback to
  pdfplumber for the style path is needed. **R2 is closed.**
- **OQ-2 — zss or APTED?** Answered empirically; see §7.2.
- **OQ-8 — which four code languages?** Python / Java / JavaScript / **C#** all
  confirmed present and tested in `tree-sitter-language-pack`.

### 8.4 Defects found and fixed during execution

Recorded because each was found by running against the real corpus, and each is
the kind of thing `plan.md` §6.1 predicted the corpus would expose:

1. **PDF text extraction was dropping spaces and shredding blocks.** Median
   block length on `contracts/` and `regulations/` was **26 characters**, with
   blocks consisting of nothing but punctuation (`'. , , , ,'`) and words welded
   together (`'CAshortstoryshortessay'`). Three causes, all fixed in
   `app/parsers/pdf.py`:
   - line grouping matched on box *top*, which splits commas onto their own line
     → replaced with vertical-**overlap** grouping;
   - PDFium's generated spaces have no char box and were being dropped;
   - many corpus PDFs emit **no space glyphs at all**, positioning words by
     displacement → spaces are now inferred from horizontal gaps, with a
     **per-line adaptive threshold** (a fixed em fraction produced
     `'A P P R O V A L'` on tight-box producers).

   Median block length went **26 → 90 characters** and aligned-pair counts rose
   several-fold. Residual artifacts remain — see §9.

2. **C24 schema allowed empty `evidence_quotes`.** Marking the field `required`
   only forces it to be *present*; the model satisfied that with `[]`, and
   **5 of 5 entries failed Layer 2 grounding** on the first real run. Adding
   `minItems: 1` makes an unquoted entry unrepresentable by the grammar.
   Failures dropped 5 → 1.

3. **Fixed token budget truncated multi-change batches.** A 1400-token cap cut
   a 5-entry generation mid-JSON. The budget now scales with batch size and
   retries once at double.

4. **Grounding validator rejected correct arithmetic.** Real Qwen3-4B output
   said "+15 days" for a 30→45 day change; 15 is not in the evidence. The check
   now allows two-operand difference, sum, ratio and percentage — deliberately
   no wider, or it starts matching arbitrary numbers by coincidence.

5. **AST diff double-reported nested changes.** A changed method body also
   changed its enclosing class's body hash, yielding both `Service.deliver
   body_changed` and `Service body_changed`. Ancestors are now suppressed when a
   nested declaration already accounts for the edit.

---

## 9. Known limitations

**Accuracy claims.**

- The headline `plan.md` §6.2 gates — micro-F1 ≥ 0.99 at IoU 0.5, per-type F1 ≥
  0.95 — are **not measured**, because they require the T1 synthetic corpus
  (5 000 mutated pairs) and the T2 expert-annotated set (500 pairs × 2
  annotators). Neither exists. **No accuracy number in this repository should be
  presented as meeting the plan's accuracy bar.**
- `real_world_corpus/` carries **no change annotations**, so it measures
  *precision and input diversity, not recall* — as its own README states.

**Not implemented in this phase.** These are `plan.md` components with no code
yet; the pipeline runs without them and does not pretend otherwise:

| ID | Component | Status |
|---|---|---|
| — | Export to PDF/DOCX/JSON, WebSocket streaming | not implemented |
| — | pdf.js overlay view (FE-3.1) | **implemented** — see §6.3 |
| — | CodeMirror code-diff view (FE-3.2) | not implemented; code renders as text |
| — | AI-report confidence calibration | C20's classifier confidence is isotonically calibrated; the **LLM's** self-reported `confidence` is not |
| — | Multi-column reading order on dense govinfo layouts | implemented, but see the residual defect in §9.5 |

### 9.1 The six components added after the first pass

`C16, C17, C20, C22c, C23, C31` were built in a second pass. Each has tests and
a recorded benchmark; each is summarised here with the honest reading of its
numbers.

| ID | Component | Where | Measured result |
|---|---|---|---|
| **C31** | Synthetic mutation engine + T1 | `app/corpus/`, `scripts/bench_t1.py` | **micro-F1 0.9910**, worst type 0.9804, **0 false positives on 30 null pairs** |
| **C16** | Table diff, two-stage grid alignment | `app/diff/tables.py` | Column/row insertion costs **one** change, not one per cell; 13 tests incl. a `tax_forms/` corpus run |
| **C17** | Image cascade (pHash → DINOv2 → SSIM) | `app/images.py` | **0% recompression false positives**, **100% genuine-edit recall** |
| **C20** | Calibrated change classifier | `app/classifier.py` | accuracy 0.839; **ECE 0.086 → 0.019** after isotonic calibration (gate ≤ 0.05) |
| **C22c** | Weight fitting | `app/weights.py`, `scripts/fit_weights.py` | out-of-fold ρ **0.748 ± 0.162** (5 grouped folds); full ablation reported |
| **C23** | Hybrid policy RAG | `app/ai/rag.py` | BM25 + dense + RRF; **cold start verified** — zero corpus is a supported state |

Regenerate any of them:

```bash
python scripts/bench_t1.py --pairs 150        # C31 -> benchmarks/t1_synthetic.md
python scripts/train_classifier.py --pairs 300  # C20 -> benchmarks/c20_classifier.md
python scripts/fit_weights.py --pairs 24        # C22c -> benchmarks/c22_weights.md
```

### 9.2 What the new numbers do and do not say

**T1 (0.9910 micro-F1) is a real result, against a synthetic edit vocabulary.**
Recall is recall *against the mutators C31 defines* — insert, delete, replace,
move, format, numeric, negation — not against the distribution of edits real
revisions contain. The null-pair column is the more valuable half: those pairs
are reflowed or producer-swapped versions of identical content, so every
reported change is a false positive by construction, and **0 across 30 pairs**
is a precision result that needed no labelling.

**C22c validates the machinery, not the weights.** §4.7.3 asks for pairwise
ordinal judgments from 3+ domain experts; none exist. The oracle used instead is
the mutation log — fewer and lighter edits rank closer to the original. That
oracle is close in spirit to what component **T** already measures, which is
exactly what the ablation shows: removing T costs 0.363 ρ while removing R, E
and F each cost under 0.015. The honest reading is *the oracle is T-shaped*, not
*R/E/F are worthless*. The shipped default therefore remains the reviewed
`balanced` profile from §4.7.2, not the fitted vector — a weight vector fitted
to a synthetic oracle should not silently displace a human-reviewed one.
`plan.md` §6.2's C22 gate (out-of-fold ρ ≥ 0.85 against **human** ranking) stays
**unmeasured**.

**C20's accuracy is on the mutator's label distribution**, so it measures
separability of the C19 signal vector, not agreement with expert judgment. The
calibration result stands on its own though: ECE fell 4.5× and was fitted on a
held-out split, never on training predictions.

**C17's gates were measured on synthetic charts**, not on corpus imagery — the
corpus PDFs are overwhelmingly text. The re-encode/edit separation it relies on
(region amplitude 30 vs 80) is wide, but a photographic corpus would test it
harder.

### 9.3 Defects found and fixed during this pass

Each was found by running against the corpus, and each is the kind the corpus
exists to surface:

1. **Font canonicalization ordering.** `NimbusRomanPSMT` canonicalized to
   `nimbus`, because the style-suffix stripper consumed `roman` — a word that is
   both a style and part of a family name — before the family lookup ran. So
   `NimbusRoman` and `TimesNewRoman`, two vendor names for one typeface, mapped
   differently and **284 phantom format changes** appeared on cross-producer
   pairs. Fixed by looking up the family before *and* after suffix stripping,
   and by preferring the longest matching prefix.
2. **Hyphen folding.** A revision that reflows can wrap at a pre-existing hyphen
   (`time-stamped` → `time-\nstamped`); repair then joins it to `timestamped`
   while the unreflowed side still reads `time-stamped`. Soft and hard hyphens
   are not distinguishable from text alone, so both sides now fold intra-word
   hyphens in the comparison key. Trade-off stated at
   `app/normalize.py::fold_intraword_hyphens`: `re-sign` and `resign` compare
   equal. Disable with `DOCDIFF_FOLD_HYPHENS=0`.
3. **Control characters.** `\x02` (a mis-decoded soft hyphen) survived
   normalization in `statutes/` and `regulations/`, making reflowed
   content-identical pairs report changes.
4. **Semantic component E was measured over the wrong population.** It averaged
   cosine over *changed* pairs only, which answers "how different are the parts
   that differ" — near-constant across documents. §4.7.1 defines it over **all
   aligned pairs**, length-weighted, with unmatched blocks contributing 0. On the
   verification pair this moved E from 0.877 to 0.996.
5. **A sampling bug in my own benchmark.** Null pairs fired at `i % 5 == 4`
   while seeds rotated at `i % len(seeds)`; with five seeds those are in
   lockstep, so **every null pair came from one document** and the precision gate
   silently covered a fifth of the corpus. The headline 1.0 it produced was not
   real. Fixed, and the corrected run exposed defect 1.
6. **Stage-1 hashing swallowed real edits.** A pHash threshold generous enough
   to absorb JPEG re-encoding (Hamming 4–5) also absorbed a genuine chart edit
   (Hamming 6), costing 20% of edit recall. Stage 1 now answers only
   "the same picture"; stage 3 decides the rest on region amplitude.
7. **Global SSIM cannot separate re-encode from edit.** A heavy re-encode scores
   worse globally than a small real edit, so thresholding the score trades one
   failure for the other (30% FP against 80% recall). Decision moved to
   per-region *amplitude* and *fill ratio*: compression damage is diffuse and
   sparse, an edit is concentrated and dense.
8. **Cross-validation was pooling incomparable predictions.** Out-of-fold rows
   from five independently-fitted weight vectors were ranked together, so the
   pooled ρ measured weight instability rather than generalisation — it sat
   below every individual fold, and every ablation appeared to improve it. The
   headline is now the mean of per-fold ρ.
9. **The mutation engine targeted blocks the differ ignores.** Once C16 began
   emitting `TABLE` blocks from pdfplumber, mutations landed in them; the text
   path excludes tables by design, so T1 `replace` recall fell 0.96 → 0.90 for
   no real reason.

### 9.4 Defects found by running the overlay view

Both were found the only way they could be — by opening the built UI and
pressing the navigation key, not by a passing test suite. Recorded because the
first one is a good illustration of a bug that typechecks, renders correctly,
and is still completely broken.

1. **`n` / `p` never left the first page.** The change counter advanced to
   "4 of 5" while both panes sat on page 1. `scrollToRow` positioned the pane
   using `el.offsetTop` on the highlight element — but a highlight is absolutely
   positioned inside its page, so its `offsetParent` is that page div, and
   `offsetTop` measures the offset *within the page* (~75 px), never the position
   in the page stack. Every jump therefore landed near the top of the document.
   The fix positions off the **page** element instead, via
   `getBoundingClientRect` deltas against the scroll container, plus the rect's
   flipped y within that page. That also fixes the lazy-render case the old code
   could not handle at all: pages raster on demand, so a highlight on page 200
   does not exist yet when the jump is requested — but the page placeholder does,
   and it already has the correct height.
2. **Scroll lock fought the jump it was supposed to follow.** Scrolling both
   panes to a change makes each pane's scroll event proportionally re-sync the
   other, dragging both off the target. Explicit navigation now suspends the lock
   while the smooth scroll animates. It is suspended **only when both sides have
   a highlight** — for a pure insert or delete one pane has nothing to scroll to,
   and proportional sync is exactly what should carry it.

`tests/test_render.py` gained seven cases covering the rectangle projection
(`highlight_rects`): word-range targeting, per-line merging, the line-wrap and
wide-gap cases that must *not* merge, kind filtering, the no-geometry fallback,
and a corpus assertion that every emitted rectangle is non-degenerate and inside
its page. The two frontend defects above are **not** covered by an automated
test — this phase has no frontend test runner (`plan.md` FE tooling is out of
scope, §8.2), so `npm run typecheck` plus the manual §6.3 walkthrough is the
guard.

### 9.5 Residual quality issues

- PDF space inference is heuristic. After the §8.4 fix, occasional artifacts
  remain on tight-tracking producers — e.g. `'1 . APPROVAL'`, `'§ 1 1 .1'`.
  This is a bounded-optimization candidate (`plan.md` §6.4), not a fixed defect.
- Scanned PDFs are rejected by design (`design_document.md` §1.5). Expect this
  to be the most common user complaint (`plan.md` R11).
- The 4B model produces shorter, blunter analysis than the frontier model the
  design assumed. `plan.md` R1 anticipates exactly this, and the deterministic
  risk floor (C27) is what bounds the consequence: **the model can raise risk,
  it cannot lower it below the rule floor** — enforced in code and tested.
- Two differences the viewer deliberately does not mark, because normalisation
  folds them before the comparison (§9.15 measures them at 1–3 glyphs per
  contract pair; Draftable marks both): an intra-word hyphen (`non-` against
  `non`, see §9.9 for what un-folding costs) and straight-versus-curly quotes or
  dash variants. Changing either is a normalisation policy decision with a
  measurable false-positive cost on reflowed pairs, not a bug. Note the
  distinction §9.15 had to make the hard way: a glyph present in **both**
  documents in different forms is a fold, while a glyph present in only one was
  an offset-mapping defect, and it was fixed rather than declared a fold.

### 9.6 Defects found by comparing against Draftable

Run on `research_papers/bert_v1.pdf` → `bert_v2.pdf` (14pp → 16pp, two-column
pdfTeX) against the same pair in Draftable. The corpus README predicted these
files would be the hard case — they are the only LaTeX/pdfTeX documents here —
and every defect below is one the `contracts/` pairs never exposed.

**Fixed.**

1. **Column detection collapsed on any page with a full-width heading.** The
   detector looked for gaps in the *character-midpoint* distribution. A paper's
   title, authors and affiliation span both columns, so they fill the gutter in:
   on page 1 of `bert_v1.pdf` the real gutter measured a **4.2pt** gap — below
   any usable threshold — while the widest gap on the page belonged to the
   rotated arXiv stamp out in the margin. Detection fell back to single-column
   and read straight across the gutter, producing text like
   `'We introduce a new language representa There are two existing strateg'`.
   Replaced with a **run-coverage profile** (`_detect_gutters`): count how many
   text runs cover each x. Four full-width lines cross the gutter against forty
   body lines either side, so it still reads as a deep minimum, and a genuinely
   single-column page still reports none. A gutter must also have a real column
   on *each* side, or the blank right margin of a narrow text block is a gutter.
2. **Line grouping ran page-wide, so the columns re-merged anyway.** Even where
   the gutter was found, lines were grouped across the whole page first, and a
   line in column 1 whose baseline sat within ~1pt of one in column 2 was
   absorbed into it. The greedy builder then stranded the remaining glyphs *by
   height*: `'Transformers. Unlike recent language repre-'` arrived as
   `'T f Ulik l'` followed by `'rans ormers. n e recent anguage repre'`. Lines
   are now regrouped **within each column band**.
3. **Rotated text was chewed into the body.** arXiv stamps the margin with a
   90°-rotated identifier; every glyph sits at its own y, so each was welded
   onto whichever body line overlapped it — blocks began `'8 tion model called
   BERT, which stands for...'`. Rotated runs are now detected from the PDF's own
   character order and kept as their own block, which is also correct: the stamp
   differs between revisions and Draftable reports it too.
4. **Space glyphs carried a degenerate box at the text-object origin** — a point
   ~7pt above the line they belong to — dragging them onto neighbouring lines.
   They now inherit the previous glyph's vertical extent, as generated spaces
   already did.
5. **pdfTeX soft hyphens were invisible to hyphenation repair.** pdfTeX encodes
   the discretionary hyphen through an unmapped font slot and PDFium surfaces it
   as **U+0002**; repair only matched `-`, so `representa\x02\ntion` degraded to
   `representa tion` — a phantom two-word change on every hyphenated line break.
   Decoded to `-` at extraction (the glyph *is* a hyphen: 2.45 × 0.63 pt), which
   also keeps the character count identical for the overlay's word boxes. The
   run now reports **268 and 313 joined line-broken words**.
6. **Relocated sections were unreachable by the aligner.** Anchors are monotonic
   by construction, so a block that moved *across* an anchor can never meet its
   partner inside a segment. bert_v2 moves whole sections into appendices —
   ~40 blocks with a **perfect** counterpart sat at offsets of +104 to +206 —
   and each was reported as a delete plus an unrelated insert. Added a global
   assignment pass over what the segments could not reach, at the same
   `TAU_BLOCK`. Blocks it pairs are marked `relocated`, and the engine reports
   them as moves: an identical text found elsewhere is a move, and the matched-
   pair path would otherwise have discarded it as "genuinely unchanged".
7. **`textual_component` charged whole blocks for one-word edits.** The span of
   a `replace` was the length of the containing block, so with column-sized
   blocks a single reworded sentence billed ~300 tokens. Now the token-level
   edit distance. On the graded `ca_gtc` pair this moved T 0.976 → 0.995 and the
   overall score 0.9847 → **0.9965**.

**Tried and reverted.** An indent-based paragraph splitter, to stop blocks being
column-sized. It made things worse and is worth recording: a paper's abstract
sits in a narrower measure than the body, so every one of its lines looked both
indented *and* preceded by a short line, and the abstract came out as twenty
one-line blocks — which also defeats hyphenation repair, since that works within
a block. Block granularity was not the binding constraint anyway: finer blocks
moved alignment recall 51% → 52%. `tests/test_page_layout.py` keeps a guard
against re-introducing it.

**Still wrong — the honest reading.** After the above, the view renders this
pair correctly: columns, figures and pagination intact, highlights welded to the
right glyphs, 14 vs 16 pages, hyphenation repaired. But:

- **Alignment recall is ~50% of A's blocks on this pair**, against a token
  overlap of 78%. The residue is an **n:m block correspondence** problem that
  1:1 assignment cannot express: v2 merges a run-in heading into its paragraph,
  splits one paragraph into two, and moves a sentence into a neighbouring one.
  Each such case is reported as a wholesale delete plus insert rather than an
  edit — visible in the UI as a fully-highlighted paragraph where Draftable
  shows a few changed words. Draftable reports 662 changes on this pair; we
  report 361, and the difference is mostly this.
- **Similarity reads 0.147 and component T is exactly 0.0**, which is wrong as a
  statement about two revisions of one paper. T saturates because an unaligned
  pair is charged on *both* sides: insert spans (7 259 tokens) plus delete spans
  (5 556) exceed the 12 741-token document. T is therefore hostage to alignment
  recall, and on this pair it pins to zero. **Do not read the similarity score
  on heavily-restructured pairs as meaningful** until n:m alignment lands.
- **148s for a 14-page pair**, dominated by C18 embeddings over ~500 blocks at
  ~7.7 embeddings/s. The deterministic pass is not the cost; the UI shows the
  diff first and this runs behind it, but it is far too slow to leave on.
- The authors line is split at the gutter into two blocks (`'Jacob Devlin
  Ming-Wei Chang'` / `'Kenton Lee Kristina Toutanova'`), because the space
  between the names genuinely straddles it. Both revisions split identically, so
  it aligns and costs nothing — a reading-order nicety, not a diff error.

### 9.7 Closing the n:m gap for *display* — the flat token stream

§9.6's "still wrong" list opens with the n:m block correspondence problem: 1:1
assignment cannot express a split or a merge, so a paragraph v2 re-cut is
reported as a wholesale delete plus insert and renders as a fully-highlighted
paragraph where Draftable highlights a few words. This pass re-ran the same
Draftable comparison, reproduced that finding independently, and fixed the
**display** half of it.

The fix does not make alignment n:m. It adds a second, independent view of the
same question in `app/diff/stream.py`: flatten both documents into one ordered
stream of words carrying page coordinates, diff the streams once, and project
the result back onto whichever block each word came from. A word is then
unchanged if it is unchanged *somewhere* in the other document, however the
blocks around it were re-cut. `render.py` uses it only for blocks the 1:1
aligner left unpaired (`segments_from_ranges`); paired blocks keep the existing
character-level intra-block diff, which is already word-granular.

**Two things had to be got right, and the first one was got wrong first.**

1. **diff_match_patch is the wrong engine for this diff.** It is O(n·d) and the
   BERT streams are 8 819 / 10 219 tokens: 23s for a minimal answer. Worse, at
   its 5s timeout it does not return a *worse* answer, it returns a **degenerate**
   one — all but 49 tokens marked changed. The first implementation shipped that
   silently: every metric moved by a percent or two and the rectangle count was
   byte-identical to the old path, which is what exposed it. Replaced with
   `difflib.SequenceMatcher(autojunk=False)`: same pair in **0.21s**. `autojunk`
   must be off — it discards tokens appearing in >1% of a long stream, i.e.
   exactly the function words that hold prose alignment together.
2. **A sequential diff is order-bound.** It can only call a word unchanged if it
   is unchanged *in the same relative position*, so bert_v2's relocated sections
   still came back as whole-section delete plus insert. A second pass
   (`_suppress_relocated`) clears the change flag on any run of 8 consecutive
   words occurring verbatim in the other document. Eight is what keeps it
   honest: a repeated word means nothing, eight in a row is relocation. Text
   that is genuinely gone does not appear in the other document and is untouched.

**Measured**, holding parsing and the ChangeSet constant and toggling only
`render._stream_ranges` (so this is the effect of the change alone):

| pair | rects off → on | solid-block rows off → on | FP off → on |
|---|---|---|---|
| `bert_v1 → bert_v2` | 9 118 → **5 485** | 346 → **176** | 56 → **2** |
| `ca_gtc 2006-03 → 2007-03` | 8 → 8 | 2 → **0** | 0 → 0 |
| `17USC107 2018 → 2023` | 1 489 → **626** | 57 → **31** | 14 → **0** |
| `35USC101 2018 → 2023` | 362 → **214** | 23 → **13** | 3 → **0** |
| `21CFR11 2019 → 2023` | 498 → **467** | 170 → **155** | 0 → 0 |

"FP" counts one-sided rows longer than 40 characters whose text occurs
**verbatim** in the other document and which were still highlighted — text that
demonstrably did not change being painted as though it had. That is a
self-evident-error count, not an accuracy measurement: it can only find false
positives, never false negatives, and no pair here carries change annotations.
The headline accuracy gates remain unmeasured (§9.2). The graded `ca_gtc` pair
is unchanged at 8 rectangles, which is the point — it had no n:m residue to fix.

**Not fixed, and unchanged by this pass.** The ChangeSet still reports 361
changes on the BERT pair against Draftable's 662, similarity still reads 0.147
with component T pinned at 0.0, and alignment recall is still ~50%. All three
are driven by 1:1 alignment in the *engine*, which this pass deliberately did
not touch — a display projection cannot fix a change record. §9.6's second and
third bullets stand exactly as written.

**Also fixed, found while testing the edge cases.** Identical inputs
short-circuited before the view was built (`pipeline.compare_documents`), so
`/view` answered 409 and the UI reported "the side-by-side view is not available
for this comparison" — a failure message for the correct answer of zero changes.
The short-circuit now builds the view too; every row comes back `equal`. Verified
on `bert_v1` against itself (0 changes, 241 rows, 0 rectangles) and on the
326-page `loc_statutes_vol1` against itself (0 changes, 2 270 rows, 57s).

**UI.** The three parser notices rendered as stacked callouts occupied ~40% of a
709px-tall viewport, pushing the page images below the fold — the one thing a
side-by-side view cannot afford. Collapsed to a single line with a disclosure
toggle (`App.tsx::WarningStrip`).

**Tests.** `tests/test_stream.py` (32) covers the split/merge and relocation
cases directly, both degenerate inputs, the size cap, the fallback-to-block path,
and re-asserts the reconstruction guarantee for the new segment partitioning.
`tests/test_render.py` gains the identical-input view test. Suite: 233 → **266**,
all passing including the `slow` C14 latency gate.

### 9.8 n:m block correspondence in the engine (C10b)

§9.7 fixed how re-segmented text is *displayed*. It said plainly that the change
record, the similarity score and alignment recall were untouched because those
are driven by 1:1 assignment in the engine. This pass closes that.

**What n:m alignment is not.** The obvious implementation — a DP over each gap
between matched anchors, allowing 1:n and n:1 steps — was built first and does
not work. Measured on the BERT pair, the best achievable pooled token-set
similarity across the fourteen unmatched gaps was **below 0.55 in twelve of
them**, because a block split in two shares only part of its vocabulary with
each half and the length-ratio damping in `token_set_similarity` penalises the
mismatch further. No threshold recovers a signal that is not there. The DP was
removed rather than tuned.

**What works.** The signal exists one level down, at the word. The flat token
stream from §9.7 already computes which A words are which B words;
`stream.token_correspondence` now returns *where* each matched word went rather
than only whether it survived, and `align._match_nm` reads that mapping and asks
which blocks those words fall in. A block correspondence induced from a word
correspondence is boundary-agnostic by construction — it does not care whether
the two revisions agree on where a paragraph starts, which is the whole problem.
Blocks are joined into components when they share at least 30% of the smaller
block's tokens (floor of 4), components are made contiguous by absorbing
intervening *unmatched* blocks only, and anything wider than 4 blocks a side is
rejected as a chain of weak links rather than a split.

The order-preserving matcher alone was not enough: it misses everything that
moved, and moved text is most of what needs help. `token_correspondence`
therefore also runs the n-gram index `_suppress_relocated` uses, so a section
relocated into an appendix still maps to its origin.

The pass is additive. Only blocks both 1:1 passes left unmatched take part; a
group that comes out 1:1 is written to `a_to_b` like any other pair, so consumers
that never learn about `Alignment.groups` keep working. `Side.block_ids` has
always been a list, so an n:m change needed no schema change.

**A second, independent defect, found while measuring.** T was not only a
victim of recall. `textual_component` charges a one-sided change its **whole
block**, which is right only if the text is really gone; when it was merely
re-cut or relocated the same text is billed twice, once as a delete and once as
an insert. On the BERT pair that summed to **12 770 charged against a 12 728-token
document** — the numerator exceeded the document, so T clamped to zero and would
have done so however good the alignment got. `_residual_fractions` now discounts
a one-sided span by the share of that block the flat stream says genuinely
differs. The two fixes are independent and are reported separately below.

| pair | | recall | changes | T | overall |
|---|---|---|---|---|---|
| `bert_v1→v2` | before | 49.8% | 361 | 0.000 | 0.119 |
| | + residual discount | 49.8% | 361 | 0.291 | 0.286 |
| | + n:m alignment | **64.3%** | **322** | **0.321** | **0.303** |
| `17USC107 2018→2023` | before | 69.8% | 70 | 0.120 | 0.276 |
| | + residual discount | 69.8% | 70 | 0.639 | 0.573 |
| | + n:m alignment | **77.4%** | **66** | **0.649** | **0.578** |
| `ca_gtc 2006→2007` | before | 99.2% | 5 | 0.995 | 0.997 |
| | + both | 99.2% | 5 | 0.996 | 0.998 |

The graded `ca_gtc` pair moves by 0.001, which is the point: it had no
re-segmentation to recover, so neither fix should touch it. T = 0.321 on the
BERT pair is corroborated independently — the flat stream calls 37% of A's words
and 45% of B's changed, which is the same answer arrived at by a different route.

**Recall has a ceiling, and it is not 100%.** Of the 120 A blocks still
unmatched, 50 share **under 20%** of their words with anything in B: bert_v2's
appendices are genuinely new writing, and refusing to align them is correct. The
reachable ceiling on this pair is roughly 69%; 64.3% is close to it, and the
residue is real content change rather than a matching failure.

**Draftable's 662 was never our 322, and §9.6 was wrong to compare them.**
Draftable's change list is *word-run* level — its panel entries read
`INSERTED "a" +1`, `DELETED "-" -1`, `REPLACED representations → model` — and
several are a single hyphen. Ours is one record per changed block. The
comparable figure is the view's highlighted-run count, now **1 572** across both
sides against Draftable's 662 merged two-sided entries, i.e. the same order once
the units match. Chasing 662 as a block-level target would have meant making the
change record worse.

**Still open.** The structural component R reads 0.0 on the BERT pair, which is
the C14 tree-edit distance and unrelated to either fix here — untouched and still
wrong on heavily restructured pairs. Suite: 266 → **278**, all passing including
the `slow` gate. `tests/test_align_nm.py` pins the recovered shapes, the ones
that must *not* be grouped (one shared word must not weld two blocks), that the
pass is additive, and a corpus-marked recall floor.

### 9.9 The wrong diff surface — reflow reported as content change

Reported from the UI: words whose *position* had changed were marked as edits,
and text that had not changed at all was highlighted. Both were the same defect,
and it was the largest single source of wrong highlighting in the view.

**The diff was running on the wrong string.** `Block.raw_text` is what the author
wrote, wrapped and hyphenated as the page sets it; `Block.text` is the normalised
form — whitespace collapsed, hyphenation joined, typography folded — and on this
corpus it contains **no newlines at all** (0 of 241 blocks). The viewer diffed
`raw_text`. Two revisions of one paragraph wrap at different points, so a
character diff of the raw forms reports every moved line break as an edit.
Dumping the segments of a single row made it unmissable:

```
row 13  DEL: ['-\n', ' ', '-\n', '\n', '\n', ' ', '-\n', '\n', ' ', '\n', ...]
        INS: ['\n', '-\n', ' ', '-\n', '\n', '\n', ' ', '\n', ' ', 'a', ...]
```

Every run is whitespace except the single inserted `a`. **716 of 1 556 highlight
runs on the BERT pair were whitespace-only.**

That explains the second symptom too. §9.6 fix 5 decodes pdfTeX's soft hyphen to
`-` and keeps it *inside* the broken word's bounding box, so marking a `-\n` run
paints a highlight over the whole of a word that never changed.

**The fix is an indirection, not a normalisation of what is shown.** The view now
diffs the normalised text and projects the resulting ranges back onto raw
offsets through an index map recovered by aligning the two strings
(`stream.norm_to_raw_map`), so line wrapping, hyphenation and typography folding
are invisible to the comparison while the reviewer still reads the document
exactly as written. Segments still partition the raw text end to end, so the
reconstruction guarantee is untouched.

**The same bug existed a second time, in the token stream.** `build_block_token_stream`
split `raw_text` on whitespace, so `repre-` and `sentation` were two words in one
revision against `representation` in the other and could never match: 320 of A's
words were line-broken halves and **62% of them came back marked changed**,
against 37% for words generally. It also defeated the relocation n-gram, so a
section that merely moved read as deleted. Tokens are now taken from the
normalised text with their offsets mapped back to raw.

| pair | highlight runs | whitespace-only runs |
|---|---|---|
| `bert_v1 → bert_v2` | 1 556 → **848** | 716 → **23** |
| `17USC107 2018 → 2023` | 382 → **250** | 191 → **64** |
| `ca_gtc 2006 → 2007` | 10 → 10 | 0 → 0 |
| `35USC101 2018 → 2023` | 42 → 42 | 2 → 2 |
| `21CFR11 2019 → 2023` | 246 → 246 | 17 → 17 |

Stream-side: A words recognised unchanged 63% → **68%**, B 55% → **59%**;
line-broken half-words 320 → 53; changes 322 → **311**.

**Checked and cleared:** rectangle merging (`_merge_rects`) was audited as a
possible cause of painting unchanged text — it joins word boxes that sit on one
line within a space of each other. Across the BERT pair it covers **1 unchanged
word in 8 600**, so it is not a contributor.

**Corroboration against the reference.** Row 5 of the abstract now yields
`DEL['representations']` and `INS['a', 'from unlabeled text', 'model']`, which is
item for item what Draftable's own change list shows for that paragraph
(`INSERTED "a"`, `INSERTED "from unlabeled text"`, `REPLACED representations →
model`).

Suite: 278 → **283**. `tests/test_render.py` gains guards that re-wrapping alone
produces no highlight, that hyphenation across a line break is not a change and
draws no rectangle, that a real edit still survives re-wrapping, and a
corpus-marked ceiling of 5% on whitespace-only highlights.

### 9.10 RCA: one phrase, two more causes

Reported: `"where models are required to produce fine-grained output at the
token-level."` on page 1 is marked as a replacement by us and by nothing at all
in Draftable. Traced end to end it turned out to be two independent defects
stacked on the same words.

**Cause 1 — a pairwise diff cannot see outside its own two blocks.**
`bert_v1` breaks that sentence across the page-1 column boundary, so the tail
leads its own block `A[9]` (page 0, column 1). `bert_v2` keeps the sentence
mid-paragraph. `A[9]` is paired with `B[9]`, which begins *"There are two
existing strategies…"* and does not contain the tail, so `inline_segments` marks
the whole phrase deleted; the matching B block marks it inserted. The flat token
stream already knew better — every one of those words came back `op=0`, present
in B — but the stream was only consulted for *unpaired* rows. It now vetoes
paired rows too (`_intersect_ranges`): a range is highlighted only where the
pairwise diff and the whole-document stream agree. Rectangles on
`17USC107 2018→2023` fell 574 → **298**, on the BERT pair 4 881 → **4 277**.

**Cause 2 — `fold_intraword_hyphens` makes a hyphen unmatchable.**
That left one residue, `token-level`, still marked. Normalisation *deletes* an
intra-word hyphen, so A carried the single token `tokenlevel` against B's two
tokens `token` `level`: not a near miss, an impossibility. Two changes to the
stream tokeniser fix it. Punctuation is now its own token (`\w+|[^\w\s]`), so
`level.` no longer fails to match `level`; and a word is split at any hyphen the
*raw* text still shows, making a hyphen equivalent to a space for matching. A
hyphen followed by whitespace is the line-break hyphen of a word broken across
lines and is deliberately left alone — those halves are one word.

Draftable tokenises the same way, which is visible in its own change list:
alongside word entries it carries standalone `INSERTED "-"` and `DELETED "-"`
rows. Stream-side the two changes took A's words recognised unchanged 68% →
**74%** and B's 59% → **64%**.

The phrase now renders in plain black on both sides, matching the reference
exactly. Verified by zooming both viewers on the same line.

**Method note.** The first attempt at cause 2 was written against a test fixture
that set `Block.text` to the raw string, so normalisation never ran and the
fixture could not reproduce the defect it was meant to pin. Tests for anything
that turns on the `text`/`raw_text` distinction have to build blocks through
`normalize_block_text`, as `_pblock`/`_wrapped` now do.

Suite: 283 → **287**, all passing. New guards: punctuation is its own token, a
hyphen matches a space, hyphen splitting keeps raw offsets on the right
characters, and a line-break hyphen is *not* a separator.

### 9.11 C10c — the rotated arXiv stamp, and short-block similarity

Reported: the rotated arXiv stamp in the page-1 margin is highlighted end to
end, where Draftable marks only the version marker and the date.

    A   arXiv:1810.04805v1 [cs.CL] 11 Oct 2018
    B   arXiv:1810.04805v2 [cs.CL] 24 May 2019

**Neither of the two mechanisms already in place could reach it.** The flat
token stream marked *every* token of both stamps as changed, including the
identical `arXiv`, `[`, `cs`, `CL`, `]` — the stamp is a 13-token island between
two very different pages, so the global LCS spends those common tokens
elsewhere, and its longest identical run (`[ cs . CL ]`, five tokens) is below
the eight-token relocation window. With the stream calling everything changed,
the §9.10 veto correctly abstains and the n:m pass has no correspondence edges
to work with.

**The actual cause is one threshold away.** The two stamps are not *paired* as
blocks, so they render as an unrelated deletion and insertion of the whole line.
`token_set_similarity` reads **0.5294** against a TAU_BLOCK of 0.55 — six words a
side, but thirteen tokens once `normalized_token_strings` splits the punctuation,
so two differing dates swamp the overlap. Character similarity on the same pair
reads ~0.68, which is what a reader sees.

`block_similarity` now falls back to character similarity for blocks of at most
**120 characters**. The bound is in characters, not tokens, deliberately: the
first attempt used a token count of 12, which the 38-character stamp already
exceeds at 13 tokens, and any token bound loose enough to admit it would also
admit real paragraphs. The restriction to short blocks is the whole safety
argument — on a paragraph, character similarity is dominated by shared function
words and English letter frequency and would pair anything with anything.

The stamps now pair, and the ordinary pairwise diff gives exactly the reference
result:

    A  equal 'arXiv:1810.'  delete '04805v1'  equal ' [cs.CL] '  delete '11 Oct'  ...
    B  equal 'arXiv:1810.'  insert '04805v2'  equal ' [cs.CL] '  insert '24 May'  ...

| pair | recall | changes | rects |
|---|---|---|---|
| `bert_v1 → bert_v2` | 65.6% → **67.6%** | 317 → 314 | 4 277 → 4 264 |
| `ca_gtc 2006 → 2007` | 99.2% → **100.0%** | 5 → 4 | 6 → 6 |
| `17USC107 2018 → 2023` | 79.2% → **81.1%** | 65 → 64 | 298 → 304 |
| `21CFR11 2019 → 2023` | 96.9% → **97.8%** | 170 → 165 | 444 → 439 |
| `35USC101 2018 → 2023` | 44.0% → 44.0% | 24 → 24 | 190 → 190 |

**One existing test changed, and it is worth being explicit about why.**
`test_semantic_component_absent_in_p1` asserted that E is absent, using
`Content here.` / `Content there.` as its fixture. Those two lines now *pair* —
correctly; two near-identical short lines being reported as an unrelated delete
plus insert is the defect class §9.7–§9.11 exist to remove — and an aligned pair
gets a semantic score wherever an embedding model is configured, so E was no
longer None. The invariant under test (an absent component has its weight
redistributed, not zeroed) is untouched; only the fixture moved, to two
genuinely unrelated lines. A fixture that aligns cannot test an absent E.

Suite: 287 → **290**. New guards: the stamp pairs rather than becoming
delete+insert; it highlights the version and date but not `[cs.CL]`; and blocks
over the character bound do *not* get the fallback, so two unrelated paragraphs
still score below TAU_BLOCK.

### 9.12 Two parser defects and one view defect, from two reported cases

Both reports turned out to be **extraction** faults, not diff faults — the diff
was faithfully reporting a difference the parser had invented. A third defect
surfaced while fixing the second.

*(The report named `attention_v2.pdf`; the corpus pair is
`attention_v1.pdf` → `attention_v5.pdf`, which is what was used.)*

**1. `_group_lines` bounded its search by recency, not by distance.**
`https://www.state.nj.us/treasury/contract_compliance/` came back as
`contract compliance` — underscore replaced by an inferred space — in the 2023
edition only, so it read as an edit against a byte-identical 2021 edition.
PDFium returns the `_` in *both* files with the same box,
`(199.4, 630.8, 204.1, 631.3)`: 0.5pt tall and sitting 6pt below its neighbours.

Characters are sorted by box top, so a short glyph is visited long after the
line it belongs to. Candidates were limited to the three most recently created
lines, and any line whose own top fell in between displaced the real one. The
2023 page carries 131 more glyphs and crossed that threshold; the 2021 page did
not. The underscore became a line of its own, and the 5pt hole it left behind
was filled by space inference.

Candidates are now bounded by vertical distance (`MAX_LINE_LOOKBACK_PT = 40`)
and the *best* overlapping line wins rather than the first acceptable one.

**2. Bridging a rotated run could not span a single-glyph token.**
`[cs.CL]` was reported as inserted on the attention pair. The stamp reads
`arXiv:1706.03762v5 [cs.CL] 6 Dec 2017`, and `_split_vertical_runs` split it
into two blocks — with the `6` dropped into the body entirely, leaving a stamp
that could no longer match v1's.

`steps_vertically` compares consecutive glyphs, and a space carries no usable
advance, so spaces break the chain. Only a *single* broken character was
bridged. `bert_v1`'s `11 Oct` survives because its two digits step vertically
against each other, leaving lone gaps either side; `6 Dec` gives
`space, 6, space` — three in a row. Bridging now spans up to
`VERTICAL_BRIDGE_MAX = 3` characters, guarded by `_same_column` so the wider
gap cannot pull horizontal text into a rotated run.

**3. A B block could be rendered twice.** Fixing (2) exposed it. Alignment is
deliberately non-monotonic — relocation crosses anchors — so a B block can have
a partner later in A. The "emit the insertions that precede this pair" loop
rendered such a block as a spurious insertion and then again beside its partner.
On the attention pair that duplicated the arXiv stamp and **silently broke the
reconstruction guarantee for document B**. B blocks that already have a partner
are now excluded from that loop.

Verified by character accounting across six pairs — rendered characters equal
source characters plus the newlines an n:m group row inserts, **exactly**, on
both sides. (A per-row/per-block list comparison cannot be used once groups
exist, since one row legitimately carries several blocks.)

| case | before | after |
|---|---|---|
| NJ URL | `replace`, 1 rect | `equal`, 0 rects |
| attention stamp | `insert` of the whole stamp + a duplicate row | `replace`: `03762v1`→`03762v5`, `12 Jun`→`6 Dec`; `[cs.CL]` and `2017` equal |
| attention pair | 260 rows, B duplicated | 246 rows, every block once |

**A note on the tests, because the first three attempts were worthless.**
Synthetic fixtures for both parser defects reproduced *nothing* — verified by
running each fixture against the old implementation, which passed. The line
fixture kept all its filler on one merged line, so the recency window never
overflowed; the rotated fixture gave spaces ordinary stepping boxes, when the
real extractor gives a space a **zero-width box inheriting the previous glyph's
y-range** — which is precisely what breaks the chain. The rotated test now
models spaces that way and fails against the old code (2 runs, stray `6`); the
line-grouping test was moved onto the real corpus files, because the trigger is
how one real page's glyphs distribute in y. Any regression test added here
should be run against the unfixed code before it is trusted.

Suite: 290 → **297**.

### 9.13 C24 generation cost — what was measured, and what was worth changing

Enabling the model layer made the cost obvious: 4 changes took ~143s, and
`bert_v1 → bert_v2`'s 314 material changes extrapolate to **~88 minutes**.
Four hypotheses were measured before anything was changed, and two of them were
wrong.

**Ruled out — the GPU is fine.** The first guess was partial offload on a 4 GB
card. It is not: `llama.cpp` reports `offloaded 37/37 layers to GPU`,
`CUDA0 model buffer size = 2375.91 MiB`. Qwen3-4B-Instruct Q4_K_M at ~15 tok/s
is simply what an RTX 3050 Ti Laptop does. There is no offload win available.

> **Half withdrawn by §9.20.** All 37 layers were indeed offloaded, but at 8192
> context with an f16 KV cache that left 169 MiB of margin — quantizing the KV
> cache frees 546 MiB of it, which is what keeps a layer from spilling when
> anything else touches the card. And ~15 tok/s is not what the card does: it is
> what the **GBNF sampler** does. Unconstrained, the same model on the same card
> runs at 38–46 tok/s.

**Ruled out — deduplication.** Repeated edits looked like an easy saving.
Measured across three pairs by hashing `(type, before, after)`: `bert` 314/314
unique, `nj_terms` 58/58, `21CFR11` 156/165. **0–6% duplicates.** Not
implemented.

**Ruled out — prefill tuning.** `n_batch` 512 → 1024 moved 14.7 → 14.8 tok/s on
an 883-token prompt: within noise, because generation dominates at this prompt
size. Kept anyway (it costs nothing and matters once a policy corpus enlarges
prompts) but recorded as noise, not a win.

**Where the tokens actually go**, measured from a real report:

| field | share | ~tok/entry |
|---|---|---|
| `evidence_quotes` | 27% | 58 |
| `impact_analysis` | 21% | 47 |
| `risk_rationale` | 20% | 45 |
| `recommendation` | 12% | 26 |
| everything else | 20% | 39 |

~215 output tokens per change against ~15 tok/s. Cost is linear in changes and
almost entirely *generation*, so the only real levers are fewer tokens or fewer
changes.

**Fixed — the grammar allowed silent under-generation.** `CHANGE_ANALYSIS_SCHEMA`
declares `minItems: 1`, so a constrained model can satisfy a six-change batch by
analysing the first change and stopping. This is not hypothetical: benchmarked
on a four-change batch, **Qwen3-1.7B returned one entry** and 221 tokens, and the
other three degraded to floor-only with nothing in the report to say why.
`prompts.schema_for_batch(n)` now pins `minItems == maxItems == n`, moving the
requirement into the grammar where it is enforced at decode time — the same
argument the module already makes for field types. With it, the 1.7B returns
4/4.

**Fixed — the run was unbounded.** `LLM_MAX_ENRICHED` (default 60) caps how
many changes reach the model, selected by **deterministic risk floor first**,
then document order. The floor is computed for every change regardless and is
exactly the signal for what matters, so the budget is spent on consequence
rather than position; document order is restored within the selection so
section batching still groups neighbours. Deferred changes keep their floor,
are counted in `generation.skipped_for_budget`, and raise an `AI_BUDGET`
warning naming the number and the setting to change. A partial analysis is
never presented as a complete one.

Verified end to end on `nj_terms_2021-12 → 2023-06` with the budget forced to
12: deterministic view at **40s**, `entries_generated: 12`,
`skipped_for_budget: 46`, and **all 58 changes still present in the report** —
46 of them carrying the floor only. The warning read *"46 of 58 material
changes carry the deterministic risk floor only; the model analysed the 12
highest-risk."* The risk distribution across those 58 was 4 high, 6 medium, 48
low, so a budget of 12 already covered every high- and medium-floor change.
That distribution — not a target runtime — is what sets the default at 60.

**Added — prompt prefix reuse** (`LlamaRAMCache`), the llama.cpp counterpart to
the vLLM prefix caching the module header already refers to. Worth ~1–2s per
batch on an 883-token prompt; real but minor, and it only helps multi-batch
runs.

> **Withdrawn by §9.20.** Measured properly, the cache *cost* ~2.6s per
> generation rather than saving time: llama.cpp's prefix reuse is native and
> needs no cache object, while the object saves the entire KV state to RAM after
> every completion. Removed.

**Model choice.** `Qwen3-1.7B-Q4_K_M` is already on disk, SHA-pinned and
Apache-2.0 in `models/REGISTRY.toml` as the C24 head-to-head fallback. With the
schema fix it is now usable — 52.9s against the 4B's 69–72s on the same batch,
**~25% faster**, and fewer output tokens. It is *not* the default: on
contract text a 1.7B produces visibly thinner analysis, and silently trading
analysis quality for speed is the wrong default for a review tool. Switch with
`DOCDIFF_LLM_MODEL_PATH` if the trade is wanted.

**Honest limits.** None of this makes a *small* comparison faster: the 4-change
`ca_gtc` pair still takes ~145s, of which ~60s is the one-time model load and
the rest is generating ~1 300 tokens at ~15 tok/s. The optimisation targets the
large-document case, which was the actual complaint. Getting a small comparison
meaningfully faster needs either shorter outputs — `evidence_quotes` is 27% of
every entry and re-transcribes text the caller already holds, so emitting
offsets instead is the obvious next step — or different hardware.

> **Withdrawn by §9.14.** That last suggestion was wrong: measured on a correct
> payload the model already quotes minimally (~45 characters), and capping quote
> length produced byte-identical output. There is no 27% to recover there.

Suite: 297 → **304**.

### 9.14 The failed verifications were the validator's fault

Every `verification_status: failed` seen since the model layer was enabled came
from the same defect, and none of them were the model's error.

**Number grounding compared spellings, not values.** `_numbers_in` returns the
matched text and membership was tested with `in` on a set of strings, so `'005'`
and `'5'` are different numbers. Both real failures were this:

| evidence | model wrote | verdict |
|---|---|---|
| `the document CCC 1 005 … CCC 3 07` | `1 → 3, 5 → 7` | `5`, `7` "not in the cited evidence" |
| `GTC-3 06.doc … GTC-3 07 .doc` | `6 → 7` | `6`, `7` "not in the cited evidence" |

In both, the figures are sitting in the entry's own quoted evidence. The report
showed a red **Failed verification** badge and confidence **0.0** on correct
analysis — worse than not checking, because it trains a reviewer to ignore the
badge. `_is_derivable` had always worked in floats, so the two halves of the
check disagreed with each other.

Numbers are now compared through a canonical `Decimal` key. On
`ca_gtc_2006-03 → 2007-03`: `validation_failures` **2 → 0**, and all four
entries moved from `failed`/0.0 to clean with confidence 0.95–1.0. A fabricated
`$250,000` against evidence of `three (3) years` is still caught — the
relaxation is exact numeric equality, not fuzziness.

**Evidence extraction — I was wrong about the saving.** §9.13 called
`evidence_quotes` "27% of every entry … the obvious next step". It is 27% of
output tokens, but that does not mean there is 27% to recover: measured on a
correct payload the model already quotes minimally — **45 characters per quote,
8 quotes, none empty, none near a cap**. Adding `maxLength: 160` produced
byte-identical output. It is kept as a bound on the worst case (a model echoing
a paragraph back), not as a speed-up, and §9.13's projection should be read as
withdrawn.

**What the quote work did find.** `minItems: 1` forces a quote *object*, not a
quote — a live generation returned two items both with `"quote": ""`, satisfying
the grammar and then failing Layer 2 for empty evidence. `minLength: 1` closes
that at decode time. Both bounds are asserted to survive
`json_schema_to_gbnf`, so if the converter ever stops honouring them the test
fails rather than the constraint silently degrading to advice.

**Method note — three benchmarks in §9.13 were run on a malformed payload.**
The harness passed `before`/`after` where `_serialize` emits
`before_text`/`after_text`, so `_render_one` rendered *"BEFORE: (absent — this
is an insertion)"* and the model was analysing nothing. It was visible in the
output all along — the model wrote *"the audit section was deleted"* and
*"although the exact text is absent"* — and was only caught when a quote-length
measurement came back as zero characters. The token counts and timings there
are still representative of generation cost at that output size, but any claim
in §9.13 about quote *content* came from a run where there was no content.
Benchmarks that feed a prompt builder should be built from the same serializer
production uses.

Suite: 304 → **315**.


### 9.15 The side-by-side view was subtractive — RCA and rewrite

Reported symptom: the side-by-side view does not match Draftable, which
"highlights even every minor difference". It was reproduced, measured, and the
cause turned out to be architectural rather than a tuning problem.

#### The property the viewer did not have

A diff viewer has exactly one guarantee worth stating:

> a word is presented as unchanged **only** when it is matched to an identical
> word in the other document.

That property is checkable without an annotated corpus, and the check is what
turned the report into a measurement. Read every character the left pane styles
as unchanged, in order; read the same from the right pane; they must be the same
text. They can only differ if something a reader can see was not marked.

Measured against `contracts/nj_terms_2019-10.pdf` → `2021-12.pdf`, they differed
in **1 726 of ~11 900 words**. Among them: a **214-word insertion** and the
deletion of the clause *"the provisions of the Prevailing Wage and Public Works
Contractor Registration Acts"* — both painted as ordinary unchanged text.
`regulations/21cfr11_2019 → 2023` differed in 144 words. `ca_gtc_2006-03 →
2007-03`, the easy pair, held.

#### Root cause: two subtractive layers on top of a pairwise diff

The display path decided highlights three times over, and two of the three
passes could only ever *remove* one.

1. **`render._paired_segments` diffed a block against its aligned partner.** A
   pairwise diff cannot see text that crossed a block boundary between
   revisions, so it marks the same words deleted on one side and inserted on the
   other; and a block the 1:1 aligner could not pair had no partner to diff
   against at all, so it was marked whole.
2. **`render._intersect_ranges` then vetoed** any of those highlights the flat
   token stream did not also call changed.
3. **`stream._suppress_relocated` cleared the change flag** on any run of eight
   words that occurred verbatim anywhere else in the other document.

Step 3 is the one that did the damage, and §9.7 records the reasoning that put
it there: a sequential diff reports relocated text as a delete plus an insert,
so text reappearing elsewhere was assumed to have moved. In prose that
assumption is defensible. In a contract it is not — **boilerplate repeats**. The
deleted Prevailing Wage clause shares eight-word runs with language that appears
elsewhere in the same document, so it was un-marked; and because step 2 had
already thrown away the pairwise verdict, nothing was left to contradict it.

The general lesson is worth keeping: *a subtractive correction can only produce
missed differences*, which is the one class of error a diff tool must not make.
The right correction to "the sequential diff cannot see moves" is to **find the
moves**, not to un-mark the text.

#### The rewrite

`app/diff/worddiff.py` (new) matches every word of A against every word of B
once, for the whole document, and `render.build_document_view` was rebuilt as a
projection of that matching. Rows now *place* highlights; they cannot add or
remove one. Nothing suppresses anything.

The matching is built in three passes:

1. **Histogram-anchored recursive matching** — git's `--histogram` strategy at
   word granularity. Inside a region, take the common word with the fewest
   occurrences, extend it into the longest run of equal words around it, accept
   that run as an anchor, recurse either side. Anchoring on *rare* words is what
   keeps boilerplate-heavy legal text aligned: `shall` and `Contractor` carry no
   positional information, a citation like `19:44A-20.13` pins the region
   exactly. This replaces `difflib.SequenceMatcher`, which anchors on the
   longest run regardless of how common its words are, and whose `autojunk`
   heuristic discards every element occurring in more than 1% of a long
   sequence — i.e. exactly the function words holding prose alignment together.
2. **Move recovery** over what pass 1 left unmatched: k-gram seeding, then
   extension in both directions while both sides stay equal and unclaimed. Both
   halves are marked `MOVED` — a third outcome, distinct from unchanged and from
   edited, and the honest form of what `_suppress_relocated` was reaching for.
3. **Seam refinement**: a relocated paragraph is rarely relocated *and*
   untouched, and an edit inside one cuts the verbatim run in two. A half
   shorter than `MIN_MOVE_WORDS` cannot seed a k-gram of its own, so it was
   reported as an edit at the seam of a paragraph otherwise painted as moved.
   The seam regions are bounded on both sides by already-matched text, so the
   ordinary in-order matcher can be run inside them safely.

**One bug in pass 1 is worth recording**, because it is a plausible reading of
histogram diff and it fails catastrophically rather than gracefully. The first
implementation ordered candidates by rarity *first*, longest run second. A word
occurring exactly once whose neighbours all differ yields a run of length one,
and under that ordering it outranks a two-hundred-word verbatim run. On an
80 000-word pair differing in 600 places it matched **4%** of the document
instead of 99%. A wrong anchor is not a small error — it is a hard constraint,
so everything on both sides of it is forced out of alignment. git's actual rule
is an *or*: take the candidate if it is longer **or** built of rarer words. The
rarity score is also taken as `max(count_in_A, count_in_B)`; counting one side
only scores a word that occurs once in B and eight times in A as maximally rare,
which is exactly the case that carries no information.

#### A second, independent defect the new test found

The completeness check flagged `thirty (30) days` → `forty-five (45) days` as
having unmarked differences: the digits were highlighted and the words `thirty`
and `forty-five` were painted as unchanged text sitting right beside them.

Cause: the display layer was comparing on `Block.text`, which is the *engine's*
comparison key and runs `canonicalize_numbers` — `thirty (30) days` reduces to
`30 days`, so the spelled-out number is not in the comparison at all. That fold
is correct for the ChangeSet (it is what lets a numeral and its spelled twin
classify as one numeric reformat) and wrong for a viewer, because it removes a
word the reader can see. `stream.comparison_key` now normalises from the raw
text with `fold_numbers=False`, keeping every other fold — hyphenation repair,
ligatures, whitespace, control characters — because each of those folds
something the reader cannot see anyway.

#### Results

Completeness, measured as above (words presented as unchanged on one side and
absent from the other side's unchanged text):

| Pair | Before | After | Of which are declared folds |
|---|---|---|---|
| `contracts/nj_terms_2019-10 → 2021-12` | 1 726 | 3 | 3 |
| `regulations/21cfr11_2019 → 2023` | 144 | 1 | 1 |
| `contracts/ca_gtc_2006-03 → 2007-03` | 0 | 0 | — |
| `contracts/ca_gtc_1999-01 → 2025-02` | 2 | 2 | 2 |

Every residual is a glyph the comparison key folds on purpose (`’` against `'`,
`–` against `-`, `non-` against `non`), so **unmarked content differences reach
zero on all four pairs** — which is what `assert_unmarked_text_agrees` asserts.

Word-level precision and recall against **exact** ground truth — documents built
by the harness, so the edits are known rather than inferred, and every edit
anchored on a token unique in both documents so there is no "which of the three
identical words was deleted?" ambiguity. 20 documents, ~520 edits, covering word
replacement, word insertion, word deletion, sentence insertion, paragraph
deletion, paragraph split, paragraph merge and relocation:

    recall = 1.0000    precision = 1.0000    (0 missed, 0 spurious)

Cost, on the pair that stresses block segmentation hardest
(`scanned/patriot_act_A_native` extracts as 7 475 blocks against the scanned
side's 409):

| | Before | After |
|---|---|---|
| `build_document_view` | 298.7s | 36.1s |
| rows | 7 682 | 1 608 |

#### What did not change, and what is still not right

`diff_documents` and the ChangeSet are untouched: they answer "what changed" at
block granularity, which is the right shape for a change list and the wrong one
for a viewer. The two are now allowed to disagree about granularity, and
`render._link_move_rows` derives move pairing from the segments rather than from
the ChangeSet for that reason.

The handful of residuals are **not** suppression. They are glyphs present in
both documents in different forms, which normalisation folds together on
purpose: an intra-word hyphen (`non-` against `non`, folded by
`fold_intraword_hyphens` because a line-break hyphen and a lexical one are not
distinguishable from text alone — §9.9 records what un-folding costs), and
straight-versus-curly quotes and dash variants folded by `normalize_unicode`.
Draftable marks both. Whether this codebase should is a normalisation policy
question, not an architecture one, and it is left where §9.9 and `normalize.py`
put it; §9.5 lists it.

**Seven of the residuals per pair were not that, and the first draft of this
section wrongly said they were.** Writing the completeness test forced the
distinction, because the folds it was given did not accept them: the failing
runs were glyphs present in *one* document only — a stray `’`, `–` or `—` that a
producer emitted between words — and a character present on one side and absent
from the other is a content difference by any definition.

The cause was `stream.norm_to_raw_map`. It aligned the raw and normalised forms
with `get_matching_blocks` and then collapsed every unmatched normalised
position onto the **previous** matched raw index. That is right for a character
normalisation *introduced* (the space that replaced a newline) and off by one
for a character *substituted*: `’ → '` left the `'` token claiming the space
before the quote, and the `’` itself in an unclaimed gap, which the viewer
paints as unchanged text. Rewritten over `get_opcodes` so a `replace` run walks
raw and normalised in step. That took `21cfr11` from seven residuals to one and
`nj_terms` from seven to three, and every one that remains is a declared fold.

The moral is the one this whole section is about: the test that could not be
made to pass was right, and the temptation was to widen its tolerance until it
did. `_fold` in `tests/test_render.py` applies the two declared folds and
nothing else, so the assertion stays **zero unmarked content differences**
rather than becoming a threshold — a matching regression hides whole words, and
whole words do not survive a character fold. "At most N words" would have been
the easy fix and would have quietly accepted the next regression up to N.

Two things this pass did **not** fix and that remain the largest quality gap on
`scanned/patriot_act_A_native` → `_B_scanned`:

- The native side extracts into **7 475 blocks against the scanned side's 409**
  for the same public law — an 18× segmentation disagreement, which is a parser
  defect, not a diff one. The word matching makes the *highlighting* immune to
  it, but the row structure still shows it.
- `diff_documents` takes **287s** on that pair, now eight times the cost of
  building the view. The bottleneck is `align.align_blocks` on 7 475 × 409
  blocks. Untouched here because it is the ChangeSet path, not the viewer.
- One comparison computes the word matching **three times** — once for the view,
  once for the similarity score (`similarity.py` → `diff_streams`), and once
  inside `align._match_nm` (→ `token_correspondence`). Not done here.

  **Resolved in §9.18, and the estimate in this bullet was wrong.** Profiling
  found the matching is 7% of the cost and building the token streams is the
  other 93%, so the fix was a content-keyed cache on both — no pipeline
  threading needed, because content is a sound key where object identity is not.

New: `app/diff/worddiff.py`, `tests/test_worddiff.py`,
`tests/test_view_accuracy.py` (the ground-truth harness above, kept as a test so
the numbers stay honest rather than being a one-off measurement), the `moved`
segment kind
(backend `SegmentKind`, `frontend/src/api/types.ts`, rendered violet in
`CompareView` and in the PDF overlay).

Suite: 315 → **349**.

### 9.16 Matching Draftable exactly — measured against its own output

§9.15 fixed *completeness*: nothing that differs is styled as unchanged. It did
not make the output **match Draftable**, and it could not have, because every
statement in it about what Draftable does was inferred rather than observed.
This pass observed it.

#### Getting the ground truth

The comparison viewer at `draftable.com/compare` embeds
`api.draftable.com/widgets/redline-online-tool` in a cross-origin iframe, so the
file inputs are only reachable by opening the widget URL directly. Once a
comparison runs, the viewer fetches

    https://diff-api.draftable.com/comparisons-ng/.../<id>/changes.json

which is **Draftable's complete change model**, not a rendering of it. That file
is what the rest of this section is measured against; nothing here rests on
reading pixels.

Its shape (`"version": 8`) is a flat sequence of spans covering both documents
end to end — the same model this viewer uses:

```json
{"kind": "match",   "text": "GTC 30", "leftRegion": {...}, "rightRegion": {...}}
{"kind": "replace", "leftText": "6", "rightText": "7", ...}
```

with `insert`/`delete` carrying only the side that has text, and each span
carrying page rectangles and a `stylesInfo` block.

#### What Draftable actually does

Three findings, on `contracts/ca_gtc_2006-03 → 2007-03` and on a synthetic pair
built to probe moves and numbers.

1. **Highlighting is character-level, with semantic cleanup, and is not snapped
   to word boundaries.** `GTC 306` → `GTC 307` is reported as `match "GTC 30"`
   then `replace "6" → "7"`. This viewer reported `306` → `307`.

   The rule is reproducible: `diff_match_patch` with `diff_cleanupSemantic`
   matches Draftable on `306`/`307` (`=30 -6 +7`), `1005`/`307` (whole replace),
   `thirty`/`forty-five` (whole replace) and `2026`/`2027` (`=202 -6 +7`). It
   differs on one case — `goods`/`services`, where dmp leaves a trailing `=s`
   and Draftable reports one whole-word replacement — because
   `diff_cleanupSemantic` can only eliminate an equality that has edits on
   *both* sides. `_trim_stray_equalities` closes that: an equality no longer
   than half the larger adjacent edit is folded into it.

   Note the direction of the correction. `_snap_to_word_boundaries` widens edits
   *out* to whole words; this narrows them *in*. The former was written to make
   `thirty`/`forty` read as words rather than `thi`/`fo` + `rty`, which is a
   real concern — but Draftable's answer to it is the semantic cleanup, not
   snapping, and snapping is what put this viewer a whole token wider than
   Draftable on every numeric edit.

2. **Draftable does not detect moves.** A section relocated to the end of the
   document comes back as `delete` spans where it was and `insert` spans where
   it went. There is no relocation marker in the schema. §9.15 added a `moved`
   segment kind; it is now off by default (`config.VIEW_DETECT_MOVES`) because
   matching Draftable is the viewer's specification. The kind, its rendering and
   the ChangeSet's own C12 move detection all remain — the flag only decides
   what the side-by-side shows.

3. **Numbers are not canonicalised.** `thirty (30) days` → `forty-five (45)
   days` is reported as **two** changes, `thirty`→`forty-five` and `30`→`45`.
   §9.15 had already stopped folding them for display, for its own reasons; this
   confirms it against the reference.

#### The larger finding: the gap was in the parser, not the diff

With character refinement in place, `ca_gtc_2006-03 → 2007-03` still reported
four changes against Draftable's three. Reconstructing Draftable's extracted
text from its `match` spans and diffing it against ours showed why, and the
difference was not in the comparison at all:

| Draftable | This parser, before |
|---|---|
| `1. APPROVAL:` | `1 . APPROVAL:` |
| `3. ASSIGNMENT:` | `3 . AS SIGNMENT:` |
| `11. CERTIFICATION` | `1 1 . CERTIFICATION` |
| `CCC 1005` | `CCC 1 005` |

That last one is the whole four-versus-three: a fabricated space inside `1005`
splits one replacement into two.

**Both defects have the same root cause**, and it is worth stating plainly
because it had been papered over twice: **`FPDFText_GetFontSize` is not a
reliable page measurement.** A producer that scales text through the text matrix
reports `size` 1.0 for 12pt text, and every glyph on `ca_gtc_2006-03.pdf` does.
Two thresholds were scaled by it:

* **Word spacing.** `_line_text` measured inter-glyph gaps from **ink** boxes
  against `0.20 * size`. Ink boxes leave a gap that varies with the glyph — `1`
  inks about a third of its digit width, so the gap from `1` to a following `.`
  is 2.32pt — and with `size` reading 1.0 the per-line median fallback could not
  save it. Now measured from the **advance** box
  (`FPDFText_GetLooseCharBox`), where consecutive characters touch by
  construction (`G` ends at 80.66, `T` starts at 80.64) and a real word gap is a
  whole advance. Ink boxes are kept for highlight rectangles, which is what they
  are right for — Draftable's own rectangle for that `6` is 111.53–116.65, the
  glyph's ink box.
* **Paragraph breaks.** The block loop split on `gap > size * PARA_GAP_FACTOR`,
  i.e. 1.6pt against a real line spacing of ~14pt, so **every line became its own
  block**: 120 blocks for a four-page contract. Now scaled by the advance box's
  height, which is the em size in page units. 120 → 27 blocks.

A third parser gap surfaced once paragraphs existed. Dense legal typesetting
separates paragraphs by a **first-line indent alone** — `21 CFR 11` sets nine-
point leading throughout and marks each new paragraph only by indenting `(2)`,
`(3)`, `(f)` — which a vertical-gap rule cannot see, so four consecutive
paragraphs fused into one insertion where Draftable reports four.
`_starts_paragraph` adds the indent rule, guarded by "the previous line ended
short of the column" so that a hanging indent does not split at every line.

#### Results

`contracts/ca_gtc_2006-03 → 2007-03`, against Draftable's `changes.json`:

| | Draftable | Before this pass | After |
|---|---|---|---|
| changes | 3 | 4 | **3** |
| change 1 | `6` → `7` | `306` → `307` | `6` → `7` |
| change 2 | `1005` → `307` | `1 005` → `3 07` | `1005` → `307` |
| change 3 | `6` → `7` | `06` → `07` | `6` → `7` |

Identical in count, text and granularity. The overlay rectangle for change 1 is
110.85–116.53 against Draftable's 111.53–116.65 — `highlight_rects` now clips a
changed run inside the words at either end, interpolating across the word box
rather than storing a box per character.

`regulations/21cfr11_2019 → 2023` is not identical and is much closer: 85 edit
spans against Draftable's 74, from 178 before. The inserted paragraphs now agree
character for character with Draftable's; the residue is where the two split
`match` spans, which changes no highlight.

#### Two things this pass got wrong first

**A broad `except` turned a bug into a silent quality regression.** §9.15 widened
the view's fallback to `except Exception` on the reasoning that a coarse render
beats an error page. An `IndexError` in the new `_trim_stray_equalities` then
sent *every* comparison down the fallback path, and the ground-truth harness
measured the result as **missed deletions** — the one error class this module
exists to prevent — with nothing in the logs. Narrowed to `except ValueError`,
which is what the anticipated conditions actually raise; anything else is a bug
and now fails loudly.

**A test written against the old granularity read as a product defect.** With
character refinement, changing `u0x0010` to `u0x0017` marks the `0` alone, and
`tests/test_view_accuracy.py` — which asked whether a highlighted segment
*equals* a ground-truth token — scored that as a missed deletion. The harness
now asks whether any *character* of the token is highlighted, which is the
question that survives the granularity change. `test_align_nm.py`'s arXiv-stamp
test moved from asserting `"2018" in deleted` to asserting the marked character
*ranges*, for the same reason.

Both are the same trap from opposite sides: when the measurement and the code
disagree, the measurement is not automatically right, and neither is the code.
The way to tell them apart here was that a reference implementation existed and
could be asked.

#### Still not matched

- **Which side of a transposition is reported as moved.** For A = `[INTRO, CONF,
  PAY, TERM]` against B = `[INTRO, PAY, TERM, CONF]`, Draftable moves `CONF`
  (one paragraph) and this viewer moves `PAY`+`TERM` (two). Both are correct
  descriptions of the same swap; Draftable's is the smaller edit. The cause is
  that histogram anchoring picks the longest *contiguous* run, and an edit
  inside `PAY` fragments its run below `CONF`'s length. Closing this needs a
  minimal (Myers) matching over the word streams, whose failure mode under load
  §9.7 already documents. Not attempted here.
- **Draftable leaves `U+0002` — the pdfTeX/Distiller discretionary hyphen — in
  its text**; this parser decodes it to a hyphen and repairs the line break, so
  `preju\x02dicial` reads as `prejudicial`. Ours is the better text and the two
  will not agree character for character on such documents.

### 9.17 PDF export of the four review surfaces

`GET /v1/comparisons/{job_id}/report.pdf?section=changes|similarity|metadata|ai`
renders whichever of the four tabs a reviewer is looking at, and the tab strip
carries a `↓ PDF` control that links to it. New: `app/reports.py`,
`tests/test_reports_pdf.py`.

#### Server-side, not in the browser

Three reasons, in order of weight.

1. **It can be tested.** `CLAUDE.md` records that `npm run typecheck` is the only
   automated guard on the frontend, so a layout built there ships unverified.
   `tests/test_reports_pdf.py` builds every section and reads the text back with
   `pypdfium2` — already a dependency because the parser uses it — so the
   assertions are about what a reader sees.
2. **It sees the whole comparison.** The frontend holds a paginated projection
   of the view; the backend holds the ChangeSet. An export built from the client
   would silently cover only the rows currently loaded.
3. **It is identical everywhere.** No dependence on which browser asked.

The download itself is a plain `<a download>` rather than a fetch into a Blob.
The browser then streams to disk, uses the `Content-Disposition` filename the
server chose, and reports its own errors — none of which has to be
reimplemented. That is why `api.reportPdfUrl` returns a URL and not bytes.

#### The dependency, and the licence trap in it

`requirements.txt` opens with a green-tier-only licence policy (MIT / Apache-2.0
/ BSD / PSF / PostgreSQL). `reportlab` is BSD-3-Clause and qualifies — but
installing it normally also pulls **`chardet`, which is LGPL-2.1** and does not.
It is used only to guess the encoding of `bytes` input, and `app/reports.py`
passes `str` exclusively, so it is installed as

    pip install --no-deps reportlab==4.2.5

and the exports were verified to work with `chardet` absent. Worth recording
because the violation is invisible: `pip install reportlab` succeeds, the feature
works, and the policy at the top of the file is quietly false. The test suite is
what keeps the decision honest — if a future change starts handing reportlab raw
bytes, it fails there rather than being fixed by reinstalling the package.

#### Fidelity to the screen

The Changes export marks inline edits with `diff.render.refine_region`, the same
character-level refinement the side-by-side viewer uses, so `GTC 306` → `GTC 307`
comes out as `GTC 30` plus a struck red `6` and an underlined green `7` —
matching both the viewer and Draftable (§9.16). An export that disagreed with the
screen about which characters changed would be worse than no export, so
`test_changes_report_marks_edits_at_the_same_granularity_as_the_viewer` asserts
it directly rather than trusting the shared call.

#### Two failure modes the round-trip test exists for

Both produce a file that opens cleanly and is missing content, which is why
"did it return bytes" would not catch either:

- **Document content is not markup.** reportlab parses `Paragraph` text as XML,
  so an unescaped `<` ends the run and takes the rest of the paragraph with it.
  This corpus has `<` in code fixtures and in `VerDate Sep<11>2014` running
  footers throughout `regulations/` and `statutes/`.
- **The base-14 fonts are WinAnsi.** A character outside cp1252 renders as a
  void — and §9.16 established that cross-producer PDFs in this corpus contain
  `U+FFFD` where a producer failed to map a glyph. `_safe` handles both, and the
  same constraint is why the header uses `—>` rather than `→`: U+2192 has no
  glyph in Helvetica and drew nothing.

#### Bounds

`MAX_CHANGES = 500` and `MAX_SIDE_CHARS = 1200`. The Patriot Act pair reports
~7,600 changes (§9.15) and a whole-section rewrite quotes thousands of
characters; without both caps the export is a document nobody can open. The cut
is stated in the PDF and the summary table still counts every change, so the cap
cannot hide a total — `test_a_large_change_list_is_capped_and_says_so` asserts
both halves.

The `ai` section renders an explanatory page when no model entries exist rather
than returning 404. The AI tab already presents that state calmly ("AI analysis
unavailable"); a download button that errors on a state the UI treats as normal
reads as a broken button.

Suite: 349 → **372**.

### 9.18 The AI report listed changes the viewer did not show

Reported symptom: the AI report contains changes that are not in the side-by-side
comparison. It is a real inconsistency and the cause was structural.

#### Two answers to "what changed", only one of them painted

The AI report is generated from `changeset.changes`, which
`engine.diff_documents` builds from `align.align_blocks` — a strictly **1:1**
block assignment. The side-by-side view is painted from
`worddiff.match_words`, a **total word-level** matching (§9.15). §9.15 left the
ChangeSet untouched on the reasoning that the two answer different questions at
different granularities, which is true, and recorded that they were "allowed to
disagree about granularity".

Disagreeing about *granularity* is not what happened. A 1:1 assignment cannot
express re-segmentation, so when a revision re-cuts a paragraph the aligner drops
the pair and reports a whole-block deletion **plus** a whole-block insertion of
the same words. The AI layer then analysed both halves, assigned them risk, and
the reviewer got an entry with nothing on screen to point at.

Measured with the matching as arbiter:

| pair | changes | matching agrees | disagrees |
|---|---|---|---|
| `contracts/ca_gtc_2006-03 → 2007-03` | 3 | 3 | 0 |
| `contracts/nj_terms_2019-10 → 2021-12` | 288 | 270 | 18 |
| `regulations/21cfr11_2019 → 2023` | 81 | 78 | 3 |

Every one was the same shape — on `nj_terms`, `'advertising; layoff or
termination; rates of pay…'` reported deleted with the same clause reported
inserted a few entries later, and headings like `'4.2 INSURANCE'` reported as
insertions because the heading split away from its paragraph. The reverse
direction was measured too and is empty: no row the viewer marks lacks a change
record.

**The first measurement of this was wrong and it is worth saying how.** The
initial probe attributed a row's segments to `row.a_block_id` / `row.b_block_id`
— which is only the row's *head* block. A row can carry a dozen blocks after the
§9.16 grouping, so every non-head block read as unmarked and the probe reported
62 and 14 phantoms instead of 18 and 3. Rendered rows are a presentation of the
matching; when the question is "does the matching call this changed", ask the
matching, where every token knows its own block.

#### The fix

`app/diff/reconcile.py` drops a change when the matching accounts for **every**
word of **every** block it touches. It runs in `compare_documents` immediately
after `diff_documents` and before semantic annotation, classification and
enrichment, so the change list, the AI report and the viewer cannot disagree, and
the most expensive stage is given less to do.

Filtering rather than making `align_blocks` n:m is deliberate. `align._match_nm`
already attempts the n:m recovery and gets most of it; the cases it misses are
exactly the ones needing word-level evidence to see that nothing changed. Tuning
a block-level heuristic against a word-level truth is worse than asking the
word-level truth.

The direction is the safe one — it only ever removes a change the matching says
is not one, never invents one — and three classes are never dropped: format-only
changes (text identical by design, so "no word changed" is not evidence),
changes on non-text block ids (table, image, metadata, structure), and everything
at all if the matching cannot run. After reconciliation the disagreement count is
**0** on all three pairs, asserted by
`test_no_surviving_change_is_one_the_matching_calls_unchanged`.

`stats["reconciled_out"]` carries the count, and the Changes PDF states it.
Without that, a reader comparing the total against an earlier run of the same
pair sees a smaller number with no way to tell a reconciliation from a missed
edit.

#### Optimisation: the cost was never where §9.15 assumed

§9.15 recorded that one comparison computes the matching three times (now four,
with reconciliation) and estimated the waste at "2 × 15s", to be fixed by
threading one matching through the pipeline. Profiling `nj_terms` first showed
that estimate was aimed at the wrong thing:

    build the two token streams : 4.00s
    match them                  : 0.28s

The matching is 7% of it. The cost is `build_block_token_stream`, which per block
runs the whole normalisation chain (`comparison_key`) and then recovers the
raw↔normalised index map by aligning the two forms with `difflib`, which is
superlinear in block length. Paragraph-level blocks (§9.16) made every block
bigger, so this got **slower exactly when the blocks got better**.

Both are now content-keyed caches in `stream.py`, which removes the need to
thread anything through the pipeline: each call site builds its own stream and
there is no object identity to key on, but there is content.

| | before | after |
|---|---|---|
| build both streams | 3.95s | 0.001s (warm) |
| four full matching passes | ~17s | 0.31s |
| `compare_documents` on `nj_terms` | — | 54.9s |

Content-keyed rather than identity- or length-keyed on purpose: a stale stream
would silently mark the wrong characters, which is a correctness failure with no
visible symptom. `test_stream.py` asserts that an edit misses the cache, that a
**same-length** edit misses it, and that `detect_moves` is part of the matching
key — the viewer asks with moves off (§9.16) and the similarity score asks with
them on, and serving one for the other would make a relocation either invisible
or a rewrite depending on which call landed first.

The deeper fix is still open and now clearly identified: computing the index map
directly from the normalisation operations, rather than recovering it by
alignment, would remove the 4s instead of caching it. That is a change to
`normalize.py`'s contract — §4.1.6 records normalisation as reversible but does
not expose an index map — and is not attempted here.

New: `app/diff/reconcile.py`, `tests/test_reconcile.py`. Suite: 372 → **387**.
---

### 9.19 The AI report — what it was spending its time on

Reported symptom: the AI report is unsatisfactory, and it should stream. Four
separate defects were behind the first half of that, and only one of them was
about the model's writing.

#### The report told the reader the tool had failed on 265 of 270 changes

`_attach_floor_only` is used for three different situations — no model
configured, generation failed, and *the budget was reached before this change* —
and all three arrived at the UI as `abstained=True`. The UI rendered every one as
"Insufficient context to assess". On a 270-change pair with the budget spent,
that is 265 changes reporting a failure to understand them, when the truth is
that the model was never shown them.

`AIEntry.analysis_state` now carries `analysed` / `abstained` / `deferred` /
`unavailable`, and the UI, the PDF (`reports._ABSTENTION_TEXT`) and the streamed
payload all say which one it was. Only `abstained` is the model declining.

The budget warning was a bare count as well. It now names the floor distribution
of what it did not reach — "210 … (3 high, 31 medium, 176 low floor)" — because
"210 changes were not analysed" and "210 were not analysed, three of them floored
high" call for entirely different responses, and the floors are computed for
every change anyway.

#### The budget was being spent on missing spaces

`_apply_budget` ranks by deterministic floor, so what the floor calls high is
exactly what the model's time is spent on. On `contracts/nj_terms_2019-10 →
2021-12`, five of those high floors were PDF space-inference artifacts
(§9.5) inside high-risk clauses:

| change | difference | floor reason |
|---|---|---|
| `chg_0059` | `in the` → `inthe` | termination clause touched |
| `chg_0083` | `a` → `A` | indemnification + limitation of liability |
| `chg_0122` | `the Director` → `theDirector` | termination clause touched |
| `chg_0241` | `nondiscrimination clause` → `nondiscriminationclause` | termination clause touched |
| `chg_0273` | `consider for` → `considerfor` | governing law clause touched |

"Any change to a termination clause is high risk" is the right rule; it fires on
*touched*, and a line wrap touched it. With 61 high floors against a 60-slot
budget, these five displaced real work — `chg_0286`, an entire new
subcontractor-integration clause also floored high, was deferred unanalysed while
the model was asked to explain a missing space.

`risk._whitespace_only` returns floor `low` with the reason *"only whitespace
differs; the words are identical"* when the two sides are identical once
whitespace is removed. `CODE_SEMANTIC` is excluded — Python indentation is
content. High floors 61 → 57, and the budget's non-clause spend went 5/60 → 0/60
(one case remains inside the budget, `a` → `A`, which is a case change and not
this rule's business).

**This is not suppression.** The change stays in the ChangeSet, stays in the
Changes tab, and stays highlighted in the side-by-side view, where it is real:
the extracted text genuinely differs. What changes is its claim on the model's
attention, and the floor reason says so in words.

#### The floor explained changes with something that had not happened

`negation_changed` compares the two sides, so a clause that was only ever added
or only ever removed satisfies it trivially — an empty side contains no negation.
Both `chg_0004` (a deleted terms-precedence clause) and `chg_0017` (an inserted
Ownership Disclosure requirement) were floored high with *"negation polarity
flipped within an obligation clause"*. Nothing flipped in either.

That matters more than a wording nit because the floor reason travels into the
prompt and the model repeats it to the reviewer as justification — the generated
`risk_rationale` for `chg_0017` reads "flags this as high due to negation polarity
flip within an obligation clause". The model was faithfully relaying a false
account.

One-sided changes now floor high with *"a clause carrying a prohibition or
exception was introduced/withdrawn"*. Same level — a prohibition appearing or
disappearing is not routine — with an account that matches the change.

#### Two validator bugs, both of which punished correct work

Four of five entries came back `verification_status: failed`, `confidence 0.00`.
Neither cause was a hallucination:

1. `prompts.QUOTE_MAX_CHARS` caps a quote at 160 characters, so the model quoted
   a long clause and closed with `...` to say it had elided. Three entries failed
   this way and all three matched **exactly** with the three dots removed — 156
   of 156, 156 of 156, 149 of 149 characters.
2. The extractor reads `N.J.S.A. 52:13D-13g` as `52: 13D-13g`. The model wrote
   the citation correctly and was flagged for inventing it.

`validator._quote_is_grounded` now matches verbatim, then verbatim after
stripping a trailing ellipsis, then verbatim ignoring whitespace entirely.
Fabrication and paraphrase still fail — the property being checked is the same
characters in the same order, which is what provenance actually means. Grounding
cannot be held to a standard the extractor does not meet, and a badge that fires
on correct quotes teaches a reviewer to ignore it.

Re-run on the same pair with a 12-change budget: `validation_failures` 4 of 5 →
**3 of 12**, `analysis_state` `{deferred: 258, analysed: 12}`, and the surviving
entries carry `confidence 1.00` where they previously carried 0.00.

A third badge problem sat behind those two. `verification_status` had no way to
say "checked and clean": entailment (Layer 4) needs an NLI model that is not
configured here, so `_run_entailment` returns immediately and **every** entry
ended `unverified` — the same badge an unchecked entry gets. `grounded` now means
the deterministic checks passed and entailment did not run; `verified` still
requires entailment.

End to end on `contracts/ca_gtc_2006-03 → 2007-03`, the fixture whose three
changes can be hand-verified one by one:

    events        ['start','entry','entry','entry','progress','summary','done']
    entries       3 generated, 0 validation failures
    analysis_state {'analysed': 3}
    verification  {'grounded': 3}
    summary       generated, coverage 3/3

All three changes were described correctly (`GTC 306 → 307`, `CCC 1005 → CCC
307`, the `.doc` path), and the model raised `chg_0001` to medium **above** a
`low` floor — the direction Layer 7 permits. `theme_counts` is empty here and
should be: none of the three touches a clause family.

That run took 1 926s for three entries against ~88s/entry on the earlier ones,
because a `uvicorn` process already held the GPU model and llama.cpp fell back to
CPU. Worth knowing when timing anything on this machine: check what else has the
model loaded before reading a generation benchmark.

#### The remaining failures were the length cap, decoding into Chinese

Three of twelve entries on `nj_terms` still came back `failed`, so the anatomy of
each rejection was dumped rather than guessed at — which check fired, the quote
as written, and the longest prefix of it present in the source. All three were
the same defect, and it was ours:

| change | quote length | verbatim prefix | tail |
|---|---|---|---|
| `chg_0017` | 160 | 157 | `1.0` |
| `chg_0040` | 160 | 155 | `官方容量在` |
| `chg_0041` | 160 | 157 | `任何商` |

Every quote was **exactly** `QUOTE_MAX_CHARS`, and the tails are not noise:

    source: "... in his/her official capacity in any manner ..."
    model:  "... in his/her" + 官方容量在        ("official capacity in")

    source: "... lease any land or building from any business entity ..."
    model:  "... from" + 任何商                  ("any business")

The model was quoting correctly and ran out of grammar budget. `maxLength` in the
JSON schema is enforced by the constrained sampler, so within a few characters of
the cap every English continuation is rejected for overrunning it while a short
CJK token still fits — and the sampler takes the highest-probability *allowed*
token, which is the same phrase in a denser script. Our cap manufactured the
garbage, and our validator then failed the entry for it.

Three changes, in increasing order of how load-bearing they are:

1. `validator.repair_quote` trims a quote back to its longest verbatim prefix,
   at a word boundary, when that prefix is at least 40 characters and at least
   75% of the quote. All three repaired and grounded. This is safe in a way that
   accepting the tail would not be — a prefix of a verbatim quote is still
   verbatim, so the reviewer is shown less, never something unchecked. A
   fabrication has no long grounded prefix and is still rejected;
   `test_a_quote_that_diverges_early_is_left_to_fail` pins that.
2. `QUOTE_MAX_CHARS` 160 → 320, redefined as a *runaway backstop* rather than the
   intended length. Raising it alone fixes nothing — the pathology recurs at any
   cap the model wants to exceed — it just makes the cap bind rarely.
3. The instruction now names the case that caused it: "as short as possible" was
   read as "the whole clause" on insertions and deletions, where the clause *is*
   the change. It now asks for the opening phrase only, and to stop at a word
   boundary. `PROMPT_VERSION` → `c24-v3`.

The repair runs in `_assemble` **before** validation, so the badge and the quote
agree; repairing afterwards would leave a `failed` badge above a quote that is
now verbatim. `GenerationLog.quotes_repaired` counts it, because a rising number
means the cap is too tight for the documents in use.

One hypothesis was measured and discarded first: `validator.py`'s own comment
claims section references and years are exempt from number grounding, and no such
exemption exists in the code — the model is shown `section:` in the prompt but
the section path is not in the evidence pool. It is a real hole and it was not
this defect: `nj_terms` and `ca_gtc` changes carry **no** section paths at all
(0 of 270, 0 of 16), so it never fired.

#### L6 regeneration, which the docstring had promised for some time

`report.py`'s own flow comment reads `... -> validate -> regenerate (max 1) ->`.
That step did not exist. `ValidationReport.feedback()` — written specifically to
produce actionable retry text ("the quote 'X' does not appear in chg_0042") — had
zero callers, and a failed entry went straight to `confidence 0.0`.

`_regenerate_failed` now re-prompts once with a CORRECTIONS block. Two properties
bound it:

* **One extra generation per batch, not per entry.** Every failed change in a
  batch is re-prompted together; at ~16 tok/s a per-entry retry would double a
  bad report's runtime.
* **A retry can only improve an entry.** The regenerated entry replaces the
  original *only if it validates*; otherwise the first is restored. So a retry
  never trades a near-miss for a worse answer, and never turns a `failed` badge
  into a false `grounded` one.

`validation_regenerations` and `validation_recovered` are counted separately from
`regenerations`, which counts retries after a **truncated** response — a budget
problem, not a grounding one. Conflating them would hide both, which is the same
mistake `analysis_state` was introduced to undo. `LLM_REGENERATE_ON_FAILURE`
turns the whole step off for a deployment where generation time is the binding
constraint.

#### Streaming

Generation runs at ~16 tok/s on this hardware, so a 60-change report is over an
hour of work. The difference between watching it fill in and watching a spinner
is not cosmetic at that duration.

`enrich_changeset(on_event=...)` emits `start` / `entry` / `progress` / `summary`
/ `done`. `Job.emit` appends to `Job.ai_events` under a lock and
`GET /v1/comparisons/{id}/report/stream` replays from a `since` cursor as SSE.
**Replay, not a queue**: a client that connects late, reloads, or reconnects gets
everything from the beginning, which a queue cannot offer. The frontend
(`useReportStream`) therefore dedupes by `change_id`. A `finally` in `_enrich`
guarantees a terminal `done` event even when generation raises, so the UI cannot
hang on a stream that will never speak again.

#### The executive summary (C24b)

A per-change list structurally cannot answer "what is the single most important
thing here" and "can this be accepted". `ai/summary.py` generates that from the
**entries**, never the documents, so it inherits the same containment as the
per-change pass. Three properties are enforced in code, not asked for in the
prompt: it cannot lower `overall_risk` below the highest per-change risk, a
finding whose citations do not resolve is dropped, and no verifiable finding at
all means no summary rather than an unverifiable one. Themes are counted by
`risk.classify_clause`, not by the model.

#### One thing that was measured and deliberately not built

Clustering repeated edits — analyse "defined term renamed" once and report it as
occurring N times — looked like the obvious way to buy back budget. It buys
nothing here. Signing each material change by its non-equal token ops:

| pair | material | distinct edits |
|---|---|---|
| `contracts/nj_terms_2019-10 → 2021-12` | 270 | 265 |
| `contracts/ca_gtc_2017-04 → 2025-02` | 16 | 16 |
| `contracts/ca_gtc_2006-03 → 2007-03` | 3 | 3 |

Zero budget slots on any pair go to a repeat. Real revisions of these documents
edit distinct places; the intuition was from source code, not contracts.

New: `app/ai/summary.py`, `frontend/src/api/useReportStream.ts`,
`tests/test_ai_summary.py`. Streaming had no test at all before this pass; it now
has seven, including that a failed job still terminates the stream. Suite: 387 →
**416**.

### 9.20 The AI report — counts removed, and where the runtime actually goes

Two requests: stop showing change counts and percentages in the AI report, and
empty the GPU on both sides of generation. Acting on the second meant measuring
the serving layer properly, and three of the things found there contradict what
§9.13 recorded.

#### The counts are gone from the AI report only

Every number the AI view printed described the **queue**, not the documents:
`31 of 60` entries, `18 of 270 changes analysed`, a `52%` progress bar, per-level
filter counts, per-theme counts. Each read as a coverage score for an analysis
that is deliberately a triage of the highest-risk changes (§9.13, `LLM_MAX_ENRICHED`)
rather than an exhaustive pass — so the page's most prominent figures were also
its most misleading, and none of them told a reviewer anything the entries
underneath did not.

Removed from `ReportView.tsx`, the tab label in `App.tsx`, and
`reports._ai_section` / `_summary_block` for the PDF export. What replaced them:

| was | is |
|---|---|
| `high (4) medium (6) low (48)` filters | plain level filters; a level with no entries is disabled |
| `12 of 60 entries` | nothing |
| `18 of 270 changes analysed` | nothing |
| `Analysing 31 of 60 · 52%` + fill bar | `Analysing changes — entries appear as they are written` + indeterminate bar |
| `Risk distribution: high 2, low 4 · 6 change(s) with a risk assessment, 3 analysed by the model` (PDF) | `Risk levels present: high, low · highest first` |
| `AI report (31/60)` tab | `AI report…` |

The fields behind them (`analysed_count`, `total_changes`, `theme_counts`, the
stream's `done`/`total`) are unchanged in the API and still drive logic — which
filters are live, whether the stream is writing entries or the summary. They are
not rendered. The **Changes** report is untouched: it is the surface that is a
tally, and `test_the_ai_pdf_states_no_change_counts` asserts both halves of that.

The distinction §9.19 introduced — deferred vs abstained vs unavailable — was
carried partly by those header counts and is now carried entirely per entry,
which is where it is actionable anyway: the reader looking at *this* change is
told why there is no prose under it.

One leak had to be closed on the way. The **summariser's prompt** is handed the
totals and the risk distribution, and `SUMMARY_SYSTEM` explicitly permits any
figure that appears in the given text — so the model was free to open with "18 of
270 changes were analysed" and put the count back on the page as prose. The
counts stay (they are what lets it judge `reviewer_effort`, and the themes have
to be counted somewhere or it recounts them badly) but every count line is now
labelled *"context only — never state these figures"*, with a matching hard
constraint in the system prompt that separates them from figures that come from
the documents, which are exactly what the summary *should* name.

#### Emptying the GPU is worth doing, and not for tidiness

`ai.llm.free_vram()` now runs before the first generation (with `keep=provider`,
so it does not unload the model about to run) and again once the summary is
written, the second in a `finally` so a failed report cannot leave the card held.
`config.LLM_FREE_VRAM_BEFORE` / `_AFTER` gate both; the sweep is skipped entirely
when no model ran, or the CPU-only profile would evict its own embedding model
every comparison for nothing.

It is not hygiene. Measured on `contracts/nj_terms_2019-10 → 2021-12`, the
deterministic pass leaves **578 MiB** resident when enrichment begins — llama.cpp
allocates a CUDA context even for the embedding model that `embeddings.py`
deliberately runs on the **CPU**. The report model then wants 3444 MiB of a
4095 MiB card, so that 578 MiB is most of the margin, and the failure it buys is
a cliff rather than a slope: layers that do not fit run on the CPU. After the
report the same instrumentation reads **152 MiB** — below where the run started,
because the sweep also collects what the deterministic pass left behind.

Two things had to change for the release to actually release. `unload()` dropped
the reference and nothing else — `Llama` frees its CUDA buffers from `__del__`,
and llama_cpp holds internal references a refcount drop does not clear — so it
now calls `close()` and collects. And `_run_entailment` was moved **after** the
summary: DeBERTa-large is a second model, and it was previously being loaded
while the 4B was still resident. Nothing in the summary reads an entailment
verdict, so the order was free.

**What it costs, and the check that it works.** Two full reports run back to back
in one process on `ca_gtc_2006-03 → 2007-03`: 95.0 s then 103.0 s, both 3 of 3
changes analysed, zero grounding failures, summary generated, card back to
186 MiB each time. The ~8 s difference is the reload the release buys, which is
the honest price — and far below the cost of one spilled layer. That the second
report works at all is the regression this pair of runs exists to catch: a
`close()` that broke reuse would fail here and nowhere in the unit suite.

Verified through the **server**, which is the path that actually matters, since
the model is loaded once per process and lives as long as it: `uvicorn` idle at
0 MiB, three comparisons submitted over HTTP one after another, `ai_ready: true`
on all three, peak 3482 MiB while generating and **186 / 188 / 188 MiB** within
seconds of each job completing. No error in the server log across the three.

One unexplained observation, recorded rather than tidied away: an earlier server
instance was seen holding 3448 MiB long after its only job had finished. It could
not be reproduced — three clean runs release correctly — and that process had
been sent a stop signal it survived and had then sat idle through the full test
suite and several competing GPU processes, so the reading may not reflect a live
model at all. If a long-lived server is ever seen pinning the card between jobs,
this is the thread to pull: `nvidia-smi --query-compute-apps` names the holder,
and `/v1/health` was cleared as a suspect (it calls `available()`, which only
stats the model file, never `_ensure_loaded`).

#### `LlamaRAMCache` was costing time, not saving it

§9.13 added it as "prompt prefix reuse … worth ~1–2s per batch". That was wrong
in both directions, and the mechanism explains why.

llama.cpp's prefix reuse is **native and unconditional**: `Llama.generate` diffs
the incoming tokens against the live KV cache and evaluates only the divergent
suffix. Batches here run back to back with a byte-identical ~880-token system
prefix, which is exactly that case. The cache object adds nothing to it — but
`_create_completion` calls `save_state()` after *every* completion, which reads
the whole KV cache back out of VRAM and copies it three times, to populate a
lookup that can only ever restore a shorter prefix than the live cache already
holds. Measured, three sequential 2-change batches, identical output:

| | per generation |
|---|---|
| with `LlamaRAMCache` | 38.48 / 35.66 / 33.43 s — mean **35.9 s** |
| native prefix reuse only | 32.74 / 34.60 / 32.58 s — mean **33.3 s** |

Removed. The header table's claim about prefix reuse is still true; it just does
not need our help.

#### Quantizing the KV cache buys headroom, not speed — and headroom is the point

§9.13 ruled out an offload win on the grounds that all 37 layers were on the GPU.
They were — but at 8192 context with an f16 KV cache the process sits at
**3926 MiB of 4095**, which is all 37 layers and 169 MiB of margin. A `q8_0` KV
cache with flash attention (llama.cpp defaults flash attention **off**, and a
quantized V cache requires it) halves the KV cache.

The first measurement of it was flattering and *not* representative — 40.6 →
45.8 tok/s, +13%, on **unconstrained** decoding. Re-measured on the path reports
actually run, three grammar-constrained 2-change batches per configuration, same
prompt, tok/s so output-length variance does not decide it:

| | generation | resident |
|---|---|---|
| f16 KV, no flash attention | 16.02 tok/s | 3926 MiB |
| f16 KV, flash attention | 16.85 tok/s | 3870 MiB |
| `q8_0` KV, flash attention | 16.49 tok/s | **3380 MiB** |

Run-to-run spread *within* one configuration is 14.9–16.9 tok/s, wider than any
gap between them: on the constrained path all three are the same speed, because
the bottleneck is the sampler and not attention (see below). The +13% does not
transfer, and claiming it would be claiming an unconstrained number for a
constrained workload.

What does transfer is **546 MiB**, which is the whole reason to take the change:
it converts a 169 MiB margin into a 715 MiB one, and the margin is what stops a
layer spilling to the CPU when anything else touches the card. Both are config
(`LLM_KV_CACHE_TYPE`, `LLM_FLASH_ATTENTION`); set `f16` / `0` to revert.

A related trap for anyone re-measuring this: on the 3-change `ca_gtc_2006-03 →
2007-03` pair the two configurations timed 82 s and 95 s, apparently a large
regression. It is noise — the model generated a different number of tokens each
time, and the second run in a process also pays the ~8 s reload that releasing
the card costs. Small-pair wall-clock cannot resolve differences this size; use
tok/s over repeated generations.

#### The ~15 tok/s figure is the *sampler*, not the card

Every report request is *constrained*, and that is where the time goes. Same
model, same card, same prompt, only the constraint changed:

| | generation |
|---|---|
| grammar (the report path) | 14.8 / 15.0 tok/s |
| grammar, quote `maxLength` removed | 14.7 tok/s |
| no grammar at all | **37.8 tok/s** |

So §9.13's "Qwen3-4B Q4_K_M at ~15 tok/s is simply what an RTX 3050 Ti Laptop
does" attributes to the card what belongs to the sampler: **~60% of per-token
time in a report is GBNF evaluation on the CPU**, scanning a 151 936-token
vocabulary every step. The GPU sits at 23–50% utilization through a real report
run, which is the same finding from the other end.

The obvious suspect was cleared in the same run: `QUOTE_MAX_CHARS` compiles to a
bounded-repetition rule and looked expensive, but removing it moved 14.8 → 14.7
tok/s — noise. It costs nothing, so it stays as the backstop §9.19 justified.
(It also confirms the instruction, not the cap, is governing quote length: with
the cap gone the model still wrote 63–102 character quotes.)

None of this is a reason to loosen the grammar. Layer 1 is the guarantee that
malformed output is *unrepresentable* rather than merely discouraged (§4.5.4),
and it is worth 60% of the runtime. It is recorded so the next person optimising
this does not re-measure the GPU and conclude, as §9.13 did, that there is
nothing left — the lever that exists is a cheaper constrained sampler, not a
faster card.

#### Prompt-side truncation, and batch packing

`LLM_MAX_SIDE_CHARS` (1200) bounds how much of each side of a change is put in
the prompt. Only the prompt: the change record, the side-by-side view and the
validator's grounding pool all keep the full text, so a quote taken from a
truncated span is still verbatim in the change it cites — a prefix of a substring
is a substring — and the cut is marked with an ellipsis, which
`_quote_is_grounded` already tolerates. Without it a section-length rewrite makes
the model read thousands of tokens before writing anything, and can push a batch
past the context window.

`_batch_by_section` now packs short adjacent groups up to `LLM_BATCH_CHANGES`
instead of emitting one generation per section. Recorded honestly: this is
**insurance, not a measured speedup**. Every change in the present corpus carries
an empty `section_path`, so all of them land in one group and the packing has
nothing to do — `nj_terms_2019-10 → 2021-12`, `ca_gtc_2017-04 → 2025-02` and
`21CFR11_2019 → 2023` produce identical batch layouts with and without it. It
matters when section extraction starts populating paths, which is when the
fragmentation appears.

#### What was verified at full scale, and what was not

`contracts/nj_terms_2019-10 → 2021-12`, 270 material changes, budget 60, the
whole path through the API: **1286 s**, 10 batches, 54 entries generated, 4
grounding failures all **recovered** by the L6 re-prompt, summary generated,
zero entries left `failed`. VRAM 578 MiB before the sweep, 3448 MiB while
generating, **152 MiB** after. The same pair through the PDF export and the
`/report` payload confirms the count removal end to end: no count survives in
either, while the summary prose names document figures — "CCC 1005 to CCC 307" —
which is exactly what it should name.

**No end-to-end A/B is reported**, and that is deliberate. The obvious
experiment — the same pair under the old serving configuration — was run and
**discarded**: the unit suite was running on the same machine for part of it, and
with ~60% of generation time on the CPU that contention is worth more than the
effect being measured. A number produced that way would be a fabrication with a
stopwatch attached. The per-component measurements above were each taken
back to back with nothing else running, and they are what the changes are
justified on.

Suite: 428 → **435**.

### 9.21 The frontend — names, model anonymity, and a design pass

Four requests: never show a model name, strip the upload prefixes from filenames
in the AI report, name the metadata columns after the documents rather than `A`
and `B`, and make the interface look designed.

#### The `a_`/`b_` prefix was a storage detail on screen

`app/api.py` writes uploads to `a_<name>` and `b_<name>` so the two sides cannot
collide on disk — which matters precisely because the most common comparison of
all is a file against another revision *of the same name*. The frontend was
printing that path as the document's name, in the header, both view toolbars,
both PDF pane labels and the metadata table.

`lib/docNames.ts` is now the single place that turns a stored name into a label:
prefixes removed when the two names differ, `old_` / `revised_` when they are the
same — because removing the prefixes in that case leaves two identical labels and
no way to tell the panes apart. Metadata columns take the same treatment, headed
with the filename stems, or `Original` / `Revised` when there is nothing to
distinguish. Verified both ways: `ca_gtc_2006-03.pdf → ca_gtc_2007-03.pdf` for
distinct names, and `old_contract.pdf → revised_contract.pdf` with `Original` /
`Revised` columns for two uploads both called `contract.pdf`.

One case only showed up on screen: the metadata table has a `filename` **field**,
whose value is itself an upload path. Left alone it printed `a_ca_gtc_2006-03.pdf`
two lines under the header that had just had the prefix removed, which reads as
the tool contradicting itself. That row goes through the same helper.

The PDF export still prints the stored names — it is generated by
`app/reports.py`, and this pass was scoped to the frontend.

#### The model name is now unreachable, not merely unrendered

It appeared in one place, beside the streaming progress line. Deleting the render
would have left the field in `ReportStreamState` for someone to print again, so
`useReportStream` drops it on the floor and `HealthResponse` omits
`llm_model`/`embedding_model` from the type entirely — extra fields on the wire
are ignored, so the cost is nothing and the rule is enforced by the type system.
Two user-facing strings that used the *word* model were reworded ("the analysis
cannot lower it"), which makes the whole rule checkable: `grep -rn model
frontend/src` now returns comments only.

#### The design pass, and the bug it was hiding

The interface was Tailwind defaults — `slate-*` everywhere, `dark:` variants
duplicated at every call site, four differently-shaped buttons per toolbar, and
`↓ PDF` / `⚠` / `▲` as text glyphs. What replaced it:

- **One palette, two themes, semantic names.** `index.css` defines a warm-neutral
  light ramp and a cool dark one behind `--c-*` variables, exposed through
  `@theme` as `bg-surface`, `border-line`, `text-muted`, `bg-high-soft` and so
  on. Components no longer name raw colours, and the ~120 `dark:` variants they
  carried are gone.
- **One button, one segmented control, one checkbox** (`components/primitives`),
  and a stroked 15-icon set drawn on a single 24-unit grid replacing the text
  glyphs.
- **Recharts removed.** The similarity view drew four bars on a fixed 0–1 domain
  with a 40 kB charting library that could not read the theme's tokens, so it was
  the one panel that did not follow the palette into dark mode. Four rules on a
  grid replace it. Bundle: **1164 kB → 795 kB**.
- **Deep-linkable comparisons.** The job id lives in `?c=` now. A reload used to
  drop the reviewer back at the upload form with the comparison sitting complete
  on the server — easy to do on a report that has been generating for minutes,
  and unrecoverable.

The pass was verified by screenshotting the running app through the DevTools
protocol rather than by typechecking — `chrome --screenshot` is no use here
because it waits for network idle and this app holds an SSE stream open — across
both themes and every tab, plus the same-filename, budget-deferred and
in-progress states.

That is what caught the one real bug in the pass, and it is the kind §9.4 warns
about. `* { border-color: var(--c-line) }` written at the top level of
`index.css` **outranks every Tailwind border utility**, because Tailwind v4 puts
its own rules in cascade layers and unlayered CSS beats all layers. Inactive tabs
grew a grey underline and the active tab's accent underline turned grey with
them. It typechecks, it builds, and it is invisible in a code review. Moved into
`@layer base`.

---

## 10. Troubleshooting

**`Failed to load shared library 'llama.dll'`**
The CUDA runtime is missing. Follow §2.2, including the DLL copy. Confirm with
`python -c "import llama_cpp"`. Falling back to the CPU wheel always works.

**`ai_layer: "unavailable"` in `/v1/health`**
No `.gguf` found in `models/`, or `llama-cpp-python` did not import. Run
`python scripts/download_models.py` then `python scripts/smoke_llm.py`.
Comparisons still work fully — only the report tab is affected.

**Model loads but generation is very slow (< 2 tok/s)**
It is running on CPU. Check `n_gpu_layers` is `-1` and that `nvidia-smi` shows
the process. With only ~3 GB free RAM, CPU inference will also page — close
other applications or set `DOCDIFF_LLM_ENABLED=0`.

**`CUDA out of memory` / model fails to load on GPU**
Lower the context: `DOCDIFF_LLM_N_CTX=4096`. If it persists, another process
holds VRAM (`nvidia-smi`), or switch to `Qwen3-1.7B-Q4_K_M.gguf` via
`DOCDIFF_LLM_MODEL_PATH`.

**`PermissionError: [WinError 32]` during model download**
A previous download still holds the file. Close it and re-run
`scripts/download_models.py` — completed files are skipped and partial ones
resume.

**AI entries all show "Failed verification"**
Working as intended: C25 rejected the model's grounding and the entry is shown
with confidence 0 rather than hidden. Inspect `validation_failures` on the
entry. Persistent failure across a whole run usually means a schema or token
budget problem — see §8.4 items 2 and 3.

**Frontend shows "AI analysis unavailable" but the diff renders**
The intended degraded path. `deterministic_ready` fired, `ai_ready` did not.
Check `/v1/health`.

**`npm run build` fails with `Property 'env' does not exist on ImportMeta`**
`src/vite-env.d.ts` is missing.

**Tests fail with `zss p95 ... exceeds the ... budget`**
The C14 latency gate on a slower machine. Lower `DOCDIFF_MAX_TED_NODES`, or run
`python scripts/bench_ted.py` to re-derive the bound and record the new number.

---

## 11. Licensing reminder

`plan.md` §2 and `CLAUDE.md` both apply to **output**, not just dependencies:

- `legislation/`, `statutes/`, `regulations/`, `tax_forms/`, `scanned/` — US
  federal works, public domain (17 U.S.C. §105), freely redistributable.
- `research_papers/` — third-party copyrighted arXiv PDFs, **local test input
  only**.
- `contracts/` — state and municipal **public records**, which is *not* the same
  as public domain; several contain vendor- and law-firm-authored text.

Publish metrics computed on the corpus; publish the *files* only from the
federal subset. Do not upload corpus documents to any third-party service.
