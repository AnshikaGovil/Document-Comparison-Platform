# Step 0 — System & Environment Profile

Measured on **2026-08-12** on the target machine, before any download or install.
This is the input to the Step 2 model-fitting decision; every deviation from
`plan.md` §4 recorded in `execution_steps.md` traces back to a number on this page.

## 1. Measured specs

| Property | Value | How measured |
|---|---|---|
| OS | Microsoft Windows 11 Home Single Language, 10.0.26200 Build 26200, 64-bit | `Get-CimInstance Win32_OperatingSystem` |
| CPU | AMD Ryzen 7 5800H with Radeon Graphics | `Get-CimInstance Win32_Processor` |
| Cores / threads | 8 physical / 16 logical | ″ |
| Max clock | 3201 MHz | ″ |
| RAM installed | **13.86 GB** (14188 MB visible) | `Win32_ComputerSystem.TotalPhysicalMemory` |
| RAM available at measurement | **~2.2–3.0 GB** | `\Memory\Available MBytes` = 3058 |
| Commit limit (RAM + pagefile) | 25.86 GB | `Win32_OperatingSystem.TotalVirtualMemorySize` |
| GPU 0 | AMD Radeon integrated (Cezanne), shared memory | `Win32_VideoController` |
| GPU 1 | **NVIDIA GeForce RTX 3050 Ti Laptop GPU** | `nvidia-smi` |
| VRAM | **4096 MiB total / 3977 MiB free** | `nvidia-smi --query-gpu=memory.total,memory.free` |
| CUDA compute capability | 8.6 (Ampere) | `nvidia-smi --query-gpu=compute_cap` |
| NVIDIA driver | 546.30 → supports CUDA runtime ≤ 12.3 | `nvidia-smi` |
| Free disk, C: | 42.1 GB | `Win32_LogicalDisk` |
| Free disk, **E: (project drive)** | **64.4 GB** | ″ |
| Free disk, F: | 249.7 GB | ″ |

### Pre-existing toolchain

| Tool | Version | Path |
|---|---|---|
| Python | **3.12.3** | `C:\Program Files\Python312\python.exe` |
| pip | 24.0 (upgraded in venv) | — |
| Node.js | **v24.19.0** | `C:\Program Files\nodejs\node.exe` |
| npm | 11.17.0 | — |
| git | 2.33.0.windows.2 | — |
| CMake | **not installed** | — |

The absent CMake matters: it rules out any Python package that requires a source
build with a C++ toolchain. `llama-cpp-python` must therefore come from a
**prebuilt wheel index**, not from the PyPI sdist.

## 2. The binding constraints

Three numbers decide the model tier, and none of them is the one `plan.md` assumed
(§9.1 A2: "at least 1× A100-80G or 2× A10G"):

1. **VRAM = 4.0 GB.** This is the hard ceiling for any fully GPU-resident model.
2. **Free system RAM ≈ 3 GB**, against 13.86 GB installed. The machine is a daily
   driver with ~11 GB already committed to other processes. CPU-offloaded inference
   competes with that, and spilling to the pagefile on a laptop SSD is the
   difference between "slow" and "unusable".
3. **No CUDA toolkit / no CMake.** Prebuilt wheels only.

## 3. What this rules out from `plan.md` §4

| plan.md selection | Requirement | Available here | Verdict |
|---|---|---|---|
| **Qwen3-32B AWQ-4bit** on vLLM (C24) | ~20 GB VRAM | 4 GB | **Does not fit — by 5×** |
| Qwen3-32B bf16 | ~64 GB VRAM | 4 GB | Does not fit |
| Qwen3-8B (C26 verification tier) | ~5.5 GB @ Q4_K_M | 4 GB VRAM / 3 GB RAM | Does not fit GPU; CPU offload thrashes |
| **vLLM** as the inference server | Linux + CUDA toolkit; no official Windows build | Windows 11, no toolkit | **Unavailable on this platform** |
| **Qwen3-Embedding-4B** (C18 GPU tier) | ~2.5 GB @ Q4 + LLM co-resident | 4 GB shared with C24 | Does not co-reside |
| Qwen3-Embedding-0.6B (C18 **CPU tier**) | ~0.6 GB @ Q8_0 | fits | **Viable — this is the plan's own degraded tier** |
| DINOv2 ViT-B/14 (C17) | 86M params, ~0.4 GB CPU | fits | Viable |
| DeBERTa-v3-large-MNLI (C26) | 0.4B, ~1.6 GB fp32 CPU | fits if loaded alone | Viable with lazy load/unload |

`plan.md` §4.4 and §4.7 already anticipate this situation: it defines a **CPU /
degraded profile** (Qwen3-Embedding-0.6B, no 32B LLM) and schedules its end-to-end
validation as P4.7. This machine *is* that profile, plus a 4 GB GPU that the plan
did not budget for. The implementation therefore targets the degraded profile as
the **default** configuration and keeps the full profile reachable by config.

## 4. Model tier selected for this machine

Decided in Step 2, recorded here for traceability. Full justification and the
head-to-head evidence are in `execution_steps.md` §"Deviations" and
`optimization_log/`.

| Component | plan.md pick | Selected here | Fit |
|---|---|---|---|
| C24 report LLM | Qwen3-32B AWQ / vLLM | **Qwen3-4B-Instruct-2507, Q4_K_M GGUF**, llama.cpp, full GPU offload | 2.5 GB of 4.0 GB VRAM; ~1.4 GB left for KV cache at 8K ctx |
| C24 serving | vLLM + XGrammar | **llama-cpp-python + GBNF grammar** from the same JSON Schema | Equivalent hard schema enforcement |
| C26 entailment | DeBERTa-v3-large-MNLI | same, CPU, lazy-loaded | ~1.6 GB peak, loaded only when the NLI stage runs |
| C18 embeddings | Qwen3-Embedding-4B | **Qwen3-Embedding-0.6B Q8_0 GGUF** (plan's own CPU tier) | ~0.65 GB |
| C18 fallback | BGE-M3 | **bge-m3 Q8_0 GGUF** — head-to-head per Step 3 | ~0.6 GB |

**Why Q4_K_M and not a larger quant of the same 4B model:** at 4096 MiB total VRAM
with ~120 MiB already held by the desktop compositor, the usable budget is ~3.85 GB.
Q5_K_M (≈2.9 GB) and Q6_K (≈3.3 GB) both fit the *weights* but leave 0.9 GB and
0.5 GB respectively for the KV cache and compute buffers. The C24 prompt carries a
cached system prefix plus a batch of ~8 changes, which needs a 8K-token context
window; that costs ~0.5 GB of KV cache at fp16. Q4_K_M is the largest quantization
that holds weights **and** the required context window on-device. This is measured,
not assumed — see `optimization_log/c24_llm.md`.
