"""Step 2 — model acquisition, fitted to this machine.

Downloads the GGUF quantizations selected in `docs/system_profile.md` into
`models/` and records provenance in `models/REGISTRY.toml` (plan.md §2.4:
model card URL, SHA, license, retrieval date).

Every entry below is Apache-2.0 or MIT — green tier per `plan.md` §2.1. The
quantized repacks are hosted by third parties (Unsloth, Qwen); the *weights*
licence is the model author's and is recorded as such.

Run:  python scripts/download_models.py            # download the selected set
      python scripts/download_models.py --all      # include eval-only fallbacks
      python scripts/download_models.py --list     # print the plan, download nothing
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    key: str
    component: str
    repo_id: str
    filename: str
    license: str
    model_card: str
    approx_mb: int
    role: str  # "selected" | "fallback"
    note: str


MODELS: list[ModelSpec] = [
    # --- C24 report generator ------------------------------------------------
    ModelSpec(
        key="llm-qwen3-4b",
        component="C24",
        repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        license="Apache-2.0",
        model_card="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
        approx_mb=2500,
        role="selected",
        note=(
            "Substitution for plan.md §4.6's Qwen3-32B AWQ on vLLM, which needs "
            "~20 GB VRAM against this machine's 4 GB. Largest Qwen3 GGUF that "
            "holds weights AND an 8K KV cache on-device."
        ),
    ),
    ModelSpec(
        key="llm-qwen3-1.7b",
        component="C24",
        repo_id="unsloth/Qwen3-1.7B-GGUF",
        filename="Qwen3-1.7B-Q4_K_M.gguf",
        license="Apache-2.0",
        model_card="https://huggingface.co/Qwen/Qwen3-1.7B",
        approx_mb=1100,
        role="fallback",
        note=(
            "Head-to-head alternative for the Step 3 C24 eval. Same family, so "
            "one tokenizer and one serving config, per plan.md §4.6."
        ),
    ),
    # --- C18 embeddings ------------------------------------------------------
    ModelSpec(
        key="emb-qwen3-0.6b",
        component="C18",
        repo_id="Qwen/Qwen3-Embedding-0.6B-GGUF",
        filename="Qwen3-Embedding-0.6B-Q8_0.gguf",
        license="Apache-2.0",
        model_card="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
        approx_mb=650,
        role="selected",
        note=(
            "plan.md §4.4's own CPU/degraded tier. The 4B GPU tier cannot "
            "co-reside with the C24 model in 4 GB of VRAM."
        ),
    ),
    ModelSpec(
        key="emb-bge-m3",
        component="C18",
        repo_id="gpustack/bge-m3-GGUF",
        filename="bge-m3-Q8_0.gguf",
        license="MIT",
        model_card="https://huggingface.co/BAAI/bge-m3",
        approx_mb=620,
        role="fallback",
        note="plan.md §4.4's named tested fallback. Step 3 runs it head-to-head.",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(spec: ModelSpec, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    target = dest_dir / spec.filename
    if target.exists():
        print(f"  [skip] {spec.filename} already present ({target.stat().st_size / 1e6:.0f} MB)")
        return target

    print(f"  [get ] {spec.repo_id} :: {spec.filename} (~{spec.approx_mb} MB)")
    got = hf_hub_download(
        repo_id=spec.repo_id,
        filename=spec.filename,
        local_dir=str(dest_dir),
    )
    return Path(got)


def write_registry(entries: list[tuple[ModelSpec, Path, str]], dest: Path) -> None:
    lines = [
        "# models/REGISTRY.toml",
        "#",
        "# plan.md §2.4: model licences recorded with model-card URL, SHA, licence",
        "# and retrieval date. Licences DO change (DINOv2 became more permissive",
        "# after community pressure; DINOv3 went the other way), so this file is",
        "# the thing a quarterly re-audit reads.",
        "",
    ]
    for spec, path, digest in entries:
        lines += [
            f"[{spec.key.replace('-', '_').replace('.', '_')}]",
            f'component   = "{spec.component}"',
            f'role        = "{spec.role}"',
            f'repo_id     = "{spec.repo_id}"',
            f'filename    = "{spec.filename}"',
            f'path        = "{path.name}"',
            f'license     = "{spec.license}"',
            f'model_card  = "{spec.model_card}"',
            f'sha256      = "{digest}"',
            f'size_bytes  = {path.stat().st_size}',
            f'retrieved   = "{time.strftime("%Y-%m-%d")}"',
            f'note        = "{spec.note}"',
            "",
        ]
    dest.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="also fetch the eval-only fallback models")
    ap.add_argument("--list", action="store_true", help="print the plan only")
    args = ap.parse_args()

    wanted = [m for m in MODELS if args.all or m.role == "selected"]

    if args.list:
        for m in wanted:
            print(f"{m.key:<18} {m.component:<5} {m.role:<9} ~{m.approx_mb:>5} MB  "
                  f"{m.repo_id}/{m.filename}  [{m.license}]")
        total = sum(m.approx_mb for m in wanted)
        print(f"\ntotal ~{total} MB")
        return 0

    dest_dir = config.MODELS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"models dir: {dest_dir}")

    entries: list[tuple[ModelSpec, Path, str]] = []
    for spec in wanted:
        path = download(spec, dest_dir)
        print("  [hash] computing sha256 ...")
        entries.append((spec, path, sha256_file(path)))

    write_registry(entries, dest_dir / "REGISTRY.toml")
    print(f"\nwrote {dest_dir / 'REGISTRY.toml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
