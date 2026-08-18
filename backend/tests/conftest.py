"""Shared fixtures.

``corpus`` marks tests that need `real_world_corpus/`; they skip cleanly when it
is absent so the unit suite stays runnable on a bare checkout.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import config

CORPUS = config.CORPUS_DIR


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def write(tmp_path: Path):
    def _inner(name: str, text: str) -> Path:
        return _write(tmp_path, name, text)

    return _inner


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    if not CORPUS.exists():
        pytest.skip("real_world_corpus/ not present")
    return CORPUS


def corpus_pair(rel_a: str, rel_b: str) -> tuple[Path, Path]:
    return CORPUS / rel_a, CORPUS / rel_b


def require_corpus(*rels: str) -> list[Path]:
    paths = [CORPUS / r for r in rels]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"corpus files missing: {missing}")
    return paths
