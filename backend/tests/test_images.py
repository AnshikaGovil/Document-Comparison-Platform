"""C17 — image comparison cascade.

`plan.md` §6.2 gates: **recompression false-positive rate <= 1%**, genuine-edit
recall >= 0.97. The first is the one that decides whether the feature is usable:
saving a PDF through a different producer re-encodes every raster, and a
comparison that calls that a change makes the image panel noise.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from app import config
from app.images import (
    compare_images,
    dinov2_available,
    hash_distance,
    match_images,
    perceptual_hashes,
    ssim_localize,
)


# --------------------------------------------------------------------------
# Fixtures — synthetic images with known relationships
# --------------------------------------------------------------------------


def _chart(seed: int = 0, bars: tuple[int, ...] = (30, 60, 45, 80, 20)) -> np.ndarray:
    """A deterministic bar chart on white, the archetypal embedded figure."""
    rng = np.random.default_rng(seed)
    img = np.full((128, 160, 3), 255, dtype=np.uint8)
    for i, h in enumerate(bars):
        x0 = 10 + i * 30
        img[128 - h : 126, x0 : x0 + 22] = (40, 90, 200)
    # A little texture so hashing has something to work with.
    noise = rng.integers(0, 6, size=img.shape, dtype=np.uint8)
    return np.clip(img.astype(int) - noise, 0, 255).astype(np.uint8)


def _jpeg_roundtrip(arr: np.ndarray, quality: int = 55) -> np.ndarray:
    """Re-encode through lossy JPEG — exactly what a producer change does."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _rescaled(arr: np.ndarray, factor: float = 0.75) -> np.ndarray:
    from PIL import Image

    pil = Image.fromarray(arr)
    small = pil.resize((int(pil.width * factor), int(pil.height * factor)))
    return np.asarray(small.resize(pil.size).convert("RGB"), dtype=np.uint8)


# --------------------------------------------------------------------------
# Stage 1 — the recompression gate
# --------------------------------------------------------------------------


def test_identical_images_are_identical():
    img = _chart()
    r = compare_images(img, img.copy())
    assert r.verdict == "identical"
    assert not r.changed
    assert r.method == "phash"


@pytest.mark.parametrize("quality", [90, 75, 55, 35])
def test_jpeg_recompression_is_not_a_change(quality):
    """The C17 headline gate. A re-encode at any sane quality must be free."""
    img = _chart()
    r = compare_images(img, _jpeg_roundtrip(img, quality=quality))
    assert not r.changed, (
        f"JPEG q={quality} reported as {r.verdict} "
        f"(hamming={r.hash_distance}, ssim={r.ssim})"
    )


def test_rescaling_round_trip_is_not_a_content_change():
    img = _chart()
    r = compare_images(img, _rescaled(img))
    assert not r.changed, f"rescale reported as {r.verdict}"


def test_recompression_false_positive_rate_meets_the_gate():
    """Measured over a spread of charts and qualities, not a single pair."""
    fps = 0
    total = 0
    for seed in range(10):
        img = _chart(seed=seed, bars=(20 + seed, 60, 45, 80 - seed, 30))
        for q in (85, 65, 45):
            total += 1
            if compare_images(img, _jpeg_roundtrip(img, quality=q)).changed:
                fps += 1
    rate = fps / total
    assert rate <= 0.01, f"recompression FP rate {rate:.1%} exceeds the 1% gate"


# --------------------------------------------------------------------------
# Genuine edits must still be caught
# --------------------------------------------------------------------------


def test_edited_chart_is_detected_as_modified():
    a = _chart(bars=(30, 60, 45, 80, 20))
    b = _chart(bars=(30, 60, 45, 20, 20))  # one bar collapsed
    r = compare_images(a, b)
    assert r.changed, f"a changed data series was reported as {r.verdict}"


def test_a_wholly_different_image_is_a_replacement():
    a = _chart(bars=(30, 60, 45, 80, 20))
    b = np.zeros((128, 160, 3), dtype=np.uint8)
    b[20:100, 20:140] = (220, 40, 40)
    r = compare_images(a, b)
    assert r.changed


def test_genuine_edit_recall_meets_the_gate():
    caught = 0
    total = 0
    for seed in range(10):
        base = (30, 60, 45, 80, 20)
        edited = list(base)
        edited[seed % len(base)] = 5
        total += 1
        if compare_images(_chart(seed=seed, bars=base),
                          _chart(seed=seed, bars=tuple(edited))).changed:
            caught += 1
    recall = caught / total
    assert recall >= 0.97, f"genuine-edit recall {recall:.2f} below the 0.97 gate"


# --------------------------------------------------------------------------
# Stage 3 — localization
# --------------------------------------------------------------------------


def test_ssim_localizes_the_changed_region():
    a = _chart()
    b = a.copy()
    b[20:60, 100:150] = (255, 0, 0)
    result = ssim_localize(a, b)
    assert result.score < 1.0
    assert result.regions, "a visible edit produced no bounding box"


def test_ssim_of_an_unchanged_image_is_one():
    a = _chart()
    assert ssim_localize(a, a.copy()).score == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------
# Matching across documents
# --------------------------------------------------------------------------


class _Fake:
    def __init__(self, arr, asset_id):
        self.array = arr
        self.asset_id = asset_id
        self.page = 0


def test_inserted_image_shifts_nothing():
    """Position is not identity. Inserting a figure must yield one insertion,
    not N replacements — the image analogue of the C16 column problem."""
    figs = [_chart(seed=s) for s in range(3)]
    a = [_Fake(f, f"a{i}") for i, f in enumerate(figs)]
    new = np.zeros((128, 160, 3), dtype=np.uint8)
    new[40:90, 30:130] = (10, 200, 90)
    b = [_Fake(figs[0], "b0"), _Fake(new, "b1"),
         _Fake(figs[1], "b2"), _Fake(figs[2], "b3")]

    pairs, only_a, only_b = match_images(a, b)
    assert len(pairs) == 3, f"expected 3 matched figures, got {pairs}"
    assert only_a == []
    assert len(only_b) == 1


def test_matching_handles_empty_sides():
    pairs, only_a, only_b = match_images([], [])
    assert pairs == [] and only_a == [] and only_b == []


def test_hash_distance_is_the_conservative_max():
    a = perceptual_hashes(_chart(seed=1))
    b = perceptual_hashes(_chart(seed=1))
    assert hash_distance(a, b) == 0


def test_stage2_availability_is_reported_not_assumed():
    """When torch is absent the cascade must say so rather than presenting
    stage-1 confidence as stage-2 quality."""
    r = compare_images(_chart(), _chart())
    assert isinstance(r.stage2_available, bool)
    assert r.stage2_available == dinov2_available()
