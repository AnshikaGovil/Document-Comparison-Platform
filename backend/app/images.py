"""C17 — image comparison cascade (`design_document.md` §4.3).

**Scope reminder.** Scanned *pages* are out of scope and the scan gate rejects
them. Images *embedded within* otherwise-digital documents — charts, logos,
diagrams, screenshots, signature blocks, and text rendered as an image — are in
scope, and are what this compares.

Three stages, cheapest first, because the overwhelmingly common answer is
"identical" and it should cost microseconds:

| stage | tool | answers |
|---|---|---|
| 1 | pHash + dHash (`ImageHash`, BSD-2) | exact / near-duplicate |
| 2 | DINOv2 ViT-B/14 (Apache-2.0) | semantically same image, transformed |
| 3 | SSIM (`scikit-image`) + ORB registration (`OpenCV`) | *where* it changed |

`plan.md` §4.5 chose DINOv2 over CLIP-family models because it wins on pure
image-to-image near-duplicate detection, and over DINOv3 because DINOv3's
licence has an approval gate. Stage 2 needs torch, which Step 0 makes optional
on this machine (`requirements-ml.txt`); without it the cascade runs stages 1
and 3 and **says so** in `method`, rather than silently reporting stage-1
confidence as if it were stage-2 quality.

The failure mode this cascade exists to prevent: **re-encoding an unchanged
image must not be a change.** Saving a PDF through a different producer
re-compresses every embedded raster, and a byte-hash comparison reports the
entire document's imagery as modified. `plan.md` §6.2 gates that at <= 1% false
positives.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from . import config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


@dataclass
class ExtractedImage:
    asset_id: str
    page: int
    bbox: tuple[float, float, float, float]
    array: np.ndarray  # HxWx3 uint8
    sha256: str

    @property
    def size(self) -> tuple[int, int]:
        return (self.array.shape[1], self.array.shape[0])


def _to_rgb_array(img) -> np.ndarray:
    from PIL import Image

    if not isinstance(img, Image.Image):  # pragma: no cover
        raise TypeError(type(img))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def extract_images(path: Path, *, max_images: int | None = None) -> list[ExtractedImage]:
    """Render each embedded image object to pixels via pypdfium2.

    Rendering rather than pulling the raw stream is deliberate: the raw stream
    is producer-specific (JPEG vs Flate vs JBIG2, different colour spaces), and
    comparing raw bytes is exactly the false-positive generator described above.
    Rendered pixels are the thing a reader actually sees.
    """
    limit = max_images if max_images is not None else config.IMAGE_MAX_PER_DOC
    out: list[ExtractedImage] = []
    try:
        import pypdfium2 as pdfium
    except ImportError:  # pragma: no cover
        return out

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:  # noqa: BLE001
        log.info("image extraction: cannot open %s: %s", path.name, exc)
        return out

    try:
        for page_index in range(len(pdf)):
            if len(out) >= limit:
                break
            try:
                page = pdf[page_index]
                objects = list(page.get_objects())
            except Exception:  # noqa: BLE001
                continue
            for obj in objects:
                if len(out) >= limit:
                    break
                if getattr(obj, "type", None) != pdfium.raw.FPDF_PAGEOBJ_IMAGE:
                    continue
                try:
                    bitmap = obj.get_bitmap(render=True)
                    pil = bitmap.to_pil()
                    arr = _to_rgb_array(pil)
                    x0, y0, x1, y1 = obj.get_pos()
                except Exception:  # noqa: BLE001 - a single unreadable image
                    continue
                if arr.shape[0] < config.IMAGE_MIN_PX or arr.shape[1] < config.IMAGE_MIN_PX:
                    continue
                digest = hashlib.sha256(arr.tobytes()).hexdigest()
                out.append(
                    ExtractedImage(
                        asset_id=f"img_p{page_index}_{len(out)}",
                        page=page_index,
                        bbox=(float(x0), float(y0), float(x1), float(y1)),
                        array=arr,
                        sha256=digest,
                    )
                )
    finally:
        try:
            pdf.close()
        except Exception:  # noqa: BLE001
            pass
    return out


# --------------------------------------------------------------------------
# Stage 1 — perceptual hashing
# --------------------------------------------------------------------------


def perceptual_hashes(arr: np.ndarray) -> tuple[object, object]:
    """(pHash, dHash). Both, because they fail differently.

    pHash is robust to compression and gamma; dHash is robust to scaling but
    sensitive to structural edits. Requiring both to agree is what keeps a
    re-encode from looking like an edit and a genuine edit from looking like a
    re-encode.
    """
    import imagehash
    from PIL import Image

    pil = Image.fromarray(arr)
    return imagehash.phash(pil), imagehash.dhash(pil)


def hash_distance(a: tuple[object, object], b: tuple[object, object]) -> int:
    """Max of the two Hamming distances — the conservative reading."""
    return max(int(a[0] - b[0]), int(a[1] - b[1]))


# --------------------------------------------------------------------------
# Stage 2 — DINOv2 embeddings (optional)
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_dinov2():
    """(processor, model, ok). Never raises — stage 2 is optional."""
    try:
        import torch  # noqa: F401
        from transformers import AutoImageProcessor, AutoModel  # type: ignore
    except Exception as exc:
        log.info("C17 stage 2 unavailable (optional deps missing): %s", exc)
        return None, None, False
    try:
        name = config.IMAGE_EMBED_MODEL
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModel.from_pretrained(name)
        model.eval()
        return proc, model, True
    except Exception as exc:  # pragma: no cover
        log.warning("C17 DINOv2 failed to load: %s", exc)
        return None, None, False


def dinov2_available() -> bool:
    if not config.IMAGE_EMBED_ENABLED:
        return False
    return _load_dinov2()[2]


def embed_images(arrays: Sequence[np.ndarray]) -> np.ndarray | None:
    proc, model, ok = _load_dinov2()
    if not ok:
        return None
    import torch
    from PIL import Image

    pils = [Image.fromarray(a) for a in arrays]
    with torch.no_grad():
        inputs = proc(images=pils, return_tensors="pt")
        out = model(**inputs)
    # CLS token is DINOv2's global image descriptor.
    vecs = out.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


# --------------------------------------------------------------------------
# Stage 3 — SSIM localization
# --------------------------------------------------------------------------


def _to_gray(arr: np.ndarray) -> np.ndarray:
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(
        np.float32
    )


def register(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Warp `b` onto `a` using ORB features + a partial affine estimate.

    Without registration, an image that was merely shifted or rescaled produces
    a full-frame SSIM difference and every pixel reads as changed. Falls back to
    a plain resize when too few correspondences are found, which is the honest
    outcome for images that genuinely share no structure.
    """
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return _resize_to(b, a.shape[:2])

    ga = _to_gray(a).astype(np.uint8)
    gb = _to_gray(b).astype(np.uint8)
    try:
        orb = cv2.ORB_create(nfeatures=500)
        ka, da = orb.detectAndCompute(ga, None)
        kb, db = orb.detectAndCompute(gb, None)
        if da is None or db is None or len(ka) < 8 or len(kb) < 8:
            return _resize_to(b, a.shape[:2])
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(da, db), key=lambda m: m.distance)[:80]
        if len(matches) < 8:
            return _resize_to(b, a.shape[:2])
        src = np.float32([kb[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([ka[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
        if matrix is None:
            return _resize_to(b, a.shape[:2])
        return cv2.warpAffine(b, matrix, (a.shape[1], a.shape[0]))
    except Exception:  # noqa: BLE001
        return _resize_to(b, a.shape[:2])


def _resize_to(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    pil = Image.fromarray(arr).resize((shape[1], shape[0]))
    return np.asarray(pil, dtype=np.uint8)


@dataclass
class SsimResult:
    score: float
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)
    changed_area_fraction: float = 0.0
    peak_amplitude: float = 0.0


def ssim_localize(a: np.ndarray, b: np.ndarray) -> SsimResult:
    """Windowed SSIM, plus the *amplitude* and extent of each differing region.

    The global SSIM score alone cannot separate the two cases this component
    must never confuse:

    * **Re-encoding** perturbs every pixel slightly. It produces a mediocre
      global score from diffuse, low-amplitude speckle spread across the frame.
    * **An edit** perturbs a few pixels enormously. It can produce a *better*
      global score than a heavy re-encode while being the only one of the two
      that is a real change.

    Thresholding the global score therefore trades one failure for the other —
    measured at a 30% recompression false-positive rate against 80% edit recall.
    What actually distinguishes them is whether the difference is *concentrated
    and large*, so this reports per-region amplitude and lets the caller decide
    on that.
    """
    from skimage.metrics import structural_similarity

    warped = register(a, b)
    ga, gb = _to_gray(a), _to_gray(warped)
    win = min(7, min(ga.shape) - (1 - min(ga.shape) % 2))
    if win < 3:
        return SsimResult(score=1.0 if np.array_equal(ga, gb) else 0.0)

    score, diff = structural_similarity(
        ga, gb, full=True, data_range=255.0, win_size=win
    )
    abs_diff = np.abs(ga - gb)
    mask = (diff < config.IMAGE_SSIM_REGION_THRESHOLD).astype(np.uint8)

    boxes = _bounding_boxes(mask)
    total_px = float(ga.size) or 1.0
    changed_px = float(mask.sum())

    # Amplitude is measured per region, then maxed: one genuinely altered area
    # is a change even when the rest of the frame is pristine.
    #
    # Only *compact* regions count. Heavy compression eventually produces a
    # single contour spanning the whole frame at ~20% density — high amplitude,
    # but sparse and global. A real edit fills its own bounding box: replacing a
    # chart bar with background changes essentially every pixel inside the bar.
    # Fill ratio is what separates "this area was rewritten" from "the whole
    # picture degraded a bit", and without it the last recompression false
    # positive survives every amplitude threshold that still catches edits.
    peak = 0.0
    for x, y, w, h in boxes:
        window = abs_diff[y : y + h, x : x + w]
        region_mask = mask[y : y + h, x : x + w].astype(bool)
        if not region_mask.any():
            continue
        fill = float(region_mask.mean())
        if fill < config.IMAGE_REGION_MIN_FILL:
            continue
        peak = max(peak, float(window[region_mask].mean()))

    return SsimResult(
        score=float(score),
        regions=boxes,
        changed_area_fraction=changed_px / total_px,
        peak_amplitude=peak,
    )


def _bounding_boxes(mask: np.ndarray, min_area: int = 64) -> list[tuple[int, int, int, int]]:
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return []
    # Close small gaps first so compression speckle does not fragment into
    # hundreds of one-pixel "regions" while a real edit stays one region.
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            boxes.append((int(x), int(y), int(w), int(h)))
    boxes.sort(key=lambda b: -(b[2] * b[3]))
    return boxes[:20]


# --------------------------------------------------------------------------
# The cascade
# --------------------------------------------------------------------------


@dataclass
class ImageComparison:
    verdict: str  # identical | near_duplicate | modified | replaced
    method: str  # which stage decided
    hash_distance: int | None = None
    embedding_cosine: float | None = None
    ssim: float | None = None
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)
    stage2_available: bool = True

    @property
    def changed(self) -> bool:
        return self.verdict in {"modified", "replaced"}


def compare_images(a: np.ndarray, b: np.ndarray) -> ImageComparison:
    """Run the three-stage cascade over one image pair."""
    ha, hb = perceptual_hashes(a), perceptual_hashes(b)
    dist = hash_distance(ha, hb)

    # Stage 1a: perceptually identical. This is the re-encode case, and it must
    # be free — both in compute and in false positives.
    if dist <= config.IMAGE_PHASH_IDENTICAL_MAX_HAMMING:
        return ImageComparison(
            verdict="identical", method="phash", hash_distance=dist,
            stage2_available=dinov2_available(),
        )

    # Stage 2: is it the same picture, transformed?
    cosine: float | None = None
    vecs = embed_images([a, b]) if dinov2_available() else None
    if vecs is not None:
        cosine = float(np.clip(np.dot(vecs[0], vecs[1]), -1.0, 1.0))
        if cosine < config.IMAGE_EMBED_DIFFERENT_MAX_COSINE:
            return ImageComparison(
                verdict="replaced", method="dinov2", hash_distance=dist,
                embedding_cosine=cosine,
            )

    # A large hash distance with no embedding to appeal to means two pictures
    # that do not resemble each other.
    if vecs is None and dist > config.IMAGE_PHASH_SIMILAR_MAX_HAMMING:
        return ImageComparison(
            verdict="replaced", method="phash-only", hash_distance=dist,
            stage2_available=False,
        )

    # Stage 3: same picture, so localize what moved and judge on amplitude.
    ssim = ssim_localize(a, b)
    edited = (
        ssim.peak_amplitude >= config.IMAGE_REGION_MIN_AMPLITUDE
        and ssim.changed_area_fraction >= config.IMAGE_REGION_MIN_AREA_FRACTION
    )
    if not edited:
        return ImageComparison(
            verdict="near_duplicate", method="ssim", hash_distance=dist,
            embedding_cosine=cosine, ssim=ssim.score,
            stage2_available=vecs is not None,
        )
    return ImageComparison(
        verdict="modified", method="ssim", hash_distance=dist,
        embedding_cosine=cosine, ssim=ssim.score, regions=ssim.regions,
        stage2_available=vecs is not None,
    )


# --------------------------------------------------------------------------
# Image-to-image matching across two documents
# --------------------------------------------------------------------------


def match_images(
    images_a: list[ExtractedImage], images_b: list[ExtractedImage]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment on perceptual-hash distance (§4.3).

    Position is not identity: inserting a figure shifts every later one, and
    comparing figure 3 to figure 4 reports two replacements where the truth is
    one insertion — the image analogue of the table problem C16 solves.
    """
    from scipy.optimize import linear_sum_assignment

    if not images_a or not images_b:
        return [], list(range(len(images_a))), list(range(len(images_b)))

    ha = [perceptual_hashes(im.array) for im in images_a]
    hb = [perceptual_hashes(im.array) for im in images_b]

    cost = np.zeros((len(ha), len(hb)), dtype=float)
    for i, x in enumerate(ha):
        for j, y in enumerate(hb):
            cost[i, j] = hash_distance(x, y)

    rows, cols = linear_sum_assignment(cost)
    pairs: list[tuple[int, int]] = []
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    for i, j in zip(rows, cols):
        if cost[i, j] <= config.IMAGE_MATCH_MAX_HAMMING:
            pairs.append((int(i), int(j)))
            matched_a.add(int(i))
            matched_b.add(int(j))

    unmatched_a = [i for i in range(len(images_a)) if i not in matched_a]
    unmatched_b = [j for j in range(len(images_b)) if j not in matched_b]
    return pairs, unmatched_a, unmatched_b


def compare_documents_images(path_a: Path, path_b: Path) -> list[dict]:
    """Full C17 path for a document pair. Returns serialisable findings."""
    images_a = extract_images(path_a)
    images_b = extract_images(path_b)
    pairs, only_a, only_b = match_images(images_a, images_b)

    out: list[dict] = []
    for i, j in pairs:
        result = compare_images(images_a[i].array, images_b[j].array)
        if not result.changed:
            continue
        out.append(
            {
                "kind": result.verdict,
                "asset_a": images_a[i].asset_id,
                "asset_b": images_b[j].asset_id,
                "page_a": images_a[i].page,
                "page_b": images_b[j].page,
                "ssim": result.ssim,
                "hash_distance": result.hash_distance,
                "embedding_cosine": result.embedding_cosine,
                "regions": result.regions,
                "method": result.method,
            }
        )
    for i in only_a:
        out.append({"kind": "image_deleted", "asset_a": images_a[i].asset_id,
                    "page_a": images_a[i].page, "method": "match"})
    for j in only_b:
        out.append({"kind": "image_inserted", "asset_b": images_b[j].asset_id,
                    "page_b": images_b[j].page, "method": "match"})
    return out
