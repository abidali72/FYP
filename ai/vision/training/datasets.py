"""Manifest dataset loader enforcing group/video-ID split disjointness and JPEG augs."""

import csv
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai.vision.training.config import resolve_vision_repo_path


@dataclass(frozen=True, slots=True)
class VisionManifestSample:
    """Single labeled image/crop sample linked to a source group/video identifier."""

    image_path: Path
    label: str
    split: str
    group_id: str


def _normalize_split(raw_split: str) -> str:
    lowered = raw_split.strip().lower()
    if lowered in ("val", "valid", "validation", "dev"):
        return "valid"
    if lowered == "test":
        return "test"
    return "train"


def _resolve_sample_path(raw_path: str, manifest_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    rel_to_manifest = (manifest_dir / candidate).resolve()
    if rel_to_manifest.exists():
        return rel_to_manifest
    return resolve_vision_repo_path(candidate)


def load_vision_manifest(
    manifest_path: Path,
    *,
    require_disjoint_groups: bool = True,
    valid_labels: set[str] | None = None,
) -> dict[str, list[VisionManifestSample]]:
    """Load JSONL or CSV manifest and verify zero cross-split group/video_id leakage."""
    resolved = resolve_vision_repo_path(manifest_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Vision manifest not found: '{resolved}'.")

    rows: list[dict[str, Any]] = []
    if resolved.suffix.lower() in (".jsonl", ".ndjson"):
        for line in resolved.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    rows.append(obj)
    else:
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            rows = [dict(r) for r in csv.DictReader(handle)]

    splits: dict[str, list[VisionManifestSample]] = {
        "train": [],
        "valid": [],
        "test": [],
    }
    group_sets: dict[str, set[str]] = {"train": set(), "valid": set(), "test": set()}

    for row in rows:
        raw_img = str(row.get("image_path") or "").strip()
        raw_label = str(row.get("label") or "").strip()
        raw_split = str(row.get("split") or "train").strip()
        if not raw_img or not raw_label:
            raise ValueError("Each manifest row requires non-empty 'image_path' and 'label'.")
        if valid_labels is not None and raw_label not in valid_labels:
            raise ValueError(
                f"Manifest label '{raw_label}' is not in configured labels {sorted(valid_labels)}."
            )

        img_path = _resolve_sample_path(raw_img, resolved.parent)
        split_name = _normalize_split(raw_split)
        group_id = str(row.get("group_id") or row.get("video_id") or img_path.stem).strip()

        splits[split_name].append(
            VisionManifestSample(
                image_path=img_path,
                label=raw_label,
                split=split_name,
                group_id=group_id,
            )
        )
        group_sets[split_name].add(group_id)

    if require_disjoint_groups:
        tv = group_sets["train"] & group_sets["valid"]
        tt = group_sets["train"] & group_sets["test"]
        vt = group_sets["valid"] & group_sets["test"]
        overlap = tv | tt | vt
        if overlap:
            sample_ids = ", ".join(sorted(overlap)[:5])
            raise ValueError(
                f"Cross-split group/video_id leakage detected across splits: {sample_ids}."
            )

    return splits


def load_rgb_for_training(path: Path) -> np.ndarray:
    """Decode an image file into RGB uint8 array for training/evaluation."""
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)


def recompress_jpeg_rgb(rgb_array: np.ndarray, *, quality: int) -> np.ndarray:
    """Apply in-memory JPEG recompression at `quality` to simulate social-media artifacts."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        return np.asarray(recomp.convert("RGB"), dtype=np.uint8)


def recompress_webp_rgb(rgb_array: np.ndarray, *, quality: int) -> np.ndarray:
    """Apply in-memory WebP recompression to simulate web/messaging app uploads."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buf, format="WEBP", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        return np.asarray(recomp.convert("RGB"), dtype=np.uint8)


def _random_scale_aspect_crop(rgb_array: np.ndarray, *, rng: random.Random) -> np.ndarray:
    """Apply random label-preserving zoom/aspect crop for close-up portrait framing tolerance."""
    from PIL import Image

    h, w = rgb_array.shape[:2]
    if min(h, w) < 32:
        return rgb_array
    scale = rng.uniform(0.78, 0.98)
    aspect = rng.uniform(0.88, 1.12)
    crop_h = max(24, min(h, int(round(h * scale))))
    crop_w = max(24, min(w, int(round(w * scale * aspect))))
    top = rng.randint(0, max(0, h - crop_h))
    left = rng.randint(0, max(0, w - crop_w))
    cropped = rgb_array[top : top + crop_h, left : left + crop_w]
    resized = Image.fromarray(cropped, mode="RGB").resize(
        (w, h),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)


def apply_forensic_augmentations(
    rgb_array: np.ndarray,
    *,
    rng: random.Random,
    jpeg_quality_range: tuple[int, int] | None = (50, 95),
    scale_crop_prob: float = 0.0,
    webp_prob: float = 0.0,
    grayscale_prob: float = 0.0,
    color_jitter_prob: float = 0.0,
) -> np.ndarray:
    """Apply label-preserving flip, framing, lighting, WebP, and JPEG social augmentations."""
    from PIL import Image, ImageEnhance

    out = rgb_array
    if rng.random() < 0.5:
        out = np.ascontiguousarray(out[:, ::-1, :])
    if scale_crop_prob > 0.0 and rng.random() < scale_crop_prob:
        out = _random_scale_aspect_crop(out, rng=rng)
    if grayscale_prob > 0.0 and rng.random() < grayscale_prob:
        gray = Image.fromarray(out, mode="RGB").convert("L").convert("RGB")
        out = np.asarray(gray, dtype=np.uint8)
    if color_jitter_prob > 0.0 and rng.random() < color_jitter_prob:
        pil_img = Image.fromarray(out, mode="RGB")
        pil_img = ImageEnhance.Brightness(pil_img).enhance(rng.uniform(0.88, 1.12))
        pil_img = ImageEnhance.Contrast(pil_img).enhance(rng.uniform(0.88, 1.12))
        out = np.asarray(pil_img, dtype=np.uint8)
    if webp_prob > 0.0 and rng.random() < webp_prob:
        q_low, q_high = jpeg_quality_range if jpeg_quality_range is not None else (45, 92)
        out = recompress_webp_rgb(out, quality=rng.randint(q_low, q_high))
    elif jpeg_quality_range is not None:
        q_low, q_high = jpeg_quality_range
        qf = rng.randint(q_low, q_high)
        out = recompress_jpeg_rgb(out, quality=qf)
    return out
