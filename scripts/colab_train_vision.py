"""End-to-end Google Colab GPU pipeline (v2 & v3) for Vision manipulation and deepfake models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _assign_split(group_id: str, seed: int = 42) -> str:
    bucket = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()[0] % 10
    if bucket == 8:
        return "valid"
    if bucket == 9:
        return "test"
    return "train"


def _to_rgb_pil(raw_image: Any) -> Any:
    from PIL import Image, ImageOps

    if isinstance(raw_image, Image.Image):
        return ImageOps.exif_transpose(raw_image).convert("RGB")
    if isinstance(raw_image, dict):
        raw_bytes = raw_image.get("bytes")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                return ImageOps.exif_transpose(im).convert("RGB")
        raw_path = raw_image.get("path")
        if raw_path:
            with Image.open(raw_path) as im:
                return ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(raw_image, bytes | bytearray):
        with Image.open(io.BytesIO(raw_image)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    raise TypeError(f"Unsupported image object type: {type(raw_image).__name__}")


def _decode_rgb_or_none(raw_image: Any, *, min_dim: int = 24) -> Any | None:
    try:
        pil_img = _to_rgb_pil(raw_image)
    except (OSError, TypeError, ValueError):
        return None
    w, h = pil_img.size
    if min(w, h) < min_dim:
        return None
    return pil_img


def _image_fingerprint(rgb_pil: Any) -> str:
    """Compute a compact resolution-invariant grayscale perceptual digest for dedup."""
    from PIL import Image

    tiny = rgb_pil.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    return hashlib.sha256(tiny.tobytes()).hexdigest()[:24]


def _load_benchmark_fingerprints() -> set[str]:
    """Hash local held-out benchmark Vision images so zero eval photos leak into training."""
    from PIL import Image, ImageOps

    bm_root = REPO_ROOT / "datasets" / "benchmarks" / "vision_multimodal"
    if not bm_root.is_dir():
        return set()

    fps: set[str] = set()
    for manifest_file in bm_root.glob("*/manifest.json"):
        try:
            items = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("image_path", "qf70_path"):
                rel = item.get(key)
                if not rel:
                    continue
                img_path = REPO_ROOT / str(rel)
                if not img_path.is_file():
                    continue
                try:
                    with Image.open(img_path) as im:
                        fps.add(_image_fingerprint(ImageOps.exif_transpose(im).convert("RGB")))
                except OSError:
                    continue
    return fps


def _ensure_face_detector() -> Any:
    """Load Apache-2.0 MediaPipe BlazeFace detector aligned with runtime deepfake inference."""
    from ai.vision.models.download import download_mediapipe_face_detector
    from ai.vision.models.face_detector import MediaPipeFaceDetector

    mp_dir = REPO_ROOT / "model_artifacts" / "vision" / "mediapipe_face_detector"
    onnx_path = mp_dir / "face_detector.onnx"
    data_path = mp_dir / "face_detector.data"
    if not (onnx_path.is_file() and data_path.is_file()):
        print(
            "Downloading Apache-2.0 MediaPipe BlazeFace detector for crop-aligned v3 training...",
            flush=True,
        )
        onnx_path = download_mediapipe_face_detector(mp_dir)
    return MediaPipeFaceDetector(onnx_path, score_threshold=0.55, max_faces=2)


_ensure_yunet_detector = _ensure_face_detector


def _extract_yunet_face_crop(
    rgb_pil: Any,
    detector: Any,
    *,
    margin: float = 1.3,
) -> tuple[Any | None, float]:
    """Return primary 1.3x-margin face crop PIL image and box area ratio."""
    import numpy as np
    from PIL import Image

    from ai.vision.preprocessing.face_crop import crop_face_with_margin

    arr = np.asarray(rgb_pil, dtype=np.uint8)
    h, w = arr.shape[:2]
    if min(w, h) < 64:
        return None, 0.0
    boxes = detector.detect(arr)
    if not boxes:
        return None, 0.0
    primary = boxes[0]
    if min(primary.width, primary.height) < 20:
        return None, 0.0
    area_ratio = float(primary.width * primary.height) / float(max(1, w * h))
    cropped = crop_face_with_margin(arr, primary, margin=margin)
    if min(cropped.shape[:2]) < 32:
        return None, area_ratio
    return Image.fromarray(cropped, mode="RGB"), area_ratio


def _format_manifest_image_path(img_path: Path) -> str:
    try:
        return img_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return img_path.resolve().as_posix()


def _save_image_variants(
    rgb_pil: Any,
    *,
    images_dir: Path,
    stem: str,
    label: str,
    split: str,
    group_id: str,
    source_name: str = "dataset",
    add_benign_distortions: bool = False,
    add_valid_distortion: bool = False,
    add_portrait_variants: bool = False,
) -> list[dict[str, str]]:
    from PIL import Image

    rows: list[dict[str, str]] = []

    def _row(img_path: Path) -> dict[str, str]:
        return {
            "image_path": _format_manifest_image_path(img_path),
            "label": label,
            "split": split,
            "group_id": group_id,
            "source": source_name,
        }

    orig_path = images_dir / f"{stem}.jpg"
    rgb_pil.save(orig_path, format="JPEG", quality=95)
    rows.append(_row(orig_path))

    if add_benign_distortions and split == "train":
        for suffix, quality in (("qf45", 45), ("qf30", 30)):
            qf_path = images_dir / f"{stem}_{suffix}.jpg"
            rgb_pil.save(qf_path, format="JPEG", quality=quality)
            rows.append(_row(qf_path))

        w, h = rgb_pil.size
        target_w = 480 if w > 480 else max(160, w // 2)
        target_h = max(64, round(h * (target_w / max(1, w))))
        resized = rgb_pil.resize((target_w, target_h), Image.Resampling.BILINEAR)
        resize_path = images_dir / f"{stem}_resized.png"
        resized.save(resize_path, format="PNG")
        rows.append(_row(resize_path))

    if add_portrait_variants and split == "train":
        w, h = rgb_pil.size
        lowres = rgb_pil.resize(
            (min(224, max(96, w // 2)), min(224, max(96, h // 2))),
            Image.Resampling.BILINEAR,
        )
        low_path = images_dir / f"{stem}_low224.jpg"
        lowres.save(low_path, format="JPEG", quality=75)
        rows.append(_row(low_path))

    if add_valid_distortion and split == "valid":
        # Include deterministic compressed validation copies so calibration & epoch selection
        # optimize against social-media compression as well as clean uploads.
        val_qf_path = images_dir / f"{stem}_val_qf55.jpg"
        rgb_pil.save(val_qf_path, format="JPEG", quality=55)
        rows.append(_row(val_qf_path))

    return rows


def _manifest_is_cached(manifest_path: Path, min_rows: int = 100) -> bool:
    if not manifest_path.is_file() or manifest_path.stat().st_size < 1000:
        return False
    lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < min_rows:
        return False
    first = json.loads(lines[0])
    img_path = REPO_ROOT / str(first.get("image_path") or "")
    return img_path.is_file()


def _download_file_atomic(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 1_000,
    timeout: float = 180.0,
) -> Path:
    import httpx

    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} downloading {url}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        handle.write(chunk)
            if tmp_path.stat().st_size < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({tmp_path.stat().st_size}B): {url}")
            tmp_path.replace(dest)
            return dest
        except (httpx.HTTPError, OSError, RuntimeError) as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_exc}") from last_exc


def _discover_parquet_urls(
    dataset_id: str,
    *,
    config: str = "default",
    split: str = "train",
    max_shards: int | None = None,
) -> list[str]:
    """Resolve parquet shard URLs via datasets-server API or repository data/ tree."""
    import httpx

    urls: list[str] = []
    try:
        resp = httpx.get(
            "https://datasets-server.huggingface.co/parquet",
            params={"dataset": dataset_id},
            timeout=20.0,
            follow_redirects=True,
        )
        if resp.status_code == 200:
            pfiles = resp.json().get("parquet_files") or []
            filtered = [
                f["url"]
                for f in pfiles
                if f.get("split") == split
                and (not config or f.get("config") == config)
                and f.get("url")
            ]
            if not filtered and config == "default":
                filtered = [f["url"] for f in pfiles if f.get("split") == split and f.get("url")]
            urls = filtered
    except httpx.HTTPError:
        urls = []

    if not urls:
        for subdir in ("data", ""):
            api_url = f"https://huggingface.co/api/datasets/{dataset_id}/tree/main/{subdir}".rstrip(
                "/"
            )
            try:
                tr = httpx.get(api_url, timeout=20.0, follow_redirects=True)
                if tr.status_code == 200 and isinstance(tr.json(), list):
                    found = sorted(
                        item["path"]
                        for item in tr.json()
                        if str(item.get("path") or "").endswith(".parquet")
                        and (not split or split in str(item.get("path") or "").lower())
                    )
                    if found:
                        urls = [
                            f"https://huggingface.co/datasets/{dataset_id}/resolve/main/{p}"
                            for p in found
                        ]
                        break
            except httpx.HTTPError:
                continue

    if not urls:
        urls = [
            f"https://huggingface.co/api/datasets/{dataset_id}/parquet/{config}/{split}/0.parquet"
        ]
    return urls[:max_shards] if max_shards is not None else urls


def _download_parquet_shard(
    dataset_id: str,
    split: str = "train",
    cache_dir: Path | None = None,
    *,
    shard_url: str | None = None,
    shard_index: int = 0,
    config: str = "default",
) -> Path:
    """Download a single HF dataset parquet shard atomically with retries."""
    target_dir = cache_dir or (REPO_ROOT / "datasets" / "raw" / "vision_parquet")
    safe_name = dataset_id.replace("/", "__")
    dest = target_dir / f"{safe_name}_{config}_{split}_{shard_index}.parquet"
    if dest.is_file() and dest.stat().st_size >= 5_000:
        print(f"Using cached parquet shard: {dest}", flush=True)
        return dest

    url = shard_url or (
        f"https://huggingface.co/api/datasets/{dataset_id}/parquet/{config}/{split}/{shard_index}.parquet"
    )
    print(
        f"Downloading {dataset_id} ({config}/{split} #{shard_index}) parquet...",
        flush=True,
    )
    return _download_file_atomic(url, dest, min_bytes=5_000)


def _iter_parquet_columns(
    parquet_path: Path,
    columns: list[str],
) -> Iterator[dict[str, Any]]:
    """Stream selected columns from a local parquet shard without Hub streaming API calls."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    available = set(pf.schema_arrow.names)
    selected = [col for col in columns if col in available]
    if not selected:
        return
    for batch in pf.iter_batches(batch_size=512, columns=selected):
        yield from batch.to_pylist()


def _iter_parquet_image_rows(parquet_path: Path) -> Iterator[dict[str, Any]]:
    """Backward-compatible single-shard streamer yielding {image, label} dicts."""
    for row in _iter_parquet_columns(parquet_path, ["image", "label"]):
        yield {"image": row.get("image"), "label": row.get("label")}


def _collect_from_parquet(
    *,
    dataset_id: str,
    prefix: str,
    lbl_map: dict[int, str],
    per_class: int,
    seed: int,
    images_dir: Path,
    add_benign_distortions: bool,
    skip_fn: Any = None,
    label_col: str = "label",
    image_col: str = "image",
    max_shards: int = 5,
    seen_fps: set[str] | None = None,
    detector: Any | None = None,
    require_face: bool = False,
    add_valid_distortion: bool = False,
    add_portrait_variants: bool = False,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Collect balanced, group-disjoint image rows across one or more HF parquet shards."""
    shard_urls = _discover_parquet_urls(dataset_id, split="train", max_shards=max_shards)
    target_labels = tuple(lbl_map.values())
    counts: Counter[str] = Counter()
    rows_out: list[dict[str, str]] = []
    global_idx = 0

    for shard_idx, url in enumerate(shard_urls):
        if all(counts[lbl] >= per_class for lbl in target_labels):
            break
        parquet_path = _download_parquet_shard(
            dataset_id,
            "train",
            shard_url=url,
            shard_index=shard_idx,
        )
        cols = [image_col] + ([label_col] if label_col else [])
        for row in _iter_parquet_columns(parquet_path, cols):
            idx = global_idx
            global_idx += 1
            if skip_fn is not None and skip_fn(idx):
                continue
            if all(counts[lbl] >= per_class for lbl in target_labels):
                break
            raw_lbl = 0 if not label_col else row.get(label_col)
            if raw_lbl is None:
                continue
            try:
                lbl_key = int(raw_lbl)
            except (TypeError, ValueError):
                continue
            if lbl_key not in lbl_map:
                continue
            label = lbl_map[lbl_key]
            if counts[label] >= per_class:
                continue
            rgb_pil = _decode_rgb_or_none(row.get(image_col))
            if rgb_pil is None:
                continue
            if seen_fps is not None:
                fp = _image_fingerprint(rgb_pil)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
            target_pil = rgb_pil
            if detector is not None:
                crop_pil, _ = _extract_yunet_face_crop(rgb_pil, detector, margin=1.3)
                if crop_pil is not None:
                    target_pil = crop_pil
                elif require_face:
                    continue

            group_id = f"{prefix}_{label}_{idx:06d}"
            split = _assign_split(group_id, seed)
            rows_out.extend(
                _save_image_variants(
                    target_pil,
                    images_dir=images_dir,
                    stem=group_id,
                    label=label,
                    split=split,
                    group_id=group_id,
                    source_name=prefix,
                    add_benign_distortions=add_benign_distortions,
                    add_valid_distortion=add_valid_distortion and (idx % 3 == 0),
                    add_portrait_variants=add_portrait_variants and (idx % 2 == 0),
                )
            )
            counts[label] += 1
    return rows_out, counts


def _collect_flux_t2i_samples(
    *,
    dataset_id: str = "Rapidata/Flux-2-pro_t2i_human_preference",
    prefix: str,
    target_label: str,
    max_items: int,
    seed: int,
    images_dir: Path,
    seen_fps: set[str],
    detector: Any | None = None,
    require_face: bool = False,
    max_shards: int = 3,
    add_benign_distortions: bool = False,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Collect 1024px modern Flux-2-Pro & GPT-4o generated imagery (optionally YuNet faces)."""
    shard_urls = _discover_parquet_urls(dataset_id, split="train", max_shards=max_shards)
    counts: Counter[str] = Counter()
    rows_out: list[dict[str, str]] = []
    idx = 0

    for shard_idx, url in enumerate(shard_urls):
        if counts[target_label] >= max_items:
            break
        parquet_path = _download_parquet_shard(
            dataset_id,
            "train",
            shard_url=url,
            shard_index=shard_idx,
        )
        for row in _iter_parquet_columns(parquet_path, ["image1", "image2", "model1", "model2"]):
            if counts[target_label] >= max_items:
                break
            idx += 1
            for img_col, mod_col in (("image1", "model1"), ("image2", "model2")):
                if counts[target_label] >= max_items:
                    break
                rgb_pil = _decode_rgb_or_none(row.get(img_col))
                if rgb_pil is None:
                    continue
                fp = _image_fingerprint(rgb_pil)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                target_pil = rgb_pil
                if detector is not None:
                    crop_pil, _ = _extract_yunet_face_crop(rgb_pil, detector, margin=1.3)
                    if crop_pil is not None:
                        target_pil = crop_pil
                    elif require_face:
                        continue
                model_tag = str(row.get(mod_col) or "flux").replace("/", "_")[:24]
                group_id = f"{prefix}_{idx:06d}_{img_col}"
                split = _assign_split(group_id, seed)
                rows_out.extend(
                    _save_image_variants(
                        target_pil,
                        images_dir=images_dir,
                        stem=group_id,
                        label=target_label,
                        split=split,
                        group_id=group_id,
                        source_name=f"{prefix}:{model_tag}",
                        add_benign_distortions=add_benign_distortions,
                        add_valid_distortion=(idx % 4 == 0),
                    )
                )
                counts[target_label] += 1
    return rows_out, counts


def _extract_gif_keyframes(gif_bytes: bytes, *, max_frames: int = 2) -> list[Any]:
    """Decode evenly spaced RGB keyframes from an animated GIF/WebP video preview."""
    from PIL import Image

    frames: list[Any] = []
    with Image.open(io.BytesIO(gif_bytes)) as im:
        n_frames = max(1, int(getattr(im, "n_frames", 1)))
        indices = (
            [0]
            if n_frames == 1 or max_frames <= 1
            else sorted(
                {
                    min(n_frames - 1, round(i * (n_frames - 1) / (max_frames - 1)))
                    for i in range(max_frames)
                }
            )
        )
        for fi in indices:
            im.seek(fi)
            frames.append(im.convert("RGB").copy())
    return frames


def _collect_rapidata_video_frames(
    *,
    dataset_ids: list[str],
    prefix: str,
    target_label: str,
    max_frames_total: int,
    seed: int,
    images_dir: Path,
    seen_fps: set[str],
    detector: Any | None = None,
    require_face: bool = False,
    frames_per_video: int = 2,
    add_benign_distortions: bool = False,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Collect Sora-2 / Veo-3 / Veo-3.1 AI video keyframes grouped strictly by video_stem."""
    import httpx

    counts: Counter[str] = Counter()
    rows_out: list[dict[str, str]] = []
    seen_videos: set[str] = set()
    client = httpx.Client(timeout=30.0, follow_redirects=True)

    try:
        for ds in dataset_ids:
            if counts[target_label] >= max_frames_total:
                break
            shard_urls = _discover_parquet_urls(ds, split="train", max_shards=1)
            if not shard_urls:
                continue
            pq_path = _download_parquet_shard(ds, "train", shard_url=shard_urls[0], shard_index=0)
            for row in _iter_parquet_columns(pq_path, ["video1", "video2", "model1", "model2"]):
                if counts[target_label] >= max_frames_total:
                    break
                for v_col, m_col in (("video1", "model1"), ("video2", "model2")):
                    if counts[target_label] >= max_frames_total:
                        break
                    url = str(row.get(v_col) or "").strip()
                    if not url.startswith("http"):
                        continue
                    v_stem = Path(url.split("?")[0]).stem
                    if not v_stem or v_stem in seen_videos:
                        continue
                    seen_videos.add(v_stem)
                    try:
                        resp = client.get(url)
                        if resp.status_code != 200 or len(resp.content) < 2048:
                            continue
                        extracted = _extract_gif_keyframes(
                            resp.content, max_frames=frames_per_video
                        )
                    except (httpx.HTTPError, OSError, ValueError):
                        continue

                    model_tag = str(row.get(m_col) or "t2v").replace("/", "_")[:24]
                    group_id = f"{prefix}_{v_stem}"
                    split = _assign_split(group_id, seed)
                    for f_idx, frame_pil in enumerate(extracted):
                        if counts[target_label] >= max_frames_total:
                            break
                        fp = _image_fingerprint(frame_pil)
                        if fp in seen_fps:
                            continue
                        seen_fps.add(fp)
                        target_pil = frame_pil
                        if detector is not None:
                            crop_pil, _ = _extract_yunet_face_crop(frame_pil, detector, margin=1.3)
                            if crop_pil is not None:
                                target_pil = crop_pil
                            elif require_face:
                                continue
                        stem = f"{group_id}_f{f_idx}"
                        rows_out.extend(
                            _save_image_variants(
                                target_pil,
                                images_dir=images_dir,
                                stem=stem,
                                label=target_label,
                                split=split,
                                group_id=group_id,
                                source_name=f"{prefix}:{model_tag}",
                                add_benign_distortions=add_benign_distortions and f_idx == 0,
                            )
                        )
                        counts[target_label] += 1
    finally:
        client.close()
    return rows_out, counts


def _collect_soravideo_images(
    *,
    prefix: str = "soravideo",
    target_label: str = "manipulated",
    max_items: int = 300,
    seed: int = 42,
    images_dir: Path,
    seen_fps: set[str],
    add_benign_distortions: bool = False,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Collect ShiyumeMeguri/SoraVideo (CC-BY-4.0) high-res extracted Sora .webp keyframes."""
    import httpx

    shard_urls = _discover_parquet_urls(
        "ShiyumeMeguri/SoraVideo",
        config="images",
        split="train",
        max_shards=1,
    )
    if not shard_urls:
        return [], Counter()
    pq_path = _download_parquet_shard(
        "ShiyumeMeguri/SoraVideo",
        "train",
        shard_url=shard_urls[0],
        shard_index=0,
        config="images",
    )
    counts: Counter[str] = Counter()
    rows_out: list[dict[str, str]] = []
    client = httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        for idx, row in enumerate(_iter_parquet_columns(pq_path, ["video", "id", "task_id"])):
            if counts[target_label] >= max_items:
                break
            vid_obj = row.get("video")
            rgb_pil = _decode_rgb_or_none(vid_obj)
            if rgb_pil is None and isinstance(vid_obj, dict) and vid_obj.get("src"):
                try:
                    r = client.get(str(vid_obj["src"]))
                    if r.status_code == 200:
                        rgb_pil = _decode_rgb_or_none(r.content)
                except httpx.HTTPError:
                    rgb_pil = None
            if rgb_pil is None:
                continue
            fp = _image_fingerprint(rgb_pil)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            task_key = str(row.get("task_id") or row.get("id") or f"sv_{idx}")[:32]
            group_id = f"{prefix}_{task_key}"
            split = _assign_split(group_id, seed)
            rows_out.extend(
                _save_image_variants(
                    rgb_pil,
                    images_dir=images_dir,
                    stem=f"{prefix}_{idx:05d}",
                    label=target_label,
                    split=split,
                    group_id=group_id,
                    source_name=prefix,
                    add_benign_distortions=add_benign_distortions,
                )
            )
            counts[target_label] += 1
    finally:
        client.close()
    return rows_out, counts


def _collect_sowaiba_deepfake(
    *,
    per_class: int,
    seed: int,
    images_dir: Path,
    seen_fps: set[str],
    detector: Any | None = None,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Download paired Sowaiba01/Deepfake (MIT, inswapper_128) grouped strictly by target_face."""
    import httpx

    base = "https://huggingface.co/datasets/Sowaiba01/Deepfake/resolve/main"
    client = httpx.Client(timeout=20.0, follow_redirects=True)
    counts: Counter[str] = Counter()
    rows_out: list[dict[str, str]] = []
    try:
        meta_resp = client.get(f"{base}/metadata.csv")
        meta_resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(meta_resp.text))
        for idx, row in enumerate(reader):
            if counts["deepfake"] >= per_class and counts["authentic"] >= per_class:
                break
            target_face = Path(str(row.get("target_face") or f"row_{idx}")).stem
            group_id = f"sowaiba_{target_face}"
            split = _assign_split(group_id, seed)
            for col_name, label in (
                ("fake_file", "deepfake"),
                ("real_file", "authentic"),
            ):
                if counts[label] >= per_class:
                    continue
                rel_file = str(row.get(col_name) or "").strip()
                if not rel_file:
                    continue
                try:
                    img_resp = client.get(f"{base}/{quote(rel_file, safe='/')}")
                    if img_resp.status_code != 200:
                        continue
                    rgb_pil = _decode_rgb_or_none(img_resp.content)
                except httpx.HTTPError:
                    continue
                if rgb_pil is None:
                    continue
                fp = _image_fingerprint(rgb_pil)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                target_pil = rgb_pil
                if detector is not None:
                    crop_pil, _ = _extract_yunet_face_crop(rgb_pil, detector, margin=1.3)
                    if crop_pil is not None:
                        target_pil = crop_pil
                rows_out.extend(
                    _save_image_variants(
                        target_pil,
                        images_dir=images_dir,
                        stem=f"sowaiba_{label}_{idx:05d}",
                        label=label,
                        split=split,
                        group_id=group_id,
                        source_name="sowaiba_deepfake",
                        add_benign_distortions=True,
                        add_valid_distortion=(idx % 4 == 0),
                    )
                )
                counts[label] += 1
    finally:
        client.close()
    return rows_out, counts


def _collect_dappai_deepfake(
    *,
    per_class: int,
    seed: int,
    images_dir: Path,
    seen_fps: set[str],
    detector: Any | None = None,
) -> tuple[list[dict[str, str]], Counter[str]]:
    """Download dappai/Deepfake-vs-Real-v2 (Apache-2.0) real & deepfake portraits."""
    import httpx

    client = httpx.Client(timeout=20.0, follow_redirects=True)
    counts: Counter[str] = Counter()
    rows_out: list[dict[str, str]] = []
    try:
        for folder, label in (("Deepfake", "deepfake"), ("Real", "authentic")):
            tr = client.get(
                f"https://huggingface.co/api/datasets/dappai/Deepfake-vs-Real-v2/tree/main/{folder}"
            )
            if tr.status_code != 200 or not isinstance(tr.json(), list):
                continue
            for idx, entry in enumerate(tr.json()):
                if counts[label] >= per_class:
                    break
                rel_path = str(entry.get("path") or "")
                if not rel_path.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                url_img = (
                    "https://huggingface.co/datasets/dappai/Deepfake-vs-Real-v2/resolve/main/"
                    f"{quote(rel_path, safe='/')}"
                )
                try:
                    ir = client.get(url_img)
                    if ir.status_code != 200:
                        continue
                    rgb_pil = _decode_rgb_or_none(ir.content)
                except httpx.HTTPError:
                    continue
                if rgb_pil is None:
                    continue
                fp = _image_fingerprint(rgb_pil)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                target_pil = rgb_pil
                if detector is not None:
                    crop_pil, _ = _extract_yunet_face_crop(rgb_pil, detector, margin=1.3)
                    if crop_pil is not None:
                        target_pil = crop_pil
                group_id = f"dappai_{label}_{idx:05d}"
                split = _assign_split(group_id, seed)
                rows_out.extend(
                    _save_image_variants(
                        target_pil,
                        images_dir=images_dir,
                        stem=group_id,
                        label=label,
                        split=split,
                        group_id=group_id,
                        source_name="dappai_deepfake_v2",
                        add_benign_distortions=True,
                        add_valid_distortion=(idx % 4 == 0),
                        add_portrait_variants=(label == "authentic" and idx % 2 == 0),
                    )
                )
                counts[label] += 1
    finally:
        client.close()
    return rows_out, counts


def _write_manifest_and_audit(
    manifest_path: Path,
    rows: list[dict[str, str]],
    *,
    preset: str,
    task: str,
    source_summary: dict[str, dict[str, int]],
    excluded_benchmark_fps: int,
) -> Path:
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    split_counts: dict[str, dict[str, int]] = {}
    for sp in ("train", "valid", "test"):
        sp_rows = [r for r in rows if r["split"] == sp]
        split_counts[sp] = dict(Counter(r["label"] for r in sp_rows))

    audit = {
        "preset": preset,
        "task": task,
        "total_rows": len(rows),
        "excluded_benchmark_fingerprints": excluded_benchmark_fps,
        "splits": split_counts,
        "sources": source_summary,
    }
    (manifest_path.parent / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )
    print(
        f"Prepared {task} ({preset}) manifest ({len(rows)} rows): {split_counts}",
        flush=True,
    )
    return manifest_path


def prepare_manipulation_dataset(*, max_per_class: int = 2000, seed: int = 42) -> Path:
    """Download Tigger-jpeg and non-eval CIFAKE parquet shards into a group-disjoint manifest."""
    out_dir = REPO_ROOT / "datasets" / "processed" / "vision_manipulation_gpu"
    images_dir = out_dir / "images"
    manifest_path = out_dir / "manifest.jsonl"
    if _manifest_is_cached(manifest_path):
        return manifest_path

    images_dir.mkdir(parents=True, exist_ok=True)
    per_source = max(100, max_per_class // 3)
    rows_out: list[dict[str, str]] = []
    lbl_map = {0: "manipulated", 1: "authentic"}

    tigger_rows, tigger_counts = _collect_from_parquet(
        dataset_id="Tigger-jpeg/ai-generated-images-classifier",
        prefix="tigger",
        lbl_map=lbl_map,
        per_class=per_source,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
    )
    rows_out.extend(tigger_rows)

    cifake_rows, cifake_counts = _collect_from_parquet(
        dataset_id="yanbax/CIFAKE_autotrain_compatible",
        prefix="cifake",
        lbl_map=lbl_map,
        per_class=per_source,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        skip_fn=lambda idx: idx < 1000 or 50_000 <= idx < 51_000,
    )
    rows_out.extend(cifake_rows)

    face_rows, face_counts = _collect_from_parquet(
        dataset_id="desireemcv/face-real-vs-fake",
        prefix="face",
        lbl_map=lbl_map,
        per_class=per_source,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
    )
    rows_out.extend(face_rows)

    return _write_manifest_and_audit(
        manifest_path,
        rows_out,
        preset="v2",
        task="manipulation",
        source_summary={
            "tigger": dict(tigger_counts),
            "cifake": dict(cifake_counts),
            "face_real_vs_fake": dict(face_counts),
        },
        excluded_benchmark_fps=0,
    )


def prepare_deepfake_dataset(*, max_per_class: int = 2000, seed: int = 42) -> Path:
    """Download desireemcv/face-real-vs-fake train parquet into a group-disjoint JSONL manifest."""
    out_dir = REPO_ROOT / "datasets" / "processed" / "vision_deepfake_gpu"
    images_dir = out_dir / "images"
    manifest_path = out_dir / "manifest.jsonl"
    if _manifest_is_cached(manifest_path):
        return manifest_path

    images_dir.mkdir(parents=True, exist_ok=True)
    rows_out, counts = _collect_from_parquet(
        dataset_id="desireemcv/face-real-vs-fake",
        prefix="face",
        lbl_map={0: "deepfake", 1: "authentic"},
        per_class=max_per_class,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=False,
    )

    return _write_manifest_and_audit(
        manifest_path,
        rows_out,
        preset="v2",
        task="deepfake",
        source_summary={"face_real_vs_fake": dict(counts)},
        excluded_benchmark_fps=0,
    )


def prepare_manipulation_v3_dataset(*, max_per_class: int = 4500, seed: int = 42) -> Path:
    """Build v3 Manipulation corpus: Parveshiiii + Flux-2-Pro + Sora2/Veo3 + FFHQ-512 + CIFAKE."""
    out_dir = REPO_ROOT / "datasets" / "processed" / "vision_manipulation_v3_gpu"
    images_dir = out_dir / "images"
    manifest_path = out_dir / "manifest.jsonl"
    if _manifest_is_cached(manifest_path, min_rows=500):
        return manifest_path

    images_dir.mkdir(parents=True, exist_ok=True)
    seen_fps = _load_benchmark_fingerprints()
    bm_count = len(seen_fps)
    rows_out: list[dict[str, str]] = []
    sources: dict[str, dict[str, int]] = {}

    parv_cap = max(300, round(max_per_class * 0.30))
    tig_cap = max(200, round(max_per_class * 0.25))
    cif_cap = max(150, round(max_per_class * 0.15))
    flux_cap = max(200, round(max_per_class * 0.20))
    vid_cap = max(80, round(max_per_class * 0.10))

    # 1. Balanced modern real vs AI photography (MIT)
    p_rows, p_cnt = _collect_from_parquet(
        dataset_id="Parveshiiii/AI-vs-Real",
        prefix="parvesh_m",
        lbl_map={0: "manipulated", 1: "authentic"},
        label_col="binary_label",
        per_class=parv_cap,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        add_valid_distortion=True,
        seen_fps=seen_fps,
        max_shards=5,
    )
    rows_out.extend(p_rows)
    sources["parveshiiii"] = dict(p_cnt)

    # 2. Tigger-jpeg train split (Apache-2.0) & CIFAKE non-eval (MIT)
    t_rows, t_cnt = _collect_from_parquet(
        dataset_id="Tigger-jpeg/ai-generated-images-classifier",
        prefix="tigger_m",
        lbl_map={0: "manipulated", 1: "authentic"},
        per_class=tig_cap,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        add_valid_distortion=True,
        seen_fps=seen_fps,
        max_shards=1,
    )
    rows_out.extend(t_rows)
    sources["tigger_train"] = dict(t_cnt)

    c_rows, c_cnt = _collect_from_parquet(
        dataset_id="yanbax/CIFAKE_autotrain_compatible",
        prefix="cifake_m",
        lbl_map={0: "manipulated", 1: "authentic"},
        per_class=cif_cap,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        seen_fps=seen_fps,
        skip_fn=lambda idx: idx < 1000 or 50_000 <= idx < 51_000,
        max_shards=1,
    )
    rows_out.extend(c_rows)
    sources["cifake_noneval"] = dict(c_cnt)

    # 3. Modern 1024px Flux-2-Pro / GPT-4o & Sora-2 / Veo-3 / Veo-3.1 AI video frames
    f_rows, f_cnt = _collect_flux_t2i_samples(
        prefix="flux2pro",
        target_label="manipulated",
        max_items=flux_cap,
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        max_shards=2,
        add_benign_distortions=True,
    )
    rows_out.extend(f_rows)
    sources["flux_2_pro"] = dict(f_cnt)

    v_rows, v_cnt = _collect_rapidata_video_frames(
        dataset_ids=[
            "Rapidata/text-2-video-human-preferences-veo3.1",
            "Rapidata/text-2-video-human-preferences-veo3",
            "Rapidata/text-2-video-human-preferences-sora-2",
        ],
        prefix="t2v_vid",
        target_label="manipulated",
        max_frames_total=vid_cap,
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        frames_per_video=2,
        add_benign_distortions=True,
    )
    rows_out.extend(v_rows)
    sources["sora2_veo3_videos"] = dict(v_cnt)

    sv_rows, sv_cnt = _collect_soravideo_images(
        target_label="manipulated",
        max_items=max(20, vid_cap // 3),
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        add_benign_distortions=True,
    )
    rows_out.extend(sv_rows)
    sources["soravideo_frames"] = dict(sv_cnt)

    # 4. Authentic close-up portraits (FFHQ-512 MIT) & Dappai real portraits to counter portrait FPR
    ai_extra = f_cnt["manipulated"] + v_cnt["manipulated"] + sv_cnt["manipulated"]
    ffhq_cap = max(300, ai_extra)
    ff_rows, ff_cnt = _collect_from_parquet(
        dataset_id="Ryan-sjtu/ffhq512-caption",
        prefix="ffhq512_m",
        lbl_map={0: "authentic"},
        label_col="",
        per_class=ffhq_cap,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        add_valid_distortion=True,
        add_portrait_variants=True,
        seen_fps=seen_fps,
        max_shards=3,
    )
    rows_out.extend(ff_rows)
    sources["ffhq512_authentic"] = dict(ff_cnt)

    return _write_manifest_and_audit(
        manifest_path,
        rows_out,
        preset="v3",
        task="manipulation",
        source_summary=sources,
        excluded_benchmark_fps=bm_count,
    )


def prepare_deepfake_v3_dataset(*, max_per_class: int = 4500, seed: int = 42) -> Path:
    """Build YuNet-aligned v3 Deepfake corpus mixing face swaps, GenAI faces, and FFHQ portraits."""
    out_dir = REPO_ROOT / "datasets" / "processed" / "vision_deepfake_v3_gpu"
    images_dir = out_dir / "images"
    manifest_path = out_dir / "manifest.jsonl"
    if _manifest_is_cached(manifest_path, min_rows=500):
        return manifest_path

    images_dir.mkdir(parents=True, exist_ok=True)
    seen_fps = _load_benchmark_fingerprints()
    bm_count = len(seen_fps)
    detector = _ensure_face_detector()
    rows_out: list[dict[str, str]] = []
    sources: dict[str, dict[str, int]] = {}

    sow_cap = max(300, round(max_per_class * 0.40))
    dapp_cap = max(200, round(max_per_class * 0.22))
    genai_face_cap = max(200, round(max_per_class * 0.22))
    vid_face_cap = max(80, round(max_per_class * 0.16))

    # 1. Paired real vs inswapper_128 face swaps strictly grouped by target_face (MIT)
    s_rows, s_cnt = _collect_sowaiba_deepfake(
        per_class=sow_cap,
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        detector=detector,
    )
    rows_out.extend(s_rows)
    sources["sowaiba_inswapper"] = dict(s_cnt)

    # 2. Modern high-res real vs deepfake faces (Apache-2.0)
    d_rows, d_cnt = _collect_dappai_deepfake(
        per_class=dapp_cap,
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        detector=detector,
    )
    rows_out.extend(d_rows)
    sources["dappai_v2"] = dict(d_cnt)

    # 3. YuNet-cropped Diffusion/Flux/Sora/Veo faces (positives) & Parveshiiii real faces
    pr_rows, pr_cnt = _collect_from_parquet(
        dataset_id="Parveshiiii/AI-vs-Real",
        prefix="parvesh_df",
        lbl_map={0: "deepfake", 1: "authentic"},
        label_col="binary_label",
        per_class=genai_face_cap,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        add_valid_distortion=True,
        add_portrait_variants=True,
        seen_fps=seen_fps,
        detector=detector,
        require_face=True,
        max_shards=5,
    )
    rows_out.extend(pr_rows)
    sources["parvesh_faces"] = dict(pr_cnt)

    fl_rows, fl_cnt = _collect_flux_t2i_samples(
        prefix="flux_df",
        target_label="deepfake",
        max_items=genai_face_cap,
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        detector=detector,
        require_face=True,
        max_shards=3,
        add_benign_distortions=True,
    )
    rows_out.extend(fl_rows)
    sources["flux_faces"] = dict(fl_cnt)

    vf_rows, vf_cnt = _collect_rapidata_video_frames(
        dataset_ids=[
            "Rapidata/text-2-video-human-preferences-veo3.1",
            "Rapidata/text-2-video-human-preferences-veo3",
            "Rapidata/text-2-video-human-preferences-sora-2",
        ],
        prefix="t2v_df",
        target_label="deepfake",
        max_frames_total=vid_face_cap,
        seed=seed,
        images_dir=images_dir,
        seen_fps=seen_fps,
        detector=detector,
        require_face=True,
        frames_per_video=2,
        add_benign_distortions=True,
    )
    rows_out.extend(vf_rows)
    sources["sora_veo_faces"] = dict(vf_cnt)

    # 4. Authentic close-up portrait hard negatives from FFHQ-512 (MIT) balancing positives!
    pos_so_far = (
        s_cnt["deepfake"]
        + d_cnt["deepfake"]
        + pr_cnt["deepfake"]
        + fl_cnt["deepfake"]
        + vf_cnt["deepfake"]
    )
    auth_so_far = s_cnt["authentic"] + d_cnt["authentic"] + pr_cnt["authentic"]
    ffhq_needed = max(400, pos_so_far - auth_so_far + 250)
    ff_rows, ff_cnt = _collect_from_parquet(
        dataset_id="Ryan-sjtu/ffhq512-caption",
        prefix="ffhq512_df",
        lbl_map={0: "authentic"},
        label_col="",
        per_class=ffhq_needed,
        seed=seed,
        images_dir=images_dir,
        add_benign_distortions=True,
        add_valid_distortion=True,
        add_portrait_variants=True,
        seen_fps=seen_fps,
        detector=detector,
        require_face=False,
        max_shards=4,
    )
    rows_out.extend(ff_rows)
    sources["ffhq512_portraits"] = dict(ff_cnt)

    return _write_manifest_and_audit(
        manifest_path,
        rows_out,
        preset="v3",
        task="deepfake",
        source_summary=sources,
        excluded_benchmark_fps=bm_count,
    )


def _run_vision_task(
    task: str,
    *,
    preset: str = "v3",
    max_per_class: int,
    epochs: int | None,
    skip_dataset_prep: bool,
    save_root: Path | None,
    register: bool,
) -> Path:
    from ai.base.registry import sha256_file
    from ai.vision.evaluation.evaluate import evaluate_vision_model
    from ai.vision.models.loader import find_vision_weights_file
    from ai.vision.training.calibrate import calibrate_vision_model
    from ai.vision.training.config import load_vision_training_config
    from ai.vision.training.register_model import register_vision_artifact
    from ai.vision.training.train_classifier import train_vision_from_config

    if preset == "v2":
        cfg_name = (
            "manipulation_effnet_v2_gpu.yaml"
            if task == "manipulation"
            else "deepfake_effnet_v2_gpu.yaml"
        )
    else:
        cfg_name = (
            "manipulation_convnext_v3_gpu.yaml"
            if task == "manipulation"
            else "deepfake_convnext_v3_gpu.yaml"
        )

    cfg_path = REPO_ROOT / "ai" / "vision" / "training" / "configs" / cfg_name
    cfg = load_vision_training_config(cfg_path)

    if not skip_dataset_prep:
        if preset == "v2":
            if task == "manipulation":
                prepare_manipulation_dataset(max_per_class=max_per_class, seed=cfg.seed)
            else:
                prepare_deepfake_dataset(max_per_class=max_per_class, seed=cfg.seed)
        else:
            if task == "manipulation":
                prepare_manipulation_v3_dataset(max_per_class=max_per_class, seed=cfg.seed)
            else:
                prepare_deepfake_v3_dataset(max_per_class=max_per_class, seed=cfg.seed)

    print(
        f"\n=== Training {cfg.task} ({preset}): {cfg.base_model} -> {cfg.model_id} ===",
        flush=True,
    )
    model_dir = train_vision_from_config(cfg, epochs=epochs)

    print(f"Calibrating {cfg.model_id} on validation split...", flush=True)
    cal_path = calibrate_vision_model(model_dir, cfg, split="valid")
    print(cal_path.read_text(encoding="utf-8"))

    print(f"Evaluating {cfg.model_id} on held-out test split...", flush=True)
    _, eval_md = evaluate_vision_model(model_dir, cfg, split="test")
    print(eval_md.read_text(encoding="utf-8"))

    weights = find_vision_weights_file(model_dir)
    if weights is None:
        raise FileNotFoundError(f"Expected trained vision weights in {model_dir}.")
    weights_sha = sha256_file(weights)
    role = f"vision_{cfg.task}"
    print(
        f"=== Registry Snippet ({role}) ===\n"
        f"  {role}:\n"
        f"    model_id: {cfg.model_id}\n"
        f"    version: {cfg.version}\n"
        f"    task: {cfg.task}\n"
        f"    runtime: pytorch\n"
        f"    path: vision/{cfg.model_id}\n"
        f"    weights_sha256: {weights_sha}\n"
        f"    base_model: {cfg.base_model}\n"
        f"    is_baseline: false\n"
        f"    calibrated: true\n"
        f"    license: {cfg.license}\n"
        f"    commercial_use_approved: true"
    )

    if save_root is not None:
        dest = save_root.expanduser().resolve() / model_dir.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model_dir, dest, dirs_exist_ok=True)
        print(f"Copied trained {cfg.task} checkpoint to: {dest}", flush=True)

    if register:
        register_vision_artifact(
            role=role,
            model_dir=model_dir,
            registry_path=REPO_ROOT / "model_artifacts" / "registry.yaml",
            commercial_use_approved=True,
        )
        print(f"Registered '{role}' in model_artifacts/registry.yaml", flush=True)

    return model_dir


def main() -> None:
    """CLI entrypoint for GPU Vision manipulation and deepfake training."""
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=["v3", "v2"],
        default="v3",
        help="Training recipe version ('v3' ConvNeXt-Tiny + Flux/Sora/Veo/FFHQ or legacy 'v2').",
    )
    parser.add_argument(
        "--task",
        choices=["manipulation", "deepfake", "all"],
        default="all",
        help="Vision model task(s) to train.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Max clean samples per class (defaults to 4500 for v3, 2000 for v2).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--skip-dataset-prep", action="store_true")
    parser.add_argument(
        "--save-root",
        type=Path,
        default=None,
        help="Optional root directory (e.g. Google Drive vision folder) to copy artifacts into.",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register trained checkpoints in model_artifacts/registry.yaml.",
    )
    args = parser.parse_args()

    max_per_class = (
        args.max_per_class
        if args.max_per_class is not None
        else (4500 if args.preset == "v3" else 2000)
    )

    gpu_label = f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " [CPU]"
    print(
        f"PyTorch {torch.__version__} | preset={args.preset} "
        f"| cuda_available={torch.cuda.is_available()}{gpu_label}"
    )

    tasks = ["manipulation", "deepfake"] if args.task == "all" else [args.task]
    for task in tasks:
        _run_vision_task(
            task,
            preset=args.preset,
            max_per_class=max_per_class,
            epochs=args.epochs,
            skip_dataset_prep=args.skip_dataset_prep,
            save_root=args.save_root,
            register=args.register,
        )


if __name__ == "__main__":
    main()
