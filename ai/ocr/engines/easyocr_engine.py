"""Offline-safe EasyOCR engine wrapper with language and polygon validation."""

import json
import math
import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ai.base.fetch import resolve_verified_ntfs_model_dir, stage_local_ntfs_model_dir
from ai.base.registry import ModelRegistry, RegistryEntry
from ai.ocr.config import REPO_ROOT, OCRConfig
from ai.ocr.engines.base import (
    OCRConfigurationError,
    OCRInferenceError,
    OCRModelUnavailableError,
    RawTextBox,
)
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ModelRuntime


def _dir_has_weights(path: Path) -> bool:
    return path.is_dir() and any(path.glob("*.pth"))


def validate_easyocr_languages(languages: Sequence[str]) -> tuple[str, ...]:
    """Normalize EasyOCR language codes and verify each code is supported."""
    import easyocr.config as easyocr_cfg

    if not languages:
        raise OCRConfigurationError("At least one EasyOCR language code must be specified.")

    supported = set(getattr(easyocr_cfg, "all_lang_list", []))
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in languages:
        code = raw.strip().lower()
        if not code:
            raise OCRConfigurationError("EasyOCR language code must not be blank.")
        if supported and code not in supported:
            raise OCRConfigurationError(
                f"Unsupported EasyOCR language code '{code}'. "
                f"Expected one of {len(supported)} EasyOCR language codes."
            )
        if code not in seen:
            seen.add(code)
            normalized.append(code)
    return tuple(normalized)


def _stage_easyocr_ntfs_dir(storage_dir: Path, languages: tuple[str, ...]) -> Path:
    """Cache only the required EasyOCR .pth files on local NTFS to avoid virtual-drive stalls."""
    resolved = Path(storage_dir).resolve()
    if os.name != "nt":
        return storage_dir
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return storage_dir
    try:
        local_root = Path(local_app_data).resolve()
        if (
            not resolved.drive
            or not local_root.drive
            or resolved.drive.upper() == local_root.drive.upper()
        ):
            return storage_dir
    except OSError:
        return storage_dir

    lang_set = set(languages)
    if lang_set <= {"en"}:
        required = ("craft_mlt_25k.pth", "english_g2.pth")
    elif lang_set <= {"en", "ur", "ar", "fa", "ug"}:
        required = ("craft_mlt_25k.pth", "english_g2.pth", "arabic.pth")
    else:
        return stage_local_ntfs_model_dir(storage_dir, None)

    try:
        cache_dir = local_root / "multimodal-misinfo-fyp" / "model-cache" / "easyocr-unhashed"
        stats_path = cache_dir / ".easyocr_stats.json"
        cached_stats: dict[str, str] = {}
        if stats_path.is_file():
            try:
                loaded = json.loads(stats_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cached_stats = {str(k): str(v) for k, v in loaded.items()}
            except (OSError, ValueError):
                cached_stats = {}

        updated_stats = dict(cached_stats)
        dirty = False
        cache_dir.mkdir(parents=True, exist_ok=True)
        for name in required:
            src = resolved / name
            if not src.is_file():
                continue
            st = src.stat()
            sig = f"{st.st_size}:{st.st_mtime_ns}"
            dest = cache_dir / name
            if dest.is_file() and dest.stat().st_size == st.st_size:
                if cached_stats.get(name) != sig:
                    updated_stats[name] = sig
                    dirty = True
                continue
            shutil.copy2(src, dest)
            updated_stats[name] = sig
            dirty = True

        if dirty:
            try:
                stats_path.write_text(json.dumps(updated_stats, sort_keys=True), encoding="utf-8")
            except OSError:
                pass
        return cache_dir
    except OSError:
        return storage_dir


def resolve_easyocr_storage_dir(
    config: OCRConfig,
    registry: ModelRegistry | None = None,
) -> tuple[Path, RegistryEntry | None, str | None]:
    """Resolve local EasyOCR model storage directory and optional registry metadata."""
    if config.model_storage_dir is not None:
        return Path(config.model_storage_dir).resolve(), None, None

    entry = registry.get(config.ocr_role) if registry is not None else None
    if entry is not None:
        resolved = registry.resolve_path(entry)  # type: ignore[union-attr]
        sha256_val = entry.weights_sha256
        if resolved.is_file():
            if sha256_val is not None:
                load_dir, actual = resolve_verified_ntfs_model_dir(
                    resolved.parent, resolved, sha256_val
                )
                if actual != sha256_val:
                    raise OCRModelUnavailableError(
                        f"SHA-256 mismatch for EasyOCR artifact '{resolved}': "
                        f"expected {sha256_val}, got {actual}."
                    )
                return load_dir, entry, sha256_val
            return resolved.parent, entry, sha256_val
        if resolved.is_dir():
            return resolved, entry, sha256_val

    repo_default = (REPO_ROOT / "model_artifacts" / "ocr" / "easyocr").resolve()
    if _dir_has_weights(repo_default):
        return repo_default, None, None

    user_cache = (Path.home() / ".EasyOCR" / "model").resolve()
    if _dir_has_weights(user_cache):
        return user_cache, None, None

    return repo_default, None, None


def polygon_to_axis_aligned_bounds(
    polygon: Sequence[Sequence[float | int]],
) -> tuple[float, float, float, float] | None:
    """Convert a 4-point OCR quadrilateral polygon to valid axis-aligned bounds."""
    if not polygon:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for pt in polygon:
        if len(pt) < 2:
            return None
        x_val = float(pt[0])
        y_val = float(pt[1])
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            return None
        xs.append(x_val)
        ys.append(y_val)

    x_min = max(0.0, min(xs))
    y_min = max(0.0, min(ys))
    x_max = max(xs)
    y_max = max(ys)
    if x_max <= x_min or y_max <= y_min:
        return None
    return (x_min, y_min, x_max, y_max)


def _has_suspected_merged_words(text: str, bw: float, bh: float) -> bool:
    """Detect wide multi-word lines where EasyOCR omitted inter-word spaces."""
    if any(len(token) >= 12 and token.isalpha() for token in text.split()):
        return True
    if len(text) >= 18 and bw / max(1.0, bh) >= 6.0:
        expected_min_spaces = max(1, int(bw / (5.0 * max(1.0, bh))))
        if text.count(" ") < expected_min_spaces:
            return True
    return False


def _easyocr_version() -> str:
    try:
        import easyocr

        return str(getattr(easyocr, "__version__", "1.7.2"))
    except Exception:
        return "1.7.2"


class EasyOCREngine:
    """Production OCR engine backed by EasyOCR with offline weight safety."""

    supports_contrast_recovery: bool = True

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        languages: Sequence[str] | None = None,
        registry: ModelRegistry | None = None,
        reader_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._config = config or OCRConfig()
        requested_langs = languages if languages is not None else self._config.languages
        self._languages = validate_easyocr_languages(requested_langs)
        storage_dir, entry, sha256_val = resolve_easyocr_storage_dir(
            self._config,
            registry=registry,
        )
        self._storage_dir = storage_dir
        load_storage_dir = (
            storage_dir
            if self._config.download_enabled
            else (
                _stage_easyocr_ntfs_dir(storage_dir, self._languages)
                if _dir_has_weights(storage_dir)
                else storage_dir
            )
        )
        if not self._config.download_enabled and (set(self._languages) & {"ar", "fa", "ug", "ur"}):
            if not (load_storage_dir / "arabic.pth").is_file():
                raise OCRModelUnavailableError(
                    f"EasyOCR Arabic/Urdu weights ('arabic.pth') are missing in '{storage_dir}' "
                    f"and download_enabled={self._config.download_enabled}. "
                    "Run `python -m ai.ocr.engines.download --languages ur en` to cache weights."
                )

        use_gpu = self._config.gpu
        if reader_factory is None:
            import easyocr

            reader_factory = easyocr.Reader

        try:
            self._reader = reader_factory(
                list(self._languages),
                gpu=use_gpu,
                model_storage_directory=str(load_storage_dir),
                download_enabled=self._config.download_enabled,
                verbose=False,
                quantize=self._config.quantize,
            )
        except FileNotFoundError as exc:
            raise OCRModelUnavailableError(
                f"EasyOCR weights are missing in '{storage_dir}' and download_enabled="
                f"{self._config.download_enabled}. Run `python -m ai.ocr.engines.download` "
                f"to cache offline EasyOCR models. Detail: {exc}"
            ) from exc
        except OSError as exc:
            raise OCRModelUnavailableError(
                f"Failed to initialize EasyOCR reader from '{storage_dir}': {exc}"
            ) from exc

        lang_tag = "-".join(self._languages)
        self._metadata = ModelMetadata(
            model_id=entry.model_id if entry is not None else f"easyocr-{lang_tag}",
            model_version=entry.version if entry is not None else _easyocr_version(),
            runtime=ModelRuntime.EASYOCR,
            weights_sha256=sha256_val,
            calibrated=False,
            is_baseline=entry.is_baseline if entry is not None else True,
        )

    @property
    def languages(self) -> tuple[str, ...]:
        """Normalized language codes configured on this EasyOCR instance."""
        return self._languages

    @property
    def metadata(self) -> ModelMetadata:
        """Registry or baseline EasyOCR provenance metadata."""
        return self._metadata

    @property
    def storage_dir(self) -> Path:
        """Resolved model weight cache directory used by EasyOCR."""
        return self._storage_dir

    def detect_and_recognize(self, rgb_image: np.ndarray) -> list[RawTextBox]:
        """Run EasyOCR readtext on an RGB ndarray and return normalized RawTextBoxes."""
        try:
            raw_detections = self._reader.readtext(
                rgb_image,
                detail=1,
                paragraph=False,
                decoder=self._config.decoder,
            )
        except Exception as exc:
            raise OCRInferenceError(f"EasyOCR readtext execution failed: {exc}") from exc

        boxes: list[RawTextBox] = []
        for item in raw_detections:
            if not isinstance(item, Sequence) or len(item) < 3:
                continue
            polygon, text_val, conf_val = item[0], item[1], item[2]
            text_str = str(text_val).strip()
            if not text_str:
                continue
            bounds = polygon_to_axis_aligned_bounds(polygon)
            if bounds is None:
                continue
            try:
                conf = float(conf_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(conf):
                continue
            clamped_conf = max(0.0, min(1.0, conf))
            boxes.append(
                RawTextBox(
                    text=text_str,
                    confidence=clamped_conf,
                    x_min=bounds[0],
                    y_min=bounds[1],
                    x_max=bounds[2],
                    y_max=bounds[3],
                )
            )
        return boxes

    def refine_low_confidence_boxes(
        self,
        rgb_image: np.ndarray,
        boxes: Sequence[RawTextBox],
        *,
        min_confidence: float,
        skip_fn: Callable[[RawTextBox], bool] | None = None,
    ) -> list[RawTextBox]:
        """Split wide below-threshold or space-glued boxes on background gaps cleanly."""
        if not boxes or not hasattr(self._reader, "recognize"):
            return list(boxes)

        img_h, img_w = int(rgb_image.shape[0]), int(rgb_image.shape[1])
        refined: list[RawTextBox] = []
        for box in boxes:
            bw = box.x_max - box.x_min
            bh = box.y_max - box.y_min
            if bw <= 2.2 * max(1.0, bh) or (skip_fn is not None and skip_fn(box)):
                refined.append(box)
                continue

            is_low_conf = box.confidence < min_confidence
            is_glued = _has_suspected_merged_words(box.text, bw, bh)
            if not is_low_conf and not is_glued:
                refined.append(box)
                continue

            split_boxes = self._split_and_recognize_box(rgb_image, box, img_w=img_w, img_h=img_h)
            if not split_boxes or len(split_boxes) <= 1:
                refined.append(box)
                continue

            orig_chars = max(1, len(box.text.replace(" ", "")))
            kept = [
                item
                for item in split_boxes
                if item.confidence >= min_confidence and len(item.text) >= 2
            ]
            kept_chars = sum(len(item.text.replace(" ", "")) for item in kept)
            total_split_chars = sum(len(item.text.replace(" ", "")) for item in split_boxes)

            if not is_low_conf:
                # Only split an already reliable box when all word crops stay reliable
                # and preserve virtually all characters while adding word separation.
                if (
                    len(split_boxes) > len(box.text.split())
                    and all(item.confidence >= min_confidence for item in split_boxes)
                    and kept_chars >= int(round(0.88 * orig_chars))
                    and total_split_chars <= int(round(1.25 * orig_chars)) + 2
                ):
                    refined.extend(split_boxes)
                else:
                    refined.append(box)
                continue

            weak_split_loss = sum(
                len(item.text.replace(" ", ""))
                for item in split_boxes
                if item.confidence < min_confidence
            )
            split_total_weight = sum(
                max(1, len(item.text.replace(" ", ""))) for item in split_boxes
            )
            split_weighted_conf = sum(
                max(1, len(item.text.replace(" ", ""))) * item.confidence for item in split_boxes
            ) / float(max(1, split_total_weight))
            is_rtl_engine = bool(set(self._languages) & {"ar", "fa", "ug", "ur"})
            if (
                kept
                and (sum(item.confidence for item in kept) / float(len(kept))) > box.confidence
                and kept_chars >= int(round(0.75 * orig_chars))
                and weak_split_loss <= max(2, int(round(0.20 * orig_chars)))
            ) or (
                is_rtl_engine
                and kept
                and total_split_chars >= int(round(0.85 * orig_chars))
                and total_split_chars <= int(round(1.25 * orig_chars)) + 2
                and split_weighted_conf >= box.confidence + 0.08
            ):
                refined.extend(split_boxes)
            else:
                refined.append(box)

        return refined

    def _split_and_recognize_box(
        self,
        rgb_image: np.ndarray,
        box: RawTextBox,
        *,
        img_w: int,
        img_h: int,
    ) -> list[RawTextBox] | None:
        import cv2

        x0 = max(0, int(math.floor(box.x_min)))
        y0 = max(0, int(math.floor(box.y_min)))
        x1 = min(img_w, int(math.ceil(box.x_max)))
        y1 = min(img_h, int(math.ceil(box.y_max)))
        bw = x1 - x0
        bh = y1 - y0
        if bw < 24 or bh < 8:
            return None

        patch = cv2.cvtColor(rgb_image[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        border_pixels = np.concatenate((patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]))
        bg_med = float(np.median(border_pixels))
        diff = np.abs(patch.astype(np.float32) - bg_med)
        p99 = float(np.percentile(diff, 99.0))
        thresh = max(12.0, p99 * 0.24)
        row_ink = (diff >= thresh).sum(axis=1)
        active_rows = np.where(row_ink >= max(2, int(round(bw * 0.015))))[0]
        cy0, cy1 = (
            (int(active_rows.min()), int(active_rows.max()) + 1) if len(active_rows) else (0, bh)
        )
        col_ink = (diff[cy0:cy1, :] >= thresh).any(axis=0)

        h_box = bh
        min_gap = max(3, int(round(h_box * 0.16)))
        raw_spans: list[tuple[int, int]] = []
        in_word = False
        word_start = 0
        zero_run = 0
        for col_idx, has_ink in enumerate(col_ink):
            if has_ink:
                if not in_word:
                    in_word = True
                    word_start = col_idx
                zero_run = 0
            elif in_word:
                zero_run += 1
                if zero_run >= min_gap:
                    word_end = col_idx - zero_run + 1
                    if word_end > word_start:
                        raw_spans.append((word_start, word_end))
                    in_word = False
                    zero_run = 0
        if in_word and (len(col_ink) - zero_run) > word_start:
            raw_spans.append((word_start, len(col_ink) - zero_run))

        spans: list[tuple[int, int]] = []
        for sp_start, sp_end in raw_spans:
            if spans:
                prev_start, prev_end = spans[-1]
                gap = sp_start - prev_end
                prev_w = prev_end - prev_start
                cur_w = sp_end - sp_start
                if (prev_w < 0.42 * h_box or cur_w < 0.42 * h_box) and gap < 0.25 * h_box:
                    spans[-1] = (prev_start, sp_end)
                    continue
            spans.append((sp_start, sp_end))

        if len(spans) <= 1:
            return None

        max_pad = max(3, int(round(h_box * 0.15)))
        horiz_list = []
        for idx, (ws, we) in enumerate(spans):
            left_gap = ws if idx == 0 else (ws - spans[idx - 1][1])
            right_gap = (bw - we) if idx == len(spans) - 1 else (spans[idx + 1][0] - we)
            pad_l = min(max_pad, max(1, left_gap // 2))
            pad_r = min(max_pad, max(1, right_gap // 2))
            horiz_list.append([max(0, ws - pad_l), min(bw, we + pad_r), 0, h_box])
        try:
            raw_words = self._reader.recognize(
                rgb_image[y0:y1, x0:x1],
                horizontal_list=horiz_list,
                free_list=[],
            )
        except Exception:
            return None

        out: list[RawTextBox] = []
        for item in raw_words:
            if not isinstance(item, Sequence) or len(item) < 3:
                continue
            text_str = str(item[1]).strip()
            bounds = polygon_to_axis_aligned_bounds(item[0])
            if not text_str or bounds is None:
                continue
            try:
                conf = float(item[2])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(conf):
                continue
            out.append(
                RawTextBox(
                    text=text_str,
                    confidence=max(0.0, min(1.0, conf)),
                    x_min=float(x0) + bounds[0],
                    y_min=float(y0) + bounds[1],
                    x_max=float(x0) + bounds[2],
                    y_max=float(y0) + bounds[3],
                )
            )
        return out or None
