"""OCRService orchestrating validation, preprocessing, EasyOCR, and cleaning."""

import re
import time
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock

from ai.base.registry import ModelRegistry, RegistryError
from ai.ocr.config import OCRConfig
from ai.ocr.engines.base import (
    OCRConfigurationError,
    OCREngineError,
    OCREngineProtocol,
    OCRModelUnavailableError,
    RawTextBox,
)
from ai.ocr.engines.easyocr_engine import EasyOCREngine
from ai.ocr.extraction.assembler import FrameOCRDetections, assemble_ocr_result
from ai.ocr.extraction.cleaner import is_ui_chrome_region, normalize_ocr_text
from ai.ocr.extraction.deduplicator import is_rtl_dominant_text
from ai.ocr.preprocessing.enhance import (
    PreprocessedFrame,
    map_box_to_original_coords,
    preprocess_frame_for_ocr,
)
from ai.ocr.preprocessing.validation import OCRValidationError, load_ocr_rgb_image
from ai.ocr.preprocessing.video import extract_ocr_video_keyframes
from shared.contracts.enums import ErrorCode, InputType, ModuleStatus
from shared.contracts.errors import ErrorDetail
from shared.contracts.ocr import BoundingBox, OCRResult
from shared.interfaces.vision_service import SampledFrame

_ARABIC_URDU_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]{3,}")


def _contains_urdu_script(text: str) -> bool:
    return len(_ARABIC_URDU_RE.findall(text)) >= 2


def _canon_consensus_text(text: str) -> str:
    return "".join(ch for ch in normalize_ocr_text(text).casefold() if not ch.isspace())


def _is_coherent_multi_word(text: str) -> bool:
    cleaned = normalize_ocr_text(text)
    if len(cleaned) < 12:
        return False
    return len(_ALPHA_WORD_RE.findall(cleaned)) >= 2


def _frame_thumbnail(frame: SampledFrame) -> object:
    """Compute a compact 64x36 grayscale float32 thumbnail for near-duplicate checks."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(frame.rgb_array, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def _select_video_ocr_plan(
    frames: Sequence[SampledFrame],
    *,
    diff_threshold: float,
    max_unique: int,
) -> tuple[list[int], dict[int, int]]:
    """Deduplicate visually near-identical video frames and cap unique OCR passes."""
    if not frames:
        return [], {}
    import numpy as np

    unique_indices: list[int] = [0]
    rep_for_pos: dict[int, int] = {0: 0}
    last_thumb = _frame_thumbnail(frames[0])
    for pos in range(1, len(frames)):
        thumb = _frame_thumbnail(frames[pos])
        diff = float(np.mean(np.abs(thumb - last_thumb)))  # type: ignore[operator]
        if diff >= diff_threshold:
            unique_indices.append(pos)
            rep_for_pos[pos] = pos
            last_thumb = thumb
        else:
            rep_for_pos[pos] = unique_indices[-1]

    if len(unique_indices) <= max_unique:
        return unique_indices, rep_for_pos

    if max_unique == 1:
        selected = [unique_indices[0]]
    else:
        step = (len(unique_indices) - 1) / float(max_unique - 1)
        picked = {unique_indices[int(round(i * step))] for i in range(max_unique)}
        selected = [idx for idx in unique_indices if idx in picked]
    selected_set = set(selected)
    filtered_map = {pos: rep for pos, rep in rep_for_pos.items() if rep in selected_set}
    return selected, filtered_map


def _overlap_metrics(bb1: BoundingBox, bb2: BoundingBox) -> tuple[float, float, float]:
    """Return vertical overlap ratio (vs min h), horizontal overlap (vs min w), and IoU."""
    ix0 = max(bb1.x_min, bb2.x_min)
    iy0 = max(bb1.y_min, bb2.y_min)
    ix1 = min(bb1.x_max, bb2.x_max)
    iy1 = min(bb1.y_max, bb2.y_max)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0, 0.0
    inter_w = ix1 - ix0
    inter_h = iy1 - iy0
    inter_area = inter_w * inter_h
    h1 = max(1e-6, bb1.y_max - bb1.y_min)
    h2 = max(1e-6, bb2.y_max - bb2.y_min)
    w1 = max(1e-6, bb1.x_max - bb1.x_min)
    w2 = max(1e-6, bb2.x_max - bb2.x_min)
    area_union = max(1e-6, (w1 * h1) + (w2 * h2) - inter_area)
    return inter_h / min(h1, h2), inter_w / min(w1, w2), inter_area / area_union


class OCRService:
    """Complete EasyOCR extraction service implementing OCRServiceProtocol."""

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        registry: ModelRegistry | None = None,
        engine: OCREngineProtocol | None = None,
        engine_factory: Callable[[tuple[str, ...]], OCREngineProtocol] | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self._explicit_registry = registry
        self._injected_engine = engine
        self._engine_factory = engine_factory

        self._lock = Lock()
        self._engines: dict[tuple[str, ...], OCREngineProtocol] = {}
        self._registry_cache: ModelRegistry | None = None
        self._registry_warnings: list[str] = []

    def reload(self) -> None:
        """Clear cached EasyOCR readers and registry manifest so next call reloads."""
        with self._lock:
            self._engines.clear()
            self._registry_cache = None
            self._registry_warnings = []

    def _get_registry(self) -> tuple[ModelRegistry, list[str]]:
        if self._explicit_registry is not None:
            return self._explicit_registry, []
        if self._registry_cache is not None:
            return self._registry_cache, list(self._registry_warnings)

        warnings: list[str] = []
        try:
            registry = ModelRegistry.load(self.config.registry_path)
        except RegistryError as exc:
            warnings.append(f"registry_error:{type(exc).__name__}")
            registry = ModelRegistry(
                schema_version="1.0",
                models={},
                artifacts_root=self.config.registry_path.parent,
            )
        self._registry_cache = registry
        self._registry_warnings = list(warnings)
        return registry, warnings

    def _normalize_lang_key(self, languages: Sequence[str] | None) -> tuple[str, ...]:
        if languages is None:
            return self.config.languages
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in languages:
            code = str(raw).strip().lower()
            if not code:
                raise OCRConfigurationError("OCR language code must not be empty.")
            if code not in seen:
                seen.add(code)
                normalized.append(code)
        if not normalized:
            raise OCRConfigurationError("At least one OCR language code is required.")
        return tuple(normalized)

    def _resolve_engine(
        self,
        languages: tuple[str, ...],
    ) -> tuple[OCREngineProtocol, list[str]]:
        with self._lock:
            if self._injected_engine is not None:
                return self._injected_engine, []

            cached = self._engines.get(languages)
            if cached is not None:
                return cached, list(self._registry_warnings)

            registry, warnings = self._get_registry()
            if self._engine_factory is not None:
                engine = self._engine_factory(languages)
            else:
                engine = EasyOCREngine(
                    self.config,
                    languages=languages,
                    registry=registry,
                )
            self._engines[languages] = engine
            return engine, warnings

    def describe_engine(self, *, languages: Sequence[str] | None = None) -> dict[str, str]:
        """Probe engine availability ('loaded', 'missing', or 'invalid_config') safely."""
        try:
            lang_key = self._normalize_lang_key(languages)
            engine, _ = self._resolve_engine(lang_key)
        except OCRConfigurationError as exc:
            return {"status": "invalid_config", "detail": str(exc)}
        except OCRModelUnavailableError as exc:
            return {"status": "missing", "detail": str(exc)}
        return {
            "status": "loaded",
            "model_id": engine.metadata.model_id,
            "languages": ",".join(engine.languages),
        }

    def _box_is_ui_chrome(
        self,
        box: RawTextBox,
        preprocessed: PreprocessedFrame,
        input_type: InputType,
    ) -> bool:
        if not self.config.strip_ui_chrome:
            return False
        bbox = map_box_to_original_coords(
            box.x_min,
            box.y_min,
            box.x_max,
            box.y_max,
            scale_x=preprocessed.scale_x,
            scale_y=preprocessed.scale_y,
            original_width=preprocessed.original_width,
            original_height=preprocessed.original_height,
            offset_x=preprocessed.offset_x,
            offset_y=preprocessed.offset_y,
            deskew_angle_deg=preprocessed.deskew_angle_deg,
            processed_width=preprocessed.processed_width or None,
            processed_height=preprocessed.processed_height or None,
        )
        if bbox is None:
            return True
        return is_ui_chrome_region(
            box.text,
            bbox=bbox,
            image_width=preprocessed.original_width,
            image_height=preprocessed.original_height,
            input_type=input_type,
        )

    def _run_frame_ocr(
        self,
        engine: OCREngineProtocol,
        preprocessed: PreprocessedFrame,
        *,
        input_type: InputType,
        refine: bool = True,
    ) -> list[RawTextBox]:
        raw_boxes = engine.detect_and_recognize(preprocessed.rgb_array)
        if not refine:
            return raw_boxes
        refine_fn = getattr(engine, "refine_low_confidence_boxes", None)
        if callable(refine_fn):
            raw_boxes = refine_fn(
                preprocessed.rgb_array,
                raw_boxes,
                min_confidence=self.config.min_confidence,
                skip_fn=lambda b: self._box_is_ui_chrome(b, preprocessed, input_type),
            )
        return raw_boxes

    def _needs_contrast_recovery(
        self,
        boxes: Sequence[RawTextBox],
        preprocessed: PreprocessedFrame,
        input_type: InputType,
    ) -> bool:
        non_chrome = [b for b in boxes if not self._box_is_ui_chrome(b, preprocessed, input_type)]
        floor = self.config.raw_confidence_floor
        if abs(preprocessed.deskew_angle_deg) >= 0.8 or preprocessed.quality.is_blurry:
            floor = min(floor, 0.08)
        return any(floor <= b.confidence < self.config.min_confidence for b in non_chrome)

    def _recovery_score(
        self,
        boxes: Sequence[RawTextBox],
        preprocessed: PreprocessedFrame,
        input_type: InputType,
    ) -> float:
        score = 0.0
        for box in boxes:
            if box.confidence < self.config.min_confidence:
                continue
            if self._box_is_ui_chrome(box, preprocessed, input_type):
                continue
            score += float(len(box.text.strip())) * box.confidence
        return score

    def _project_boxes(
        self,
        boxes: Sequence[RawTextBox],
        preprocessed: PreprocessedFrame,
    ) -> list[tuple[RawTextBox, BoundingBox]]:
        projected: list[tuple[RawTextBox, BoundingBox]] = []
        for box in boxes:
            bbox = map_box_to_original_coords(
                box.x_min,
                box.y_min,
                box.x_max,
                box.y_max,
                scale_x=preprocessed.scale_x,
                scale_y=preprocessed.scale_y,
                original_width=preprocessed.original_width,
                original_height=preprocessed.original_height,
                offset_x=preprocessed.offset_x,
                offset_y=preprocessed.offset_y,
                deskew_angle_deg=preprocessed.deskew_angle_deg,
                processed_width=preprocessed.processed_width or None,
                processed_height=preprocessed.processed_height or None,
            )
            if bbox is not None:
                projected.append((box, bbox))
        return projected

    def _merge_pass_detections(
        self,
        pass1_boxes: Sequence[RawTextBox],
        pass1_prep: PreprocessedFrame,
        pass2_boxes: Sequence[RawTextBox],
        pass2_prep: PreprocessedFrame,
        *,
        input_type: InputType,
    ) -> list[RawTextBox]:
        """Merge Pass 1 and Pass 2 boxes in original coordinates without losing valid lines."""
        proj1 = self._project_boxes(pass1_boxes, pass1_prep)
        proj2 = self._project_boxes(pass2_boxes, pass2_prep)
        img_w = pass1_prep.original_width
        img_h = pass1_prep.original_height
        min_conf = self.config.min_confidence

        # Phase 1: resolve Pass 2 boxes that span multiple Pass 1 boxes (no mid-loop mutation).
        consumed_p1: set[int] = set()
        consumed_p2: set[int] = set()
        multi_winners: list[tuple[RawTextBox, BoundingBox]] = []

        for p2_idx, (box2, bb2) in enumerate(proj2):
            overlaps = [
                p1_idx
                for p1_idx, (_, bb1) in enumerate(proj1)
                if p1_idx not in consumed_p1
                and _overlap_metrics(bb1, bb2)[0] >= 0.45
                and _overlap_metrics(bb1, bb2)[1] >= 0.30
            ]
            if len(overlaps) <= 1:
                continue
            consumed_p2.add(p2_idx)
            total_p1_chars = sum(max(1, len(proj1[i][0].text.strip())) for i in overlaps)
            p1_weighted = sum(
                max(1, len(proj1[i][0].text.strip())) * proj1[i][0].confidence for i in overlaps
            ) / float(max(1, total_p1_chars))
            p1_x_min = min(proj1[i][1].x_min for i in overlaps)
            p1_x_max = max(proj1[i][1].x_max for i in overlaps)
            p1_span = max(1.0, p1_x_max - p1_x_min)
            p2_span = max(1.0, bb2.x_max - bb2.x_min)
            if p2_span >= 0.72 * p1_span:
                has_p1_drop_hole = any(proj1[i][0].confidence < min_conf for i in overlaps)
                if box2.confidence > p1_weighted + 0.01 or (
                    has_p1_drop_hole
                    and box2.confidence >= min_conf
                    and box2.confidence >= p1_weighted - 0.12
                ):
                    consumed_p1.update(overlaps)
                    multi_winners.append((box2, bb2))
                elif p1_weighted < min_conf and box2.confidence < min_conf:
                    p1_rtl = is_rtl_dominant_text(" ".join(proj1[i][0].text for i in overlaps))
                    ordered_p1 = sorted(
                        (proj1[i] for i in overlaps),
                        key=(lambda pair: -pair[1].x_max)
                        if p1_rtl
                        else (lambda pair: pair[1].x_min),
                    )
                    joined_p1 = " ".join(b.text for b, _ in ordered_p1)
                    if (
                        max(p1_weighted, box2.confidence) >= 0.30
                        and min(p1_weighted, box2.confidence) >= 0.15
                        and _is_coherent_multi_word(joined_p1)
                        and _is_coherent_multi_word(box2.text)
                        and SequenceMatcher(
                            None,
                            _canon_consensus_text(joined_p1),
                            _canon_consensus_text(box2.text),
                        ).ratio()
                        >= 0.78
                    ):
                        combined = round(
                            min(
                                0.86,
                                1.0 - (1.0 - p1_weighted) * (1.0 - box2.confidence),
                            ),
                            4,
                        )
                        if combined >= min_conf:
                            consumed_p1.update(overlaps)
                            multi_winners.append(
                                (
                                    RawTextBox(
                                        text=box2.text,
                                        confidence=combined,
                                        x_min=box2.x_min,
                                        y_min=box2.y_min,
                                        x_max=box2.x_max,
                                        y_max=box2.y_max,
                                    ),
                                    bb2,
                                )
                            )

        # Phase 2: map remaining Pass 2 boxes against remaining Pass 1 boxes.
        matched_to_p1: dict[int, list[tuple[RawTextBox, BoundingBox]]] = {}
        unmatched_p2: list[tuple[RawTextBox, BoundingBox]] = []
        for p2_idx, (box2, bb2) in enumerate(proj2):
            if p2_idx in consumed_p2:
                continue
            best_i: int | None = None
            best_w = 0.0
            for p1_idx, (_, bb1) in enumerate(proj1):
                if p1_idx in consumed_p1:
                    continue
                v_ov, h_ov, _ = _overlap_metrics(bb1, bb2)
                if v_ov >= 0.45 and h_ov >= 0.30:
                    iw = max(0.0, min(bb1.x_max, bb2.x_max) - max(bb1.x_min, bb2.x_min))
                    if iw > best_w:
                        best_w = iw
                        best_i = p1_idx
            if best_i is None:
                unmatched_p2.append((box2, bb2))
            else:
                matched_to_p1.setdefault(best_i, []).append((box2, bb2))

        updated_merged: list[tuple[RawTextBox, BoundingBox]] = list(multi_winners)
        for p1_idx, (box1, bb1) in enumerate(proj1):
            if p1_idx in consumed_p1:
                continue
            candidates = matched_to_p1.get(p1_idx)
            if not candidates:
                updated_merged.append((box1, bb1))
                continue

            p1_span = max(1.0, bb1.x_max - bb1.x_min)
            c2_x_min = min(bb.x_min for _, bb in candidates)
            c2_x_max = max(bb.x_max for _, bb in candidates)
            c2_span = max(1.0, c2_x_max - c2_x_min)
            c2_chars = sum(max(1, len(b.text.strip())) for b, _ in candidates)
            c2_weighted = sum(
                max(1, len(b.text.strip())) * b.confidence for b, _ in candidates
            ) / float(max(1, c2_chars))

            # Independent two-pass consensus for genuinely corroborated degraded multi-word text.
            chosen: list[tuple[RawTextBox, BoundingBox]] = [(box1, bb1)]
            is_chrome = self.config.strip_ui_chrome and is_ui_chrome_region(
                box1.text,
                bbox=bb1,
                image_width=img_w,
                image_height=img_h,
                input_type=input_type,
            )
            consensus_applied = False
            if (
                len(candidates) == 1
                and c2_span >= 0.72 * p1_span
                and not is_chrome
                and box1.confidence < min_conf
                and candidates[0][0].confidence < min_conf
                and max(box1.confidence, candidates[0][0].confidence) >= 0.30
                and min(box1.confidence, candidates[0][0].confidence) >= 0.15
                and _is_coherent_multi_word(box1.text)
                and _is_coherent_multi_word(candidates[0][0].text)
            ):
                box2, bb2 = candidates[0]
                sim = SequenceMatcher(
                    None,
                    _canon_consensus_text(box1.text),
                    _canon_consensus_text(box2.text),
                ).ratio()
                if sim >= 0.78:
                    consensus_conf = round(
                        min(
                            0.86,
                            1.0 - (1.0 - box1.confidence) * (1.0 - box2.confidence),
                        ),
                        4,
                    )
                    winner_box, winner_bb = (
                        (box2, bb2) if box2.confidence >= box1.confidence else (box1, bb1)
                    )
                    chosen = [
                        (
                            RawTextBox(
                                text=winner_box.text,
                                confidence=max(winner_box.confidence, consensus_conf),
                                x_min=winner_box.x_min,
                                y_min=winner_box.y_min,
                                x_max=winner_box.x_max,
                                y_max=winner_box.y_max,
                            ),
                            winner_bb,
                        )
                    ]
                    consensus_applied = True
            if (
                not consensus_applied
                and c2_span >= 0.72 * p1_span
                and c2_weighted > box1.confidence + 0.01
            ):
                chosen = candidates

            updated_merged.extend(chosen)

        for box2, bb2 in unmatched_p2:
            if not any(
                _overlap_metrics(bb_ex, bb2)[0] >= 0.45 and _overlap_metrics(bb_ex, bb2)[1] >= 0.30
                for _, bb_ex in updated_merged
            ):
                updated_merged.append((box2, bb2))

        return [
            RawTextBox(
                text=box.text,
                confidence=box.confidence,
                x_min=bb.x_min,
                y_min=bb.y_min,
                x_max=bb.x_max,
                y_max=bb.y_max,
            )
            for box, bb in updated_merged
        ]

    def _run_frames(
        self,
        engine: OCREngineProtocol,
        frames: Sequence[SampledFrame],
        *,
        input_type: InputType,
        is_video: bool,
        warnings: list[str],
        deadline: float | None = None,
    ) -> list[FrameOCRDetections]:
        frame_detections: list[FrameOCRDetections] = []
        supports_recovery = bool(getattr(engine, "supports_contrast_recovery", False))

        if is_video and len(frames) > 1:
            selected_positions, rep_map = _select_video_ocr_plan(
                frames,
                diff_threshold=self.config.video_frame_diff_threshold,
                max_unique=self.config.max_video_ocr_frames,
            )
            rep_results: dict[int, FrameOCRDetections] = {}
            for run_idx, pos in enumerate(selected_positions):
                if deadline is not None and run_idx > 0 and (deadline - time.perf_counter()) < 6.5:
                    if "ocr_time_budget_reached" not in warnings:
                        warnings.append("ocr_time_budget_reached")
                    break
                frame = frames[pos]
                preprocessed = preprocess_frame_for_ocr(
                    frame.rgb_array,
                    input_type=input_type,
                    config=self.config,
                )
                warnings.extend(preprocessed.warnings)
                # Skip word-by-word box refinement on multi-frame video to stay inside budget.
                raw_boxes = self._run_frame_ocr(
                    engine, preprocessed, input_type=input_type, refine=False
                )
                rep_results[pos] = FrameOCRDetections(
                    frame_index=frame.frame_index,
                    timestamp_seconds=frame.timestamp_seconds,
                    width=preprocessed.original_width,
                    height=preprocessed.original_height,
                    scale_x=preprocessed.scale_x,
                    scale_y=preprocessed.scale_y,
                    boxes=raw_boxes,
                    offset_x=preprocessed.offset_x,
                    offset_y=preprocessed.offset_y,
                    deskew_angle_deg=preprocessed.deskew_angle_deg,
                    processed_width=preprocessed.processed_width,
                    processed_height=preprocessed.processed_height,
                )
            for pos, frame in enumerate(frames):
                rep_pos = rep_map.get(pos)
                if rep_pos is None or rep_pos not in rep_results:
                    continue
                rep_det = rep_results[rep_pos]
                if pos == rep_pos:
                    frame_detections.append(rep_det)
                else:
                    frame_detections.append(
                        FrameOCRDetections(
                            frame_index=frame.frame_index,
                            timestamp_seconds=frame.timestamp_seconds,
                            width=rep_det.width,
                            height=rep_det.height,
                            scale_x=rep_det.scale_x,
                            scale_y=rep_det.scale_y,
                            boxes=rep_det.boxes,
                            offset_x=rep_det.offset_x,
                            offset_y=rep_det.offset_y,
                            deskew_angle_deg=rep_det.deskew_angle_deg,
                            processed_width=rep_det.processed_width,
                            processed_height=rep_det.processed_height,
                        )
                    )
            return frame_detections

        for frame in frames:
            preprocessed = preprocess_frame_for_ocr(
                frame.rgb_array,
                input_type=input_type,
                config=self.config,
            )
            warnings.extend(preprocessed.warnings)
            raw_boxes = self._run_frame_ocr(engine, preprocessed, input_type=input_type)
            det = FrameOCRDetections(
                frame_index=frame.frame_index,
                timestamp_seconds=frame.timestamp_seconds,
                width=preprocessed.original_width,
                height=preprocessed.original_height,
                scale_x=preprocessed.scale_x,
                scale_y=preprocessed.scale_y,
                boxes=raw_boxes,
                offset_x=preprocessed.offset_x,
                offset_y=preprocessed.offset_y,
                deskew_angle_deg=preprocessed.deskew_angle_deg,
                processed_width=preprocessed.processed_width,
                processed_height=preprocessed.processed_height,
            )

            if (
                not is_video
                and supports_recovery
                and self._needs_contrast_recovery(raw_boxes, preprocessed, input_type)
            ):
                if deadline is not None and (deadline - time.perf_counter()) < 4.5:
                    if "ocr_contrast_recovery_skipped_time_budget" not in warnings:
                        warnings.append("ocr_contrast_recovery_skipped_time_budget")
                else:
                    rec_prep = preprocess_frame_for_ocr(
                        frame.rgb_array,
                        input_type=input_type,
                        config=self.config,
                        contrast_recovery=True,
                        skip_deskew=(abs(preprocessed.deskew_angle_deg) >= 0.8),
                    )
                    rec_boxes = self._run_frame_ocr(engine, rec_prep, input_type=input_type)
                    merged_orig = self._merge_pass_detections(
                        raw_boxes,
                        preprocessed,
                        rec_boxes,
                        rec_prep,
                        input_type=input_type,
                    )
                    det = FrameOCRDetections(
                        frame_index=frame.frame_index,
                        timestamp_seconds=frame.timestamp_seconds,
                        width=preprocessed.original_width,
                        height=preprocessed.original_height,
                        scale_x=1.0,
                        scale_y=1.0,
                        boxes=merged_orig,
                    )
            frame_detections.append(det)
        return frame_detections

    def _can_try_urdu_fallback(
        self,
        engine: OCREngineProtocol,
        frames: Sequence[SampledFrame],
        lang_key: tuple[str, ...],
        explicit_languages: Sequence[str] | None,
        *,
        has_primary_boxes: bool = True,
    ) -> bool:
        if (
            not has_primary_boxes
            or not self.config.auto_detect_urdu
            or explicit_languages is not None
            or lang_key != ("en",)
            or self._injected_engine is not None
            or self._engine_factory is not None
        ):
            return False
        storage_dir = getattr(engine, "storage_dir", None)
        if not isinstance(storage_dir, Path) or not (storage_dir / "arabic.pth").is_file():
            return False
        return any(float(frame.rgb_array.std()) >= 6.0 for frame in frames)

    def _should_prefer_urdu_result(self, primary: OCRResult, urdu: OCRResult) -> bool:
        if _contains_urdu_script(urdu.cleaned_text) and urdu.status == ModuleStatus.SUCCESS:
            return True
        if _contains_urdu_script(urdu.raw_text) and primary.status in {
            ModuleStatus.MISSING_RESULTS,
            ModuleStatus.LOW_CONFIDENCE,
            ModuleStatus.INSUFFICIENT_INPUT,
        }:
            return True
        if (
            primary.status
            in {
                ModuleStatus.MISSING_RESULTS,
                ModuleStatus.LOW_CONFIDENCE,
                ModuleStatus.INSUFFICIENT_INPUT,
            }
            and urdu.status == ModuleStatus.SUCCESS
        ):
            return True
        return False

    def extract(
        self,
        media_path: Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: Sequence[SampledFrame] | None = None,
        languages: Sequence[str] | None = None,
        deadline: float | None = None,
    ) -> OCRResult:
        """Validate, preprocess, run EasyOCR, clean UI chrome, and validate OCRResult."""
        started = time.perf_counter()
        if input_type == InputType.TEXT:
            return OCRResult(
                status=ModuleStatus.MISSING_RESULTS,
                status_reason="OCR is not applicable to text-only submissions.",
                frames_sampled=0,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        try:
            lang_key = self._normalize_lang_key(languages)
        except OCRConfigurationError as exc:
            return OCRResult(
                status=ModuleStatus.FAILURE,
                status_reason=str(exc),
                frames_sampled=0,
                error=ErrorDetail(
                    code=ErrorCode.VALIDATION_ERROR,
                    message=str(exc),
                    retryable=False,
                ),
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        warnings: list[str] = []
        resolved_path = Path(media_path)
        is_video = input_type == InputType.VIDEO

        try:
            if is_video:
                if shared_frames is not None:
                    frames = list(shared_frames)[: self.config.max_video_keyframes]
                    if len(shared_frames) > self.config.max_video_keyframes:
                        warnings.append(
                            f"Truncated shared_frames to {self.config.max_video_keyframes} frames."
                        )
                    if not frames:
                        return OCRResult(
                            status=ModuleStatus.FAILURE,
                            status_reason="No shared video frames supplied for OCR.",
                            frames_sampled=0,
                            error=ErrorDetail(
                                code=ErrorCode.VALIDATION_ERROR,
                                message="Shared video frames list is empty.",
                                retryable=False,
                            ),
                            warnings=warnings,
                            processing_ms=int((time.perf_counter() - started) * 1000),
                        )
                else:
                    extraction = extract_ocr_video_keyframes(
                        resolved_path,
                        config=self.config,
                        declared_mime_type=declared_mime_type,
                    )
                    frames = extraction.frames
                    warnings.extend(extraction.warnings)
            else:
                rgb_array = load_ocr_rgb_image(
                    resolved_path,
                    config=self.config,
                    declared_mime_type=declared_mime_type,
                )
                frames = [
                    SampledFrame(
                        frame_index=0,
                        timestamp_seconds=0.0,
                        rgb_array=rgb_array,
                        width=int(rgb_array.shape[1]),
                        height=int(rgb_array.shape[0]),
                    )
                ]
        except OCRValidationError as exc:
            return OCRResult(
                status=ModuleStatus.FAILURE,
                status_reason=str(exc),
                frames_sampled=0,
                error=ErrorDetail(
                    code=exc.error_code,
                    message=str(exc),
                    retryable=False,
                ),
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        frames_sampled = min(len(frames), self.config.max_video_keyframes)
        try:
            engine, engine_warnings = self._resolve_engine(lang_key)
            warnings.extend(engine_warnings)
        except OCRConfigurationError as exc:
            return OCRResult(
                status=ModuleStatus.FAILURE,
                status_reason=str(exc),
                frames_sampled=frames_sampled,
                error=ErrorDetail(
                    code=ErrorCode.VALIDATION_ERROR,
                    message=str(exc),
                    retryable=False,
                ),
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )
        except OCRModelUnavailableError as exc:
            return OCRResult(
                status=ModuleStatus.UNAVAILABLE_MODEL,
                status_reason=str(exc),
                frames_sampled=frames_sampled,
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        engine_started = time.perf_counter()
        try:
            frame_detections = self._run_frames(
                engine,
                frames,
                input_type=input_type,
                is_video=is_video,
                warnings=warnings,
                deadline=deadline,
            )
        except OCREngineError as exc:
            return OCRResult(
                status=ModuleStatus.FAILURE,
                status_reason=str(exc),
                frames_sampled=frames_sampled,
                error=ErrorDetail(
                    code=ErrorCode.INFERENCE_FAILURE,
                    message=str(exc),
                    retryable=True,
                ),
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception:
            return OCRResult(
                status=ModuleStatus.FAILURE,
                status_reason="Unexpected OCR engine failure.",
                frames_sampled=frames_sampled,
                error=ErrorDetail(
                    code=ErrorCode.INFERENCE_FAILURE,
                    message="OCR engine inference failed.",
                    retryable=True,
                ),
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        engine_ms = int((time.perf_counter() - engine_started) * 1000)
        model_meta = engine.metadata.model_copy(update={"latency_ms": engine_ms})
        total_ms = int((time.perf_counter() - started) * 1000)
        primary_result = assemble_ocr_result(
            frame_detections,
            input_type=input_type,
            config=self.config,
            model_meta=model_meta,
            frames_sampled=frames_sampled,
            processing_ms=total_ms,
            warnings=warnings,
        )

        weak_primary = (
            primary_result.status
            in {
                ModuleStatus.MISSING_RESULTS,
                ModuleStatus.LOW_CONFIDENCE,
                ModuleStatus.INSUFFICIENT_INPUT,
            }
            or len(primary_result.cleaned_text.strip()) < 12
            or (primary_result.confidence is not None and primary_result.confidence < 0.65)
        )
        urdu_budget_ok = deadline is None or (deadline - time.perf_counter()) >= 6.0
        if (
            weak_primary
            and urdu_budget_ok
            and self._can_try_urdu_fallback(
                engine,
                frames,
                lang_key,
                languages,
                has_primary_boxes=any(bool(det.boxes) for det in frame_detections),
            )
        ):
            try:
                urdu_engine, urdu_warnings = self._resolve_engine(("ur", "en"))
                if is_video and len(frames) > self.config.urdu_fallback_max_video_frames:
                    active_positions = [
                        i for i, det in enumerate(frame_detections) if det.boxes and i < len(frames)
                    ]
                    probe_source = (
                        active_positions if active_positions else list(range(len(frames)))
                    )
                    probe_cap = self.config.urdu_fallback_max_video_frames
                    if len(probe_source) > probe_cap:
                        step = (len(probe_source) - 1) / float(max(1, probe_cap - 1))
                        probe_frames = [
                            frames[probe_source[int(round(i * step))]] for i in range(probe_cap)
                        ]
                    else:
                        probe_frames = [frames[i] for i in probe_source]
                else:
                    probe_frames = list(frames)
                urdu_frames = self._run_frames(
                    urdu_engine,
                    probe_frames,
                    input_type=input_type,
                    is_video=is_video,
                    warnings=list(urdu_warnings),
                    deadline=deadline,
                )
                urdu_elapsed = int((time.perf_counter() - engine_started) * 1000)
                urdu_meta = urdu_engine.metadata.model_copy(update={"latency_ms": urdu_elapsed})
                urdu_result = assemble_ocr_result(
                    urdu_frames,
                    input_type=input_type,
                    config=self.config,
                    model_meta=urdu_meta,
                    frames_sampled=frames_sampled,
                    processing_ms=int((time.perf_counter() - started) * 1000),
                    warnings=[*warnings, *urdu_warnings],
                )
                if self._should_prefer_urdu_result(primary_result, urdu_result):
                    return urdu_result.model_copy(
                        update={
                            "warnings": list(
                                dict.fromkeys(
                                    [
                                        *urdu_result.warnings,
                                        "urdu_ocr_fallback_selected",
                                    ]
                                )
                            )
                        }
                    )
            except OCREngineError:
                pass

        return primary_result
