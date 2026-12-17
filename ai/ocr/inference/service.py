"""OCRService orchestrating validation, preprocessing, EasyOCR, and cleaning."""

import time
from collections.abc import Callable, Sequence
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
from ai.ocr.extraction.cleaner import is_ui_chrome_region
from ai.ocr.preprocessing.enhance import (
    PreprocessedFrame,
    map_box_to_original_coords,
    preprocess_frame_for_ocr,
)
from ai.ocr.preprocessing.validation import OCRValidationError, load_ocr_rgb_image
from ai.ocr.preprocessing.video import extract_ocr_video_keyframes
from shared.contracts.enums import ErrorCode, InputType, ModuleStatus
from shared.contracts.errors import ErrorDetail
from shared.contracts.ocr import OCRResult
from shared.interfaces.vision_service import SampledFrame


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
    ) -> list[RawTextBox]:
        raw_boxes = engine.detect_and_recognize(preprocessed.rgb_array)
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
        reliable = [b for b in non_chrome if b.confidence >= self.config.min_confidence]
        weak = [
            b
            for b in non_chrome
            if self.config.raw_confidence_floor <= b.confidence < self.config.min_confidence
        ]
        return len(reliable) < 2 and len(weak) > 0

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

    def extract(
        self,
        media_path: Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: Sequence[SampledFrame] | None = None,
        languages: Sequence[str] | None = None,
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
        frame_detections: list[FrameOCRDetections] = []
        try:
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
                    and getattr(engine, "supports_contrast_recovery", False)
                    and self._needs_contrast_recovery(raw_boxes, preprocessed, input_type)
                ):
                    rec_prep = preprocess_frame_for_ocr(
                        frame.rgb_array,
                        input_type=input_type,
                        config=self.config,
                        contrast_recovery=True,
                    )
                    rec_boxes = self._run_frame_ocr(engine, rec_prep, input_type=input_type)
                    if self._recovery_score(rec_boxes, rec_prep, input_type) > self._recovery_score(
                        raw_boxes, preprocessed, input_type
                    ):
                        det = FrameOCRDetections(
                            frame_index=frame.frame_index,
                            timestamp_seconds=frame.timestamp_seconds,
                            width=rec_prep.original_width,
                            height=rec_prep.original_height,
                            scale_x=rec_prep.scale_x,
                            scale_y=rec_prep.scale_y,
                            boxes=rec_boxes,
                            offset_x=rec_prep.offset_x,
                            offset_y=rec_prep.offset_y,
                            deskew_angle_deg=rec_prep.deskew_angle_deg,
                            processed_width=rec_prep.processed_width,
                            processed_height=rec_prep.processed_height,
                        )
                frame_detections.append(det)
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
        return assemble_ocr_result(
            frame_detections,
            input_type=input_type,
            config=self.config,
            model_meta=model_meta,
            frames_sampled=frames_sampled,
            processing_ms=total_ms,
            warnings=warnings,
        )
