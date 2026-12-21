"""VisionService orchestrating image/video validation, ELA, EXIF, and neural inference."""

import re
import time
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

import numpy as np

from ai.base.registry import ModelRegistry, RegistryError
from ai.vision.config import VisionConfig
from ai.vision.inference.decision import (
    _frame_risk,
    aggregate_vision_result,
    deepfake_decision,
    manipulation_decision,
)
from ai.vision.models.errors import (
    VisionIntegrityError,
    VisionModelCardError,
    VisionModelUnavailableError,
)
from ai.vision.models.face_detector import (
    FaceDetectorProtocol,
    load_face_detector_from_registry,
)
from ai.vision.models.loader import (
    VisionClassifierProtocol,
    load_classifier_from_registry,
)
from ai.vision.preprocessing.face_crop import crop_face_with_margin
from ai.vision.preprocessing.forensics import compute_ela, inspect_exif
from ai.vision.preprocessing.image import load_rgb_image
from ai.vision.preprocessing.validation import VisionValidationError
from ai.vision.video.aggregator import build_flagged_frames
from ai.vision.video.extractor import extract_video_keyframes
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ErrorCode, InputType, ModuleStatus
from shared.contracts.errors import ErrorDetail
from shared.contracts.vision import (
    DeepfakePrediction,
    ELAArtifact,
    EXIFForensics,
    FlaggedVideoFrame,
    ManipulationPrediction,
    VisionResult,
)
from shared.interfaces.vision_service import SampledFrame


def _predict_checked(
    classifier: VisionClassifierProtocol, images: Sequence[np.ndarray]
) -> list[list[float]]:
    """Reject incomplete batches or invalid probabilities before scoring any frames."""
    rows = classifier.predict_proba(images)
    scores = np.asarray(rows, dtype=float)
    if (
        scores.shape != (len(images), len(classifier.card.labels))
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
        or not np.allclose(scores.sum(axis=1), 1.0, atol=0.01)
    ):
        raise RuntimeError("Invalid vision prediction")
    return rows


def _center_detail_crop(rgb_array: np.ndarray) -> np.ndarray:
    """Return a native-detail centered crop for high-resolution imagery."""
    height, width = rgb_array.shape[:2]
    side = min(max(224, min(height, width) // 2), min(height, width))
    y0 = max(0, (height - side) // 2)
    x0 = max(0, (width - side) // 2)
    return rgb_array[y0 : y0 + side, x0 : x0 + side]


def _blend_probs(
    full_probs: Sequence[float],
    crop_probs: Sequence[float],
    manip_indices: Sequence[int],
) -> list[float]:
    """Blend full-frame and detail-crop probabilities cleanly without losing local AI artifacts."""
    full_arr = [float(p) for p in full_probs]
    crop_arr = [float(p) for p in crop_probs]
    if len(full_arr) != len(crop_arr) or not manip_indices:
        return full_arr
    full_manip = sum(full_arr[i] for i in manip_indices)
    crop_manip = sum(crop_arr[i] for i in manip_indices)
    crop_w = 0.80 if (crop_manip >= 0.92 and full_manip >= 0.45) else 0.35
    blended = [(1.0 - crop_w) * a + crop_w * b for a, b in zip(full_arr, crop_arr, strict=True)]
    total = sum(blended)
    if total > 0.0:
        blended = [v / total for v in blended]
    return blended


def _is_flat_graphic(rgb_array: np.ndarray) -> bool:
    """Detect near-solid graphics using two dominant quantized colors."""
    step = max(1, min(rgb_array.shape[:2]) // 128)
    pixels = rgb_array[::step, ::step].astype(np.uint16) >> 4
    palette = (pixels[..., 0] << 8) | (pixels[..., 1] << 4) | pixels[..., 2]
    counts = np.bincount(palette.ravel(), minlength=4096)
    return bool(np.partition(counts, -2)[-2:].sum() >= 0.96 * palette.size)


def _is_ui_screen_recording_frame(rgb_array: np.ndarray) -> bool:
    """Detect flat-graphic slides or multi-color UI screen-recording frames."""
    if _is_flat_graphic(rgb_array):
        return True
    h, w = rgb_array.shape[:2]
    if min(h, w) < 256:
        return False
    step = max(1, min(h, w) // 128)
    sub = rgb_array[::step, ::step]
    pixels = sub.astype(np.uint16) >> 4
    palette = (pixels[..., 0] << 8) | (pixels[..., 1] << 4) | pixels[..., 2]
    counts = np.bincount(palette.ravel(), minlength=4096)
    top8_frac = float(np.partition(counts, -8)[-8:].sum() / max(1, palette.size))
    if top8_frac < 0.80:
        return False
    gray = sub.mean(axis=2)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    zero_grad_frac = float(((dx <= 0.5).mean() + (dy <= 0.5).mean()) / 2.0)
    return zero_grad_frac >= 0.55


class VisionService:
    """Complete Computer Vision forensics service implementing VisionServiceProtocol."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        *,
        registry: ModelRegistry | None = None,
        manipulation_classifier: VisionClassifierProtocol | None = None,
        deepfake_classifier: VisionClassifierProtocol | None = None,
        face_detector: FaceDetectorProtocol | None = None,
    ) -> None:
        self.config = config or VisionConfig()
        self._explicit_registry = registry
        self._injected_manip = manipulation_classifier
        self._injected_deepfake = deepfake_classifier
        self._injected_face = face_detector

        self._lock = Lock()
        self._loaded = False
        self._manip: VisionClassifierProtocol | None = manipulation_classifier
        self._deepfake: VisionClassifierProtocol | None = deepfake_classifier
        self._face_detector: FaceDetectorProtocol | None = face_detector
        self._model_states: dict[str, str] = {}
        self._load_warnings: list[str] = []

    def reload(self) -> None:
        """Clear lazy-loaded model cache so the next call reloads from registry."""
        with self._lock:
            self._loaded = False
            self._manip = self._injected_manip
            self._deepfake = self._injected_deepfake
            self._face_detector = self._injected_face
            self._model_states = {}
            self._load_warnings = []

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return

            warnings: list[str] = []
            states: dict[str, str] = {}
            try:
                registry = (
                    self._explicit_registry
                    if self._explicit_registry is not None
                    else ModelRegistry.load(self.config.registry_path)
                )
            except RegistryError as exc:
                warnings.append(f"registry_error:{type(exc).__name__}")
                registry = ModelRegistry(
                    schema_version="1.0",
                    models={},
                    artifacts_root=self.config.registry_path.parent,
                )

            self._manip, states[self.config.manipulation_role] = self._resolve_classifier(
                injected=self._injected_manip,
                registry=registry,
                role=self.config.manipulation_role,
                warnings=warnings,
            )
            self._deepfake, states[self.config.deepfake_role] = self._resolve_classifier(
                injected=self._injected_deepfake,
                registry=registry,
                role=self.config.deepfake_role,
                warnings=warnings,
            )
            self._face_detector, states[self.config.face_detector_role] = (
                self._resolve_face_detector(
                    injected=self._injected_face,
                    registry=registry,
                    warnings=warnings,
                )
            )

            self._model_states = states
            self._load_warnings = warnings
            self._loaded = True

    def _resolve_classifier(
        self,
        *,
        injected: VisionClassifierProtocol | None,
        registry: ModelRegistry,
        role: str,
        warnings: list[str],
    ) -> tuple[VisionClassifierProtocol | None, str]:
        if injected is not None:
            return injected, "loaded"
        try:
            loaded = load_classifier_from_registry(registry, role, self.config)
        except (
            VisionModelUnavailableError,
            VisionModelCardError,
            VisionIntegrityError,
            OSError,
            RuntimeError,
        ) as exc:
            warnings.append(f"model_load_error:{role}:{type(exc).__name__}")
            return None, "error"
        if loaded is None:
            return None, "missing"
        return loaded, "loaded"

    def _resolve_face_detector(
        self,
        *,
        injected: FaceDetectorProtocol | None,
        registry: ModelRegistry,
        warnings: list[str],
    ) -> tuple[FaceDetectorProtocol | None, str]:
        if injected is not None:
            return injected, "loaded"
        try:
            loaded = load_face_detector_from_registry(registry, self.config)
        except (
            VisionModelUnavailableError,
            VisionIntegrityError,
            OSError,
            RuntimeError,
        ) as exc:
            warnings.append(
                f"model_load_error:{self.config.face_detector_role}:{type(exc).__name__}"
            )
            return None, "error"
        if loaded is None:
            return None, "missing"
        return loaded, "loaded"

    def describe_models(self) -> dict[str, str]:
        """Return availability status ('loaded', 'missing', or 'error') per vision role."""
        self._ensure_loaded()
        return dict(self._model_states)

    def check_inference(self) -> None:
        """Exercise each classifier even when the synthetic frame contains no faces."""
        self._ensure_loaded()
        if self._face_detector is None or self._manip is None or self._deepfake is None:
            raise RuntimeError("Required vision model unavailable")
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        self._face_detector.detect(frame)
        for classifier in (self._manip, self._deepfake):
            _predict_checked(classifier, [frame])

    def analyze(
        self,
        media_path: Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: Sequence[SampledFrame] | None = None,
        artifact_output_dir: Path | None = None,
        artifact_url_prefix: str | None = None,
    ) -> VisionResult:
        """Run validation, deterministic forensics, and available manipulation/deepfake models."""
        started = time.perf_counter()
        if input_type == InputType.TEXT:
            return VisionResult(
                status=ModuleStatus.MISSING_RESULTS,
                status_reason="Vision forensics is not applicable to text-only submissions.",
                sampled_frame_count=0,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        self._ensure_loaded()
        warnings: list[str] = list(self._load_warnings)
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
                        return VisionResult(
                            status=ModuleStatus.FAILURE,
                            status_reason="No shared video frames supplied for evaluation.",
                            sampled_frame_count=0,
                            error=ErrorDetail(
                                code=ErrorCode.VALIDATION_ERROR,
                                message="Shared video frames list is empty.",
                                retryable=False,
                            ),
                            warnings=warnings,
                            processing_ms=int((time.perf_counter() - started) * 1000),
                        )
                else:
                    extraction = extract_video_keyframes(
                        resolved_path,
                        config=self.config,
                        declared_mime_type=declared_mime_type,
                    )
                    frames = extraction.frames
                    warnings.extend(extraction.warnings)

                ela_artifact = ELAArtifact(
                    status=ModuleStatus.MISSING_RESULTS,
                    summary="Still-image ELA skipped for video submissions.",
                )
                exif_artifact = EXIFForensics(
                    status=ModuleStatus.MISSING_RESULTS,
                    exif_present=False,
                    anomaly_notes=["Still-image EXIF inspection skipped for video submissions."],
                )
            else:
                rgb_array = load_rgb_image(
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
                stem = resolved_path.stem or "image"
                ela_artifact = compute_ela(
                    rgb_array,
                    quality_factor=self.config.ela_quality_factor,
                    scale_multiplier=self.config.ela_scale_multiplier,
                    artifact_output_dir=artifact_output_dir,
                    artifact_stem=stem,
                    artifact_url_prefix=artifact_url_prefix,
                )
                exif_artifact = inspect_exif(resolved_path)
        except VisionValidationError as exc:
            return VisionResult(
                status=ModuleStatus.FAILURE,
                status_reason=str(exc),
                sampled_frame_count=0,
                error=ErrorDetail(
                    code=exc.error_code,
                    message=str(exc),
                    retryable=False,
                ),
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception:
            return VisionResult(
                status=ModuleStatus.FAILURE,
                status_reason="Unexpected failure decoding visual media.",
                sampled_frame_count=0,
                error=ErrorDetail(
                    code=ErrorCode.INTERNAL_ERROR,
                    message="Unexpected vision media decoding failure.",
                    retryable=False,
                ),
                warnings=warnings,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )

        sampled_count = len(frames)
        active_metas: list[ModelMetadata] = []
        unavailable_roles: list[str] = []
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", resolved_path.stem or "frame").strip("_")[:48]
        if not safe_stem:
            safe_stem = "frame"

        manip_per_frame: dict[int, float] = {}
        df_per_frame: dict[int, float] = {}
        max_face_area_ratio: float | None = None

        # 1. Whole-image / keyframe manipulation detection
        if self._manip is None:
            unavailable_roles.append(self.config.manipulation_role)
            manip_pred = ManipulationPrediction(status=ModuleStatus.UNAVAILABLE_MODEL)
        elif not is_video and _is_flat_graphic(frames[0].rgb_array):
            warnings.append("Whole-image photo forensics skipped for a flat graphic.")
            manip_pred = ManipulationPrediction(status=ModuleStatus.MISSING_RESULTS)
        elif (
            is_video
            and all(
                _is_ui_screen_recording_frame(frame.rgb_array)
                and min(frame.width, frame.height) >= 256
                for frame in frames
            )
            and any(float(frame.rgb_array.std()) >= 2.0 for frame in frames)
        ):
            warnings.append(
                "Whole-image photo forensics skipped for flat graphic or "
                "UI screen-recording video frames."
            )
            manip_pred = ManipulationPrediction(status=ModuleStatus.MISSING_RESULTS)
        else:
            try:
                m_start = time.perf_counter()
                frame_arrays = [frame.rgb_array for frame in frames]
                manip_probs = _predict_checked(self._manip, frame_arrays)
                manip_indices = [
                    idx
                    for idx, lbl in enumerate(self._manip.card.labels)
                    if self._manip.card.label_polarity.get(lbl) == "manipulated"
                ]
                hd_candidates = [
                    (
                        idx,
                        sum(float(manip_probs[idx][m_i]) for m_i in manip_indices)
                        if manip_indices
                        else 0.0,
                    )
                    for idx, frame in enumerate(frames)
                    if min(frame.height, frame.width) >= 448
                    and not _is_flat_graphic(frame.rgb_array)
                ]
                if hd_candidates:
                    if is_video and len(hd_candidates) > 6:
                        hd_candidates.sort(key=lambda item: item[1], reverse=True)
                        hd_candidates = hd_candidates[:6]
                    crop_indices = [item[0] for item in hd_candidates]
                    crop_arrays = [_center_detail_crop(frames[i].rgb_array) for i in crop_indices]
                    crop_probs = _predict_checked(self._manip, crop_arrays)
                    for pos, frame_idx in enumerate(crop_indices):
                        manip_probs[frame_idx] = _blend_probs(
                            manip_probs[frame_idx],
                            crop_probs[pos],
                            manip_indices,
                        )

                m_ms = int((time.perf_counter() - m_start) * 1000)
                active_metas.append(self._manip.metadata.model_copy(update={"latency_ms": m_ms}))
                for frame, probs in zip(frames, manip_probs, strict=True):
                    manip_per_frame[frame.frame_index] = _frame_risk(
                        probs, self._manip.card, "manipulated"
                    )

                manip_pred = manipulation_decision(
                    manip_probs,
                    self._manip.card,
                    self.config,
                    is_video=is_video,
                )
            except Exception:
                warnings.append("manipulation_inference_failed")
                manip_pred = ManipulationPrediction(status=ModuleStatus.FAILURE)

        # 2. Face detection + facial deepfake classification
        if self._deepfake is None:
            unavailable_roles.append(self.config.deepfake_role)
            deepfake_pred = DeepfakePrediction(
                status=ModuleStatus.UNAVAILABLE_MODEL,
                faces_detected=0,
                frames_evaluated=0,
            )
        elif self._face_detector is None:
            unavailable_roles.append(self.config.face_detector_role)
            warnings.append(
                f"Face detector '{self.config.face_detector_role}' unavailable; "
                "deepfake inference skipped."
            )
            deepfake_pred = DeepfakePrediction(
                status=ModuleStatus.UNAVAILABLE_MODEL,
                faces_detected=0,
                frames_evaluated=0,
            )
        else:
            total_faces = 0
            try:
                df_start = time.perf_counter()
                all_crops: list[np.ndarray] = []
                frame_crop_slices: list[tuple[SampledFrame, int, int]] = []

                detector_id = self._face_detector.metadata.model_id
                for frame in frames:
                    start_idx = len(all_crops)
                    if min(frame.width, frame.height) < 64:
                        frame_crop_slices.append((frame, start_idx, len(all_crops)))
                        continue
                    boxes = self._face_detector.detect(frame.rgb_array)
                    frame_area = float(max(1, frame.width * frame.height))
                    for box in boxes:
                        if min(box.width, box.height) < 20:
                            continue
                        if (
                            self._deepfake.card.model_id == "vit-deepfake-vs-real-baseline"
                            and min(box.width, box.height) < 64
                        ):
                            continue
                        if detector_id == "mediapipe-face-detector":
                            # BlazeFace emits tight inner-face squares; scale to outer head framing
                            # to match the 0.05 portrait prominence boundary cleanly.
                            eff_w = min(float(frame.width), box.width * 1.5)
                            eff_h = min(float(frame.height), box.height * 1.5)
                            area_ratio = (eff_w * eff_h) / frame_area
                        else:
                            area_ratio = float(box.width * box.height) / frame_area
                        if max_face_area_ratio is None or area_ratio > max_face_area_ratio:
                            max_face_area_ratio = area_ratio
                        crop = crop_face_with_margin(
                            frame.rgb_array,
                            box,
                            margin=self.config.face_crop_margin,
                        )
                        all_crops.append(crop)
                        total_faces += 1
                    frame_crop_slices.append((frame, start_idx, len(all_crops)))

                active_metas.append(self._face_detector.metadata)

                if total_faces == 0:
                    deepfake_pred = DeepfakePrediction(
                        status=ModuleStatus.MISSING_RESULTS,
                        faces_detected=0,
                        frames_evaluated=sampled_count,
                    )
                else:
                    all_face_probs = _predict_checked(self._deepfake, all_crops)
                    df_ms = int((time.perf_counter() - df_start) * 1000)
                    active_metas.append(
                        self._deepfake.metadata.model_copy(update={"latency_ms": df_ms})
                    )
                    paired = [
                        (frame, all_face_probs[s_idx:e_idx])
                        for frame, s_idx, e_idx in frame_crop_slices
                    ]
                    for frame, face_probs_list in paired:
                        if not face_probs_list:
                            continue
                        best_df = max(
                            _frame_risk(p, self._deepfake.card, "deepfake") for p in face_probs_list
                        )
                        df_per_frame[frame.frame_index] = best_df

                    deepfake_pred = deepfake_decision(
                        paired,
                        total_faces=total_faces,
                        frames_evaluated=sampled_count,
                        card=self._deepfake.card,
                        config=self.config,
                        is_video=is_video,
                        artifact_output_dir=artifact_output_dir,
                        artifact_stem=safe_stem,
                        artifact_url_prefix=artifact_url_prefix,
                    )
            except Exception:
                warnings.append("deepfake_inference_failed")
                deepfake_pred = DeepfakePrediction(
                    status=ModuleStatus.FAILURE,
                    faces_detected=total_faces,
                    frames_evaluated=sampled_count,
                )

        vision_flagged: list[FlaggedVideoFrame] = []
        if is_video and (manip_per_frame or df_per_frame):
            combined_pairs = [
                (
                    frame,
                    max(
                        df_per_frame.get(frame.frame_index, 0.0),
                        manip_per_frame.get(frame.frame_index, 0.0),
                    ),
                )
                for frame in frames
            ]
            combined_threshold = min(self.config.frame_flag_threshold, 0.55)
            vision_flagged = build_flagged_frames(
                combined_pairs,
                flag_threshold=combined_threshold,
                artifact_output_dir=artifact_output_dir,
                artifact_stem=safe_stem,
                artifact_url_prefix=artifact_url_prefix,
            )

        model_meta = active_metas[0] if active_metas else None
        sub_models = active_metas[1:] if len(active_metas) > 1 else []
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return aggregate_vision_result(
            sampled_frame_count=sampled_count,
            ela=ela_artifact,
            exif=exif_artifact,
            manipulation=manip_pred,
            deepfake=deepfake_pred,
            config=self.config,
            model_meta=model_meta,
            sub_models=sub_models,
            warnings=warnings,
            processing_ms=elapsed_ms,
            unavailable_roles=unavailable_roles,
            max_face_area_ratio=max_face_area_ratio,
            flagged_frames=vision_flagged,
        )
