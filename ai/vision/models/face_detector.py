"""ONNX face detector wrappers (MediaPipe BlazeFace & OpenCV Zoo YuNet) using OpenCV DNN."""

import json
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ai.base.fetch import resolve_verified_ntfs_model_dir, stage_local_ntfs_model_dir
from ai.base.registry import ModelRegistry, RegistryEntry, sha256_file
from ai.vision.config import VisionConfig
from ai.vision.models.errors import VisionIntegrityError, VisionModelUnavailableError
from ai.vision.preprocessing.face_crop import FaceBox
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ModelRuntime


class FaceDetectorProtocol(Protocol):
    """Protocol implemented by face detectors and deterministic test stubs."""

    @property
    def metadata(self) -> ModelMetadata:
        """Return detector provenance metadata."""

    def detect(self, rgb_array: np.ndarray) -> list[FaceBox]:
        """Detect up to max_faces_per_frame faces sorted by descending prominence."""


def _prepare_verified_onnx(
    onnx_path: Path,
    *,
    label: str,
    expected_sha256: str | None = None,
    registry_entry: RegistryEntry | None = None,
) -> tuple[Path, Path, str]:
    """Verify ONNX weights digest and stage onto local NTFS when needed."""
    resolved = Path(onnx_path).resolve()
    if not resolved.is_file():
        raise VisionModelUnavailableError(f"{label} ONNX file not found: '{resolved}'.")

    target_sha = expected_sha256 or (
        registry_entry.weights_sha256 if registry_entry is not None else None
    )
    if target_sha is not None:
        staged_dir, computed_sha = resolve_verified_ntfs_model_dir(
            resolved.parent, resolved, target_sha
        )
        if computed_sha != target_sha:
            raise VisionIntegrityError(
                f"SHA-256 verification failed for {label} ONNX file '{resolved}'."
            )
    else:
        computed_sha = sha256_file(resolved)
        staged_dir = stage_local_ntfs_model_dir(resolved.parent, computed_sha)

    meta_path = resolved.parent / "face_detector_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ext_file = str(meta.get("external_data_file") or "").strip()
        ext_sha = str(meta.get("external_data_sha256") or "").strip()
        if ext_file:
            companion = resolved.parent / ext_file
            if not companion.is_file():
                raise VisionModelUnavailableError(
                    f"{label} companion weights file not found: '{companion}'."
                )
            verify_companion = companion
            staged_companion = staged_dir / ext_file
            if (
                staged_dir != resolved.parent
                and staged_companion.is_file()
                and staged_companion.stat().st_size == companion.stat().st_size
            ):
                verify_companion = staged_companion
            if ext_sha and sha256_file(verify_companion) != ext_sha:
                raise VisionIntegrityError(
                    f"SHA-256 verification failed for {label} companion weights '{companion}'."
                )

    staged_onnx = staged_dir / resolved.name
    load_onnx = staged_onnx if staged_onnx.is_file() else resolved
    return resolved, load_onnx, computed_sha


def _build_blazeface_back_anchors(input_size: int = 256) -> np.ndarray:
    """Generate the 896 normalized [cx, cy] BlazeFace 256x256 anchor centers."""
    anchors: list[tuple[float, float]] = []
    for stride, num_anchors in ((16, 2), (32, 6)):
        grid = input_size // stride
        for y in range(grid):
            cy = (y + 0.5) / grid
            for x in range(grid):
                cx = (x + 0.5) / grid
                for _ in range(num_anchors):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


_BLAZEFACE_INPUT_SIZE = 256
_BLAZEFACE_ANCHORS = _build_blazeface_back_anchors(_BLAZEFACE_INPUT_SIZE)


class MediaPipeFaceDetector:
    """Apache-2.0 BlazeFace 256x256 ONNX face detector via OpenCV DNN."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        max_faces: int = 5,
        expected_sha256: str | None = None,
        registry_entry: RegistryEntry | None = None,
    ) -> None:
        _, load_onnx, computed_sha = _prepare_verified_onnx(
            onnx_path,
            label="MediaPipe BlazeFace",
            expected_sha256=expected_sha256,
            registry_entry=registry_entry,
        )
        import cv2

        self._score_threshold = float(score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._max_faces = max_faces
        self._net: Any = cv2.dnn.readNetFromONNX(str(load_onnx))
        self._infer_lock = threading.Lock()
        self._metadata = ModelMetadata(
            model_id=(
                registry_entry.model_id if registry_entry is not None else "mediapipe-face-detector"
            ),
            model_version=registry_entry.version if registry_entry is not None else "1.0.0",
            runtime=ModelRuntime.ONNX,
            weights_sha256=computed_sha,
            calibrated=False,
            is_baseline=True,
        )

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    def _decode_boxes(
        self,
        coords: np.ndarray,
        scores: np.ndarray,
        *,
        threshold: float,
        scale: float,
        pad_x: int,
        pad_y: int,
        orig_width: int,
        orig_height: int,
    ) -> list[FaceBox]:
        import cv2

        mask = scores >= threshold
        if not np.any(mask):
            return []

        selected_coords = coords[mask]
        selected_anchors = _BLAZEFACE_ANCHORS[mask]
        selected_scores = scores[mask]

        cx = (
            selected_coords[:, 0] + selected_anchors[:, 0] * _BLAZEFACE_INPUT_SIZE - pad_x
        ) / scale
        cy = (
            selected_coords[:, 1] + selected_anchors[:, 1] * _BLAZEFACE_INPUT_SIZE - pad_y
        ) / scale
        bw = selected_coords[:, 2] / scale
        bh = selected_coords[:, 3] / scale

        x1 = np.clip(cx - bw / 2.0, 0.0, float(orig_width))
        y1 = np.clip(cy - bh / 2.0, 0.0, float(orig_height))
        x2 = np.clip(cx + bw / 2.0, 0.0, float(orig_width))
        y2 = np.clip(cy + bh / 2.0, 0.0, float(orig_height))

        raw_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            raw_boxes,
            selected_scores.tolist(),
            threshold,
            self._nms_threshold,
        )
        boxes: list[FaceBox] = []
        for idx in indices.flatten() if len(indices) > 0 else []:
            bx, by, bw_i, bh_i = raw_boxes[int(idx)]
            ix = max(0, round(bx))
            iy = max(0, round(by))
            iw = max(1, min(orig_width - ix, round(bw_i)))
            ih = max(1, min(orig_height - iy, round(bh_i)))
            if iw >= 4 and ih >= 4:
                boxes.append(
                    FaceBox(
                        x=ix,
                        y=iy,
                        width=iw,
                        height=ih,
                        score=float(selected_scores[int(idx)]),
                    )
                )
        boxes.sort(key=lambda b: (b.width * b.height, b.score), reverse=True)
        return boxes[: self._max_faces]

    def detect(self, rgb_array: np.ndarray) -> list[FaceBox]:
        """Detect faces in an RGB uint8 image and return clamped FaceBox instances."""
        import cv2

        height, width = rgb_array.shape[:2]
        if height <= 0 or width <= 0:
            return []

        scale = float(_BLAZEFACE_INPUT_SIZE) / float(max(height, width))
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        resized = cv2.resize(rgb_array, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (_BLAZEFACE_INPUT_SIZE - resized_w) // 2
        pad_y = (_BLAZEFACE_INPUT_SIZE - resized_h) // 2
        canvas = np.zeros((_BLAZEFACE_INPUT_SIZE, _BLAZEFACE_INPUT_SIZE, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized

        inp = canvas.astype(np.float32) / 255.0
        blob = np.transpose(inp, (2, 0, 1))[None, ...]

        with self._infer_lock:
            self._net.setInput(blob)
            raw = self._net.forward(
                ["box_coords_1", "box_coords_2", "box_scores_1", "box_scores_2"]
            )

        coords = np.concatenate([raw[0][0], raw[1][0]], axis=0)
        logits = np.concatenate([raw[2][0], raw[3][0]], axis=0)[:, 0]
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

        boxes = self._decode_boxes(
            coords,
            scores,
            threshold=self._score_threshold,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_width=width,
            orig_height=height,
        )
        if not boxes and self._score_threshold > 0.45:
            boxes = self._decode_boxes(
                coords,
                scores,
                threshold=0.45,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                orig_width=width,
                orig_height=height,
            )
        return boxes


class YuNetFaceDetector:
    """Face detector backed by OpenCV FaceDetectorYN (YuNet ONNX)."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        max_faces: int = 5,
        expected_sha256: str | None = None,
        registry_entry: RegistryEntry | None = None,
    ) -> None:
        _, load_onnx, computed_sha = _prepare_verified_onnx(
            onnx_path,
            label="YuNet",
            expected_sha256=expected_sha256,
            registry_entry=registry_entry,
        )
        import cv2

        self._score_threshold = float(score_threshold)
        self._detector: Any = cv2.FaceDetectorYN.create(
            str(load_onnx),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            5000,
        )
        self._max_faces = max_faces
        self._metadata = ModelMetadata(
            model_id=(
                registry_entry.model_id if registry_entry is not None else "yunet-face-detector"
            ),
            model_version=registry_entry.version if registry_entry is not None else "2023mar",
            runtime=ModelRuntime.ONNX,
            weights_sha256=computed_sha,
            calibrated=False,
            is_baseline=True,
        )

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    def detect(self, rgb_array: np.ndarray) -> list[FaceBox]:
        """Detect faces in an RGB uint8 image and return clamped FaceBox instances."""
        import cv2

        height, width = rgb_array.shape[:2]
        if height <= 0 or width <= 0:
            return []

        bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        self._detector.setInputSize((int(width), int(height)))
        _, raw_faces = self._detector.detect(bgr)
        if (raw_faces is None or len(raw_faces) == 0) and self._score_threshold > 0.45:
            # Retry once with a slightly relaxed threshold so compressed, shadowed,
            # or angled deepfake faces are less likely to be dropped completely.
            try:
                self._detector.setScoreThreshold(0.45)
                _, raw_faces = self._detector.detect(bgr)
            finally:
                self._detector.setScoreThreshold(self._score_threshold)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        boxes: list[FaceBox] = []
        for row in raw_faces:
            x = max(0, round(float(row[0])))
            y = max(0, round(float(row[1])))
            w = max(1, min(width - x, round(float(row[2]))))
            h = max(1, min(height - y, round(float(row[3]))))
            score = float(row[14]) if len(row) > 14 else 1.0
            if w > 0 and h > 0:
                boxes.append(FaceBox(x=x, y=y, width=w, height=h, score=score))

        boxes.sort(key=lambda b: (b.width * b.height, b.score), reverse=True)
        return boxes[: self._max_faces]


def _resolve_onnx_path(candidate: Path) -> Path:
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for name in (
            "face_detector.onnx",
            "face_detection_yunet_2023mar.onnx",
            "model.onnx",
        ):
            sub = candidate / name
            if sub.is_file():
                return sub
    return candidate


def load_face_detector_from_registry(
    registry: ModelRegistry,
    config: VisionConfig,
) -> FaceDetectorProtocol | None:
    """Load the registered commercial face detector, or return None if unregistered."""
    entry = registry.get(config.face_detector_role)
    if entry is None:
        return None
    resolved = _resolve_onnx_path(registry.resolve_path(entry))
    detector_cls: type[MediaPipeFaceDetector | YuNetFaceDetector] = (
        MediaPipeFaceDetector
        if entry.model_id.startswith("mediapipe") or resolved.name == "face_detector.onnx"
        else YuNetFaceDetector
    )
    return detector_cls(
        resolved,
        score_threshold=config.face_score_threshold,
        max_faces=config.max_faces_per_frame,
        expected_sha256=entry.weights_sha256,
        registry_entry=entry,
    )
