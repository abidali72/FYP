"""Configuration schema and guardrails for the OCR extraction module."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator

from shared.constants import (
    MAX_IMAGE_SIZE_BYTES,
    MAX_VIDEO_DURATION_SECONDS,
    MAX_VIDEO_KEYFRAMES,
    MAX_VIDEO_SIZE_BYTES,
    MIN_OCR_CONFIDENCE,
    OCR_DEDUP_SIMILARITY_THRESHOLD,
    VIDEO_SAMPLE_FPS,
)
from shared.contracts.base import ContractBaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]

OCR_NON_VERIFICATION_NOTE = (
    "Extracted text reflects optical character recognition of visual glyphs only "
    "and does not verify factual accuracy or authenticity of any claims."
)


class OCRConfig(ContractBaseModel):
    """Runtime configuration for OCR media validation, preprocessing, and EasyOCR."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        validate_assignment=True,
    )

    registry_path: Path = Field(
        default_factory=lambda: REPO_ROOT / "model_artifacts" / "registry.yaml"
    )
    ocr_role: str = "ocr_easyocr"
    model_storage_dir: Path | None = None
    download_enabled: bool = False
    languages: tuple[str, ...] = ("en",)
    auto_detect_urdu: bool = True
    gpu: bool = False
    quantize: bool = False
    decoder: Literal["greedy", "beamsearch", "wordbeamsearch"] = "greedy"

    max_image_bytes: int = Field(default=MAX_IMAGE_SIZE_BYTES, gt=0)
    min_image_dim: int = Field(default=16, ge=1)
    max_image_dim: int = Field(default=8192, ge=64)
    max_image_pixels: int = Field(default=25_000_000, ge=1024)

    max_video_bytes: int = Field(default=MAX_VIDEO_SIZE_BYTES, gt=0)
    max_video_duration_seconds: float = Field(default=float(MAX_VIDEO_DURATION_SECONDS), gt=0.0)
    video_sample_fps: float = Field(default=float(VIDEO_SAMPLE_FPS), gt=0.0)
    max_video_keyframes: int = Field(default=MAX_VIDEO_KEYFRAMES, ge=1, le=MAX_VIDEO_KEYFRAMES)
    max_video_ocr_frames: int = Field(default=4, ge=1, le=MAX_VIDEO_KEYFRAMES)
    video_frame_diff_threshold: float = Field(default=4.0, ge=0.0, le=255.0)
    urdu_fallback_max_video_frames: int = Field(default=3, ge=1, le=MAX_VIDEO_KEYFRAMES)
    max_total_grabs: int = Field(default=20_000, ge=1)
    ffprobe_timeout_seconds: int = Field(default=10, ge=1, le=60)

    min_upscale_edge: int = Field(default=640, ge=64, le=2048)
    max_canvas_edge: int = Field(default=1280, ge=256, le=4096)
    video_max_canvas_edge: int = Field(default=1024, ge=256, le=4096)
    low_sharpness_threshold: float = Field(default=35.0, ge=0.0)
    low_contrast_threshold: float = Field(default=22.0, ge=0.0)
    dark_mode_luminance_threshold: float = Field(default=85.0, ge=0.0, le=255.0)

    min_confidence: float = Field(default=MIN_OCR_CONFIDENCE, ge=0.0, le=1.0)
    raw_confidence_floor: float = Field(default=0.15, ge=0.0, le=1.0)
    dedup_similarity_threshold: float = Field(
        default=OCR_DEDUP_SIMILARITY_THRESHOLD,
        ge=0.0,
        le=1.0,
    )
    strip_ui_chrome: bool = True

    @field_validator("languages", mode="before")
    @classmethod
    def _normalize_languages(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            raw_items: Sequence[Any] = [part for part in value.split(",")]
        elif isinstance(value, Sequence):
            raw_items = value
        else:
            raise ValueError("languages must be a non-empty sequence of EasyOCR language codes.")

        normalized: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            if not isinstance(item, str):
                raise ValueError("Each OCR language code must be a string.")
            code = item.strip().lower()
            if not code or not code.isascii():
                raise ValueError(f"Invalid EasyOCR language code: {item!r}.")
            if code not in seen:
                seen.add(code)
                normalized.append(code)

        if not normalized:
            raise ValueError("At least one OCR language code must be configured.")
        return tuple(normalized)
