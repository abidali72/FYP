"""Computer vision forensics, ELA, EXIF, manipulation, and deepfake contracts."""

from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from shared.constants import MAX_VIDEO_KEYFRAMES
from shared.contracts.base import (
    ConfidenceScore,
    ContractBaseModel,
    Latitude,
    Longitude,
    NonNegativeFloat,
    NonNegativeInt,
    Score01,
)
from shared.contracts.common import ModuleResultBase
from shared.contracts.enums import NON_PREDICTIVE_MODULE_STATUSES, ModuleStatus, RiskTier


class GPSCoordinates(ContractBaseModel):
    """Geographic coordinates extracted from media EXIF metadata."""

    latitude: Latitude
    longitude: Longitude
    altitude_meters: float | None = None


class ELAArtifact(ContractBaseModel):
    """Error Level Analysis (ELA) residual heatmap artifact summary."""

    status: ModuleStatus
    artifact_url: str | None = Field(default=None, max_length=500)
    anomaly_score: Score01 | None = None
    quality_factor: int = Field(default=90, ge=1, le=100)
    summary: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _validate_ela(self) -> "ELAArtifact":
        if self.status in NON_PREDICTIVE_MODULE_STATUSES and self.anomaly_score is not None:
            raise ValueError("ELA anomaly_score must be None when status is non-predictive")
        return self


class EXIFForensics(ContractBaseModel):
    """Sanitized EXIF metadata inspection summary."""

    status: ModuleStatus
    exif_present: bool
    camera_make: str | None = Field(default=None, max_length=128)
    camera_model: str | None = Field(default=None, max_length=128)
    software_tag: str | None = Field(default=None, max_length=128)
    captured_at: AwareDatetime | None = None
    gps: GPSCoordinates | None = None
    anomaly_notes: list[str] = Field(default_factory=list)


class ManipulationPrediction(ContractBaseModel):
    """Whole-image or keyframe splicing/synthetic manipulation detection output."""

    status: ModuleStatus
    manipulation_score: Score01 | None = None
    risk_tier: RiskTier | None = None
    confidence: ConfidenceScore | None = None
    is_synthetic_suspected: bool | None = None

    @model_validator(mode="after")
    def _validate_manipulation(self) -> "ManipulationPrediction":
        if self.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}:
            if self.manipulation_score is None or self.risk_tier is None or self.confidence is None:
                raise ValueError(
                    "manipulation_score, risk_tier, and confidence are required when "
                    f"status is '{self.status.value}'"
                )
            if self.risk_tier == RiskTier.INCONCLUSIVE:
                raise ValueError("ManipulationPrediction.risk_tier cannot be 'inconclusive'")
        elif self.status in NON_PREDICTIVE_MODULE_STATUSES:
            if (
                self.manipulation_score is not None
                or self.risk_tier is not None
                or self.confidence is not None
                or self.is_synthetic_suspected is not None
            ):
                raise ValueError(
                    "ManipulationPrediction predictive fields must be None when status is "
                    f"'{self.status.value}'"
                )
        return self


class FlaggedVideoFrame(ContractBaseModel):
    """Video keyframe flagged for elevated facial deepfake indicators."""

    frame_index: NonNegativeInt
    timestamp_seconds: NonNegativeFloat
    deepfake_score: Score01
    thumbnail_url: str | None = Field(default=None, max_length=500)


class DeepfakePrediction(ContractBaseModel):
    """Face detection and facial deepfake classification output."""

    status: ModuleStatus
    faces_detected: NonNegativeInt = 0
    frames_evaluated: NonNegativeInt = 0
    deepfake_score: Score01 | None = None
    risk_tier: RiskTier | None = None
    confidence: ConfidenceScore | None = None
    aggregation_method: Literal["single_image", "max_pool", "top_k_mean"] | None = None
    flagged_frames: list[FlaggedVideoFrame] = Field(
        default_factory=list,
        max_length=MAX_VIDEO_KEYFRAMES,
    )

    @model_validator(mode="after")
    def _validate_deepfake(self) -> "DeepfakePrediction":
        if self.faces_detected == 0 and self.status in {
            ModuleStatus.SUCCESS,
            ModuleStatus.LOW_CONFIDENCE,
        }:
            raise ValueError("DeepfakePrediction cannot be predictive when faces_detected is 0")

        if self.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}:
            if (
                self.faces_detected < 1
                or self.deepfake_score is None
                or self.risk_tier is None
                or self.confidence is None
            ):
                raise ValueError(
                    "faces_detected >= 1, deepfake_score, risk_tier, and confidence are required "
                    f"when status is '{self.status.value}'"
                )
            if self.risk_tier == RiskTier.INCONCLUSIVE:
                raise ValueError("DeepfakePrediction.risk_tier cannot be 'inconclusive'")
        elif self.status in NON_PREDICTIVE_MODULE_STATUSES:
            if (
                self.deepfake_score is not None
                or self.risk_tier is not None
                or self.confidence is not None
                or self.flagged_frames
            ):
                raise ValueError(
                    "DeepfakePrediction predictive fields must be empty/None when status is "
                    f"'{self.status.value}'"
                )
        return self


class VisionResult(ModuleResultBase):
    """Output contract for the Computer Vision forensics and deepfake module."""

    sampled_frame_count: int = Field(default=1, ge=0, le=MAX_VIDEO_KEYFRAMES)
    visual_risk_score: Score01 | None = None
    ela: ELAArtifact | None = None
    exif: EXIFForensics | None = None
    manipulation: ManipulationPrediction | None = None
    deepfake: DeepfakePrediction | None = None
    flagged_frames: list[FlaggedVideoFrame] = Field(
        default_factory=list,
        max_length=MAX_VIDEO_KEYFRAMES,
    )

    @model_validator(mode="after")
    def _validate_vision_result(self) -> "VisionResult":
        if self.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}:
            if self.visual_risk_score is None:
                raise ValueError(
                    f"visual_risk_score is required when status is '{self.status.value}'"
                )
        elif self.status in NON_PREDICTIVE_MODULE_STATUSES:
            if self.visual_risk_score is not None or self.flagged_frames:
                raise ValueError(
                    "visual_risk_score and flagged_frames must be empty/None "
                    f"when VisionResult status is '{self.status.value}'"
                )
        return self
