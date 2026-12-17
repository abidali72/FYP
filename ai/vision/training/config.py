"""YAML-backed training configuration schema for Vision manipulation and deepfake models."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from ai.vision.config import REPO_ROOT
from ai.vision.models.model_card import VisionArchitecture, VisionPolarity, VisionTask
from shared.contracts.base import ContractBaseModel


class VisionDatasetConfig(ContractBaseModel):
    """Manifest dataset configuration enforcing optional group/video disjointness."""

    manifest_path: Path
    require_disjoint_groups: bool = True


class VisionTrainingConfig(ContractBaseModel):
    """Fine-tuning, calibration, and evaluation configuration for vision classifiers."""

    task: VisionTask
    architecture: VisionArchitecture
    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    base_model: str = Field(min_length=1, max_length=256)
    pretrained_backbone: bool = True

    dataset: VisionDatasetConfig
    labels: list[str] = Field(min_length=2, max_length=10)
    label_polarity: dict[str, VisionPolarity]
    synthetic_labels: list[str] = Field(default_factory=list)

    input_size: int = Field(default=224, ge=32, le=1024)
    batch_size: int = Field(default=16, ge=1, le=256)
    eval_batch_size: int = Field(default=32, ge=1, le=512)
    epochs: int = Field(default=5, ge=1, le=50)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.25)
    lr_scheduler: Literal["none", "cosine"] = "none"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.3)
    selection_metric: Literal["macro_f1", "balanced_fpr_f1"] = "macro_f1"
    jpeg_aug_quality_range: tuple[int, int] | None = (50, 95)
    scale_crop_aug_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    webp_aug_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    grayscale_aug_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    color_jitter_aug_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 42
    class_weighting: bool = True
    early_stopping_patience: int = Field(default=2, ge=1, le=20)
    device: Literal["cpu", "cuda", "auto"] = "auto"

    output_dir: Path | None = None
    max_train_examples: int | None = Field(default=None, ge=1)
    license: str | None = None
    training_datasets: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_training_config(self) -> "VisionTrainingConfig":
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("VisionTrainingConfig.labels must be unique.")

        label_set = set(self.labels)
        if set(self.label_polarity.keys()) != label_set:
            raise ValueError("label_polarity keys must match labels.")

        expected_pol = (
            {"manipulated", "authentic"}
            if self.task == "manipulation"
            else {"deepfake", "authentic"}
        )
        if set(self.label_polarity.values()) != expected_pol:
            raise ValueError(
                f"Task '{self.task}' requires label_polarity values {sorted(expected_pol)}."
            )

        if self.task == "deepfake" and not self.dataset.require_disjoint_groups:
            raise ValueError(
                "require_disjoint_groups must be True for deepfake training to prevent "
                "frame-level identity leakage across splits."
            )

        if self.jpeg_aug_quality_range is not None:
            q_low, q_high = self.jpeg_aug_quality_range
            if not (1 <= q_low <= q_high <= 100):
                raise ValueError("jpeg_aug_quality_range must satisfy 1 <= low <= high <= 100.")

        return self

    def resolved_output_dir(self) -> Path:
        """Resolve output directory relative to REPO_ROOT."""
        target = (
            self.output_dir
            if self.output_dir is not None
            else Path("model_artifacts") / "vision" / self.model_id
        )
        return target if target.is_absolute() else (REPO_ROOT / target).resolve()


def resolve_vision_repo_path(path: Path) -> Path:
    """Resolve a path relative to REPO_ROOT if not already absolute."""
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_vision_training_config(path: Path) -> VisionTrainingConfig:
    """Load and validate a YAML VisionTrainingConfig."""
    resolved = Path(path).resolve()
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Vision training config '{resolved}' must be a YAML mapping.")
    return VisionTrainingConfig.model_validate(data)
