"""YAML-backed training configuration schema and validation."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from ai.nlp.config import REPO_ROOT
from ai.nlp.datasets.label_schemes import get_scheme
from ai.nlp.models.model_card import NLPTask, Polarity
from shared.contracts.base import ContractBaseModel
from shared.contracts.enums import BiasSlant


class DatasetConfig(ContractBaseModel):
    """Dataset source and field-mapping configuration for training/evaluation."""

    loader: Literal["liar", "fakenewsnet", "generic"]
    label_scheme: str = Field(min_length=1, max_length=64)

    train_path: Path | None = None
    valid_path: Path | None = None
    test_path: Path | None = None
    data_dir: Path | None = None

    text_field: str = "text"
    label_field: str = "label"
    split_field: str | None = None
    id_field: str | None = "id"
    source_field: str | None = None
    source_dataset: str | None = None
    hash_split_seed: int = 42


class TrainingConfig(ContractBaseModel):
    """Full fine-tuning, calibration, and evaluation specification."""

    task: NLPTask
    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    base_model: str = Field(min_length=1, max_length=256)

    dataset: DatasetConfig
    labels: list[str] = Field(min_length=2, max_length=20)
    label_polarity: dict[str, Polarity] | None = None
    label_slant: dict[str, BiasSlant] | None = None
    biased_label: str | None = None

    max_length: int = Field(default=128, ge=8, le=512)
    batch_size: int = Field(default=16, ge=1, le=256)
    eval_batch_size: int = Field(default=32, ge=1, le=512)
    epochs: int = Field(default=3, ge=1, le=50)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.06, ge=0.0, lt=1.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=32)
    use_amp: bool = True
    freeze_encoder_layers: int = Field(default=0, ge=0, le=24)
    seed: int = 42
    class_weighting: bool = True
    group_class_weighting: bool = False
    balance_length_buckets: bool = False
    lr_scheduler: Literal["linear", "cosine"] = "linear"
    layer_lr_decay: float = Field(default=1.0, gt=0.0, le=1.0)
    selection_metric: Literal["macro_f1", "roc_auc", "source_balanced_auc"] = "macro_f1"
    early_stopping_patience: int = Field(default=2, ge=1, le=20)
    device: Literal["cpu", "cuda", "auto"] = "auto"

    output_dir: Path | None = None
    max_train_examples: int | None = Field(default=None, ge=1)
    license: str | None = None
    training_datasets: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_labels_and_scheme(self) -> "TrainingConfig":
        scheme = get_scheme(self.dataset.label_scheme)
        if list(self.labels) != list(scheme.labels):
            raise ValueError(
                f"TrainingConfig.labels {self.labels} must match scheme '{scheme.name}' "
                f"labels {list(scheme.labels)}."
            )

        label_set = set(self.labels)
        if self.task == "credibility":
            if self.label_polarity is None or set(self.label_polarity.keys()) != label_set:
                raise ValueError("credibility task requires label_polarity matching all labels.")
            if set(self.label_polarity.values()) != {"fake", "reliable"}:
                raise ValueError("label_polarity must include both 'fake' and 'reliable'.")
        elif self.task == "media_bias":
            if self.label_slant is None or set(self.label_slant.keys()) != label_set:
                raise ValueError("media_bias task requires label_slant matching all labels.")
        elif self.task == "loaded_language":
            if not self.biased_label or self.biased_label not in label_set:
                raise ValueError("loaded_language task requires biased_label in labels.")

        return self

    def resolved_output_dir(self) -> Path:
        """Resolve output_dir relative to REPO_ROOT, defaulting to model_artifacts/nlp/<id>."""
        target = (
            self.output_dir
            if self.output_dir is not None
            else Path("model_artifacts") / "nlp" / self.model_id
        )
        return target if target.is_absolute() else (REPO_ROOT / target).resolve()


def resolve_repo_path(path: Path) -> Path:
    """Resolve a path relative to REPO_ROOT when not already absolute."""
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_training_config(path: Path) -> TrainingConfig:
    """Load and validate a YAML TrainingConfig file."""
    resolved = Path(path).resolve()
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Training config '{resolved}' must decode to a YAML mapping.")
    return TrainingConfig.model_validate(data)
