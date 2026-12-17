"""Self-describing VisionModelCard enforcing task-finetuned manipulation/deepfake semantics."""

from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from ai.vision.models.errors import VisionModelCardError
from shared.contracts.base import ContractBaseModel

VisionTask = Literal["manipulation", "deepfake"]
VisionArchitecture = Literal[
    "torchvision_efficientnet_b0",
    "torchvision_efficientnet_b2",
    "torchvision_convnext_tiny",
    "torchvision_vit_b_16",
    "hf_vit",
]
VisionPolarity = Literal["manipulated", "deepfake", "authentic"]


class VisionModelCard(ContractBaseModel):
    """Metadata stored as model_card.json inside each vision artifact directory."""

    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    task: VisionTask
    architecture: VisionArchitecture
    base_model: str = Field(min_length=1, max_length=256)

    is_task_finetuned: bool = True
    labels: list[str] = Field(min_length=2, max_length=10)
    label_polarity: dict[str, VisionPolarity]
    synthetic_labels: list[str] = Field(default_factory=list)

    input_size: int = Field(default=224, ge=32, le=1024)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    temperature: float = Field(default=1.0, gt=0.0)
    calibrated: bool = False
    is_baseline: bool = False

    training_datasets: list[str] = Field(min_length=1)
    license: str | None = None
    source_url: str | None = None
    source_revision: str | None = None
    created_at: AwareDatetime
    metrics_files: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_task_specificity(self) -> "VisionModelCard":
        if not self.is_task_finetuned:
            raise ValueError(
                "General un-finetuned classifiers cannot be used for manipulation/deepfake tasks "
                "(is_task_finetuned must be True)."
            )

        if len(set(self.labels)) != len(self.labels):
            raise ValueError("VisionModelCard.labels must contain unique label names.")

        cleaned_datasets = [ds.strip().lower() for ds in self.training_datasets if ds.strip()]
        if not cleaned_datasets or all("imagenet" in ds for ds in cleaned_datasets):
            raise ValueError(
                "training_datasets must specify task-appropriate forensics/deepfake datasets, "
                "not ImageNet alone."
            )

        label_set = set(self.labels)
        if set(self.label_polarity.keys()) != label_set:
            raise ValueError("label_polarity keys must exactly match VisionModelCard.labels.")

        expected_polarities = (
            {"manipulated", "authentic"}
            if self.task == "manipulation"
            else {"deepfake", "authentic"}
        )
        if set(self.label_polarity.values()) != expected_polarities:
            raise ValueError(
                f"Task '{self.task}' requires label_polarity values {sorted(expected_polarities)}."
            )

        for syn in self.synthetic_labels:
            if syn not in label_set:
                raise ValueError(f"synthetic_labels entry '{syn}' must appear in labels.")

        return self

    @classmethod
    def load(cls, model_dir: Path) -> "VisionModelCard":
        """Load and validate model_card.json from a vision artifact directory."""
        card_path = Path(model_dir) / "model_card.json"
        if not card_path.is_file():
            raise VisionModelCardError(f"Missing model_card.json in '{model_dir}'.")
        try:
            return cls.model_validate_json(card_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise VisionModelCardError(f"Invalid model_card.json in '{model_dir}': {exc}") from exc

    def save(self, model_dir: Path) -> Path:
        """Write model_card.json into the target directory and return its path."""
        target_dir = Path(model_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        card_path = target_dir / "model_card.json"
        card_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return card_path
