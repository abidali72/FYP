"""Local-only vision classifier loader supporting torchvision and Hugging Face ViT."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from ai.base.fetch import resolve_verified_ntfs_model_dir, stage_local_ntfs_model_dir
from ai.base.registry import ModelRegistry, RegistryEntry, sha256_file
from ai.base.transformers_runtime import transformers_import_lock
from ai.vision.config import VisionConfig
from ai.vision.models.errors import (
    VisionIntegrityError,
    VisionModelCardError,
    VisionModelUnavailableError,
)
from ai.vision.models.model_card import VisionModelCard
from ai.vision.preprocessing.image import preprocess_rgb_batch
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ModelRuntime


class VisionClassifierProtocol(Protocol):
    """Protocol implemented by loaded vision classifiers and test stubs."""

    @property
    def card(self) -> VisionModelCard:
        """Return model card describing labels, architecture, and preprocessing."""

    @property
    def metadata(self) -> ModelMetadata:
        """Return ModelMetadata provenance for VisionResult."""

    def predict_proba(self, rgb_images: Sequence[np.ndarray]) -> list[list[float]]:
        """Return calibrated probabilities aligned with card.labels for RGB uint8 arrays."""


def find_vision_weights_file(model_dir: Path) -> Path | None:
    """Locate serialized model weights inside a vision artifact directory."""
    for filename in ("model.safetensors", "pytorch_model.bin", "model.pt"):
        candidate = model_dir / filename
        if candidate.is_file():
            return candidate
    return None


def _resolve_device(requested: str, torch_mod: Any) -> str:
    if requested in ("cuda", "auto") and torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


def build_torchvision_backbone(
    architecture: Literal[
        "torchvision_efficientnet_b0",
        "torchvision_efficientnet_b2",
        "torchvision_convnext_tiny",
        "torchvision_vit_b_16",
    ],
    *,
    num_labels: int,
    pretrained_imagenet_stem: bool = False,
) -> Any:
    """Construct EfficientNet-B0/B2, ConvNeXt-Tiny, or ViT-B/16 with a task head."""
    import torch.nn as nn
    import torchvision.models as tvm

    if architecture == "torchvision_efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained_imagenet_stem else None
        model = tvm.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_labels)
        return model

    if architecture == "torchvision_efficientnet_b2":
        weights = tvm.EfficientNet_B2_Weights.DEFAULT if pretrained_imagenet_stem else None
        model = tvm.efficientnet_b2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_labels)
        return model

    if architecture == "torchvision_convnext_tiny":
        weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained_imagenet_stem else None
        model = tvm.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_labels)
        return model

    if architecture == "torchvision_vit_b_16":
        weights = tvm.ViT_B_16_Weights.DEFAULT if pretrained_imagenet_stem else None
        model = tvm.vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_labels)
        return model

    raise VisionModelCardError(f"Unsupported torchvision architecture '{architecture}'.")


class TorchvisionVisionClassifier:
    """Stateless PyTorch/torchvision image classifier wrapper."""

    def __init__(
        self,
        *,
        card: VisionModelCard,
        model: Any,
        device: str,
        batch_size: int,
        weights_sha256: str | None = None,
    ) -> None:
        self._card = card
        self._model = model
        self._device = device
        self._batch_size = batch_size
        self._metadata = ModelMetadata(
            model_id=card.model_id,
            model_version=card.version,
            runtime=ModelRuntime.PYTORCH,
            weights_sha256=weights_sha256,
            calibrated=card.calibrated,
            is_baseline=card.is_baseline,
        )

    @property
    def card(self) -> VisionModelCard:
        return self._card

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    def predict_proba(self, rgb_images: Sequence[np.ndarray]) -> list[list[float]]:
        """Run batched inference under torch.inference_mode with temperature scaling."""
        if not rgb_images:
            return []
        import torch

        all_probs: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(rgb_images), self._batch_size):
                batch = rgb_images[start : start + self._batch_size]
                tensor = preprocess_rgb_batch(
                    batch,
                    input_size=self._card.input_size,
                    mean=self._card.mean,
                    std=self._card.std,
                ).to(self._device)
                logits = self._model(tensor) / self._card.temperature
                probs = torch.softmax(logits, dim=-1)
                all_probs.extend(probs.detach().cpu().tolist())
        return all_probs


class HFVisionClassifier:
    """Stateless Hugging Face ViT image classifier wrapper (local_files_only=True)."""

    def __init__(
        self,
        *,
        card: VisionModelCard,
        model: Any,
        processor: Any,
        device: str,
        batch_size: int,
        weights_sha256: str | None = None,
    ) -> None:
        self._card = card
        self._model = model
        self._processor = processor
        self._device = device
        self._batch_size = batch_size
        self._metadata = ModelMetadata(
            model_id=card.model_id,
            model_version=card.version,
            runtime=ModelRuntime.PYTORCH,
            weights_sha256=weights_sha256,
            calibrated=card.calibrated,
            is_baseline=card.is_baseline,
        )

    @property
    def card(self) -> VisionModelCard:
        return self._card

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    def predict_proba(self, rgb_images: Sequence[np.ndarray]) -> list[list[float]]:
        """Run batched ViT inference under torch.inference_mode with temperature scaling."""
        if not rgb_images:
            return []
        import torch
        from PIL import Image

        all_probs: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(rgb_images), self._batch_size):
                batch_pil = [
                    Image.fromarray(arr, mode="RGB")
                    for arr in rgb_images[start : start + self._batch_size]
                ]
                encoded = self._processor(images=batch_pil, return_tensors="pt")
                moved = {
                    k: v.to(self._device) if hasattr(v, "to") else v for k, v in encoded.items()
                }
                logits = self._model(**moved).logits / self._card.temperature
                probs = torch.softmax(logits, dim=-1)
                all_probs.extend(probs.detach().cpu().tolist())
        return all_probs


def load_vision_classifier(
    model_dir: Path,
    *,
    device: str = "cpu",
    batch_size: int = 8,
    expected_sha256: str | None = None,
    registry_entry: RegistryEntry | None = None,
) -> VisionClassifierProtocol:
    """Load a local task-finetuned vision classifier after verifying card and SHA-256."""
    resolved_dir = Path(model_dir).resolve()
    if not resolved_dir.is_dir():
        raise VisionModelUnavailableError(
            f"Vision model directory '{resolved_dir}' does not exist."
        )

    card = VisionModelCard.load(resolved_dir)
    weights_file = find_vision_weights_file(resolved_dir)
    target_sha = expected_sha256 or (
        registry_entry.weights_sha256 if registry_entry is not None else None
    )
    computed_sha: str | None = None
    if weights_file is not None:
        if target_sha is not None:
            load_dir, computed_sha = resolve_verified_ntfs_model_dir(
                resolved_dir, weights_file, target_sha
            )
            if computed_sha != target_sha:
                raise VisionIntegrityError(
                    f"SHA-256 verification failed for vision model directory '{resolved_dir}'."
                )
        else:
            computed_sha = sha256_file(weights_file)
            load_dir = stage_local_ntfs_model_dir(resolved_dir, computed_sha)
    else:
        if target_sha is not None:
            raise VisionIntegrityError(
                f"SHA-256 verification failed for vision model directory '{resolved_dir}'."
            )
        load_dir = stage_local_ntfs_model_dir(resolved_dir, None)

    import torch

    resolved_device = _resolve_device(device, torch)

    if card.architecture == "hf_vit":
        with transformers_import_lock:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

        try:
            processor = AutoImageProcessor.from_pretrained(str(load_dir), local_files_only=True)
            model = AutoModelForImageClassification.from_pretrained(
                str(load_dir),
                local_files_only=True,
            )
        except Exception as exc:
            raise VisionModelUnavailableError(
                f"Failed to load local HF vision artifacts from '{resolved_dir}': {exc}"
            ) from exc

        num_labels = getattr(model.config, "num_labels", None)
        if num_labels != len(card.labels):
            raise VisionModelCardError(
                f"Model config num_labels ({num_labels}) does not match "
                f"model_card.json labels ({len(card.labels)})."
            )
        model.to(resolved_device)
        model.eval()
        return HFVisionClassifier(
            card=card,
            model=model,
            processor=processor,
            device=resolved_device,
            batch_size=batch_size,
            weights_sha256=computed_sha,
        )

    if weights_file is None:
        raise VisionModelUnavailableError(
            f"Missing weights file (model.safetensors / model.pt) in '{resolved_dir}'."
        )

    model = build_torchvision_backbone(
        card.architecture,
        num_labels=len(card.labels),
        pretrained_imagenet_stem=False,
    )
    staged_weights = find_vision_weights_file(load_dir) or weights_file
    try:
        if staged_weights.suffix == ".safetensors":
            from safetensors.torch import load_file

            state_dict = load_file(str(staged_weights), device=resolved_device)
        else:
            state_dict = torch.load(
                str(staged_weights),
                map_location=resolved_device,
                weights_only=True,
            )
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise VisionModelCardError(
            f"Failed to load state_dict into {card.architecture} from '{staged_weights}': {exc}"
        ) from exc

    model.to(resolved_device)
    model.eval()
    return TorchvisionVisionClassifier(
        card=card,
        model=model,
        device=resolved_device,
        batch_size=batch_size,
        weights_sha256=computed_sha,
    )


def load_classifier_from_registry(
    registry: ModelRegistry,
    role: str,
    config: VisionConfig,
) -> VisionClassifierProtocol | None:
    """Load a vision classifier registered under `role`, or return None if unregistered."""
    entry = registry.get(role)
    if entry is None:
        return None
    model_dir = registry.resolve_path(entry)
    return load_vision_classifier(
        model_dir,
        device=config.device,
        batch_size=config.batch_size,
        expected_sha256=entry.weights_sha256,
        registry_entry=entry,
    )
