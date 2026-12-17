"""Explicit CLI for registering an evaluated Vision model or detector in registry.yaml."""

import argparse
import os
from pathlib import Path

from ai.base.registry import RegistryEntry, register_model, sha256_file
from ai.vision.config import REPO_ROOT
from ai.vision.models.loader import find_vision_weights_file
from ai.vision.models.model_card import VisionModelCard
from shared.contracts.enums import ModelRuntime


def register_vision_artifact(
    *,
    role: str,
    model_dir: Path,
    registry_path: Path,
    allow_unevaluated: bool = False,
    commercial_use_approved: bool = False,
) -> RegistryEntry:
    """Validate a Vision model directory and write its SHA-256 entry to registry.yaml."""
    resolved_dir = Path(model_dir).resolve()
    resolved_registry = Path(registry_path).resolve()

    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Vision model directory '{resolved_dir}' does not exist.")

    try:
        rel_path = Path(os.path.relpath(resolved_dir, resolved_registry.parent)).as_posix()
    except ValueError:
        rel_path = resolved_dir.as_posix()

    mp_file = resolved_dir / "face_detector.onnx"
    if mp_file.is_file() and not (resolved_dir / "model_card.json").is_file():
        import json

        meta_file = resolved_dir / "face_detector_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        entry = RegistryEntry(
            model_id=str(meta.get("model_id") or "mediapipe-face-detector"),
            version=str(meta.get("version") or "1.0.0"),
            task="face_detection",
            runtime=ModelRuntime.ONNX,
            path=rel_path,
            weights_sha256=sha256_file(mp_file),
            is_baseline=True,
            calibrated=False,
            license=str(
                meta.get("license")
                or (
                    "Apache-2.0 (Google MediaPipe BlazeFace / zmurez/MediaPipePyTorch / "
                    "Qualcomm AI Hub ONNX)"
                )
            ),
            commercial_use_approved=commercial_use_approved,
        )
        register_model(resolved_registry, role, entry)
        return entry

    yunet_file = resolved_dir / "face_detection_yunet_2023mar.onnx"
    if yunet_file.is_file() and not (resolved_dir / "model_card.json").is_file():
        entry = RegistryEntry(
            model_id="yunet-face-detector",
            version="2023mar",
            task="face_detection",
            runtime=ModelRuntime.ONNX,
            path=rel_path,
            weights_sha256=sha256_file(yunet_file),
            is_baseline=True,
            calibrated=False,
            license="MIT (OpenCV Zoo YuNet)",
            commercial_use_approved=commercial_use_approved,
        )
        register_model(resolved_registry, role, entry)
        return entry

    eval_test_path = resolved_dir / "eval_test.json"
    if not allow_unevaluated and not eval_test_path.is_file():
        raise RuntimeError(
            f"Refusing to register '{resolved_dir}' without eval_test.json. "
            "Run evaluation first or pass --allow-unevaluated."
        )

    card = VisionModelCard.load(resolved_dir)
    weights_file = find_vision_weights_file(resolved_dir)
    weights_sha = sha256_file(weights_file) if weights_file is not None else None

    entry = RegistryEntry(
        model_id=card.model_id,
        version=card.version,
        task=card.task,
        runtime=ModelRuntime.PYTORCH,
        path=rel_path,
        weights_sha256=weights_sha,
        base_model=card.base_model,
        is_baseline=card.is_baseline,
        calibrated=card.calibrated,
        license=card.license,
        commercial_use_approved=commercial_use_approved,
    )
    register_model(resolved_registry, role, entry)
    return entry


def main() -> None:
    """CLI entrypoint for registering an evaluated Vision model or detector."""
    parser = argparse.ArgumentParser(description="Register a Vision artifact in registry.yaml.")
    parser.add_argument(
        "--role",
        required=True,
        help="Registry role (vision_manipulation, vision_deepfake, or vision_face_detector).",
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Artifact directory.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=REPO_ROOT / "model_artifacts" / "registry.yaml",
        help="Path to registry.yaml.",
    )
    parser.add_argument("--allow-unevaluated", action="store_true")
    parser.add_argument("--commercial-use-approved", action="store_true")
    args = parser.parse_args()

    entry = register_vision_artifact(
        role=args.role,
        model_dir=args.model_dir,
        registry_path=args.registry,
        allow_unevaluated=args.allow_unevaluated,
        commercial_use_approved=args.commercial_use_approved,
    )
    print(f"Registered role '{args.role}' -> {entry.model_id} ({entry.path})")


if __name__ == "__main__":
    main()
