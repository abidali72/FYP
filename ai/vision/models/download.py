"""Explicit opt-in CLI for downloading verified baseline vision artifacts."""

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from ai.vision.config import REPO_ROOT
from ai.vision.models.model_card import VisionModelCard


def download_mediapipe_face_detector(output_dir: Path) -> Path:
    """Download Apache-2.0 MediaPipe BlazeFace ONNX detector (Heliosoph/mediapipe-face-onnx)."""
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = "Heliosoph/mediapipe-face-onnx"
    revision = HfApi().model_info(repo_id).sha
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    onnx_dl = Path(
        hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename="float/face_detector.onnx",
            local_dir=str(target_dir),
        )
    )
    data_dl = Path(
        hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename="float/face_detector.data",
            local_dir=str(target_dir),
        )
    )
    license_dl = Path(
        hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename="LICENSE.md",
            local_dir=str(target_dir),
        )
    )

    final_onnx = target_dir / "face_detector.onnx"
    final_data = target_dir / "face_detector.data"
    if onnx_dl.resolve() != final_onnx.resolve():
        shutil.copy2(onnx_dl, final_onnx)
    if data_dl.resolve() != final_data.resolve():
        shutil.copy2(data_dl, final_data)
    shutil.rmtree(target_dir / "float", ignore_errors=True)
    shutil.rmtree(target_dir / ".cache", ignore_errors=True)

    data_sha = hashlib.sha256(final_data.read_bytes()).hexdigest()
    meta = {
        "model_id": "mediapipe-face-detector",
        "version": "1.0.0",
        "architecture": "mediapipe_blazeface_onnx",
        "license": (
            "Apache-2.0 (Google MediaPipe BlazeFace / zmurez/MediaPipePyTorch / "
            "Qualcomm AI Hub ONNX)"
        ),
        "training_datasets": [
            "Google MediaPipe proprietary face detection dataset (non-WIDER-FACE)"
        ],
        "external_data_file": "face_detector.data",
        "external_data_sha256": data_sha,
        "source_url": f"https://huggingface.co/{repo_id}",
        "source_revision": revision,
        "license_file": license_dl.name,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (target_dir / "face_detector_meta.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    return final_onnx


def download_yunet_face_detector(output_dir: Path) -> Path:
    """Download OpenCV Zoo YuNet face detector ONNX weights (MIT license)."""
    from huggingface_hub import hf_hub_download

    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id="opencv/face_detection_yunet",
        filename="face_detection_yunet_2023mar.onnx",
        local_dir=str(target_dir),
    )
    return Path(downloaded)


def _download_hf_classifier(repo_id: str, output_dir: Path) -> tuple[Path, str]:
    """Download minimal Hugging Face image classifier files without cache artifacts."""
    import shutil

    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info(repo_id).sha
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target_dir),
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )
    shutil.rmtree(target_dir / ".cache", ignore_errors=True)
    return target_dir, revision


def download_vit_deepfake_baseline(output_dir: Path) -> Path:
    """Download dima806/deepfake_vs_real_image_detection (Apache-2.0) + write model card."""
    repo_id = "dima806/deepfake_vs_real_image_detection"
    target_dir, revision = _download_hf_classifier(repo_id, output_dir)
    card = VisionModelCard(
        model_id="vit-deepfake-vs-real-baseline",
        version="1.0.0",
        task="deepfake",
        architecture="hf_vit",
        base_model=repo_id,
        is_task_finetuned=True,
        labels=["Real", "Fake"],
        label_polarity={"Real": "authentic", "Fake": "deepfake"},
        input_size=224,
        temperature=1.0,
        calibrated=False,
        is_baseline=True,
        training_datasets=[
            "Deepfake vs Real Faces Kaggle/community subset (concept-drift caveat per author)"
        ],
        license="Apache-2.0 (per Hugging Face model card)",
        source_url=f"https://huggingface.co/{repo_id}",
        source_revision=revision,
        created_at=datetime.now(UTC),
    )
    return card.save(target_dir)


def download_dinov2_manipulation_baseline(output_dir: Path) -> Path:
    """Download Tamarillo/ai-image-forensics-guard-tiny (Apache-2.0) + write model card."""
    repo_id = "Tamarillo/ai-image-forensics-guard-tiny"
    target_dir, revision = _download_hf_classifier(repo_id, output_dir)
    card = VisionModelCard(
        model_id="dinov2-forensics-guard-tiny",
        version="1.0.0",
        task="manipulation",
        architecture="hf_vit",
        base_model=repo_id,
        is_task_finetuned=True,
        labels=["artificial", "human"],
        label_polarity={"artificial": "manipulated", "human": "authentic"},
        synthetic_labels=["artificial"],
        input_size=224,
        temperature=1.3757,
        calibrated=True,
        is_baseline=True,
        training_datasets=[
            "COCO-2017",
            "OpenImages",
            "OwensLab/CommunityForensics (Apache-2.0 baseline)",
        ],
        license="Apache-2.0 (per Hugging Face model card)",
        source_url=f"https://huggingface.co/{repo_id}",
        source_revision=revision,
        created_at=datetime.now(UTC),
    )
    return card.save(target_dir)


def main() -> None:
    """CLI entrypoint for downloading verified baseline vision models."""
    parser = argparse.ArgumentParser(description="Download baseline vision artifacts.")
    parser.add_argument(
        "--preset",
        choices=[
            "mediapipe-face-detector",
            "yunet-face-detector",
            "vit-deepfake-baseline",
            "dinov2-manipulation-baseline",
        ],
        required=True,
        help="Baseline artifact preset to download locally.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional target output directory.",
    )
    args = parser.parse_args()

    if args.preset == "mediapipe-face-detector":
        out = args.output_dir or (
            REPO_ROOT / "model_artifacts" / "vision" / "mediapipe_face_detector"
        )
        path = download_mediapipe_face_detector(out)
        print(f"Downloaded MediaPipe BlazeFace detector to {path}")
    elif args.preset == "yunet-face-detector":
        out = args.output_dir or (REPO_ROOT / "model_artifacts" / "vision" / "yunet_face_detector")
        path = download_yunet_face_detector(out)
        print(f"Downloaded YuNet face detector to {path}")
    elif args.preset == "dinov2-manipulation-baseline":
        out = args.output_dir or (
            REPO_ROOT / "model_artifacts" / "vision" / "dinov2_manipulation_baseline"
        )
        card_path = download_dinov2_manipulation_baseline(out)
        print(f"Downloaded DINOv2 manipulation baseline and wrote model card to {card_path}")
    else:
        out = args.output_dir or (
            REPO_ROOT / "model_artifacts" / "vision" / "vit_deepfake_baseline"
        )
        card_path = download_vit_deepfake_baseline(out)
        print(f"Downloaded ViT deepfake baseline and wrote model card to {card_path}")


if __name__ == "__main__":
    main()
