"""Unit tests for VisionModelCard guardrails, loaders, pooling, and flagged frames."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from ai.base.registry import sha256_file
from ai.vision.models.errors import VisionIntegrityError, VisionModelCardError
from ai.vision.models.loader import (
    build_torchvision_backbone,
    find_vision_weights_file,
    load_vision_classifier,
)
from ai.vision.models.model_card import VisionModelCard
from ai.vision.video.aggregator import build_flagged_frames, pool_frame_scores
from shared.interfaces.vision_service import SampledFrame


def test_model_card_rejects_unfinetuned_or_imagenet_models() -> None:
    """VisionModelCard rejects un-finetuned models, 1000-class ImageNet, and ImageNet-only data."""
    with pytest.raises(ValidationError):
        VisionModelCard(
            model_id="imagenet-resnet",
            version="1.0.0",
            task="deepfake",
            architecture="torchvision_efficientnet_b0",
            base_model="resnet50",
            is_task_finetuned=False,
            labels=["authentic", "deepfake"],
            label_polarity={"authentic": "authentic", "deepfake": "deepfake"},
            training_datasets=["FaceForensics++"],
            created_at=datetime.now(UTC),
        )

    with pytest.raises(ValidationError):
        VisionModelCard(
            model_id="imagenet-only",
            version="1.0.0",
            task="manipulation",
            architecture="torchvision_vit_b_16",
            base_model="vit_b_16",
            is_task_finetuned=True,
            labels=["authentic", "manipulated"],
            label_polarity={"authentic": "authentic", "manipulated": "manipulated"},
            training_datasets=["ImageNet-1K"],
            created_at=datetime.now(UTC),
        )


@pytest.mark.parametrize(
    "architecture",
    [
        "torchvision_efficientnet_b0",
        "torchvision_efficientnet_b2",
        "torchvision_convnext_tiny",
    ],
)
def test_torchvision_efficientnet_safetensors_save_load_and_sha_check(
    tmp_path: Path,
    architecture: str,
) -> None:
    """Torchvision EfficientNet/ConvNeXt saves/loads via safetensors and verifies SHA-256."""
    from safetensors.torch import save_file

    model_dir = tmp_path / architecture
    model_dir.mkdir()
    model = build_torchvision_backbone(
        architecture,  # type: ignore[arg-type]
        num_labels=2,
        pretrained_imagenet_stem=False,
    )
    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    weights_path = model_dir / "model.safetensors"
    save_file(state_dict, str(weights_path))

    card = VisionModelCard(
        model_id=f"{architecture}-test",
        version="0.1.0",
        task="manipulation",
        architecture=architecture,  # type: ignore[arg-type]
        base_model=f"torchvision/{architecture.removeprefix('torchvision_')}",
        is_task_finetuned=True,
        labels=["authentic", "manipulated"],
        label_polarity={"authentic": "authentic", "manipulated": "manipulated"},
        input_size=64,
        training_datasets=["synthetic-test-fixture"],
        created_at=datetime.now(UTC),
    )
    card.save(model_dir)

    digest = sha256_file(weights_path)
    clf = load_vision_classifier(model_dir, expected_sha256=digest)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    probs = clf.predict_proba([img])
    assert len(probs) == 1
    assert abs(sum(probs[0]) - 1.0) < 1e-4

    with pytest.raises(VisionIntegrityError):
        load_vision_classifier(model_dir, expected_sha256="0" * 64)


def test_hf_vit_temperature_and_label_mismatch_checks(
    tiny_vision_classifier_factory,
) -> None:
    """HF ViT loader checks num_labels against card and applies temperature scaling."""
    model_dir = tiny_vision_classifier_factory(task="deepfake")
    weights = find_vision_weights_file(model_dir)
    assert weights is not None

    clf = load_vision_classifier(model_dir, expected_sha256=sha256_file(weights))
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    p_base = clf.predict_proba([img])[0]

    card = VisionModelCard.load(model_dir)
    card.model_copy(update={"temperature": 5.0, "calibrated": True}).save(model_dir)
    hot_clf = load_vision_classifier(model_dir)
    p_hot = hot_clf.predict_proba([img])[0]
    assert abs(p_hot[0] - 0.5) <= abs(p_base[0] - 0.5) + 1e-6

    card.model_copy(
        update={
            "labels": ["authentic", "deepfake", "swap"],
            "label_polarity": {
                "authentic": "authentic",
                "deepfake": "deepfake",
                "swap": "deepfake",
            },
        }
    ).save(model_dir)
    with pytest.raises(VisionModelCardError):
        load_vision_classifier(model_dir)


def test_temporal_pooling_and_flagged_video_frame_thumbnails(tmp_path: Path) -> None:
    """pool_frame_scores supports single_image/max_pool/top_k_mean and builds thumbnails."""
    scores = [0.10, 0.80, 0.90, 0.40, 0.70]
    assert pool_frame_scores(scores, method="max_pool") == 0.9
    assert pool_frame_scores(scores, method="top_k_mean", top_k=3) == 0.8

    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    frames = [
        SampledFrame(frame_index=0, timestamp_seconds=0.0, rgb_array=arr, width=64, height=64),
        SampledFrame(frame_index=5, timestamp_seconds=1.25, rgb_array=arr, width=64, height=64),
    ]
    flagged = build_flagged_frames(
        [(frames[0], 0.20), (frames[1], 0.85)],
        flag_threshold=0.50,
        artifact_output_dir=tmp_path / "thumbs",
        artifact_stem="vid",
        artifact_url_prefix="/media/frames",
    )
    assert len(flagged) == 1
    assert flagged[0].frame_index == 5
    assert flagged[0].thumbnail_url == "/media/frames/vid_frame_5.png"
    assert (tmp_path / "thumbs" / "vid_frame_5.png").is_file()


def test_mediapipe_face_detector_checks_integrity_and_decodes_boxes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MediaPipeFaceDetector validates .onnx/.data SHA-256 and decodes letterboxed boxes."""
    import json

    import cv2

    from ai.vision.models.errors import VisionModelUnavailableError
    from ai.vision.models.face_detector import MediaPipeFaceDetector

    model_dir = tmp_path / "mediapipe_face_detector"
    model_dir.mkdir()
    onnx_path = model_dir / "face_detector.onnx"
    data_path = model_dir / "face_detector.data"
    onnx_path.write_bytes(b"fake-onnx-graph")
    data_path.write_bytes(b"fake-onnx-weights")

    onnx_sha = sha256_file(onnx_path)
    data_sha = sha256_file(data_path)
    meta_path = model_dir / "face_detector_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "external_data_file": "face_detector.data",
                "external_data_sha256": data_sha,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(VisionIntegrityError):
        MediaPipeFaceDetector(onnx_path, expected_sha256="f" * 64)

    data_path.write_bytes(b"tampered-weights")
    with pytest.raises(VisionIntegrityError):
        MediaPipeFaceDetector(onnx_path, expected_sha256=onnx_sha)

    data_path.write_bytes(b"fake-onnx-weights")
    data_path.unlink()
    with pytest.raises(VisionModelUnavailableError):
        MediaPipeFaceDetector(onnx_path, expected_sha256=onnx_sha)

    data_path.write_bytes(b"fake-onnx-weights")

    class _FakeNet:
        def setInput(self, blob: np.ndarray) -> None:
            assert blob.shape == (1, 3, 256, 256)

        def forward(self, names: list[str]) -> tuple[np.ndarray, ...]:
            coords1 = np.zeros((1, 512, 16), dtype=np.float32)
            coords2 = np.zeros((1, 384, 16), dtype=np.float32)
            scores1 = np.full((1, 512, 1), -10.0, dtype=np.float32)
            scores2 = np.full((1, 384, 1), -10.0, dtype=np.float32)
            scores1[0, 272, 0] = 3.0
            coords1[0, 272, 0] = 0.0
            coords1[0, 272, 1] = 0.0
            coords1[0, 272, 2] = 64.0
            coords1[0, 272, 3] = 64.0
            return coords1, coords2, scores1, scores2

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _p: _FakeNet())
    det = MediaPipeFaceDetector(onnx_path, expected_sha256=onnx_sha)
    assert det.metadata.model_id == "mediapipe-face-detector"
    img = np.zeros((256, 512, 3), dtype=np.uint8)
    boxes = det.detect(img)
    assert len(boxes) == 1
    assert boxes[0].score > 0.9
    assert 0 <= boxes[0].x < 512 and 0 <= boxes[0].y < 256
    assert boxes[0].width > 50 and boxes[0].height > 50
    assert det.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []
