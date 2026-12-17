"""Unit and integration tests for VisionService orchestration and lazy imports."""

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai.base.registry import RegistryEntry, register_model, sha256_file
from ai.vision.config import REPO_ROOT, VisionConfig
from ai.vision.inference.service import VisionService
from ai.vision.models.loader import find_vision_weights_file
from ai.vision.models.model_card import VisionModelCard
from ai.vision.preprocessing.face_crop import FaceBox
from ai.vision.tests.conftest import (
    StubFaceDetector,
    StubVisionClassifier,
    make_exif_gps_bytes,
    make_synthetic_image,
    make_synthetic_mp4,
)
from shared.contracts.enums import (
    ErrorCode,
    InputType,
    ModelRuntime,
    ModuleStatus,
    RiskTier,
)
from shared.contracts.vision import VisionResult
from shared.interfaces.vision_service import SampledFrame


def _manip_card() -> VisionModelCard:
    return VisionModelCard(
        model_id="stub-manip",
        version="1.0.0",
        task="manipulation",
        architecture="torchvision_vit_b_16",
        base_model="vit_b_16",
        is_task_finetuned=True,
        labels=["authentic", "manipulated"],
        label_polarity={"authentic": "authentic", "manipulated": "manipulated"},
        training_datasets=["CASIA v2.0"],
        created_at=datetime.now(UTC),
    )


def _deepfake_card() -> VisionModelCard:
    return VisionModelCard(
        model_id="stub-deepfake",
        version="1.0.0",
        task="deepfake",
        architecture="torchvision_efficientnet_b0",
        base_model="efficientnet_b0",
        is_task_finetuned=True,
        labels=["authentic", "deepfake"],
        label_polarity={"authentic": "authentic", "deepfake": "deepfake"},
        training_datasets=["FaceForensics++ c23"],
        created_at=datetime.now(UTC),
    )


def test_empty_registry_reports_unavailable_model_while_running_ela_and_exif(
    tmp_path: Path,
) -> None:
    """Out of the box (empty registry), VisionService reports unavailable_model + ELA/EXIF."""
    img_path = make_synthetic_image(
        tmp_path / "gps_photo.jpg",
        fmt="JPEG",
        size=(96, 96),
        exif_bytes=make_exif_gps_bytes(),
    )
    cfg = VisionConfig(registry_path=tmp_path / "empty_registry.yaml")
    service = VisionService(cfg)

    res = service.analyze(img_path, input_type=InputType.IMAGE)
    assert isinstance(res, VisionResult)
    assert res.status == ModuleStatus.UNAVAILABLE_MODEL
    assert res.visual_risk_score is None
    assert res.confidence is None
    assert res.ela is not None and res.ela.status == ModuleStatus.SUCCESS
    assert res.exif is not None and res.exif.gps is not None
    assert res.manipulation is not None
    assert res.manipulation.status == ModuleStatus.UNAVAILABLE_MODEL
    assert res.deepfake is not None
    assert res.deepfake.status == ModuleStatus.UNAVAILABLE_MODEL


def test_zero_faces_does_not_penalize_manipulation_result(tmp_path: Path) -> None:
    """When manipulation model runs and 0 faces appear, deepfake is missing_results."""
    img_path = make_synthetic_image(tmp_path / "scene.jpg", fmt="JPEG", size=(64, 64))
    manip_stub = StubVisionClassifier(_manip_card(), fixed_probs=[0.10, 0.90])
    df_stub = StubVisionClassifier(_deepfake_card(), fixed_probs=[0.90, 0.10])
    no_face_detector = StubFaceDetector(boxes=[])

    service = VisionService(
        manipulation_classifier=manip_stub,
        deepfake_classifier=df_stub,
        face_detector=no_face_detector,
    )
    res = service.analyze(img_path, input_type=InputType.IMAGE)
    assert res.status == ModuleStatus.SUCCESS
    assert res.visual_risk_score == 0.9
    assert res.manipulation is not None and res.manipulation.risk_tier == RiskTier.HIGH
    assert res.deepfake is not None
    assert res.deepfake.status == ModuleStatus.MISSING_RESULTS
    assert res.deepfake.faces_detected == 0
    assert df_stub.call_batches == []


def test_video_inference_shared_frames_and_temporal_aggregation(tmp_path: Path) -> None:
    """Video inference pools frame manipulation + face deepfake scores and reuses shared_frames."""
    mp4_path = make_synthetic_mp4(tmp_path / "clip.mp4", num_frames=12, fps=4.0, size=(64, 64))
    manip_stub = StubVisionClassifier(
        _manip_card(),
        probs_per_call=[[0.85, 0.15], [0.20, 0.80], [0.10, 0.90]],
    )
    df_stub = StubVisionClassifier(
        _deepfake_card(),
        probs_per_call=[[0.80, 0.20], [0.05, 0.95], [0.10, 0.90]],
    )
    face_det = StubFaceDetector(boxes=[FaceBox(x=8, y=8, width=24, height=24, score=0.95)])

    service = VisionService(
        VisionConfig(top_k_frames=2, frame_flag_threshold=0.50),
        manipulation_classifier=manip_stub,
        deepfake_classifier=df_stub,
        face_detector=face_det,
    )
    res = service.analyze(
        mp4_path,
        input_type=InputType.VIDEO,
        declared_mime_type="video/mp4",
        artifact_output_dir=tmp_path / "thumbs",
    )
    assert res.status == ModuleStatus.SUCCESS
    assert res.sampled_frame_count >= 2
    assert res.deepfake is not None
    assert res.deepfake.aggregation_method == "top_k_mean"
    assert res.deepfake.faces_detected == res.sampled_frame_count
    assert len(res.deepfake.flagged_frames) >= 1

    # Passing pre-extracted shared_frames skips video file decoding entirely.
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    shared = [
        SampledFrame(frame_index=0, timestamp_seconds=0.0, rgb_array=arr, width=64, height=64),
        SampledFrame(frame_index=10, timestamp_seconds=1.0, rgb_array=arr, width=64, height=64),
    ]
    shared_res = service.analyze(
        tmp_path / "does_not_even_need_decode.mp4",
        input_type=InputType.VIDEO,
        shared_frames=shared,
    )
    assert shared_res.sampled_frame_count == 2
    assert shared_res.deepfake is not None
    assert shared_res.deepfake.frames_evaluated == 2


def test_tiny_registered_model_end_to_end_and_error_handling(
    tiny_vision_classifier_factory,
    tmp_path: Path,
) -> None:
    """Registered tiny local ViT runs end-to-end; signature mismatch maps to FAILURE."""
    model_dir = tiny_vision_classifier_factory(task="manipulation")
    weights = find_vision_weights_file(model_dir)
    assert weights is not None

    reg_path = tmp_path / "registry.yaml"
    register_model(
        reg_path,
        "vision_manipulation",
        RegistryEntry(
            model_id="test-tiny-vision-random",
            version="0.0.1",
            task="manipulation",
            runtime=ModelRuntime.PYTORCH,
            path=str(model_dir),
            weights_sha256=sha256_file(weights),
            is_baseline=True,
        ),
    )

    cfg = VisionConfig(registry_path=reg_path)
    service = VisionService(cfg)
    img_path = make_synthetic_image(tmp_path / "test.png", fmt="PNG", size=(48, 48))

    ok_res = service.analyze(img_path, input_type=InputType.MEME, declared_mime_type="image/png")
    assert ok_res.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}
    assert ok_res.model_meta is not None
    assert ok_res.model_meta.model_id == "test-tiny-vision-random"

    mismatch_res = service.analyze(
        img_path,
        input_type=InputType.IMAGE,
        declared_mime_type="image/jpeg",
    )
    assert mismatch_res.status == ModuleStatus.FAILURE
    assert mismatch_res.error is not None
    assert mismatch_res.error.code == ErrorCode.MEDIA_SIGNATURE_MISMATCH

    text_res = service.analyze(img_path, input_type=InputType.TEXT)
    assert text_res.status == ModuleStatus.MISSING_RESULTS
    assert text_res.sampled_frame_count == 0


def test_importing_vision_service_does_not_import_heavy_ml_packages() -> None:
    """Importing ai.vision.inference.service does not eagerly import torch or cv2."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import sys, ai.vision.inference.service; "
        "bad = [m for m in ('torch', 'torchvision', 'transformers', 'cv2') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, check=True)
