"""Tests for vision aggregation, AI PNG/C2PA metadata, HD multi-crop, and video frames."""

from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, PngImagePlugin

from ai.vision.config import VisionConfig
from ai.vision.inference.decision import aggregate_vision_result
from ai.vision.inference.service import VisionService
from ai.vision.models.model_card import VisionModelCard, VisionTask
from ai.vision.preprocessing.face_crop import FaceBox
from ai.vision.preprocessing.forensics import has_ai_generation_metadata, inspect_exif
from ai.vision.tests.conftest import make_synthetic_image
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import InputType, ModelRuntime, ModuleStatus, RiskTier
from shared.contracts.vision import DeepfakePrediction, ManipulationPrediction
from shared.interfaces.vision_service import SampledFrame


class _FixedClassifier:
    def __init__(self, card: VisionModelCard, probs: list[float]) -> None:
        self.card = card
        self._probs = probs
        self.calls: list[int] = []
        self.metadata = ModelMetadata(
            model_id=card.model_id,
            model_version=card.version,
            runtime=ModelRuntime.PYTORCH,
            calibrated=True,
            is_baseline=False,
        )

    def predict_proba(self, images: list[object]) -> list[list[float]]:
        self.calls.append(len(images))
        return [list(self._probs) for _ in images]


class _FixedDetector:
    def __init__(self, boxes: list[FaceBox]) -> None:
        self._boxes = boxes
        self.metadata = ModelMetadata(
            model_id="yunet-test",
            model_version="1.0",
            runtime=ModelRuntime.ONNX,
            calibrated=False,
            is_baseline=True,
        )

    def detect(self, rgb_array: object) -> list[FaceBox]:
        del rgb_array
        return list(self._boxes)


def _make_card(task: VisionTask) -> VisionModelCard:
    pos = "manipulated" if task == "manipulation" else "deepfake"
    return VisionModelCard(
        model_id=f"test-{task}",
        version="1.0.0",
        task=task,
        architecture="torchvision_efficientnet_b0",
        base_model="torchvision/efficientnet_b0",
        is_task_finetuned=True,
        labels=["authentic", pos],
        label_polarity={"authentic": "authentic", pos: pos},
        calibrated=True,
        is_baseline=False,
        training_datasets=["synthetic-test"],
        created_at=datetime.now(UTC),
    )


def test_png_ai_generator_parameters_and_c2pa_markers_are_detected(
    tmp_path: Path,
) -> None:
    """PNG tEXt generation metadata (Automatic1111/ComfyUI/C2PA) is detected even without EXIF."""
    img = Image.new("RGB", (96, 96), color=(120, 80, 200))
    info = PngImagePlugin.PngInfo()
    info.add_text(
        "parameters",
        "city skyline\nNegative prompt: blurry\nSteps: 28, Sampler: Euler a, CFG scale: 7",
    )
    ai_png = tmp_path / "sd_output.png"
    img.save(ai_png, format="PNG", pnginfo=info)

    exif = inspect_exif(ai_png)
    assert exif.status == ModuleStatus.SUCCESS
    assert exif.exif_present is True
    assert has_ai_generation_metadata(exif) is True
    assert any("AI-generation or C2PA" in note for note in exif.anomaly_notes)

    clean_png = make_synthetic_image(tmp_path / "plain.png", fmt="PNG")
    clean_exif = inspect_exif(clean_png)
    assert has_ai_generation_metadata(clean_exif) is False
    assert clean_exif.exif_present is False


def test_aggregate_vision_preserves_strong_deepfake_and_wide_ai_scene_scores() -> None:
    """Real backgrounds must not dilute strong deepfakes, nor face absence dilute AI scenes."""
    cfg = VisionConfig()
    manip_low = ManipulationPrediction(
        status=ModuleStatus.SUCCESS,
        manipulation_score=0.14,
        risk_tier=RiskTier.LOW,
        confidence=0.72,
        is_synthetic_suspected=False,
    )
    df_high = DeepfakePrediction(
        status=ModuleStatus.SUCCESS,
        faces_detected=1,
        frames_evaluated=1,
        deepfake_score=0.95,
        risk_tier=RiskTier.HIGH,
        confidence=0.90,
        aggregation_method="single_image",
    )
    res_df = aggregate_vision_result(
        sampled_frame_count=1,
        ela=None,
        exif=None,
        manipulation=manip_low,
        deepfake=df_high,
        config=cfg,
        model_meta=None,
        sub_models=[],
        warnings=[],
        processing_ms=10,
        unavailable_roles=[],
        max_face_area_ratio=0.12,
    )
    assert res_df.visual_risk_score is not None
    assert res_df.visual_risk_score >= 0.80

    # Wide AI-generated scene with a small face must not be pulled down by authentic face score
    manip_high = ManipulationPrediction(
        status=ModuleStatus.SUCCESS,
        manipulation_score=0.92,
        risk_tier=RiskTier.HIGH,
        confidence=0.84,
        is_synthetic_suspected=True,
    )
    df_low = DeepfakePrediction(
        status=ModuleStatus.SUCCESS,
        faces_detected=1,
        frames_evaluated=1,
        deepfake_score=0.10,
        risk_tier=RiskTier.LOW,
        confidence=0.80,
        aggregation_method="single_image",
    )
    res_scene = aggregate_vision_result(
        sampled_frame_count=1,
        ela=None,
        exif=None,
        manipulation=manip_high,
        deepfake=df_low,
        config=cfg,
        model_meta=None,
        sub_models=[],
        warnings=[],
        processing_ms=10,
        unavailable_roles=[],
        max_face_area_ratio=0.04,
    )
    assert res_scene.visual_risk_score is not None
    assert res_scene.visual_risk_score >= 0.78

    # Medium-shot authentic portrait resized (~5.8% face area) remains portrait-damped
    res_resized_portrait = aggregate_vision_result(
        sampled_frame_count=1,
        ela=None,
        exif=None,
        manipulation=manip_high,
        deepfake=df_low,
        config=cfg,
        model_meta=None,
        sub_models=[],
        warnings=[],
        processing_ms=10,
        unavailable_roles=[],
        max_face_area_ratio=0.058,
    )
    assert res_resized_portrait.visual_risk_score is not None
    assert res_resized_portrait.visual_risk_score < 0.40


def test_video_manipulation_without_faces_emits_unified_flagged_frame_thumbnails(
    tmp_path: Path,
) -> None:
    """AI-generated videos without faces still populate VisionResult.flagged_frames with URLs."""
    svc = VisionService(
        config=VisionConfig(),
        manipulation_classifier=_FixedClassifier(_make_card("manipulation"), [0.08, 0.92]),
        deepfake_classifier=_FixedClassifier(_make_card("deepfake"), [0.90, 0.10]),
        face_detector=_FixedDetector([]),
    )
    video_dummy = tmp_path / "ai clip (demo).mp4"
    video_dummy.write_bytes(b"ftypmp42")
    frame_img = make_synthetic_image(tmp_path / "frame.png", fmt="PNG", size=(512, 512))
    import numpy as np

    arr = np.asarray(Image.open(frame_img).convert("RGB"))
    frames = [
        SampledFrame(frame_index=0, timestamp_seconds=0.0, rgb_array=arr, width=512, height=512),
        SampledFrame(frame_index=3, timestamp_seconds=3.0, rgb_array=arr, width=512, height=512),
    ]
    out_dir = tmp_path / "frames_out"

    result = svc.analyze(
        video_dummy,
        input_type=InputType.VIDEO,
        shared_frames=frames,
        artifact_output_dir=out_dir,
        artifact_url_prefix="/media/frames/11111111-1111-4111-8111-111111111111",
    )
    assert result.status == ModuleStatus.SUCCESS
    assert result.deepfake is not None
    assert result.deepfake.faces_detected == 0
    assert result.deepfake.flagged_frames == []
    assert len(result.flagged_frames) == 2
    assert result.flagged_frames[0].deepfake_score >= 0.90
    assert result.flagged_frames[0].thumbnail_url is not None
    assert result.flagged_frames[0].thumbnail_url.startswith(
        "/media/frames/11111111-1111-4111-8111-111111111111/"
    )
    assert (out_dir / result.flagged_frames[0].thumbnail_url.rsplit("/", 1)[-1]).is_file()
