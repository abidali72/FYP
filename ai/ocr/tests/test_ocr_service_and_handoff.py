"""End-to-end OCRService, DAG/lazy-import, and OCR->NLP handoff integration tests."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from app.services.ocr_nlp_handoff import OCRNLPHandoffService

from ai.base.registry import ModelRegistry
from ai.nlp.inference.service import NLPService
from ai.ocr.config import OCR_NON_VERIFICATION_NOTE, OCRConfig
from ai.ocr.engines.base import RawTextBox
from ai.ocr.inference.service import OCRService
from ai.ocr.tests.conftest import (
    FakeOCREngine,
    make_synthetic_image,
    make_synthetic_mp4,
)
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ErrorCode, InputType, ModelRuntime, ModuleStatus
from shared.contracts.ocr import OCRResult
from shared.interfaces.vision_service import SampledFrame

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_ocr_service_image_screenshot_and_meme_extraction(tmp_path: Path) -> None:
    """OCRService processes standard images, screenshots, and memes into OCRResult."""
    meme_path = make_synthetic_image(
        tmp_path / "meme.png",
        fmt="PNG",
        size=(360, 200),
        text_lines=["Geneva", "summit talks"],
    )
    engine = FakeOCREngine(
        [
            [
                RawTextBox("10:42 PM", 0.95, 10.0, 10.0, 120.0, 35.0),
                RawTextBox("URGENT CLAIM:", 0.92, 20.0, 100.0, 240.0, 140.0),
                RawTextBox("Troops massed near Geneva", 0.89, 20.0, 160.0, 340.0, 200.0),
            ]
        ]
    )
    service = OCRService(OCRConfig(), engine=engine)
    result = service.extract(meme_path, input_type=InputType.MEME, declared_mime_type="image/png")
    assert isinstance(result, OCRResult)
    assert result.status == ModuleStatus.SUCCESS
    assert result.cleaned_text == "URGENT CLAIM:\nTroops massed near Geneva"
    assert result.alphabetic_token_count == 6
    assert result.ui_chrome_stripped_count == 1
    assert result.frames_sampled == 1
    assert "does not verify factual accuracy" in OCR_NON_VERIFICATION_NOTE


def test_ocr_service_handles_blank_low_quality_unavailable_and_crash(
    tmp_path: Path,
) -> None:
    """No-text, blurry low-confidence, missing weights, and engine errors map cleanly."""
    blank_img = make_synthetic_image(tmp_path / "blank.jpg", fmt="JPEG")
    blank_svc = OCRService(OCRConfig(), engine=FakeOCREngine([[]]))
    blank_res = blank_svc.extract(blank_img, input_type=InputType.IMAGE)
    assert blank_res.status == ModuleStatus.MISSING_RESULTS
    assert blank_res.confidence is None
    assert blank_res.cleaned_text == ""
    assert blank_res.regions == []

    low_conf_engine = FakeOCREngine(
        [[RawTextBox("Smudged claim text", 0.38, 20.0, 40.0, 260.0, 80.0)]]
    )
    low_res = OCRService(OCRConfig(), engine=low_conf_engine).extract(blank_img)
    assert low_res.status == ModuleStatus.LOW_CONFIDENCE
    assert low_res.confidence == pytest.approx(0.38)
    assert low_res.cleaned_text == ""
    assert "Smudged claim text" in low_res.raw_text
    assert "low_ocr_confidence_below_threshold" in low_res.warnings

    borderline_engine = FakeOCREngine(
        [[RawTextBox("Borderline text", 0.58, 20.0, 40.0, 260.0, 80.0)]]
    )
    borderline_res = OCRService(OCRConfig(), engine=borderline_engine).extract(blank_img)
    assert borderline_res.status == ModuleStatus.INSUFFICIENT_INPUT
    assert borderline_res.confidence is None
    assert borderline_res.cleaned_text == ""

    empty_weights = tmp_path / "empty_weights"
    empty_weights.mkdir()
    offline_cfg = OCRConfig(model_storage_dir=empty_weights, download_enabled=False)
    offline_res = OCRService(offline_cfg).extract(blank_img)
    assert offline_res.status == ModuleStatus.UNAVAILABLE_MODEL
    assert offline_res.confidence is None
    assert offline_res.cleaned_text == ""

    class _CrashingEngine:
        languages = ("en",)
        metadata = ModelMetadata(
            model_id="crash-engine",
            model_version="1.0.0",
            runtime=ModelRuntime.EASYOCR,
            is_baseline=True,
        )

        def detect_and_recognize(self, rgb_image):
            del rgb_image
            raise RuntimeError("boom")

    crash_res = OCRService(OCRConfig(), engine=_CrashingEngine()).extract(blank_img)
    assert crash_res.status == ModuleStatus.FAILURE
    assert crash_res.error is not None
    assert crash_res.error.code == ErrorCode.INFERENCE_FAILURE
    assert crash_res.error.retryable is True


def test_ocr_service_video_frames_shared_frames_and_language_override(
    tmp_path: Path,
) -> None:
    """Video OCR extracts shared/streamed keyframes, deduplicates lines, and caches langs."""
    video_path = make_synthetic_mp4(tmp_path / "news.mp4", num_frames=12, fps=4.0)
    video_engine = FakeOCREngine(
        [
            [RawTextBox("BREAKING: Curfew in Geneva", 0.90, 20.0, 20.0, 300.0, 60.0)],
            [RawTextBox("BREAKING: Curfew in Geneva", 0.88, 20.0, 20.0, 300.0, 60.0)],
            [RawTextBox("BREAKING: Curfew in Geneva!", 0.95, 20.0, 20.0, 300.0, 60.0)],
        ]
    )
    video_svc = OCRService(OCRConfig(), engine=video_engine)
    mp4_res = video_svc.extract(
        video_path,
        input_type=InputType.VIDEO,
        declared_mime_type="video/mp4",
    )
    assert mp4_res.status == ModuleStatus.SUCCESS
    assert mp4_res.frames_sampled >= 3
    assert mp4_res.deduplicated_line_count >= 2
    assert mp4_res.cleaned_text == "BREAKING: Curfew in Geneva!"

    import numpy as np

    shared = [
        SampledFrame(
            frame_index=0,
            timestamp_seconds=0.0,
            rgb_array=np.full((120, 240, 3), 220, dtype=np.uint8),
            width=240,
            height=120,
        ),
        SampledFrame(
            frame_index=4,
            timestamp_seconds=1.0,
            rgb_array=np.full((120, 240, 3), 220, dtype=np.uint8),
            width=240,
            height=120,
        ),
    ]
    shared_res = OCRService(
        OCRConfig(),
        engine=FakeOCREngine(
            [
                [RawTextBox("City hall closed", 0.91, 20.0, 20.0, 200.0, 60.0)],
                [RawTextBox("City hall closed", 0.89, 20.0, 20.0, 200.0, 60.0)],
            ]
        ),
    ).extract(video_path, input_type=InputType.VIDEO, shared_frames=shared)
    assert shared_res.frames_sampled == 2
    assert shared_res.deduplicated_line_count == 1
    assert shared_res.cleaned_text == "City hall closed"

    factory_calls: list[tuple[str, ...]] = []

    def _lang_factory(langs: tuple[str, ...]) -> FakeOCREngine:
        factory_calls.append(langs)
        return FakeOCREngine(
            [[RawTextBox("Hello", 0.90, 10.0, 10.0, 80.0, 40.0)]],
            languages=langs,
        )

    cached_svc = OCRService(OCRConfig(), engine_factory=_lang_factory)
    img_path = make_synthetic_image(tmp_path / "lang.png", fmt="PNG")
    cached_svc.extract(img_path, languages=("en", "fr"))
    cached_svc.extract(img_path, languages=("EN", "FR"))
    assert factory_calls == [("en", "fr")]


def test_real_ocr_to_nlp_handoff_integration(tmp_path: Path) -> None:
    """Extracted cleaned OCR text flows through OCRNLPHandoffService into NLPService."""
    meme_path = make_synthetic_image(tmp_path / "claim.jpg", fmt="JPEG", size=(360, 180))
    long_claim = (
        "City officials in Geneva confirmed emergency water repairs across three "
        "districts starting tomorrow morning at six according to public utility notices."
    )
    ocr_svc = OCRService(
        OCRConfig(),
        engine=FakeOCREngine([[RawTextBox(long_claim, 0.92, 10.0, 40.0, 500.0, 120.0)]]),
    )
    empty_registry = ModelRegistry(schema_version="1.0", models={}, artifacts_root=tmp_path)
    nlp_svc = NLPService(registry=empty_registry)
    handoff = OCRNLPHandoffService(ocr_service=ocr_svc, nlp_service=nlp_svc)

    paired = handoff.extract_and_analyze(
        meme_path,
        input_type=InputType.MEME,
        declared_mime_type="image/jpeg",
    )
    assert paired.ocr_result.status == ModuleStatus.SUCCESS
    assert paired.forwarded_ocr_text == long_claim
    # NLP receives the >=15-token OCR text (not insufficient_input) and reports unavailable
    # model truthfully since registry has no trained credibility classifier weights.
    assert paired.nlp_result.alphabetic_token_count >= 15
    assert paired.nlp_result.status == ModuleStatus.UNAVAILABLE_MODEL


def test_ocr_module_dag_isolation_and_lazy_ml_imports() -> None:
    """ai/ocr imports no sibling AI/React/DB packages and delays heavy ML imports."""
    ocr_root = REPO_ROOT / "ai" / "ocr"
    forbidden = (
        "ai.nlp",
        "ai.vision",
        "ai.geolocation",
        "ai.fusion",
        "backend",
        "app",
        "sqlalchemy",
    )

    for py_file in ocr_root.rglob("*.py"):
        if "tests" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{py_file}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{py_file}: {node.module}"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import sys, ai.ocr.inference.service; "
        "bad = [m for m in ('torch', 'easyocr', 'cv2', 'transformers', 'spacy') "
        "if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports on module import: {bad}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, check=True)


def test_two_pass_merge_preserves_good_lines_applies_consensus_and_fixes_drop_holes() -> None:
    """Pass 1/2 merge keeps strong lines, corroborates matching weak text, and guards noise."""
    import numpy as np

    from ai.ocr.preprocessing.enhance import ImageQualityMetrics, PreprocessedFrame

    svc = OCRService(OCRConfig())
    dummy = np.full((200, 600, 3), 245, dtype=np.uint8)
    qual = ImageQualityMetrics(
        width=600,
        height=200,
        sharpness_laplacian_var=100.0,
        contrast_std=25.0,
        mean_luminance=240.0,
        is_blurry=False,
        is_low_contrast=False,
        is_dark_mode=False,
        scale_x=1.0,
        scale_y=1.0,
    )
    pf = PreprocessedFrame(
        rgb_array=dummy,
        original_width=600,
        original_height=200,
        scale_x=1.0,
        scale_y=1.0,
        quality=qual,
        warnings=[],
        processed_width=600,
        processed_height=200,
    )

    # Line 1 strong in P1 / weak in P2; Line 2 matching weak in both (noisy-OR >= 0.65);
    # Line 3 low weak in both (0.30 + 0.30 -> 0.51 < 0.65); Line 4 dissimilar noise stays weak.
    p1 = [
        RawTextBox("Heavy rainfall recorded in Lahore", 0.78, 20.0, 20.0, 420.0, 48.0),
        RawTextBox("Drainage crews deployed across streets", 0.52, 20.0, 70.0, 440.0, 98.0),
        RawTextBox("Too weak duplicated phrase here", 0.30, 20.0, 115.0, 380.0, 140.0),
        RawTextBox("Random foliage garbled token", 0.45, 20.0, 155.0, 360.0, 180.0),
    ]
    p2 = [
        RawTextBox("Heavy rainfall recorded in Lahore", 0.42, 20.0, 20.0, 420.0, 48.0),
        RawTextBox("Drainage crews deployed acros streets", 0.54, 20.0, 70.0, 440.0, 98.0),
        RawTextBox("Too weak duplicated phrase here", 0.30, 20.0, 115.0, 380.0, 140.0),
        RawTextBox("Completely unrelated text output", 0.45, 20.0, 155.0, 360.0, 180.0),
    ]
    merged = svc._merge_pass_detections(p1, pf, p2, pf, input_type=InputType.IMAGE)
    by_text = {b.text: b.confidence for b in merged}
    assert by_text["Heavy rainfall recorded in Lahore"] == pytest.approx(0.78)
    assert by_text["Drainage crews deployed acros streets"] >= 0.65
    assert by_text["Too weak duplicated phrase here"] < 0.65
    assert by_text["Random foliage garbled token"] < 0.65

    # Hole-prevention: full reliable Pass 2 line replaces Pass 1 word split that dropped 'False'.
    split_p1 = [
        RawTextBox("Warning:", 0.99, 20.0, 20.0, 110.0, 48.0),
        RawTextBox("False", 0.39, 115.0, 20.0, 180.0, 48.0),
        RawTextBox("rumors of bank freeze", 0.98, 185.0, 20.0, 440.0, 48.0),
    ]
    full_p2 = [
        RawTextBox("Warning: False rumors of bank freeze", 0.89, 20.0, 20.0, 440.0, 48.0),
    ]
    healed = svc._merge_pass_detections(split_p1, pf, full_p2, pf, input_type=InputType.IMAGE)
    assert len(healed) == 1
    assert healed[0].text == "Warning: False rumors of bank freeze"
    assert healed[0].confidence == pytest.approx(0.89)

    # Urdu fallback preference checks: prefers Urdu script success, ignores empty noise.
    assert svc._should_prefer_urdu_result(
        OCRResult(status=ModuleStatus.MISSING_RESULTS, cleaned_text="", frames_sampled=1),
        OCRResult(
            status=ModuleStatus.SUCCESS,
            cleaned_text="لاہور میں آج شدید بارش ہے",
            confidence=0.88,
            frames_sampled=1,
        ),
    )
    assert not svc._should_prefer_urdu_result(
        OCRResult(
            status=ModuleStatus.SUCCESS,
            cleaned_text="Valid English news text",
            confidence=0.90,
            frames_sampled=1,
        ),
        OCRResult(
            status=ModuleStatus.LOW_CONFIDENCE,
            cleaned_text="",
            raw_text="noise",
            confidence=0.25,
            frames_sampled=1,
        ),
    )

    # Zero detected CRAFT boxes skip Urdu fallback even on high-variance noise images.
    from types import SimpleNamespace

    from shared.interfaces.vision_service import SampledFrame

    noisy_frame = SampledFrame(
        frame_index=0,
        timestamp_seconds=0.0,
        rgb_array=np.random.default_rng(1).integers(0, 256, size=(60, 120, 3), dtype=np.uint8),
        width=120,
        height=60,
    )
    assert not svc._can_try_urdu_fallback(
        SimpleNamespace(storage_dir=REPO_ROOT / "model_artifacts" / "ocr" / "easyocr"),
        [noisy_frame],
        ("en",),
        None,
        has_primary_boxes=False,
    )

    # RTL multi-box Phase 1 consensus joins Pass 1 Urdu boxes right-to-left.
    urdu_p1 = [
        RawTextBox("شدید بارش", 0.45, 20.0, 20.0, 200.0, 60.0),
        RawTextBox("لاہور میں", 0.48, 220.0, 20.0, 420.0, 60.0),
    ]
    urdu_p2 = [RawTextBox("لاہور میں شدید بارش", 0.46, 20.0, 20.0, 420.0, 60.0)]
    urdu_merged = svc._merge_pass_detections(urdu_p1, pf, urdu_p2, pf, input_type=InputType.IMAGE)
    assert len(urdu_merged) == 1
    assert urdu_merged[0].text == "لاہور میں شدید بارش"
    assert urdu_merged[0].confidence >= 0.65
