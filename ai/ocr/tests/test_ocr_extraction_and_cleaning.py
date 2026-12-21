"""Tests for OCR cleaning, UI-chrome removal, video deduplication, and CER/WER."""

import json

import pytest

from ai.ocr.config import OCRConfig
from ai.ocr.engines.base import RawTextBox
from ai.ocr.evaluation.metrics import character_error_rate, word_error_rate
from ai.ocr.extraction.assembler import FrameOCRDetections, assemble_ocr_result
from ai.ocr.extraction.cleaner import (
    count_alphabetic_tokens,
    is_ui_chrome_region,
    strip_inline_ui_chrome,
)
from ai.ocr.extraction.deduplicator import (
    deduplicate_across_frames,
    sort_regions_reading_order,
)
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import InputType, ModelRuntime, ModuleStatus
from shared.contracts.ocr import BoundingBox, OCRResult, OCRTextRegion


def test_ui_chrome_detection_and_inline_stripping_preserve_claims() -> None:
    """Social/device chrome is stripped without deleting claim numbers or dates."""
    status_bbox = BoundingBox(x_min=12.0, y_min=8.0, x_max=60.0, y_max=28.0)
    body_bbox = BoundingBox(x_min=16.0, y_min=140.0, x_max=280.0, y_max=190.0)

    assert (
        is_ui_chrome_region(
            "10:42 PM",
            bbox=status_bbox,
            image_width=320,
            image_height=640,
            input_type=InputType.SCREENSHOT,
        )
        is True
    )
    assert (
        is_ui_chrome_region(
            "98%",
            bbox=status_bbox,
            image_width=320,
            image_height=640,
            input_type=InputType.SCREENSHOT,
        )
        is True
    )
    assert (
        is_ui_chrome_region(
            "Inflation rose 98% since Nov 27",
            bbox=body_bbox,
            image_width=320,
            image_height=640,
            input_type=InputType.SCREENSHOT,
        )
        is False
    )
    assert (
        is_ui_chrome_region(
            "14.2K Likes",
            bbox=body_bbox,
            image_width=320,
            image_height=640,
            input_type=InputType.SCREENSHOT,
        )
        is True
    )

    cleaned, stripped = strip_inline_ui_chrome("10:42 PM BREAKING: Curfew declared in Geneva")
    assert cleaned == "BREAKING: Curfew declared in Geneva"
    assert stripped == 1
    assert count_alphabetic_tokens(cleaned) == 5


def test_reading_order_and_cross_frame_fuzzy_deduplication() -> None:
    """Regions sort left-to-right within visual lines; near-duplicate frames merge."""
    r2 = OCRTextRegion(
        text="Geneva",
        confidence=0.92,
        bbox=BoundingBox(x_min=120.0, y_min=20.0, x_max=200.0, y_max=45.0),
    )
    r1 = OCRTextRegion(
        text="Curfew in",
        confidence=0.91,
        bbox=BoundingBox(x_min=10.0, y_min=22.0, x_max=110.0, y_max=47.0),
    )
    r3 = OCRTextRegion(
        text="Starts tonight",
        confidence=0.90,
        bbox=BoundingBox(x_min=10.0, y_min=80.0, x_max=180.0, y_max=105.0),
    )
    ordered = sort_regions_reading_order([r3, r2, r1])
    assert [region.text for region in ordered] == [
        "Curfew in",
        "Geneva",
        "Starts tonight",
    ]

    lines, dedup_count = deduplicate_across_frames(
        [
            (0, "BREAKING: Curfew declared downtown", 0.84),
            (1, "BREAKING: Curfew declared downtwon", 0.78),
            (2, "BREAKING: Curfew declared downtown!", 0.94),
            (3, "New mayor press briefing", 0.90),
        ],
        similarity_threshold=0.85,
    )
    assert dedup_count == 2
    assert len(lines) == 2
    assert lines[0] == "BREAKING: Curfew declared downtown!"


def test_assemble_ocr_result_preserves_raw_text_and_validates_json_contract() -> None:
    """Assembly preserves raw text, confidence threshold filtering, and JSON serialization."""
    meta = ModelMetadata(
        model_id="easyocr-en",
        model_version="1.7.2",
        runtime=ModelRuntime.EASYOCR,
        is_baseline=True,
        latency_ms=42,
    )
    frame = FrameOCRDetections(
        frame_index=0,
        timestamp_seconds=0.0,
        width=400,
        height=400,
        scale_x=2.0,
        scale_y=2.0,
        boxes=[
            RawTextBox("10:42 PM", 0.96, 10.0, 10.0, 140.0, 40.0),
            RawTextBox("Curfew declared in Geneva.", 0.91, 20.0, 180.0, 500.0, 230.0),
            RawTextBox("Blur noise token", 0.45, 20.0, 300.0, 300.0, 340.0),
        ],
    )
    result = assemble_ocr_result(
        [frame],
        input_type=InputType.SCREENSHOT,
        config=OCRConfig(),
        model_meta=meta,
        frames_sampled=1,
        processing_ms=55,
    )
    assert result.status == ModuleStatus.SUCCESS
    assert result.confidence == pytest.approx(0.91)
    assert result.cleaned_text == "Curfew declared in Geneva."
    assert "Blur noise token" in result.raw_text
    assert result.ui_chrome_stripped_count == 1

    round_tripped = OCRResult.model_validate_json(json.dumps(result.model_dump(mode="json")))
    assert round_tripped.cleaned_text == result.cleaned_text


def test_cer_and_wer_evaluation_metrics() -> None:
    """CER and WER return 0.0 on exact matches and exact edit ratios on mismatches."""
    assert character_error_rate("Geneva curfew", "Geneva curfew") == 0.0
    assert word_error_rate("Geneva curfew", "Geneva curfew") == 0.0
    assert character_error_rate("abcd", "abce") == pytest.approx(0.25)
    assert word_error_rate("curfew in geneva", "curfew at geneva") == pytest.approx(0.3333)


def test_composite_social_footer_and_dot_clock_filtering() -> None:
    """Dot-separated AM/PM clocks and multi-token social bars filter cleanly."""
    footer_bbox = BoundingBox(x_min=10.0, y_min=300.0, x_max=300.0, y_max=335.0)
    top_bbox = BoundingBox(x_min=10.0, y_min=8.0, x_max=90.0, y_max=28.0)

    assert (
        is_ui_chrome_region(
            "10.42 PM",
            bbox=top_bbox,
            image_width=400,
            image_height=600,
            input_type=InputType.SCREENSHOT,
        )
        is True
    )
    assert (
        is_ui_chrome_region(
            "3.14",
            bbox=footer_bbox,
            image_width=400,
            image_height=600,
            input_type=InputType.SCREENSHOT,
        )
        is False
    )
    assert (
        is_ui_chrome_region(
            "Reply  Share  142 likes",
            bbox=footer_bbox,
            image_width=400,
            image_height=600,
            input_type=InputType.SCREENSHOT,
        )
        is True
    )
    assert (
        is_ui_chrome_region(
            "Retweets 480  Subscribe",
            bbox=footer_bbox,
            image_width=400,
            image_height=600,
            input_type=InputType.SCREENSHOT,
        )
        is True
    )
    cleaned, stripped = strip_inline_ui_chrome(
        "9.15 AM Market update from Karachi  Reply  Share  142 likes"
    )
    assert cleaned == "Market update from Karachi"
    assert stripped >= 1


def test_fuzzy_social_chrome_filters_garbled_footers_without_dropping_claims() -> None:
    """OCR-garbled social chrome tokens filter cleanly while substantive claims stay intact."""
    footer_bbox = BoundingBox(x_min=20.0, y_min=270.0, x_max=220.0, y_max=295.0)
    body_bbox = BoundingBox(x_min=20.0, y_min=110.0, x_max=500.0, y_max=150.0)

    for garbled in (
        "Retwveets 480 Subocribe",
        "Petiveets 480 Subocri be",
        "Peply Share 142 likes",
    ):
        assert (
            is_ui_chrome_region(
                garbled,
                bbox=footer_bbox,
                image_width=900,
                image_height=320,
                input_type=InputType.IMAGE,
            )
            is True
        )

    assert (
        is_ui_chrome_region(
            "Citizens subscribe to official emergency bulletins tonight",
            bbox=body_bbox,
            image_width=900,
            image_height=320,
            input_type=InputType.SCREENSHOT,
        )
        is False
    )


def test_count_alphabetic_tokens_supports_urdu_and_mixed_scripts() -> None:
    """Unicode alphabetic word counter matches NLP semantics for Urdu and mixed text."""
    assert count_alphabetic_tokens("لاہور میں آج شدید بارش ہے") == 6
    assert count_alphabetic_tokens("Breaking: لاہور میں بارش 2026") == 4
    assert count_alphabetic_tokens("12345 !@#") == 0


def test_rtl_reading_order_and_urdu_variant_normalization() -> None:
    """RTL lines sort right-to-left and Urdu frames fold Arabic yeh/kaf cleanly."""
    from ai.ocr.extraction.deduplicator import group_regions_into_lines

    r_right = OCRTextRegion(
        text="شہریوں",
        confidence=0.80,
        bbox=BoundingBox(x_min=710.0, y_min=200.0, x_max=900.0, y_max=280.0),
    )
    r_mid = OCRTextRegion(
        text="کو",
        confidence=0.70,
        bbox=BoundingBox(x_min=630.0, y_min=200.0, x_max=705.0, y_max=280.0),
    )
    r_left = OCRTextRegion(
        text="احتیاط",
        confidence=0.75,
        bbox=BoundingBox(x_min=480.0, y_min=200.0, x_max=625.0, y_max=280.0),
    )
    assert group_regions_into_lines([r_left, r_right, r_mid]) == ["شہریوں کو احتیاط"]

    meta = ModelMetadata(
        model_id="easyocr-ur-en",
        model_version="1.7.2",
        runtime=ModelRuntime.EASYOCR,
        is_baseline=True,
        latency_ms=42,
    )
    urdu_frame = FrameOCRDetections(
        frame_index=0,
        timestamp_seconds=0.0,
        width=960,
        height=300,
        scale_x=1.0,
        scale_y=1.0,
        boxes=[
            RawTextBox("يقین", 0.85, 200.0, 40.0, 320.0, 90.0),
            RawTextBox("ميں", 0.90, 400.0, 40.0, 520.0, 90.0),
            RawTextBox("کراچی", 0.95, 550.0, 40.0, 700.0, 90.0),
        ],
    )
    urdu_res = assemble_ocr_result(
        [urdu_frame],
        input_type=InputType.IMAGE,
        config=OCRConfig(),
        model_meta=meta,
        frames_sampled=1,
        processing_ms=10,
    )
    assert urdu_res.cleaned_text == "کراچی میں یقین"

    # Pure Arabic without Urdu-specific markers remains untouched.
    arabic_frame = FrameOCRDetections(
        frame_index=0,
        timestamp_seconds=0.0,
        width=600,
        height=200,
        scale_x=1.0,
        scale_y=1.0,
        boxes=[RawTextBox("في مكتبة", 0.90, 100.0, 40.0, 300.0, 90.0)],
    )
    arabic_res = assemble_ocr_result(
        [arabic_frame],
        input_type=InputType.IMAGE,
        config=OCRConfig(),
        model_meta=meta,
        frames_sampled=1,
        processing_ms=10,
    )
    assert arabic_res.cleaned_text == "في مكتبة"
