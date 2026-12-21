"""Assemble raw OCR frame detections into contract-valid OCRResult objects."""

from collections.abc import Sequence
from dataclasses import dataclass

from ai.ocr.config import OCRConfig
from ai.ocr.engines.base import RawTextBox
from ai.ocr.extraction.cleaner import (
    contains_urdu_specific_chars,
    count_alphabetic_tokens,
    is_ui_chrome_region,
    normalize_ocr_text,
    normalize_urdu_script_variants,
    strip_inline_ui_chrome,
)
from ai.ocr.extraction.deduplicator import (
    deduplicate_across_frames,
    group_regions_into_lines,
    sort_regions_reading_order,
)
from ai.ocr.preprocessing.enhance import map_box_to_original_coords
from shared.contracts.base import LOW_CONFIDENCE_THRESHOLD
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import InputType, ModuleStatus
from shared.contracts.ocr import OCRResult, OCRTextRegion


@dataclass(frozen=True, slots=True)
class FrameOCRDetections:
    """Raw detections and coordinate transform scales for one analyzed frame."""

    frame_index: int
    timestamp_seconds: float
    width: int
    height: int
    scale_x: float
    scale_y: float
    boxes: list[RawTextBox]
    offset_x: float = 0.0
    offset_y: float = 0.0
    deskew_angle_deg: float = 0.0
    processed_width: int = 0
    processed_height: int = 0


def _weighted_confidence(regions: Sequence[OCRTextRegion]) -> float:
    total_chars = sum(max(1, len(region.text)) for region in regions)
    if total_chars == 0:
        return 0.0
    weighted_sum = sum(region.confidence * max(1, len(region.text)) for region in regions)
    return round(max(0.0, min(1.0, weighted_sum / float(total_chars))), 4)


def assemble_ocr_result(
    frame_detections: Sequence[FrameOCRDetections],
    *,
    input_type: InputType,
    config: OCRConfig,
    model_meta: ModelMetadata | None,
    frames_sampled: int,
    processing_ms: int,
    warnings: Sequence[str] = (),
) -> OCRResult:
    """Clean, deduplicate, confidence-filter, and validate an OCRResult payload."""
    all_warnings = list(dict.fromkeys(warnings))
    all_regions: list[OCRTextRegion] = []
    frame_lines_for_clean: list[tuple[int, str, float]] = []
    single_frame_clean_lines: list[str] = []
    ui_chrome_stripped = 0
    truncated_warning_added = False

    for frame in frame_detections:
        frame_regions: list[OCRTextRegion] = []
        frame_is_urdu = any(contains_urdu_specific_chars(box.text) for box in frame.boxes)
        for box in frame.boxes:
            if box.confidence < config.raw_confidence_floor:
                continue
            normalized = normalize_ocr_text(box.text)
            if frame_is_urdu:
                normalized = normalize_urdu_script_variants(normalized)
            if not normalized:
                continue
            if len(normalized) > 2000:
                normalized = normalized[:2000]
                if not truncated_warning_added:
                    all_warnings.append("ocr_region_text_truncated_to_2000_chars")
                    truncated_warning_added = True

            bbox = map_box_to_original_coords(
                box.x_min,
                box.y_min,
                box.x_max,
                box.y_max,
                scale_x=frame.scale_x,
                scale_y=frame.scale_y,
                original_width=frame.width,
                original_height=frame.height,
                offset_x=frame.offset_x,
                offset_y=frame.offset_y,
                deskew_angle_deg=frame.deskew_angle_deg,
                processed_width=frame.processed_width or None,
                processed_height=frame.processed_height or None,
            )
            if bbox is None:
                continue

            is_chrome = (
                is_ui_chrome_region(
                    normalized,
                    bbox=bbox,
                    image_width=frame.width,
                    image_height=frame.height,
                    input_type=input_type,
                )
                if config.strip_ui_chrome
                else False
            )
            if is_chrome:
                ui_chrome_stripped += 1

            frame_regions.append(
                OCRTextRegion(
                    text=normalized,
                    confidence=round(box.confidence, 4),
                    bbox=bbox,
                    frame_index=frame.frame_index,
                    timestamp_seconds=frame.timestamp_seconds,
                    filtered_as_ui_chrome=is_chrome,
                )
            )

        ordered_frame = sort_regions_reading_order(frame_regions)
        all_regions.extend(ordered_frame)

        reliable_frame_regions = [
            region
            for region in ordered_frame
            if not region.filtered_as_ui_chrome and region.confidence >= config.min_confidence
        ]
        if not reliable_frame_regions:
            continue

        line_mean_conf = _weighted_confidence(reliable_frame_regions)
        visual_lines = group_regions_into_lines(reliable_frame_regions)
        for line in visual_lines:
            if config.strip_ui_chrome:
                cleaned_line, inline_stripped = strip_inline_ui_chrome(line)
                ui_chrome_stripped += inline_stripped
            else:
                cleaned_line = line
            if not cleaned_line:
                continue
            single_frame_clean_lines.append(cleaned_line)
            frame_lines_for_clean.append((frame.frame_index, cleaned_line, line_mean_conf))

    raw_text = (
        "\n".join(group_regions_into_lines(all_regions))
        if frames_sampled == 1
        else ("\n".join(region.text for region in all_regions))
    )

    if frames_sampled > 1:
        deduped_lines, deduplicated_count = deduplicate_across_frames(
            frame_lines_for_clean,
            similarity_threshold=config.dedup_similarity_threshold,
        )
        cleaned_text = "\n".join(deduped_lines)
    else:
        deduplicated_count = 0
        cleaned_text = "\n".join(single_frame_clean_lines)

    alpha_count = count_alphabetic_tokens(cleaned_text)
    reliable_regions = [
        region
        for region in all_regions
        if not region.filtered_as_ui_chrome and region.confidence >= config.min_confidence
    ]
    non_chrome_regions = [region for region in all_regions if not region.filtered_as_ui_chrome]

    bounded_frames = max(0, min(30, frames_sampled))

    if not all_regions:
        return OCRResult(
            status=ModuleStatus.MISSING_RESULTS,
            status_reason="No readable text regions detected in media.",
            confidence=None,
            model_meta=model_meta,
            warnings=all_warnings,
            processing_ms=processing_ms,
            raw_text="",
            cleaned_text="",
            alphabetic_token_count=0,
            regions=[],
            frames_sampled=bounded_frames,
            deduplicated_line_count=0,
            ui_chrome_stripped_count=0,
        )

    if reliable_regions and cleaned_text.strip():
        agg_conf = _weighted_confidence(reliable_regions)
        if agg_conf >= LOW_CONFIDENCE_THRESHOLD:
            status = ModuleStatus.SUCCESS
            status_reason = None
        else:
            status = ModuleStatus.LOW_CONFIDENCE
            status_reason = (
                f"Extracted OCR text confidence ({agg_conf:.2f}) fell below "
                f"{LOW_CONFIDENCE_THRESHOLD:.2f}."
            )
        return OCRResult(
            status=status,
            status_reason=status_reason,
            confidence=agg_conf,
            model_meta=model_meta,
            warnings=all_warnings,
            processing_ms=processing_ms,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            alphabetic_token_count=alpha_count,
            regions=all_regions,
            frames_sampled=bounded_frames,
            deduplicated_line_count=deduplicated_count,
            ui_chrome_stripped_count=ui_chrome_stripped,
        )

    if not non_chrome_regions:
        return OCRResult(
            status=ModuleStatus.INSUFFICIENT_INPUT,
            status_reason=(
                "Only device or social-UI chrome elements were detected; "
                "no substantive text remained."
            ),
            confidence=None,
            model_meta=model_meta,
            warnings=all_warnings,
            processing_ms=processing_ms,
            raw_text=raw_text,
            cleaned_text="",
            alphabetic_token_count=0,
            regions=all_regions,
            frames_sampled=bounded_frames,
            deduplicated_line_count=0,
            ui_chrome_stripped_count=ui_chrome_stripped,
        )

    low_conf = _weighted_confidence(non_chrome_regions)
    if "low_ocr_confidence_below_threshold" not in all_warnings:
        all_warnings.append("low_ocr_confidence_below_threshold")

    if low_conf < LOW_CONFIDENCE_THRESHOLD:
        return OCRResult(
            status=ModuleStatus.LOW_CONFIDENCE,
            status_reason=(
                f"Detected text confidence ({low_conf:.2f}) fell below reliable OCR "
                f"threshold ({config.min_confidence:.2f}); omitted from cleaned NLP text."
            ),
            confidence=low_conf,
            model_meta=model_meta,
            warnings=all_warnings,
            processing_ms=processing_ms,
            raw_text=raw_text,
            cleaned_text="",
            alphabetic_token_count=0,
            regions=all_regions,
            frames_sampled=bounded_frames,
            deduplicated_line_count=0,
            ui_chrome_stripped_count=ui_chrome_stripped,
        )

    return OCRResult(
        status=ModuleStatus.INSUFFICIENT_INPUT,
        status_reason=(
            f"Detected text confidence ({low_conf:.2f}) fell below minimum extraction "
            f"threshold ({config.min_confidence:.2f}); omitted from cleaned NLP text."
        ),
        confidence=None,
        model_meta=model_meta,
        warnings=all_warnings,
        processing_ms=processing_ms,
        raw_text=raw_text,
        cleaned_text="",
        alphabetic_token_count=0,
        regions=all_regions,
        frames_sampled=bounded_frames,
        deduplicated_line_count=0,
        ui_chrome_stripped_count=ui_chrome_stripped,
    )
