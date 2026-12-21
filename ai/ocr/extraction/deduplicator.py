"""Reading-order sorting and cross-frame fuzzy deduplication for OCR lines."""

import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from statistics import median

from ai.ocr.extraction.cleaner import normalize_ocr_text
from shared.contracts.ocr import OCRTextRegion

_RTL_CHAR_RE = re.compile(r"[\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_ALPHA_CHAR_RE = re.compile(r"[^\W\d_]")


def is_rtl_dominant_text(text: str) -> bool:
    """Return True when the majority of alphabetic characters belong to an RTL script."""
    alpha_chars = _ALPHA_CHAR_RE.findall(text)
    if not alpha_chars:
        return False
    return len(_RTL_CHAR_RE.findall(text)) > (len(alpha_chars) / 2.0)


def sort_regions_reading_order(regions: Sequence[OCRTextRegion]) -> list[OCRTextRegion]:
    """Group bounding boxes into visual lines (top-to-bottom), LTR or RTL per line."""
    if len(regions) <= 1:
        return list(regions)

    heights = [max(1.0, region.bbox.y_max - region.bbox.y_min) for region in regions]
    line_tolerance = max(6.0, 0.5 * median(heights))

    ordered_by_y = sorted(
        regions,
        key=lambda region: (
            0.5 * (region.bbox.y_min + region.bbox.y_max),
            region.bbox.x_min,
        ),
    )

    lines: list[tuple[float, list[OCRTextRegion]]] = []
    for region in ordered_by_y:
        center_y = 0.5 * (region.bbox.y_min + region.bbox.y_max)
        if not lines:
            lines.append((center_y, [region]))
            continue
        prev_y, prev_items = lines[-1]
        if abs(center_y - prev_y) <= line_tolerance:
            prev_items.append(region)
            avg_y = sum(0.5 * (item.bbox.y_min + item.bbox.y_max) for item in prev_items) / len(
                prev_items
            )
            lines[-1] = (avg_y, prev_items)
        else:
            lines.append((center_y, [region]))

    result: list[OCRTextRegion] = []
    for _, line_items in lines:
        line_text = " ".join(item.text for item in line_items)
        if is_rtl_dominant_text(line_text):
            result.extend(sorted(line_items, key=lambda item: -item.bbox.x_max))
        else:
            result.extend(sorted(line_items, key=lambda item: item.bbox.x_min))
    return result


def group_regions_into_lines(regions: Sequence[OCRTextRegion]) -> list[str]:
    """Combine reading-order regions from a single frame into joined line strings."""
    ordered = sort_regions_reading_order(regions)
    if not ordered:
        return []

    heights = [max(1.0, region.bbox.y_max - region.bbox.y_min) for region in ordered]
    line_tolerance = max(6.0, 0.5 * median(heights))

    grouped: list[tuple[float, list[str]]] = []
    for region in ordered:
        center_y = 0.5 * (region.bbox.y_min + region.bbox.y_max)
        if not grouped:
            grouped.append((center_y, [region.text]))
            continue
        prev_y, tokens = grouped[-1]
        if abs(center_y - prev_y) <= line_tolerance:
            tokens.append(region.text)
        else:
            grouped.append((center_y, [region.text]))

    return [" ".join(tokens).strip() for _, tokens in grouped if tokens]


def _canon_for_similarity(text: str) -> str:
    return " ".join(normalize_ocr_text(text).lower().split())


def deduplicate_across_frames(
    frame_lines: Sequence[tuple[int, str, float]],
    *,
    similarity_threshold: float = 0.85,
) -> tuple[list[str], int]:
    """Merge near-identical consecutive/repeated OCR lines across video keyframes."""
    kept_texts: list[str] = []
    kept_confs: list[float] = []
    kept_norms: list[str] = []
    dedup_count = 0

    for _, raw_line, confidence in frame_lines:
        cleaned = normalize_ocr_text(raw_line)
        norm = _canon_for_similarity(cleaned)
        if not norm:
            continue

        matched_index: int | None = None
        for idx, existing_norm in enumerate(kept_norms):
            if norm == existing_norm:
                matched_index = idx
                break
            ratio = SequenceMatcher(None, existing_norm, norm).ratio()
            if ratio >= similarity_threshold:
                matched_index = idx
                break

        if matched_index is None:
            kept_texts.append(cleaned)
            kept_confs.append(confidence)
            kept_norms.append(norm)
        else:
            dedup_count += 1
            if confidence > kept_confs[matched_index] + 0.02 or (
                abs(confidence - kept_confs[matched_index]) <= 0.02
                and len(cleaned) > len(kept_texts[matched_index])
            ):
                kept_texts[matched_index] = cleaned
                kept_confs[matched_index] = confidence
                kept_norms[matched_index] = norm

    return kept_texts, dedup_count
