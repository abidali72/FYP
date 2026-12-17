"""Modality-aware OCR image enhancement, quality assessment, and coordinate mapping."""

import math
from dataclasses import dataclass

import numpy as np

from ai.ocr.config import OCRConfig
from shared.contracts.enums import InputType
from shared.contracts.ocr import BoundingBox


@dataclass(frozen=True, slots=True)
class ImageQualityMetrics:
    """Image resolution, sharpness, contrast, luminance, and scaling telemetry."""

    width: int
    height: int
    sharpness_laplacian_var: float
    contrast_std: float
    mean_luminance: float
    is_blurry: bool
    is_low_contrast: bool
    is_dark_mode: bool
    scale_x: float
    scale_y: float


@dataclass(frozen=True, slots=True)
class PreprocessedFrame:
    """Enhanced RGB image ready for EasyOCR alongside coordinate back-projection transforms."""

    rgb_array: np.ndarray
    original_width: int
    original_height: int
    scale_x: float
    scale_y: float
    quality: ImageQualityMetrics
    warnings: list[str]
    offset_x: float = 0.0
    offset_y: float = 0.0
    deskew_angle_deg: float = 0.0
    processed_width: int = 0
    processed_height: int = 0


def _apply_lab_clahe(rgb_array: np.ndarray, *, clip_limit: float = 2.0) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _apply_unsharp_mask(
    rgb_array: np.ndarray,
    *,
    amount: float = 1.45,
    sigma_x: float = 1.4,
) -> np.ndarray:
    import cv2

    blurred = cv2.GaussianBlur(rgb_array, (0, 0), sigmaX=sigma_x)
    return cv2.addWeighted(rgb_array, amount, blurred, -(amount - 1.0), 0)


def _estimate_glyph_height_and_roi(
    rgb_array: np.ndarray,
    gray: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    """Estimate foreground contrast delta, median glyph height, and optional tight ROI."""
    import cv2

    orig_h, orig_w = int(rgb_array.shape[0]), int(rgb_array.shape[1])
    med = float(np.median(gray))
    diff = np.abs(gray.astype(np.float32) - med)
    fg_delta = float(np.percentile(diff, 99.85))

    thresh = max(8.0, min(18.0, fg_delta * 0.25))
    fg_mask = (diff >= thresh).astype(np.uint8)
    ys, xs = np.where(fg_mask > 0)

    glyph_h = 32.0
    roi = rgb_array
    offset_x = 0.0
    offset_y = 0.0
    if len(xs) >= 16:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
        heights = [
            int(stats[i, cv2.CC_STAT_HEIGHT])
            for i in range(1, num_labels)
            if 4 <= stats[i, cv2.CC_STAT_HEIGHT] <= int(orig_h * 0.5)
            and stats[i, cv2.CC_STAT_AREA] >= 6
        ]
        if heights:
            glyph_h = float(np.median(heights))

        x0 = max(0, int(xs.min()) - 28)
        y0 = max(0, int(ys.min()) - 28)
        x1 = min(orig_w, int(xs.max()) + 29)
        y1 = min(orig_h, int(ys.max()) + 29)
        roi_area = (x1 - x0) * (y1 - y0)
        if (
            orig_w >= 480
            and (x1 - x0) >= 32
            and (y1 - y0) >= 16
            and roi_area < int(0.75 * orig_w * orig_h)
        ):
            roi = np.ascontiguousarray(rgb_array[y0:y1, x0:x1])
            offset_x = float(x0)
            offset_y = float(y0)

    return roi, fg_delta, glyph_h, offset_x, offset_y


def _apply_contrast_stretch_or_clahe(work: np.ndarray, *, clip_limit: float = 2.0) -> np.ndarray:
    """Stretch dark-on-light washed-out text to full dynamic range, or fall back to CLAHE."""
    import cv2

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY).astype(np.float32)
    med = float(np.median(gray))
    p01 = float(np.percentile(gray, 0.1))
    p999 = float(np.percentile(gray, 99.9))
    is_dark_fg = (med - p01) >= (p999 - med)
    lo = float(np.percentile(gray, 0.05))
    if is_dark_fg and med > lo + 8.0:
        hi = max(lo + 8.0, med - 3.0)
        return np.clip((work.astype(np.float32) - lo) * (246.0 / (hi - lo)), 0, 255).astype(
            np.uint8
        )
    return _apply_lab_clahe(work, clip_limit=clip_limit)


def _estimate_and_deskew(work: np.ndarray, *, scale: float) -> tuple[np.ndarray, float]:
    """Correct modest horizontal tilt (0.8..15 deg) via dilated text-line linear fits."""
    import cv2

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    med = float(np.median(gray))
    diff = np.abs(gray.astype(np.float32) - med)
    fg_delta = float(np.percentile(diff, 99.85))
    if fg_delta < 12.0:
        return work, 0.0

    mask = (diff >= max(14.0, fg_delta * 0.28)).astype(np.uint8) * 255
    dil_w = max(12, int(round(18.0 * max(1.0, scale))))
    dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 3)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dil)

    min_comp_w = max(32, int(round(40.0 * max(1.0, scale))))
    min_span_x = max(24.0, 30.0 * max(1.0, scale))
    slopes: list[float] = []
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_WIDTH] < min_comp_w:
            continue
        ly, lx = np.where((labels == idx) & (mask > 0))
        if len(lx) >= 20 and float(lx.max() - lx.min()) > min_span_x:
            slope, _ = np.polyfit(lx, ly, 1)
            deg = float(np.degrees(np.arctan(slope)))
            if abs(deg) <= 15.0:
                slopes.append(deg)

    if not slopes:
        return work, 0.0

    angle = float(np.median(slopes))
    if abs(angle) < 0.8:
        return work, 0.0

    height, width = int(work.shape[0]), int(work.shape[1])
    rot = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    border_col = tuple(int(c) for c in np.median(work, axis=(0, 1)))
    rotated = cv2.warpAffine(
        work,
        rot,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderValue=border_col,
    )
    return rotated, round(angle, 4)


def preprocess_frame_for_ocr(
    rgb_array: np.ndarray,
    *,
    input_type: InputType = InputType.IMAGE,
    config: OCRConfig | None = None,
    contrast_recovery: bool = False,
) -> PreprocessedFrame:
    """Inspect image quality, rescale safely, and enhance glyphs for EasyOCR."""
    import cv2

    cfg = config or OCRConfig()
    if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
        raise ValueError("Expected RGB image array with shape (H, W, 3).")

    orig_h, orig_w = int(rgb_array.shape[0]), int(rgb_array.shape[1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("Image array dimensions must be positive.")

    base = np.ascontiguousarray(rgb_array, dtype=np.uint8)
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    luminance = float(gray.mean())

    roi, fg_delta, glyph_h, offset_x, offset_y = _estimate_glyph_height_and_roi(base, gray)
    roi_h, roi_w = int(roi.shape[0]), int(roi.shape[1])

    is_blurry = sharpness < cfg.low_sharpness_threshold
    is_low_contrast = contrast < cfg.low_contrast_threshold and fg_delta < 120.0
    is_dark_mode = luminance < cfg.dark_mode_luminance_threshold

    warnings: list[str] = []
    longest = max(orig_h, orig_w)
    roi_longest = max(roi_h, roi_w)
    scale = 1.0
    if longest > cfg.max_canvas_edge and roi_longest > cfg.max_canvas_edge:
        scale = cfg.max_canvas_edge / float(roi_longest)
    else:
        if longest < cfg.min_upscale_edge:
            scale = min(
                2.0,
                cfg.min_upscale_edge / float(max(1, longest)),
                cfg.max_canvas_edge / float(max(1, roi_longest)),
            )
        if glyph_h < 22.0 and roi_longest < cfg.max_canvas_edge:
            cap = 2.45 if contrast_recovery else 2.2
            target = 2.4 if contrast_recovery else 22.0 / max(4.0, glyph_h)
            glyph_scale = min(cap, max(2.0, target))
            scale = max(scale, glyph_scale)
        scale = min(scale, cfg.max_canvas_edge / float(max(1, roi_longest)))

    work = roi
    if input_type == InputType.SCREENSHOT and is_dark_mode:
        work = (255 - work).astype(np.uint8)

    if input_type == InputType.MEME:
        work = cv2.bilateralFilter(work, d=5, sigmaColor=40, sigmaSpace=40)
    elif (
        not is_blurry
        and not contrast_recovery
        and not (input_type == InputType.SCREENSHOT and is_dark_mode)
    ):
        work = cv2.bilateralFilter(work, d=3, sigmaColor=18, sigmaSpace=18)

    if abs(scale - 1.0) > 1e-3:
        new_w = max(1, int(round(roi_w * scale)))
        new_h = max(1, int(round(roi_h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        work = cv2.resize(work, (new_w, new_h), interpolation=interp)

    proc_h, proc_w = int(work.shape[0]), int(work.shape[1])
    scale_x = proc_w / float(roi_w)
    scale_y = proc_h / float(roi_h)

    if contrast_recovery:
        work = _apply_contrast_stretch_or_clahe(work, clip_limit=2.0)
        if is_blurry:
            work = _apply_unsharp_mask(work, amount=1.55, sigma_x=1.5)
    elif input_type == InputType.SCREENSHOT:
        if is_low_contrast or fg_delta < 120.0:
            work = _apply_lab_clahe(work, clip_limit=1.8)
    elif input_type == InputType.MEME:
        work = _apply_lab_clahe(work, clip_limit=2.4)
    elif is_blurry or is_low_contrast or fg_delta < 120.0:
        work = _apply_lab_clahe(work, clip_limit=1.6)

    if is_low_contrast:
        warnings.append("low_image_contrast")
    if is_blurry:
        if not contrast_recovery:
            work = _apply_unsharp_mask(work, amount=1.45, sigma_x=1.4)
        warnings.append("low_image_sharpness")

    deskew_angle = 0.0
    if proc_w >= 80 and proc_h >= 24:
        work, deskew_angle = _estimate_and_deskew(work, scale=scale_x)

    metrics = ImageQualityMetrics(
        width=orig_w,
        height=orig_h,
        sharpness_laplacian_var=round(sharpness, 3),
        contrast_std=round(contrast, 3),
        mean_luminance=round(luminance, 3),
        is_blurry=is_blurry,
        is_low_contrast=is_low_contrast,
        is_dark_mode=is_dark_mode and input_type == InputType.SCREENSHOT,
        scale_x=scale_x,
        scale_y=scale_y,
    )
    return PreprocessedFrame(
        rgb_array=work,
        original_width=orig_w,
        original_height=orig_h,
        scale_x=scale_x,
        scale_y=scale_y,
        quality=metrics,
        warnings=warnings,
        offset_x=offset_x,
        offset_y=offset_y,
        deskew_angle_deg=deskew_angle,
        processed_width=proc_w,
        processed_height=proc_h,
    )


def map_box_to_original_coords(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    *,
    scale_x: float,
    scale_y: float,
    original_width: int,
    original_height: int,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    deskew_angle_deg: float = 0.0,
    processed_width: int | None = None,
    processed_height: int | None = None,
) -> BoundingBox | None:
    """Back-project preprocessed coordinates to clamped original image pixel bounds."""
    if scale_x <= 0.0 or scale_y <= 0.0:
        return None
    if original_width <= 0 or original_height <= 0:
        return None

    unrot_x_min, unrot_y_min, unrot_x_max, unrot_y_max = x_min, y_min, x_max, y_max
    if abs(deskew_angle_deg) >= 1e-3:
        pw = (
            float(processed_width)
            if processed_width and processed_width > 0
            else float(original_width) * scale_x
        )
        ph = (
            float(processed_height)
            if processed_height and processed_height > 0
            else float(original_height) * scale_y
        )
        cx, cy = pw / 2.0, ph / 2.0
        # Invert OpenCV getRotationMatrix2D(+angle) by rotating corners by -angle.
        rad = math.radians(-deskew_angle_deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        corners = (
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        )
        xs_rot: list[float] = []
        ys_rot: list[float] = []
        for px, py in corners:
            dx = px - cx
            dy = py - cy
            # OpenCV affine rotation uses [cos, sin; -sin, cos] on (dx, dy)
            xs_rot.append(cx + dx * cos_a + dy * sin_a)
            ys_rot.append(cy - dx * sin_a + dy * cos_a)
        unrot_x_min, unrot_x_max = min(xs_rot), max(xs_rot)
        unrot_y_min, unrot_y_max = min(ys_rot), max(ys_rot)

    mapped_x_min = round(max(0.0, min(float(original_width), offset_x + unrot_x_min / scale_x)), 2)
    mapped_y_min = round(max(0.0, min(float(original_height), offset_y + unrot_y_min / scale_y)), 2)
    mapped_x_max = round(max(0.0, min(float(original_width), offset_x + unrot_x_max / scale_x)), 2)
    mapped_y_max = round(max(0.0, min(float(original_height), offset_y + unrot_y_max / scale_y)), 2)

    if mapped_x_max <= mapped_x_min or mapped_y_max <= mapped_y_min:
        return None

    return BoundingBox(
        x_min=mapped_x_min,
        y_min=mapped_y_min,
        x_max=mapped_x_max,
        y_max=mapped_y_max,
    )
