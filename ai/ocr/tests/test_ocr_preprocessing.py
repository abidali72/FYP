"""Tests for OCR image/video validation, quality enhancement, and video streaming."""

from pathlib import Path

import numpy as np
import pytest

from ai.ocr.config import OCRConfig
from ai.ocr.preprocessing.enhance import (
    map_box_to_original_coords,
    preprocess_frame_for_ocr,
)
from ai.ocr.preprocessing.validation import (
    OCRCorruptMediaError,
    OCRMediaTooLargeError,
    OCRSignatureMismatchError,
    OCRUnsupportedFormatError,
    OCRVideoDurationExceededError,
    load_ocr_rgb_image,
    validate_ocr_image_file,
)
from ai.ocr.preprocessing.video import (
    extract_ocr_video_keyframes,
    validate_and_probe_ocr_video,
)
from ai.ocr.tests.conftest import make_synthetic_image, make_synthetic_mp4
from shared.contracts.enums import InputType


def test_validate_image_accepts_jpeg_png_webp_and_exif_transpose(
    tmp_path: Path,
) -> None:
    """Validation accepts JPEG/PNG/WebP and applies EXIF orientation transposition."""
    jpg_path = make_synthetic_image(
        tmp_path / "rotated.jpg",
        fmt="JPEG",
        size=(120, 80),
        exif_orientation=6,
    )
    png_path = make_synthetic_image(tmp_path / "shot.png", fmt="PNG", size=(100, 60))
    webp_path = make_synthetic_image(tmp_path / "meme.webp", fmt="WEBP", size=(90, 90))

    assert validate_ocr_image_file(jpg_path, declared_mime_type="image/jpeg").mime_type == (
        "image/jpeg"
    )
    assert validate_ocr_image_file(png_path, declared_mime_type="image/png").mime_type == (
        "image/png"
    )
    assert validate_ocr_image_file(webp_path, declared_mime_type="image/webp").mime_type == (
        "image/webp"
    )

    loaded_rgb = load_ocr_rgb_image(jpg_path, declared_mime_type="image/jpeg")
    # EXIF orientation=6 rotates 120x80 (w x h) to 80x120 -> numpy shape (120, 80, 3).
    assert loaded_rgb.shape == (120, 80, 3)
    assert loaded_rgb.dtype == np.uint8


def test_validate_image_rejects_mismatch_oversize_and_corrupt(tmp_path: Path) -> None:
    """Validation fails loudly on spoofed MIME, oversized payload, and corrupt bytes."""
    png_spoofed = make_synthetic_image(tmp_path / "fake.jpg", fmt="PNG")
    with pytest.raises(OCRSignatureMismatchError):
        validate_ocr_image_file(png_spoofed, declared_mime_type="image/jpeg")

    tiny_cfg = OCRConfig(max_image_bytes=200)
    with pytest.raises(OCRMediaTooLargeError):
        validate_ocr_image_file(png_spoofed, config=tiny_cfg)

    bad_mime = tmp_path / "payload.bmp"
    bad_mime.write_bytes(b"BM" + b"\x00" * 64)
    with pytest.raises(OCRUnsupportedFormatError):
        validate_ocr_image_file(bad_mime)

    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
    with pytest.raises(OCRCorruptMediaError):
        validate_ocr_image_file(corrupt_jpg)


def test_modality_aware_preprocessing_and_coordinate_backprojection(
    tmp_path: Path,
) -> None:
    """Dark screenshots invert luminance, blurry images warn, and coords back-project."""
    dark_path = make_synthetic_image(
        tmp_path / "dark_shot.png",
        fmt="PNG",
        size=(200, 100),
        background=(15, 18, 22),
        text_lines=["Dark mode post text"],
        text_color=(240, 240, 240),
    )
    dark_rgb = load_ocr_rgb_image(dark_path)
    shot_out = preprocess_frame_for_ocr(dark_rgb, input_type=InputType.SCREENSHOT)
    assert shot_out.quality.is_dark_mode is True
    assert float(shot_out.rgb_array.mean()) > float(dark_rgb.mean())
    assert shot_out.scale_x > 1.0

    mapped = map_box_to_original_coords(
        20.0,
        10.0,
        180.0,
        50.0,
        scale_x=shot_out.scale_x,
        scale_y=shot_out.scale_y,
        original_width=shot_out.original_width,
        original_height=shot_out.original_height,
    )
    assert mapped is not None
    assert mapped.x_max <= 200.0 and mapped.y_max <= 100.0

    blurry_path = make_synthetic_image(
        tmp_path / "blurry.jpg",
        fmt="JPEG",
        size=(320, 160),
        background=(125, 125, 125),
        text_lines=["Low contrast blur"],
        text_color=(135, 135, 135),
        blur_radius=4.0,
    )
    blurry_rgb = load_ocr_rgb_image(blurry_path)
    blur_out = preprocess_frame_for_ocr(blurry_rgb, input_type=InputType.MEME)
    assert blur_out.quality.is_blurry is True
    assert blur_out.quality.is_low_contrast is True
    assert "low_image_sharpness" in blur_out.warnings
    assert "low_image_contrast" in blur_out.warnings


def test_video_probe_streaming_extraction_and_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Video pipeline probes with ffprobe/OpenCV fallback, streams 1fps, and enforces caps."""
    clip = make_synthetic_mp4(tmp_path / "clip.mp4", num_frames=16, fps=4.0)
    extraction = extract_ocr_video_keyframes(clip, declared_mime_type="video/mp4")
    assert 3 <= len(extraction.frames) <= 5
    assert extraction.video_meta.mime_type == "video/mp4"

    monkeypatch.setattr("ai.ocr.preprocessing.video.shutil.which", lambda _: None)
    fallback_meta = validate_and_probe_ocr_video(clip, declared_mime_type="video/mp4")
    assert fallback_meta.duration_seconds > 0.0

    short_cap_cfg = OCRConfig(max_video_duration_seconds=1.5)
    with pytest.raises(OCRVideoDurationExceededError):
        validate_and_probe_ocr_video(clip, config=short_cap_cfg)

    tiny_bytes_cfg = OCRConfig(max_video_bytes=128)
    with pytest.raises(OCRMediaTooLargeError):
        validate_and_probe_ocr_video(clip, config=tiny_bytes_cfg)

    with pytest.raises(OCRSignatureMismatchError):
        validate_and_probe_ocr_video(clip, declared_mime_type="video/webm")

    corrupt_vid = tmp_path / "broken.mp4"
    corrupt_vid.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\xff" * 64)
    with pytest.raises(OCRCorruptMediaError):
        validate_and_probe_ocr_video(corrupt_vid, declared_mime_type="video/mp4")


def test_small_glyph_roi_upscaling_deskew_and_inverse_coordinate_mapping() -> None:
    """Wide sparse images upscale small glyphs without false low-contrast and invert deskew."""
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (900, 320), (244, 244, 244))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((36, 32), "State Bank cuts policy rate by 100 bps", fill=(24, 24, 24), font=font)
    draw.text(
        (36, 96),
        "Karachi banking desks report steady yield",
        fill=(24, 24, 24),
        font=font,
    )

    wide_rgb = np.asarray(canvas, dtype=np.uint8)
    wide_out = preprocess_frame_for_ocr(wide_rgb, input_type=InputType.IMAGE)
    assert wide_out.scale_x > 1.5
    assert wide_out.quality.is_low_contrast is False
    assert "low_image_contrast" not in wide_out.warnings
    assert wide_out.offset_x > 0.0 or wide_out.offset_y > 0.0

    mapped_roi = map_box_to_original_coords(
        10.0,
        10.0,
        120.0,
        40.0,
        scale_x=wide_out.scale_x,
        scale_y=wide_out.scale_y,
        original_width=wide_out.original_width,
        original_height=wide_out.original_height,
        offset_x=wide_out.offset_x,
        offset_y=wide_out.offset_y,
    )
    assert mapped_roi is not None
    assert mapped_roi.x_min >= wide_out.offset_x
    assert mapped_roi.x_max <= 900.0 and mapped_roi.y_max <= 320.0

    # Slightly rotated text should trigger line-level deskew and valid inverse projection.
    tilted_pil = canvas.rotate(2.8, resample=Image.Resampling.BICUBIC, fillcolor=(244, 244, 244))
    tilted_rgb = np.asarray(tilted_pil, dtype=np.uint8)
    tilted_out = preprocess_frame_for_ocr(tilted_rgb, input_type=InputType.IMAGE)
    assert abs(tilted_out.deskew_angle_deg) >= 0.8
    mapped_rot = map_box_to_original_coords(
        40.0,
        40.0,
        300.0,
        90.0,
        scale_x=tilted_out.scale_x,
        scale_y=tilted_out.scale_y,
        original_width=tilted_out.original_width,
        original_height=tilted_out.original_height,
        offset_x=tilted_out.offset_x,
        offset_y=tilted_out.offset_y,
        deskew_angle_deg=tilted_out.deskew_angle_deg,
        processed_width=tilted_out.processed_width,
        processed_height=tilted_out.processed_height,
    )
    assert mapped_rot is not None
    assert 0.0 <= mapped_rot.x_min < mapped_rot.x_max <= 900.0
    assert 0.0 <= mapped_rot.y_min < mapped_rot.y_max <= 320.0

    # skip_deskew=True keeps un-rotated view available for tilted recovery passes.
    no_deskew = preprocess_frame_for_ocr(tilted_rgb, input_type=InputType.IMAGE, skip_deskew=True)
    assert no_deskew.deskew_angle_deg == 0.0
    assert no_deskew.scale_x > 1.0
