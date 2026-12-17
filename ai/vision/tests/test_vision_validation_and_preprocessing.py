"""Unit tests for image validation, magic-byte checks, face cropping, and tensor batching."""

from pathlib import Path

import numpy as np
import pytest

from ai.vision.config import VisionConfig
from ai.vision.preprocessing.face_crop import FaceBox, crop_face_with_margin
from ai.vision.preprocessing.image import load_rgb_image, preprocess_rgb_batch
from ai.vision.preprocessing.validation import (
    CorruptMediaError,
    MediaTooLargeError,
    SignatureMismatchError,
    UnsupportedFormatError,
    validate_image_file,
)
from ai.vision.tests.conftest import make_synthetic_image


def test_validate_image_accepts_jpeg_png_and_webp(tmp_path: Path) -> None:
    """Valid JPEG, PNG, and WebP files pass validation and decode to RGB arrays."""
    for ext, fmt, mime in (
        (".jpg", "JPEG", "image/jpeg"),
        (".png", "PNG", "image/png"),
        (".webp", "WEBP", "image/webp"),
    ):
        img_path = make_synthetic_image(tmp_path / f"sample{ext}", fmt=fmt, size=(64, 48))
        info = validate_image_file(img_path, declared_mime_type=mime)
        assert info.mime_type == mime
        assert (info.width, info.height) == (64, 48)
        rgb = load_rgb_image(img_path, declared_mime_type=mime)
        assert rgb.shape == (48, 64, 3)
        assert rgb.dtype == np.uint8


def test_validate_image_rejects_signature_mismatch_oversize_and_corrupt(
    tmp_path: Path,
) -> None:
    """Validation rejects disguised PNG-as-JPEG, oversized, unsupported, and corrupt bytes."""
    png_as_jpg = make_synthetic_image(tmp_path / "disguised.jpg", fmt="PNG")
    with pytest.raises(SignatureMismatchError):
        validate_image_file(png_as_jpg, declared_mime_type="image/jpeg")

    valid_jpg = make_synthetic_image(tmp_path / "big.jpg", fmt="JPEG", size=(128, 128))
    tiny_cfg = VisionConfig(max_image_bytes=64)
    with pytest.raises(MediaTooLargeError):
        validate_image_file(valid_jpg, config=tiny_cfg)

    txt_file = tmp_path / "note.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        validate_image_file(txt_file)

    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)
    with pytest.raises(CorruptMediaError):
        validate_image_file(corrupt_jpg)


def test_face_crop_margin_and_tensor_batch_preprocessing() -> None:
    """crop_face_with_margin clamps safely and preprocess_rgb_batch produces (N, 3, H, W)."""
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    box = FaceBox(x=10, y=10, width=40, height=40, score=0.95)
    crop = crop_face_with_margin(img, box, margin=1.3)
    assert crop.ndim == 3
    assert crop.shape[0] > 40 and crop.shape[1] > 40

    tensor = preprocess_rgb_batch([img, crop], input_size=64)
    assert tuple(tensor.shape) == (2, 3, 64, 64)
