"""Unit tests for deterministic ELA residual heatmaps and EXIF/GPS forensics."""

from pathlib import Path

from ai.vision.preprocessing.forensics import compute_ela, inspect_exif
from ai.vision.preprocessing.image import load_rgb_image
from ai.vision.tests.conftest import make_exif_gps_bytes, make_synthetic_image
from shared.contracts.enums import ModuleStatus


def test_compute_ela_generates_heatmap_and_bounded_anomaly_score(
    tmp_path: Path,
) -> None:
    """compute_ela writes an external PNG heatmap and produces a [0, 1] anomaly score."""
    img_path = make_synthetic_image(tmp_path / "photo.jpg", fmt="JPEG", size=(96, 96))
    rgb = load_rgb_image(img_path)
    out_dir = tmp_path / "ela_out"

    ela = compute_ela(
        rgb,
        quality_factor=90,
        artifact_output_dir=out_dir,
        artifact_stem="sample",
        artifact_url_prefix="/media/ela",
    )
    assert ela.status == ModuleStatus.SUCCESS
    assert ela.anomaly_score is not None
    assert 0.0 <= ela.anomaly_score <= 1.0
    assert ela.artifact_url == "/media/ela/sample_ela.png"
    assert (out_dir / "sample_ela.png").is_file()


def test_inspect_exif_extracts_camera_gps_software_and_handles_stripped(
    tmp_path: Path,
) -> None:
    """inspect_exif extracts camera/GPS/software notes and treats stripped EXIF neutrally."""
    exif_bytes = make_exif_gps_bytes(software="Adobe Photoshop 25.0")
    img_with_exif = make_synthetic_image(
        tmp_path / "with_exif.jpg",
        fmt="JPEG",
        size=(80, 80),
        exif_bytes=exif_bytes,
    )
    exif_res = inspect_exif(img_with_exif)
    assert exif_res.status == ModuleStatus.SUCCESS
    assert exif_res.exif_present is True
    assert exif_res.camera_make == "Canon"
    assert exif_res.camera_model == "EOS R5"
    assert exif_res.software_tag == "Adobe Photoshop 25.0"
    assert exif_res.gps is not None
    assert abs(exif_res.gps.latitude - 46.2044) < 0.01
    assert abs(exif_res.gps.longitude - 6.1432) < 0.01
    assert any("Editing" in note for note in exif_res.anomaly_notes)

    stripped_img = make_synthetic_image(tmp_path / "stripped.png", fmt="PNG", size=(80, 80))
    stripped_res = inspect_exif(stripped_img)
    assert stripped_res.status == ModuleStatus.SUCCESS
    assert stripped_res.exif_present is False
    assert any("stripped" in note.lower() for note in stripped_res.anomaly_notes)
