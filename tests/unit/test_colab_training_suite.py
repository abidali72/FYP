"""Tests validating Colab GPU training notebooks, configs, and registration helpers."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from ai.base.fetch import verify_present_models
from ai.base.registry import ModelRegistry
from ai.nlp.models.model_card import NLPModelCard
from ai.vision.models.model_card import VisionModelCard
from ai.vision.training.config import load_vision_training_config
from scripts.register_colab_models import register_colab_models

REPO_ROOT = Path(__file__).resolve().parents[2]
_REF_PATH_RE = re.compile(
    r"(?:scripts/[A-Za-z0-9_]+\.py|ai/(?:nlp|vision)/training/configs/[A-Za-z0-9_]+\.yaml)"
)


def test_colab_notebooks_are_valid_and_reference_existing_files() -> None:
    """Every notebook in notebooks/ is valid nbformat v4 JSON with valid dependencies/paths."""
    notebook_files = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebook_files) >= 5

    for nb_path in notebook_files:
        payload = json.loads(nb_path.read_text(encoding="utf-8"))
        assert payload.get("nbformat") == 4, f"{nb_path.name} must use nbformat 4"
        cells = payload.get("cells")
        assert isinstance(cells, list) and len(cells) >= 3

        joined = "\n".join(
            "".join(cell.get("source") or []) for cell in cells if isinstance(cell, dict)
        )
        assert "protobuf>=7.36.1" not in joined, f"{nb_path.name} has broken protobuf pin"

        referenced_paths = set(_REF_PATH_RE.findall(joined))
        assert referenced_paths, f"{nb_path.name} should reference repo scripts or configs"
        for rel_path in referenced_paths:
            assert (REPO_ROOT / rel_path).is_file(), (
                f"{nb_path.name} references missing file '{rel_path}'"
            )


def test_gpu_vision_training_configs_validate_cleanly() -> None:
    """GPU EfficientNet-B0 v2 and ConvNeXt-Tiny v3 YAML configs pass schema validation."""
    manip_v2 = load_vision_training_config(
        REPO_ROOT / "ai" / "vision" / "training" / "configs" / "manipulation_effnet_v2_gpu.yaml"
    )
    deepfake_v2 = load_vision_training_config(
        REPO_ROOT / "ai" / "vision" / "training" / "configs" / "deepfake_effnet_v2_gpu.yaml"
    )
    manip_v3 = load_vision_training_config(
        REPO_ROOT / "ai" / "vision" / "training" / "configs" / "manipulation_convnext_v3_gpu.yaml"
    )
    deepfake_v3 = load_vision_training_config(
        REPO_ROOT / "ai" / "vision" / "training" / "configs" / "deepfake_convnext_v3_gpu.yaml"
    )

    assert manip_v2.task == "manipulation"
    assert manip_v2.model_id == "efficientnet-b0-manipulation-v2-gpu"
    assert deepfake_v2.model_id == "efficientnet-b0-deepfake-v2-gpu"

    for cfg in (manip_v3, deepfake_v3):
        assert cfg.architecture == "torchvision_convnext_tiny"
        assert cfg.dataset.require_disjoint_groups is True
        assert cfg.lr_scheduler == "cosine"
        assert cfg.selection_metric == "balanced_fpr_f1"
        assert cfg.label_smoothing == 0.05
        assert cfg.scale_crop_aug_prob > 0.0
    assert manip_v3.model_id == "convnext-tiny-manipulation-v3-gpu"
    assert deepfake_v3.model_id == "convnext-tiny-deepfake-v3-gpu"


def test_colab_vision_v3_helpers_dedup_gif_and_portrait_variants(
    tmp_path: Path,
) -> None:
    """v3 helpers compute stable perceptual fingerprints, extract GIF frames, and isolate splits."""
    import io

    from PIL import Image

    from scripts.colab_train_vision import (
        _extract_gif_keyframes,
        _image_fingerprint,
        _save_image_variants,
    )

    img_big = Image.new("RGB", (128, 128), color=(40, 120, 200))
    img_resized = img_big.resize((64, 64), Image.Resampling.BILINEAR)
    assert _image_fingerprint(img_big) == _image_fingerprint(img_resized)

    frames = [
        Image.new("RGB", (64, 64), color=(20, 30, 40)),
        Image.new("RGB", (64, 64), color=(120, 130, 140)),
        Image.new("RGB", (64, 64), color=(220, 230, 240)),
    ]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], loop=0)
    extracted = _extract_gif_keyframes(buf.getvalue(), max_frames=2)
    assert len(extracted) == 2

    out_rows = _save_image_variants(
        img_big,
        images_dir=tmp_path,
        stem="sample_01",
        label="authentic",
        split="train",
        group_id="grp_01",
        source_name="ffhq512",
        add_benign_distortions=True,
        add_portrait_variants=True,
    )
    assert len(out_rows) == 5
    assert all(r["group_id"] == "grp_01" and r["split"] == "train" for r in out_rows)
    for row in out_rows:
        assert Path(row["image_path"]).is_file() or (REPO_ROOT / row["image_path"]).is_file()


def test_register_colab_models_registers_and_verifies_sha256(tmp_path: Path) -> None:
    """register_colab_models registers synthetic evaluated NLP + Vision models and verifies SHA."""
    artifacts = tmp_path / "model_artifacts"
    registry_path = artifacts / "registry.yaml"

    nlp_dir = artifacts / "nlp" / "deberta-v3-base-credibility-v4"
    nlp_dir.mkdir(parents=True)
    (nlp_dir / "model.safetensors").write_bytes(b"synthetic-nlp-v4-weights")
    (nlp_dir / "eval_test.json").write_text('{"accuracy": 0.91}', encoding="utf-8")
    NLPModelCard(
        model_id="deberta-v3-base-credibility-v4",
        version="4.0.0",
        task="credibility",
        base_model="microsoft/deberta-v3-base",
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        max_length=256,
        temperature=1.1,
        calibrated=True,
        is_baseline=False,
        training_datasets=["liar2", "gonzalo"],
        license="MIT base",
        created_at=datetime.now(UTC),
    ).save(nlp_dir)

    manip_dir = artifacts / "vision" / "efficientnet-b0-manipulation-v2-gpu"
    manip_dir.mkdir(parents=True)
    (manip_dir / "model.safetensors").write_bytes(b"synthetic-vision-manip-weights")
    (manip_dir / "eval_test.json").write_text('{"accuracy": 0.93}', encoding="utf-8")
    VisionModelCard(
        model_id="efficientnet-b0-manipulation-v2-gpu",
        version="2.0.0",
        task="manipulation",
        architecture="torchvision_efficientnet_b0",
        base_model="torchvision/efficientnet_b0",
        labels=["authentic", "manipulated"],
        label_polarity={"authentic": "authentic", "manipulated": "manipulated"},
        input_size=224,
        temperature=1.05,
        calibrated=True,
        is_baseline=False,
        training_datasets=["tigger-jpeg", "cifake"],
        license="Apache-2.0 / MIT",
        created_at=datetime.now(UTC),
    ).save(manip_dir)

    outcomes = register_colab_models(
        registry_path=registry_path,
        auto_discover=True,
    )
    assert set(outcomes.keys()) == {"nlp_credibility", "vision_manipulation"}

    loaded = ModelRegistry.load(registry_path)
    cred_entry = loaded.get("nlp_credibility")
    manip_entry = loaded.get("vision_manipulation")
    assert cred_entry is not None and cred_entry.commercial_use_approved is False
    assert manip_entry is not None and manip_entry.commercial_use_approved is True

    verified = verify_present_models(loaded, require_all=True)
    assert set(verified.keys()) == {"nlp_credibility", "vision_manipulation"}


def test_register_colab_models_prefers_v3_over_v2(tmp_path: Path) -> None:
    """auto_discover prefers ConvNeXt v3 Vision checkpoints when both v2 and v3 exist."""
    artifacts = tmp_path / "model_artifacts"
    registry_path = artifacts / "registry.yaml"

    for name, model_id, version, arch in (
        (
            "efficientnet-b0-deepfake-v2-gpu",
            "efficientnet-b0-deepfake-v2-gpu",
            "2.0.0",
            "torchvision_efficientnet_b0",
        ),
        (
            "convnext-tiny-deepfake-v3-gpu",
            "convnext-tiny-deepfake-v3-gpu",
            "3.0.0",
            "torchvision_convnext_tiny",
        ),
    ):
        mdir = artifacts / "vision" / name
        mdir.mkdir(parents=True)
        (mdir / "model.safetensors").write_bytes(f"weights-{name}".encode())
        (mdir / "eval_test.json").write_text('{"accuracy": 0.95}', encoding="utf-8")
        VisionModelCard(
            model_id=model_id,
            version=version,
            task="deepfake",
            architecture=arch,  # type: ignore[arg-type]
            base_model="torchvision/convnext_tiny",
            labels=["authentic", "deepfake"],
            label_polarity={"authentic": "authentic", "deepfake": "deepfake"},
            input_size=224,
            temperature=1.1,
            calibrated=True,
            is_baseline=False,
            training_datasets=["sowaiba", "ffhq512"],
            license="MIT",
            created_at=datetime.now(UTC),
        ).save(mdir)

    outcomes = register_colab_models(registry_path=registry_path, auto_discover=True)
    assert outcomes["vision_deepfake"][0] == "convnext-tiny-deepfake-v3-gpu"
