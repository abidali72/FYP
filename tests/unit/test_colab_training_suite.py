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
        if "sentencepiece" in joined:
            assert "sentencepiece>=0.2.0,<0.2.3" in joined, (
                f"{nb_path.name} must pin sentencepiece<0.2.3 for protobuf<7.0 compatibility"
            )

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


def _write_synthetic_nlp_dir(
    mdir: Path,
    *,
    model_id: str,
    license_str: str = "Apache-2.0 / MIT",
) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "model.safetensors").write_bytes(f"weights-{model_id}".encode())
    (mdir / "eval_test.json").write_text('{"accuracy": 0.72}', encoding="utf-8")
    NLPModelCard(
        model_id=model_id,
        version="4.0.0",
        task="credibility",
        base_model="microsoft/deberta-v3-base",
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        max_length=256,
        temperature=1.2,
        calibrated=True,
        is_baseline=False,
        training_datasets=["liar2", "pubhealth", "intel"],
        license=license_str,
        created_at=datetime.now(UTC),
    ).save(mdir)


def test_register_colab_models_prefers_commercial_deberta_folder(tmp_path: Path) -> None:
    """auto_discover prefers commercial DeBERTa v4 and defaults commercial_use_approved=False."""
    artifacts = tmp_path / "model_artifacts"
    registry_path = artifacts / "registry.yaml"

    _write_synthetic_nlp_dir(
        artifacts / "nlp" / "deberta-v3-base-credibility-v4",
        model_id="deberta-v3-base-credibility-v4",
        license_str="Research only",
    )
    _write_synthetic_nlp_dir(
        artifacts / "nlp" / "deberta-v3-base-credibility-commercial-v4",
        model_id="deberta-v3-base-credibility-commercial-v4",
        license_str="MIT / Apache-2.0 / CDLA-Permissive-2.0",
    )

    outcomes = register_colab_models(registry_path=registry_path, auto_discover=True)
    assert outcomes["nlp_credibility"][0] == "deberta-v3-base-credibility-commercial-v4"
    loaded = ModelRegistry.load(registry_path)
    entry = loaded.get("nlp_credibility")
    assert entry is not None and entry.commercial_use_approved is False


def test_register_colab_models_commercial_flag_requires_dataset_audit(
    tmp_path: Path,
) -> None:
    """commercial_nlp_credibility=True enforces verified dataset_audit.json before approving."""
    import pytest

    artifacts = tmp_path / "model_artifacts"
    registry_path = artifacts / "registry.yaml"
    comm_dir = artifacts / "nlp" / "deberta-v3-base-credibility-commercial-v4"
    _write_synthetic_nlp_dir(
        comm_dir,
        model_id="deberta-v3-base-credibility-commercial-v4",
    )

    with pytest.raises(ValueError, match="dataset_audit.json"):
        register_colab_models(
            registry_path=registry_path,
            nlp_credibility=comm_dir,
            commercial_nlp_credibility=True,
        )

    (comm_dir / "dataset_audit.json").write_text(
        json.dumps({"commercial_license_verified": True}),
        encoding="utf-8",
    )
    register_colab_models(
        registry_path=registry_path,
        nlp_credibility=comm_dir,
        commercial_nlp_credibility=True,
    )
    entry = ModelRegistry.load(registry_path).get("nlp_credibility")
    assert entry is not None and entry.commercial_use_approved is True


def test_build_promotion_check_gates(tmp_path: Path) -> None:
    """Promotion gates enforce macro-F1 improvement, no split regression, ECE, and probe parity."""
    from scripts.colab_train_nlp_v4 import build_promotion_check, render_promotion_markdown

    def _write_eval(
        directory: Path,
        filename: str,
        *,
        model_id: str,
        macro_f1: float,
        roc_auc: float | None = 0.75,
        ece: float = 0.06,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": model_id,
            "task": "credibility",
            "split": "test",
            "samples": 100,
            "samples_sha256": "a" * 64,
            "threshold": 0.50,
            "polarity_metrics": {"macro_f1": macro_f1},
            "raw_metrics": {"macro_f1": macro_f1},
            "roc_auc_fake": roc_auc,
            "ece": ece,
            "selective": {"coverage": 0.70, "selective_accuracy": 0.78},
        }
        (directory / filename).write_text(json.dumps(payload), encoding="utf-8")

    def _write_probe(directory: Path, *, model_id: str, decisive_correct: int) -> None:
        (directory / "probe_report.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "total_cases": 7,
                    "samples_sha256": "b" * 64,
                    "threshold": 0.50,
                    "decisive_count": decisive_correct,
                    "uncertain_count": 7 - decisive_correct,
                    "decisive_correct_count": decisive_correct,
                }
            ),
            encoding="utf-8",
        )

    base_dir = tmp_path / "baseline"
    _write_eval(
        base_dir, "eval_test.json", model_id="electra-v4", macro_f1=0.68, roc_auc=0.75, ece=0.07
    )
    _write_eval(
        base_dir,
        "eval_liar2_test.json",
        model_id="electra-v4",
        macro_f1=0.61,
        roc_auc=0.69,
        ece=0.08,
    )
    _write_probe(base_dir, model_id="electra-v4", decisive_correct=5)

    good_dir = tmp_path / "good_cand"
    _write_eval(
        good_dir, "eval_test.json", model_id="deberta-v4", macro_f1=0.72, roc_auc=0.80, ece=0.05
    )
    _write_eval(
        good_dir,
        "eval_liar2_test.json",
        model_id="deberta-v4",
        macro_f1=0.63,
        roc_auc=0.71,
        ece=0.06,
    )
    _write_probe(good_dir, model_id="deberta-v4", decisive_correct=6)

    good_check = build_promotion_check(good_dir, base_dir)
    assert good_check["recommend_promotion"] is True
    assert good_check["baseline_model_id"] == "electra-v4"
    assert good_check["candidate_model_id"] == "deberta-v4"
    assert "RECOMMENDED" in render_promotion_markdown(good_check)
    assert good_check["metrics"]["eval_test.json"]["macro_f1"]["delta"] == 0.04

    # More correct calls must not conceal a rise in confidently wrong verdicts.
    probe_path = good_dir / "probe_report.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    probe["decisive_count"] = 7
    probe["uncertain_count"] = 0
    probe_path.write_text(json.dumps(probe), encoding="utf-8")
    check = build_promotion_check(good_dir, base_dir)
    assert check["metrics"]["probe_report.json"]["decisive_wrong_count"]["delta"] == 1
    assert check["recommend_promotion"] is False
    _write_probe(good_dir, model_id="deberta-v4", decisive_correct=6)

    for filename, key, value in (
        ("eval_test.json", "samples_sha256", None),
        ("eval_test.json", "samples_sha256", "not-a-digest"),
        ("eval_test.json", "samples_sha256", "c" * 64),
        ("eval_test.json", "samples", 99),
        ("eval_test.json", "threshold", 0.55),
        ("eval_test.json", "split", "valid"),
        ("eval_test.json", "task", "media_bias"),
        ("eval_test.json", "label_polarity", {"fake": "reliable", "reliable": "fake"}),
        ("eval_liar2_test.json", "samples_sha256", "c" * 64),
        ("eval_liar2_test.json", "model_id", "stale-checkpoint"),
        ("probe_report.json", "uncertain_count", 0),
        ("probe_report.json", "samples_sha256", "c" * 64),
    ):
        path = good_dir / filename
        original = path.read_text(encoding="utf-8")
        altered = json.loads(original)
        if value is None:
            del altered[key]
        else:
            altered[key] = value
        path.write_text(json.dumps(altered), encoding="utf-8")
        check = build_promotion_check(good_dir, base_dir)
        assert check["recommend_promotion"] is False
        assert filename in check["incomparable"]
        assert filename not in check["metrics"]
        assert f"{filename} incomparable" in render_promotion_markdown(check)
        path.write_text(original, encoding="utf-8")

    low_probe_dir = tmp_path / "low_probe"
    _write_eval(
        low_probe_dir,
        "eval_test.json",
        model_id="deberta-v4",
        macro_f1=0.72,
        roc_auc=0.80,
        ece=0.05,
    )
    _write_eval(
        low_probe_dir,
        "eval_liar2_test.json",
        model_id="deberta-v4",
        macro_f1=0.63,
        roc_auc=0.71,
        ece=0.06,
    )
    _write_probe(low_probe_dir, model_id="deberta-v4", decisive_correct=4)
    assert build_promotion_check(low_probe_dir, base_dir)["recommend_promotion"] is False

    regressed_dir = tmp_path / "regressed"
    _write_eval(
        regressed_dir,
        "eval_test.json",
        model_id="deberta-v4",
        macro_f1=0.72,
        roc_auc=0.80,
        ece=0.05,
    )
    _write_eval(
        regressed_dir,
        "eval_liar2_test.json",
        model_id="deberta-v4",
        macro_f1=0.59,
        roc_auc=0.71,
        ece=0.06,
    )
    _write_probe(regressed_dir, model_id="deberta-v4", decisive_correct=6)
    assert build_promotion_check(regressed_dir, base_dir)["recommend_promotion"] is False


def test_commercial_media_bias_config_mapper_and_registration(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Apache-2.0 media-bias config validates, maps 0/1/2 cleanly, and gates approval."""
    import pytest

    from ai.nlp.training.config import load_training_config
    from ai.nlp.training.prepare_commercial_media_bias_dataset import (
        map_article_bias_rows,
        resolve_bias_label,
    )
    from scripts.register_colab_models import register_colab_models

    monkeypatch.setenv("ALLOW_TEST_MODEL_LOAD", "1")
    cfg = load_training_config(
        REPO_ROOT
        / "ai"
        / "nlp"
        / "training"
        / "configs"
        / "media_bias_commercial_v1_distilroberta_gpu.yaml"
    )
    assert cfg.task == "media_bias"
    assert cfg.model_id == "distilroberta-media-bias-commercial-v1"
    assert cfg.base_model == "distilbert/distilroberta-base"
    assert cfg.labels == ["left", "center", "right"]

    assert resolve_bias_label({"bias": 0, "bias_text": 0}) == "left"
    assert resolve_bias_label({"bias": 1, "bias_text": 2}) == "center"
    assert resolve_bias_label({"bias": 2, "bias_text": 1}) == "right"

    long_body = " ".join(["economic policy legislation congress budget debate"] * 4)
    sample_rows = [
        {"ID": "1", "title": "Left report", "content": long_body, "bias": 0, "source": "Politico"},
        {
            "ID": "2",
            "title": "Center report",
            "content": long_body + " extra",
            "bias": 1,
            "source": "NPR",
        },
        {
            "ID": "3",
            "title": "Right report",
            "content": long_body + " more",
            "bias": 2,
            "source": "Fox",
        },
        {
            "ID": "4",
            "title": "Too short",
            "content": "five short words",
            "bias": 0,
            "source": "Politico",
        },
    ]
    mapped, counts = map_article_bias_rows(sample_rows, split_name="train", max_per_class=5)
    assert {ex.label for ex in mapped} == {"left", "center", "right"}
    assert len(mapped) == 3
    assert counts["Politico"] == 1

    artifacts = tmp_path / "model_artifacts"
    registry_path = artifacts / "registry.yaml"
    bias_dir = artifacts / "nlp" / "distilroberta-media-bias-commercial-v1"
    bias_dir.mkdir(parents=True)
    (bias_dir / "model.safetensors").write_bytes(b"synthetic-bias-weights")
    (bias_dir / "eval_test.json").write_text('{"accuracy": 0.78}', encoding="utf-8")
    NLPModelCard(
        model_id="distilroberta-media-bias-commercial-v1",
        version="1.0.0",
        task="media_bias",
        base_model="distilbert/distilroberta-base",
        labels=["left", "center", "right"],
        label_slant={"left": "left", "center": "center", "right": "right"},
        max_length=256,
        temperature=1.1,
        calibrated=True,
        is_baseline=False,
        training_datasets=["siddharthmb/article-bias-prediction-media-splits (Apache-2.0)"],
        license="Apache-2.0",
        created_at=datetime.now(UTC),
    ).save(bias_dir)

    with pytest.raises(ValueError, match="dataset_audit.json"):
        register_colab_models(
            registry_path=registry_path,
            auto_discover=True,
            commercial_nlp_media_bias=True,
        )

    (bias_dir / "dataset_audit.json").write_text(
        json.dumps({"commercial_license_verified": True}),
        encoding="utf-8",
    )
    outcomes = register_colab_models(
        registry_path=registry_path,
        auto_discover=True,
        commercial_nlp_media_bias=True,
    )
    assert outcomes["nlp_media_bias"][0] == "distilroberta-media-bias-commercial-v1"
    entry = ModelRegistry.load(registry_path).get("nlp_media_bias")
    assert entry is not None and entry.commercial_use_approved is True
