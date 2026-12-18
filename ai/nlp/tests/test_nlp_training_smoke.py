"""End-to-end smoke test for train_classifier -> calibrate -> evaluate -> register_model."""

import json
from pathlib import Path

import pytest

from ai.base.registry import ModelRegistry
from ai.nlp.evaluation.evaluate import evaluate_model
from ai.nlp.models.model_card import NLPModelCard
from ai.nlp.training.calibrate import calibrate_model
from ai.nlp.training.config import DatasetConfig, TrainingConfig
from ai.nlp.training.register_model import register_artifact
from ai.nlp.training.train_classifier import train_from_config


def _write_synthetic_jsonl(path: Path) -> None:
    rows = [
        (
            "t1",
            "Officials in Geneva confirmed emergency reserves remain above seasonal targets.",
            "true",
            "train",
        ),
        (
            "t2",
            "Government minister announced verified economic study data today.",
            "true",
            "train",
        ),
        (
            "t3",
            "Confirmed report shows new city policy targets energy reserves.",
            "true",
            "train",
        ),
        (
            "t4",
            "Sources confirmed verified evidence from London data study today.",
            "true",
            "train",
        ),
        (
            "t5",
            "Breaking viral post rumors claim false downtown protests tonight.",
            "false",
            "train",
        ),
        (
            "t6",
            "Viral claim across social media stated rumors without evidence.",
            "false",
            "train",
        ),
        (
            "t7",
            "Breaking rumors circulating online claim false election report.",
            "false",
            "train",
        ),
        (
            "t8",
            "Viral post announced false claim despite confirmed official data.",
            "false",
            "train",
        ),
        (
            "v1",
            "Officials in Paris confirmed verified report data yesterday.",
            "true",
            "valid",
        ),
        (
            "v2",
            "Breaking viral rumors claim false protests across downtown city.",
            "false",
            "valid",
        ),
        (
            "v3",
            "Minister announced verified policy study in Geneva today.",
            "true",
            "valid",
        ),
        (
            "v4",
            "Rumors circulating online claim false government report tonight.",
            "false",
            "valid",
        ),
        (
            "s1",
            "Confirmed study in London shows emergency reserves remain stable.",
            "true",
            "test",
        ),
        (
            "s2",
            "Breaking viral post rumors claim false protests in Paris tonight.",
            "false",
            "test",
        ),
        (
            "s3",
            "Official report confirmed verified economic data across city.",
            "true",
            "test",
        ),
        (
            "s4",
            "Rumors online claim false election evidence without verified data.",
            "false",
            "test",
        ),
    ]
    payload = [
        {"id": row_id, "text": text, "label": label, "split": split}
        for row_id, text, label, split in rows
    ]
    path.write_text("\n".join(json.dumps(r) for r in payload) + "\n", encoding="utf-8")


def test_training_calibration_evaluation_and_registration_smoke(
    tiny_classifier_factory,
    tmp_path: Path,
) -> None:
    """Full offline workflow runs cleanly against tiny local BERT and isolated tmp registry."""
    base_dir = tiny_classifier_factory()
    data_path = tmp_path / "synthetic.jsonl"
    _write_synthetic_jsonl(data_path)
    out_dir = tmp_path / "trained_out"

    cfg = TrainingConfig(
        task="credibility",
        model_id="smoke-cred-model",
        version="0.1.0",
        base_model=str(base_dir),
        dataset=DatasetConfig(
            loader="generic",
            label_scheme="LIAR_BINARY",
            train_path=data_path,
            split_field="split",
            source_dataset="synthetic",
        ),
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        max_length=32,
        batch_size=4,
        eval_batch_size=4,
        epochs=1,
        device="cpu",
        output_dir=out_dir,
        training_datasets=["synthetic-smoke-fixture"],
    )

    saved_dir = train_from_config(cfg)
    assert (saved_dir / "model_card.json").is_file()
    assert (saved_dir / "training_log.json").is_file()
    assert NLPModelCard.load(saved_dir).calibrated is False

    reg_path = tmp_path / "registry.yaml"
    with pytest.raises(RuntimeError):
        register_artifact(
            role="nlp_credibility",
            model_dir=saved_dir,
            registry_path=reg_path,
        )

    cal_path = calibrate_model(saved_dir, cfg, split="valid")
    assert cal_path.is_file()
    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
    assert "best_temperature" in cal_data
    assert NLPModelCard.load(saved_dir).calibrated is True

    eval_json, eval_md = evaluate_model(saved_dir, cfg, split="test", threshold=0.50)
    assert eval_json.is_file()
    assert eval_md.is_file()
    eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
    assert "raw_metrics" in eval_data
    assert "polarity_metrics" in eval_data
    assert "ece" in eval_data
    assert "length_slices" in eval_data

    entry = register_artifact(
        role="nlp_credibility",
        model_dir=saved_dir,
        registry_path=reg_path,
    )
    assert entry.model_id == "smoke-cred-model"
    assert entry.calibrated is True
    assert ModelRegistry.load(reg_path).get("nlp_credibility") is not None


def test_train_classifier_converts_fp16_weights_to_float32(
    tmp_path: Path,
    tiny_classifier_factory,
) -> None:
    """Base checkpoints stored in float16 train cleanly in float32 via model.float()."""
    import torch
    from transformers import AutoModelForSequenceClassification

    base_dir = tiny_classifier_factory(task="credibility")
    fp16_model = AutoModelForSequenceClassification.from_pretrained(str(base_dir)).half()
    fp16_model.save_pretrained(str(base_dir))

    data_file = tmp_path / "synthetic_fp16.jsonl"
    _write_synthetic_jsonl(data_file)
    out_dir = tmp_path / "trained_from_fp16"

    cfg = TrainingConfig(
        task="credibility",
        model_id="smoke-fp16-to-fp32",
        version="1.0.0",
        base_model=str(base_dir),
        dataset=DatasetConfig(
            loader="generic",
            label_scheme="LIAR_BINARY",
            train_path=data_file,
            split_field="split",
            source_dataset="synthetic",
        ),
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        max_length=32,
        batch_size=4,
        eval_batch_size=4,
        epochs=1,
        device="cpu",
        output_dir=out_dir,
        training_datasets=["synthetic-fp16-smoke"],
    )

    saved_dir = train_from_config(cfg)
    reloaded = AutoModelForSequenceClassification.from_pretrained(str(saved_dir))
    assert next(reloaded.parameters()).dtype == torch.float32


def test_v2_trainer_options_calibration_coverage_and_probe_benchmark(
    tmp_path: Path,
    tiny_classifier_factory,
) -> None:
    """Verify grad accumulation, label smoothing, layer freezing, and 7-case probe runner."""
    from scripts.benchmark_nlp_probe import run_probe_benchmark

    base_dir = tiny_classifier_factory(task="credibility")
    data_file = tmp_path / "v2_smoke.jsonl"
    _write_synthetic_jsonl(data_file)
    out_dir = tmp_path / "trained_v2_smoke"

    cfg = TrainingConfig(
        task="credibility",
        model_id="smoke-v2-opts",
        version="2.0.0",
        base_model=str(base_dir),
        dataset=DatasetConfig(
            loader="generic",
            label_scheme="LIAR_BINARY",
            train_path=data_file,
            split_field="split",
            source_dataset="synthetic",
        ),
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        max_length=32,
        batch_size=3,
        gradient_accumulation_steps=2,
        label_smoothing=0.05,
        freeze_encoder_layers=1,
        eval_batch_size=4,
        epochs=1,
        device="cpu",
        output_dir=out_dir,
        training_datasets=["synthetic-v2-smoke"],
    )

    saved_dir = train_from_config(cfg)
    log = json.loads((saved_dir / "training_log.json").read_text(encoding="utf-8"))
    assert log["gradient_accumulation_steps"] == 2
    assert log["label_smoothing"] == 0.05
    assert log["frozen_parameter_tensors"] > 0

    cal_path = calibrate_model(saved_dir, cfg, split="valid")
    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
    assert "selective_coverage_after_0_50" in cal_data

    probe_report = run_probe_benchmark(model_dir=saved_dir, threshold=0.50)
    assert probe_report["total_cases"] == 7
    assert len(probe_report["cases"]) == 7


def test_prepare_commercial_v4_dataset_filters_noise_and_deduplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commercial v4 dataset builder filters prompt artifacts, excludes leaks, and writes audit."""
    import csv

    import ai.nlp.training.prepare_commercial_v4_dataset as comm_mod
    from ai.nlp.datasets.schema import TextExample

    bm_dir = tmp_path / "benchmarks"
    nlp_ind = bm_dir / "nlp_independent"
    nlp_ind.mkdir(parents=True)
    liar_valid = nlp_ind / "liar2_valid.tsv"
    liar_test = nlp_ind / "liar2_test.tsv"
    liar_valid.write_text(
        "text\tlabel\nValid political claim repeated across sets here.\treliable\n",
        encoding="utf-8",
    )
    liar_test.write_text(
        "text\tlabel\nHeld out liar test claim must never enter train.\tfake\n",
        encoding="utf-8",
    )

    liar_train = tmp_path / "liar2_train.tsv"
    with liar_train.open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle, delimiter="\t")
        w.writerow(["text", "label"])
        w.writerow(["Held out liar test claim must never enter train.", "fake"])
        for i in range(6):
            w.writerow(
                [
                    f"Clean political economic statement reliable index {i} verified today.",
                    "reliable",
                ]
            )
            w.writerow(
                [
                    f"False political claim statement fake index {i} fabricated today.",
                    "fake",
                ]
            )

    # The synthetic TSV is smaller than the downloader's minimum cache size.
    monkeypatch.setattr(comm_mod, "_fetch_liar2_train", lambda path: path)
    monkeypatch.setattr(
        comm_mod,
        "_load_pubhealth_splits",
        lambda: {
            "train": [
                TextExample(
                    text=f"Clinical health study verified observation {i} from medical journal.",
                    label="reliable",
                    source_dataset="pubhealth_mit",
                    example_id=f"ph-t-{i}",
                    split="train",
                )
                for i in range(5)
            ]
            + [
                TextExample(
                    text=f"Unproven miracle health rumor cure {i} fabricated claim online.",
                    label="fake",
                    source_dataset="pubhealth_mit",
                    example_id=f"ph-f-{i}",
                    split="train",
                )
                for i in range(5)
            ],
            "valid": [
                TextExample(
                    text="Verified public health guidance report on seasonal vaccination today.",
                    label="reliable",
                    source_dataset="pubhealth_mit",
                    example_id="ph-v-1",
                    split="valid",
                ),
                TextExample(
                    text="False vaccine microchip viral rumor claim shared across social feeds.",
                    label="fake",
                    source_dataset="pubhealth_mit",
                    example_id="ph-v-2",
                    split="valid",
                ),
            ],
            "test": [
                TextExample(
                    text=(
                        "Public health officials report routine water fluoridation "
                        "safety study results."
                    ),
                    label="reliable",
                    source_dataset="pubhealth_mit",
                    example_id="ph-te-1",
                    split="test",
                ),
                TextExample(
                    text="Fake news blog says boiling lemon peels eliminates all tumors instantly.",
                    label="fake",
                    source_dataset="pubhealth_mit",
                    example_id="ph-te-2",
                    split="test",
                ),
            ],
        },
    )

    intel_csv = tmp_path / "intel.csv"
    with intel_csv.open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["output", "reasoning", "label", "model"])
        w.writerow(
            [
                "Modified OUTPUT: broken artifact sentence should be dropped here.",
                "",
                "false",
                "m",
            ]
        )
        w.writerow(["Vaccines are a hoax debunked claim wrong label.", "", "true", "m"])
        for i in range(6):
            w.writerow(
                [
                    (
                        "Peer reviewed climate monitoring recorded steady ocean "
                        f"temperature trends example {i}."
                    ),
                    "",
                    "true",
                    "m",
                ]
            )
            w.writerow(
                [
                    (
                        "Leaked secret portal requires biometric scans before bank "
                        f"accounts close example {i}."
                    ),
                    "",
                    "false",
                    "m",
                ]
            )

    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda repo, fn, repo_type=None: str(intel_csv),
    )

    out_dir = tmp_path / "out_comm"
    comm_mod.build_commercial_v4_dataset(
        output_dir=out_dir,
        liar2_train_path=liar_train,
        benchmarks_dir=bm_dir,
        liar2_per_class=4,
        pubhealth_per_class=3,
        intel_per_class=3,
        debias_per_class_per_source=1,
        intel_valid_per_class=1,
        seed=42,
    )
    audit = json.loads((out_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    assert audit["commercial_license_verified"] is True
    train_txt = (out_dir / "train.tsv").read_text(encoding="utf-8")
    assert "Modified OUTPUT" not in train_txt
    assert "Held out liar test claim must never enter train" not in train_txt
    assert (nlp_ind / "pubhealth_test.tsv").is_file()


def test_commercial_media_bias_train_calibrate_evaluate_and_register_smoke(
    tiny_classifier_factory,
    tmp_path: Path,
) -> None:
    """Offline 3-way media_bias workflow trains, calibrates, evaluates, and approves cleanly."""
    from shared.contracts.enums import BiasSlant

    base_dir = tiny_classifier_factory(
        task="media_bias",
        labels=["left", "center", "right"],
        label_slant={
            "left": BiasSlant.LEFT,
            "center": BiasSlant.CENTER,
            "right": BiasSlant.RIGHT,
        },
    )
    bias_tsv = tmp_path / "media_bias.tsv"
    rows = [
        ("b1", "Officials in Geneva confirmed budget policy study data today.", "left", "train"),
        (
            "b2",
            "Sources announced verified economic legislation data yesterday.",
            "center",
            "train",
        ),
        ("b3", "Confirmed report shows downtown city election data tonight.", "right", "train"),
        ("b4", "Minister announced policy study across downtown city yesterday.", "left", "train"),
        ("b5", "Official report confirmed emergency reserves data today.", "center", "train"),
        ("b6", "Breaking post across media stated election study tonight.", "right", "train"),
        ("bv1", "Officials in London confirmed budget policy study today.", "left", "valid"),
        ("bv2", "Sources in Paris confirmed verified report data yesterday.", "center", "valid"),
        ("bv3", "Minister announced downtown city election study tonight.", "right", "valid"),
        ("bt1", "Confirmed budget study in Geneva shows policy data today.", "left", "test"),
        ("bt2", "Official economic study confirmed verified data yesterday.", "center", "test"),
        ("bt3", "Breaking media post stated downtown election data tonight.", "right", "test"),
    ]
    with bias_tsv.open("w", encoding="utf-8") as handle:
        handle.write("id\ttext\tlabel\tsplit\n")
        for row_id, text, lbl, split_name in rows:
            handle.write(f"{row_id}\t{text}\t{lbl}\t{split_name}\n")

    out_dir = tmp_path / "bias_out"
    cfg = TrainingConfig(
        task="media_bias",
        model_id="smoke-commercial-media-bias",
        version="1.0.0",
        base_model=str(base_dir),
        dataset=DatasetConfig(
            loader="generic",
            label_scheme="BIAS_3WAY",
            train_path=bias_tsv,
            split_field="split",
            source_dataset="siddharthmb_apache2",
        ),
        labels=["left", "center", "right"],
        label_slant={
            "left": BiasSlant.LEFT,
            "center": BiasSlant.CENTER,
            "right": BiasSlant.RIGHT,
        },
        max_length=32,
        batch_size=3,
        eval_batch_size=4,
        epochs=1,
        device="cpu",
        output_dir=out_dir,
        license="Apache-2.0",
        training_datasets=["siddharthmb/article-bias-prediction-media-splits (Apache-2.0)"],
    )

    saved_dir = train_from_config(cfg)
    assert NLPModelCard.load(saved_dir).task == "media_bias"
    cal_path = calibrate_model(saved_dir, cfg, split="valid")
    assert cal_path.is_file()
    eval_json, eval_md = evaluate_model(saved_dir, cfg, split="test", threshold=0.50)
    assert eval_json.is_file() and eval_md.is_file()
    assert "Per-Slant Metrics" in eval_md.read_text(encoding="utf-8")

    reg_path = tmp_path / "registry.yaml"
    entry = register_artifact(
        role="nlp_media_bias",
        model_dir=saved_dir,
        registry_path=reg_path,
        commercial_use_approved=True,
    )
    assert entry.commercial_use_approved is True
    assert ModelRegistry.load(reg_path).get("nlp_media_bias") is not None
