"""Offline promotion checks, using synthetic inputs and randomly initialized local BERTs."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ai.base.registry import sha256_file
from ai.nlp.config import REPO_ROOT
from ai.nlp.datasets.schema import TextExample
from ai.nlp.evaluation import evaluate
from ai.nlp.evaluation.fingerprint import samples_sha256
from ai.nlp.models.model_card import NLPModelCard
from ai.nlp.tests.conftest import StubClassifier
from ai.nlp.training.config import DatasetConfig, TrainingConfig
from scripts.colab_train_nlp_v4 import build_promotion_check


def test_samples_sha256_hashes_exact_text_and_label_pairs() -> None:
    pairs = [("A\nB", "fake"), ("Café", "reliable")]
    digest = samples_sha256(pairs)
    assert len(digest) == 64
    assert samples_sha256(reversed(pairs)) == digest
    assert samples_sha256([*pairs, pairs[0]]) != digest
    assert samples_sha256([("A\nb", "fake"), pairs[1]]) != digest
    assert samples_sha256([("A\nB", "reliable"), ("Café", "fake")]) != digest


def test_two_legacy_reports_cannot_promote(tmp_path: Path) -> None:
    for role, score in (("candidate", 0.90), ("baseline", 0.60)):
        directory = tmp_path / role
        directory.mkdir()
        report = {
            "task": "credibility",
            "split": "test",
            "samples": 2,
            "threshold": 0.50,
            "polarity_metrics": {"macro_f1": score},
            "roc_auc_fake": score,
            "ece": 0.02,
        }
        (directory / "eval_test.json").write_text(json.dumps(report), encoding="utf-8")
    check = build_promotion_check(tmp_path / "candidate", tmp_path / "baseline")
    assert not check["recommend_promotion"]
    assert "samples_sha256" in check["incomparable"]["eval_test.json"]
    assert "eval_test.json" not in check["metrics"]


def test_evaluator_separates_margin_coverage_from_the_service_length_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    card = NLPModelCard(
        model_id="stub",
        version="1",
        base_model="stub",
        created_at=datetime.now(UTC),
        task="credibility",
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
    )
    config = TrainingConfig(
        task=card.task,
        model_id=card.model_id,
        base_model=card.base_model,
        labels=card.labels,
        label_polarity=card.label_polarity,
        dataset=DatasetConfig(loader="generic", label_scheme="FAKENEWSNET_BINARY"),
    )
    stub = StubClassifier(card, fixed_probs=[0.95, 0.05])
    monkeypatch.setattr(evaluate, "load_sequence_classifier", lambda *args, **kwargs: stub)
    examples = [
        TextExample("word " * 14, "fake", "fixture", "1", "test"),
        TextExample("word " * 15, "reliable", "fixture", "2", "test"),
    ]
    output, _ = evaluate.evaluate_model(tmp_path, config, examples=examples)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["selective"]["coverage"] == 1.0
    assert report["length_gated_selective"]["coverage"] == 0.50
    assert report["length_gated_selective"]["selective_accuracy"] == 1.0
    assert report["samples_sha256"] == samples_sha256(
        zip(stub.calls[0], ["fake", "reliable"], strict=True)
    )


def test_compare_only_cli_uses_jointly_held_out_pairs(
    tiny_classifier_factory, tmp_path: Path
) -> None:
    """Exercise the same runner as Colab, including both leakage checks and service probes."""
    output = tmp_path / "comparison"
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/colab_train_nlp_v4.py"),
        "--save-dir",
        str(output),
        "--benchmarks-dir",
        str(tmp_path),
    ]
    held_out = [("Geneva study", "reliable"), ("False rumor", "fake")]
    rows = [*held_out, ("geneva STUDY", "reliable"), ("unmapped", "other")]
    for role in ("baseline", "candidate"):
        rows.extend([(f"{role} train", "fake"), (f"{role} valid", "reliable")])
    test_path = tmp_path / "test.tsv"
    test_path.write_text(
        "text\tlabel\n" + "".join(f"{t}\t{y}\n" for t, y in rows), encoding="utf-8"
    )
    benchmark = tmp_path / "nlp_independent"
    benchmark.mkdir()
    (benchmark / "liar2_test.tsv").write_text(
        "text\tlabel\nLondon report\treliable\nElection rumor\tfake\n", encoding="utf-8"
    )
    originals = {}
    for role in ("baseline", "candidate"):
        model = tiny_classifier_factory()
        card = NLPModelCard.load(model).model_copy(update={"model_id": role})
        card.save(model)
        originals[model] = (model / "model_card.json").read_bytes()
        for split in ("train", "valid"):
            (model / f"{split}.tsv").write_text(
                f"text\tlabel\n{role} {split}\tfake\n", encoding="utf-8"
            )
        config = TrainingConfig(
            model_id=role,
            version=card.version,
            task=card.task,
            base_model=card.base_model,
            labels=card.labels,
            label_polarity=card.label_polarity,
            device="cpu",
            dataset=DatasetConfig(
                loader="generic",
                label_scheme="FAKENEWSNET_BINARY",
                train_path=model / "train.tsv",
                valid_path=model / "valid.tsv",
                test_path=test_path if role == "baseline" else model / "unused_test.tsv",
            ),
        )
        path = model / "training.yaml"
        path.write_text(config.model_dump_json(), encoding="utf-8")
        command.extend(
            [
                "--baseline-dir" if role == "baseline" else "--compare-only",
                str(model),
                "--baseline-config" if role == "baseline" else "--config",
                str(path),
                f"--{role}-sha256",
                sha256_file(model / "model.safetensors"),
            ]
        )
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    assert result.returncode == 0, result.stderr
    check = json.loads((output / "promotion_check.json").read_text(encoding="utf-8"))
    assert check["incomparable"] == {}
    assert check["matched"]["eval_test.json"]["samples_sha256"] == samples_sha256(held_out)
    assert check["matched"]["eval_liar2_test.json"]["samples"] == 2
    assert check["matched"]["probe_report.json"]["samples"] == 7
    assert check["metrics"]["eval_test.json"]["macro_f1"]["delta"] == 0
    assert not check["recommend_promotion"]
    for model, original in originals.items():
        assert (model / "model_card.json").read_bytes() == original
        assert not (model / "eval_test.json").exists()
    for role in ("baseline", "candidate"):
        report = json.loads((output / role / "eval_test.json").read_text(encoding="utf-8"))
        assert report["samples"] == 2
        assert report["length_gated_selective"]["accepted"] == 0
        assert report["samples_sha256"] in (output / "promotion_check.md").read_text(
            encoding="utf-8"
        )
