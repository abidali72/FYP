"""Offline regressions for the vision benchmark's deepfake denominators."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from shared.contracts.enums import ModuleStatus


def _result(status: ModuleStatus | None, score=None, manipulation=None):
    return SimpleNamespace(
        model_meta=SimpleNamespace(model_id="test-classifier"),
        sub_models=[],
        deepfake=SimpleNamespace(
            status=status,
            frames_evaluated=int(status != ModuleStatus.UNAVAILABLE_MODEL),
            faces_detected=int(score is not None),
            deepfake_score=score,
        )
        if status
        else None,
        manipulation=SimpleNamespace(status=ModuleStatus.SUCCESS, manipulation_score=manipulation)
        if manipulation is not None
        else None,
        visual_risk_score=manipulation,
    )


def _run(tmp_path, monkeypatch, rows, benign):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "backend"))
    from scripts import run_baseline_suite as suite

    monkeypatch.setattr(suite, "BM_ROOT", tmp_path)
    monkeypatch.setattr(suite, "OUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_baseline_suite.py", "--only", "vision"])
    results = {name: result for name, _, result in rows}
    service = SimpleNamespace(analyze=lambda path: results[path.name])
    monkeypatch.setattr(suite, "get_vision_service", lambda settings: service)
    for dataset, items in {
        "cifake_mit": [],
        "ai_gen_apache": [],
        "deepfake_faces": [{"image_path": name, "polarity": label} for name, label, _ in rows],
        "benign_distortions": [{"image_path": name, "condition": "orig"} for name in benign],
    }.items():
        directory = tmp_path / "vision_multimodal" / dataset
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps(items), encoding="utf-8")

    suite.main()
    return json.loads((tmp_path / "baseline_summary.json").read_text(encoding="utf-8"))["vision"]


def test_deepfake_metrics_compare_only_matched_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        ("real", "authentic", _result(ModuleStatus.SUCCESS, 0.0, 0.95)),
        ("swap", "deepfake", _result(ModuleStatus.SUCCESS, 0.9, 0.05)),
        ("face_only", "authentic", _result(ModuleStatus.SUCCESS, 0.9)),
        ("scene", "authentic", _result(ModuleStatus.MISSING_RESULTS, manipulation=0.0)),
        ("unsure", "authentic", _result(ModuleStatus.LOW_CONFIDENCE, 0.5, 0.1)),
        ("unavailable", "deepfake", _result(ModuleStatus.UNAVAILABLE_MODEL)),
        ("unknown", "deepfake", _result(None)),
        ("unlabelled", "unknown", _result(ModuleStatus.SUCCESS, 0.8, 0.9)),
    ]
    vision = _run(tmp_path, monkeypatch, rows, ["real", "face_only", "scene", "unsure"])
    report = vision["deepfake_faces"]
    assert report["samples"] == 8 and report["scored"] == 3 and report["unscored"] == 5
    assert report["status_counts"] == {
        "success": 3,
        "missing_results": 1,
        "low_confidence": 1,
        "unavailable_model": 1,
        "unknown": 1,
        "unknown_label": 1,
    }
    assert report["face_detection_rate"] == 0.8
    assert report["accuracy_all"] is None and report["macro_f1_all"] is None
    assert report["accuracy_faces_only"] == 0.666667
    assert report["models_used"] == ["test-classifier"]
    paired = report["paired_comparison"]
    assert paired["samples"] == 2
    assert paired["deepfake"]["accuracy"] == paired["deepfake"]["roc_auc"] == 1.0
    assert paired["manipulation"]["accuracy"] == paired["manipulation"]["roc_auc"] == 0.0
    benign = vision["benign_distortion_fpr"]["orig"]
    assert benign["df_scored"] == 2 and benign["df_unscored"] == 2
    assert benign["df_fpr"] == 0.5


def test_all_missing_faces_produce_no_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [("scene", "authentic", _result(ModuleStatus.MISSING_RESULTS, manipulation=0.1))]
    vision = _run(tmp_path, monkeypatch, rows, ["scene"])
    report = vision["deepfake_faces"]
    assert report["no_face"] == 1 and report["scored"] == 0
    assert report["accuracy_all"] is None and report["accuracy_faces_only"] is None
    assert report["roc_auc_faces_only"] is None and report["ece_faces_only"] is None
    assert report["paired_comparison"]["samples"] == 0
    assert report["paired_comparison"]["manipulation"]["accuracy"] is None
    assert vision["benign_distortion_fpr"]["orig"]["df_fpr"] is None
