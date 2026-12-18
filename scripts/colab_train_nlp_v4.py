"""End-to-end Google Colab GPU pipeline (v4): dataset prep, train, calibrate, and eval."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_liar2_train(liar2_train_path: Path) -> Path:
    """Download chengxuphd/liar2 train split from Hugging Face if not already cached."""
    if liar2_train_path.is_file() and liar2_train_path.stat().st_size > 1000:
        return liar2_train_path

    import httpx

    liar2_train_path.parent.mkdir(parents=True, exist_ok=True)
    tree = httpx.get(
        "https://huggingface.co/api/datasets/chengxuphd/liar2/tree/main",
        params={"recursive": "true"},
        timeout=20.0,
    )
    tree.raise_for_status()
    csv_urls = [
        f"https://huggingface.co/datasets/chengxuphd/liar2/resolve/main/{item['path']}"
        for item in tree.json()
        if item["type"] == "file"
        and "train" in item["path"].lower()
        and item["path"].endswith(".csv")
    ]
    if not csv_urls:
        raise FileNotFoundError("Could not locate train CSV files in chengxuphd/liar2.")

    rows_out: list[tuple[str, str, str]] = []
    for url in csv_urls:
        resp = httpx.get(url, timeout=60.0, follow_redirects=True)
        resp.raise_for_status()
        for row in csv.DictReader(io.StringIO(resp.content.decode("utf-8"))):
            stmt = str(row.get("statement") or "").strip()
            lbl_int = int(row["label"])
            if lbl_int == 3 or not stmt:
                continue
            pol = "fake" if lbl_int <= 2 else "reliable"
            rows_out.append(
                (
                    stmt.replace("\t", " ").replace("\r", " ").replace("\n", " "),
                    pol,
                    "liar2_apache2",
                )
            )

    with liar2_train_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["text", "label", "source_dataset"])
        writer.writerows(rows_out)
    return liar2_train_path


def _upload_to_hf(model_dir: Path, hf_repo: str, hf_token: str | None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    allow_patterns = [
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "tokenizer*",
        "spm.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "model_card.json",
        "training_log.json",
        "calibration.json",
        "eval_*.json",
        "eval_*.md",
        "probe_report.json",
        "probe_report.md",
        "dataset_audit.json",
        "promotion_check.*",
    ]
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=hf_repo,
        repo_type="model",
        allow_patterns=allow_patterns,
        commit_message=(
            "Upload calibrated sentilliQ commercial v4 DeBERTa-v3-base NLP credibility checkpoint"
        ),
    )
    return f"https://huggingface.co/{hf_repo}"


_EVAL_FILES_FOR_PROMOTION: tuple[str, ...] = (
    "eval_test.json",
    "eval_liar2_test.json",
    "eval_pubhealth_test.json",
)
_MIN_EVAL_MACRO_F1_GAIN = 0.01
_MAX_EVAL_REGRESSION = 0.005
_MAX_CALIBRATED_ECE = 0.10


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _extract_eval_summary(data: dict[str, Any]) -> dict[str, float | None]:
    polarity = data.get("polarity_metrics")
    raw = data.get("raw_metrics")
    macro_f1: float | None = None
    if isinstance(polarity, dict):
        macro_f1 = _as_float(polarity.get("macro_f1"))
    if macro_f1 is None and isinstance(raw, dict):
        macro_f1 = _as_float(raw.get("macro_f1"))

    selective = data.get("selective")
    coverage: float | None = None
    selective_accuracy: float | None = None
    if isinstance(selective, dict):
        coverage = _as_float(selective.get("coverage"))
        selective_accuracy = _as_float(selective.get("selective_accuracy"))

    return {
        "macro_f1": macro_f1,
        "roc_auc": _as_float(data.get("roc_auc_fake")),
        "ece": _as_float(data.get("ece")),
        "coverage": coverage,
        "selective_accuracy": selective_accuracy,
    }


def _resolve_model_id(artifact_dir: Path, default_name: str) -> str:
    for fname in (*_EVAL_FILES_FOR_PROMOTION, "probe_report.json", "model_card.json"):
        payload = _read_json_dict(artifact_dir / fname)
        if payload and isinstance(payload.get("model_id"), str) and payload["model_id"].strip():
            return payload["model_id"].strip()
    return default_name


def build_promotion_check(candidate_dir: Path, baseline_dir: Path) -> dict[str, Any]:
    """Compare a candidate NLP checkpoint against a baseline on shared eval and probe artifacts."""
    cand_dir = Path(candidate_dir).resolve()
    base_dir = Path(baseline_dir).resolve()

    metrics: dict[str, dict[str, dict[str, float | int | None]]] = {}
    shared_summaries: dict[str, tuple[dict[str, float | None], dict[str, float | None]]] = {}

    for fname in _EVAL_FILES_FOR_PROMOTION:
        cand_data = _read_json_dict(cand_dir / fname)
        base_data = _read_json_dict(base_dir / fname)
        if cand_data is None or base_data is None:
            continue
        cand_summary = _extract_eval_summary(cand_data)
        base_summary = _extract_eval_summary(base_data)
        shared_summaries[fname] = (base_summary, cand_summary)

        file_metrics: dict[str, dict[str, float | int | None]] = {}
        for key in ("macro_f1", "roc_auc", "ece", "coverage", "selective_accuracy"):
            b_val = base_summary.get(key)
            c_val = cand_summary.get(key)
            delta = round(c_val - b_val, 6) if b_val is not None and c_val is not None else None
            file_metrics[key] = {"baseline": b_val, "candidate": c_val, "delta": delta}
        metrics[fname] = file_metrics

    cand_probe = _read_json_dict(cand_dir / "probe_report.json")
    base_probe = _read_json_dict(base_dir / "probe_report.json")
    if cand_probe is not None or base_probe is not None:
        b_dec = (
            int(base_probe["decisive_correct_count"])
            if base_probe and isinstance(base_probe.get("decisive_correct_count"), int)
            else None
        )
        c_dec = (
            int(cand_probe["decisive_correct_count"])
            if cand_probe and isinstance(cand_probe.get("decisive_correct_count"), int)
            else None
        )
        b_tot = (
            int(base_probe["total_cases"])
            if base_probe and isinstance(base_probe.get("total_cases"), int)
            else None
        )
        c_tot = (
            int(cand_probe["total_cases"])
            if cand_probe and isinstance(cand_probe.get("total_cases"), int)
            else None
        )
        metrics["probe_report.json"] = {
            "decisive_correct_count": {
                "baseline": b_dec,
                "candidate": c_dec,
                "delta": (c_dec - b_dec) if b_dec is not None and c_dec is not None else None,
            },
            "total_cases": {
                "baseline": b_tot,
                "candidate": c_tot,
                "delta": (c_tot - b_tot) if b_tot is not None and c_tot is not None else None,
            },
        }

    gates: list[dict[str, Any]] = []

    # Gate 1: eval_test macro_f1 improves by >= 0.01
    if "eval_test.json" not in shared_summaries:
        gates.append(
            {
                "name": "eval_test_macro_f1_improvement",
                "passed": False,
                "detail": "eval_test.json missing in candidate or baseline directory.",
            }
        )
    else:
        b_f1 = shared_summaries["eval_test.json"][0].get("macro_f1")
        c_f1 = shared_summaries["eval_test.json"][1].get("macro_f1")
        if b_f1 is None or c_f1 is None:
            gates.append(
                {
                    "name": "eval_test_macro_f1_improvement",
                    "passed": False,
                    "detail": "macro_f1 missing in eval_test.json.",
                }
            )
        else:
            gain = c_f1 - b_f1
            gates.append(
                {
                    "name": "eval_test_macro_f1_improvement",
                    "passed": gain + 1e-9 >= _MIN_EVAL_MACRO_F1_GAIN,
                    "detail": (
                        f"candidate={c_f1:.4f}, baseline={b_f1:.4f}, "
                        f"delta={gain:+.4f} (min +{_MIN_EVAL_MACRO_F1_GAIN:.2f})"
                    ),
                }
            )

    # Gate 2: No >0.005 regression on macro_f1 or roc_auc across shared eval files
    regressions: list[str] = []
    missing_pairs: list[str] = []
    checked_pairs = 0
    for fname, (b_sum, c_sum) in shared_summaries.items():
        for metric_name in ("macro_f1", "roc_auc"):
            b_val = b_sum.get(metric_name)
            c_val = c_sum.get(metric_name)
            if b_val is None or c_val is None:
                missing_pairs.append(f"{fname}:{metric_name}")
                continue
            checked_pairs += 1
            delta = c_val - b_val
            if delta < -_MAX_EVAL_REGRESSION - 1e-9:
                regressions.append(f"{fname}:{metric_name} ({delta:+.4f})")

    if regressions:
        gates.append(
            {
                "name": "no_split_regression",
                "passed": False,
                "detail": "Regressed > 0.005: " + ", ".join(regressions),
            }
        )
    elif checked_pairs == 0 or missing_pairs:
        gates.append(
            {
                "name": "no_split_regression",
                "passed": None,
                "detail": (
                    "Missing metric(s): " + ", ".join(missing_pairs)
                    if missing_pairs
                    else "No shared eval files found."
                ),
            }
        )
    else:
        gates.append(
            {
                "name": "no_split_regression",
                "passed": True,
                "detail": (
                    f"All {checked_pairs} shared macro_f1/roc_auc comparisons "
                    f"within -{_MAX_EVAL_REGRESSION:.3f}."
                ),
            }
        )

    # Gate 3: Candidate eval_test ece <= 0.10
    cand_eval_test = _read_json_dict(cand_dir / "eval_test.json")
    cand_ece = _extract_eval_summary(cand_eval_test)["ece"] if cand_eval_test else None
    if cand_ece is None:
        gates.append(
            {
                "name": "candidate_ece_calibrated",
                "passed": False,
                "detail": "Candidate eval_test.json or ece missing.",
            }
        )
    else:
        gates.append(
            {
                "name": "candidate_ece_calibrated",
                "passed": cand_ece <= _MAX_CALIBRATED_ECE + 1e-9,
                "detail": f"candidate_ece={cand_ece:.4f} (max {_MAX_CALIBRATED_ECE:.2f})",
            }
        )

    # Gate 4: Probe decisive_correct_count >= baseline
    c_dec_val = (
        int(cand_probe["decisive_correct_count"])
        if cand_probe and isinstance(cand_probe.get("decisive_correct_count"), int)
        else None
    )
    b_dec_val = (
        int(base_probe["decisive_correct_count"])
        if base_probe and isinstance(base_probe.get("decisive_correct_count"), int)
        else None
    )
    if c_dec_val is None or b_dec_val is None:
        gates.append(
            {
                "name": "probe_non_regression",
                "passed": False,
                "detail": (
                    "Candidate probe_report.json missing decisive_correct_count."
                    if c_dec_val is None
                    else "Baseline probe_report.json missing decisive_correct_count."
                ),
            }
        )
    else:
        gates.append(
            {
                "name": "probe_non_regression",
                "passed": c_dec_val >= b_dec_val,
                "detail": f"candidate={c_dec_val}, baseline={b_dec_val}",
            }
        )

    recommend_promotion = all(g["passed"] is not False for g in gates) and all(
        gates[idx]["passed"] is True for idx in (0, 2, 3)
    )
    return {
        "candidate_model_id": _resolve_model_id(cand_dir, cand_dir.name),
        "baseline_model_id": _resolve_model_id(base_dir, base_dir.name),
        "metrics": metrics,
        "gates": gates,
        "recommend_promotion": recommend_promotion,
    }


def render_promotion_markdown(check: dict[str, Any]) -> str:
    """Render promotion check metrics and gates as a readable Markdown report."""
    status = "RECOMMENDED" if check.get("recommend_promotion") else "NOT RECOMMENDED"
    lines = [
        (
            f"# Promotion Check: `{check.get('candidate_model_id')}` "
            f"vs `{check.get('baseline_model_id')}`"
        ),
        "",
        f"- **Decision**: **{status}** (`recommend_promotion={check.get('recommend_promotion')}`)",
        "",
        "## Metrics Comparison",
        "",
        "| Artifact | Metric | Baseline | Candidate | Delta |",
        "| --- | --- | --- | --- | --- |",
    ]
    metrics = check.get("metrics") or {}
    for fname, file_metrics in metrics.items():
        if not isinstance(file_metrics, dict):
            continue
        for metric_name, vals in file_metrics.items():
            b_val = vals.get("baseline")
            c_val = vals.get("candidate")
            d_val = vals.get("delta")
            b_str = (
                f"{b_val:.4f}"
                if isinstance(b_val, float)
                else (str(b_val) if b_val is not None else "n/a")
            )
            c_str = (
                f"{c_val:.4f}"
                if isinstance(c_val, float)
                else (str(c_val) if c_val is not None else "n/a")
            )
            if isinstance(d_val, float):
                d_str = f"{d_val:+.4f}"
            elif isinstance(d_val, int):
                d_str = f"{d_val:+d}"
            else:
                d_str = "n/a"
            lines.append(f"| `{fname}` | `{metric_name}` | {b_str} | {c_str} | {d_str} |")

    lines.extend(
        [
            "",
            "## Promotion Gates",
            "",
            "| Gate | Status | Detail |",
            "| --- | --- | --- |",
        ]
    )
    for gate in check.get("gates") or []:
        passed = gate.get("passed")
        badge = "PASS" if passed is True else ("SKIP/UNKNOWN" if passed is None else "FAIL")
        lines.append(f"| `{gate.get('name')}` | {badge} | {gate.get('detail')} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Run full v4 NLP dataset build, GPU training, calibration, multi-split eval, and probe."""
    import torch

    from ai.base.registry import sha256_file
    from ai.nlp.evaluation.evaluate import evaluate_model
    from ai.nlp.models.loader import find_weights_file
    from ai.nlp.training.calibrate import calibrate_model
    from ai.nlp.training.config import load_training_config
    from ai.nlp.training.prepare_commercial_v4_dataset import (
        build_commercial_v4_dataset,
    )
    from ai.nlp.training.prepare_strong_v3_dataset import build_strong_v4_dataset
    from ai.nlp.training.prepare_v2_dataset import build_combined_v2_dataset
    from ai.nlp.training.train_classifier import train_from_config
    from scripts.benchmark_nlp_probe import render_probe_markdown, run_probe_benchmark

    parser = argparse.ArgumentParser(description="Turnkey Colab GPU NLP v4 training runner.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT
        / "ai"
        / "nlp"
        / "training"
        / "configs"
        / "credibility_commercial_v4_deberta_gpu.yaml",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--liar2-per-class", type=int, default=3500)
    parser.add_argument("--pubhealth-per-class", type=int, default=2400)
    parser.add_argument("--intel-per-class", type=int, default=1800)
    parser.add_argument("--debias-per-class", type=int, default=350)
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=REPO_ROOT / "datasets" / "benchmarks",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Optional baseline artifact directory to run promotion comparison against.",
    )
    parser.add_argument("--skip-dataset-prep", action="store_true")
    parser.add_argument("--hf-repo", type=str, default=os.getenv("NLP_MODEL_HF_REPO", "").strip())
    parser.add_argument(
        "--hf-token",
        type=str,
        default=(os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip(),
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional output directory (e.g. Google Drive path) to copy trained artifacts into.",
    )
    args = parser.parse_args()

    print(
        f"PyTorch {torch.__version__} | cuda_available={torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " [CPU SLOW!]")
    )
    if not torch.cuda.is_available():
        print(
            "WARNING: Running without CUDA GPU. Select 'T4 GPU' in Colab Runtime for fast training."
        )

    if not args.skip_dataset_prep:
        if "commercial" in str(args.config).lower():
            liar2_valid_bm = args.benchmarks_dir / "nlp_independent" / "liar2_valid.tsv"
            liar2_test_bm = args.benchmarks_dir / "nlp_independent" / "liar2_test.tsv"
            if not (liar2_valid_bm.is_file() and liar2_test_bm.is_file()):
                raise SystemExit(
                    f"Missing LIAR2 held-out splits under "
                    f"'{args.benchmarks_dir / 'nlp_independent'}'. "
                    "Sync datasets/benchmarks/nlp_independent from Google Drive; commercial runs "
                    "must not rebuild LIAR2 held-out from the non-commercial combined_v2 corpus."
                )
            print("Step 1/6: Building strictly commercial v4 NLP dataset...")
            ds_dir = build_commercial_v4_dataset(
                output_dir=REPO_ROOT / "datasets" / "processed" / "credibility_commercial_v4_gpu",
                benchmarks_dir=args.benchmarks_dir,
                liar2_per_class=args.liar2_per_class,
                pubhealth_per_class=args.pubhealth_per_class,
                intel_per_class=args.intel_per_class,
                debias_per_class_per_source=args.debias_per_class,
            )
        else:
            print("Step 1/6: Ensuring base corpora and building bidirectional v4 dataset...")
            combined_dir = REPO_ROOT / "datasets" / "raw" / "combined_v2"
            if not (combined_dir / "train.tsv").is_file():
                build_combined_v2_dataset(output_dir=combined_dir)
            liar2_train = REPO_ROOT / "datasets" / "processed" / "liar2_commercial" / "train.tsv"
            _ensure_liar2_train(liar2_train)
            liar2_valid_bm = (
                REPO_ROOT / "datasets" / "benchmarks" / "nlp_independent" / "liar2_valid.tsv"
            )
            liar2_test_bm = (
                REPO_ROOT / "datasets" / "benchmarks" / "nlp_independent" / "liar2_test.tsv"
            )
            if not (liar2_valid_bm.is_file() and liar2_test_bm.is_file()):
                from scripts.build_evaluation_suites import fetch_hf_liar2_heldout

                fetch_hf_liar2_heldout()
            ds_dir = build_strong_v4_dataset()
        print(f"Dataset ready at {ds_dir}")
        print((ds_dir / "dataset_audit.json").read_text(encoding="utf-8"))

    cfg = load_training_config(args.config)
    print(f"Step 2/6: Fine-tuning {cfg.base_model} -> {cfg.model_id}...")
    model_dir = train_from_config(
        cfg,
        epochs=args.epochs,
        max_train_examples=args.max_train_examples,
    )

    print("Step 3/6: Fitting temperature calibration on balanced validation split...")
    cal_path = calibrate_model(model_dir, cfg, split="valid")
    print(cal_path.read_text(encoding="utf-8"))

    print("Step 4/6: Evaluating combined_v2 test split (@ confidence threshold 0.50)...")
    _, eval_md = evaluate_model(model_dir, cfg, split="test", threshold=0.50)
    print(eval_md.read_text(encoding="utf-8"))

    liar2_test = REPO_ROOT / "datasets" / "benchmarks" / "nlp_independent" / "liar2_test.tsv"
    if liar2_test.is_file():
        print("Step 5/6: Evaluating independent LIAR2 held-out test split...")
        liar2_cfg = cfg.model_copy(
            update={
                "dataset": cfg.dataset.model_copy(
                    update={
                        "test_path": liar2_test,
                        "id_field": None,
                        "split_field": None,
                        "source_dataset": "liar2_test",
                    }
                )
            }
        )
        _, liar2_md = evaluate_model(
            model_dir,
            liar2_cfg,
            split="test",
            threshold=0.50,
            output_path=model_dir / "eval_liar2_test.json",
        )
        print(liar2_md.read_text(encoding="utf-8"))
    else:
        print("Step 5/6: Skipping independent LIAR2 test split (file not found).")

    pubhealth_test = (
        REPO_ROOT / "datasets" / "benchmarks" / "nlp_independent" / "pubhealth_test.tsv"
    )
    if pubhealth_test.is_file():
        print("Step 5b/6: Evaluating independent PubHealth (MIT) held-out test split...")
        ph_cfg = cfg.model_copy(
            update={
                "dataset": cfg.dataset.model_copy(
                    update={
                        "test_path": pubhealth_test,
                        "id_field": None,
                        "split_field": None,
                        "source_dataset": "pubhealth_test",
                    }
                )
            }
        )
        _, ph_md = evaluate_model(
            model_dir,
            ph_cfg,
            split="test",
            threshold=0.50,
            output_path=model_dir / "eval_pubhealth_test.json",
        )
        print(ph_md.read_text(encoding="utf-8"))

    print("Step 6/6: Running 7-case real-world & hoax verification probe benchmark...")
    probe = run_probe_benchmark(model_dir=model_dir, threshold=0.50)
    probe_md = render_probe_markdown(probe)
    (model_dir / "probe_report.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    (model_dir / "probe_report.md").write_text(probe_md, encoding="utf-8")
    print(probe_md)

    audit_data: dict[str, Any] | None = None
    if cfg.dataset.train_path is not None:
        raw_train_path = Path(cfg.dataset.train_path)
        resolved_train_path = (
            raw_train_path if raw_train_path.is_absolute() else (REPO_ROOT / raw_train_path)
        )
        audit_src = resolved_train_path.parent / "dataset_audit.json"
        if audit_src.is_file():
            shutil.copy2(audit_src, model_dir / "dataset_audit.json")
            audit_data = _read_json_dict(model_dir / "dataset_audit.json")

    if args.baseline_dir is not None and args.baseline_dir.is_dir():
        promotion = build_promotion_check(model_dir, args.baseline_dir.expanduser().resolve())
        promotion_md = render_promotion_markdown(promotion)
        (model_dir / "promotion_check.json").write_text(
            json.dumps(promotion, indent=2),
            encoding="utf-8",
        )
        (model_dir / "promotion_check.md").write_text(promotion_md, encoding="utf-8")
        print(promotion_md)

    weights = find_weights_file(model_dir)
    if weights is None:
        raise FileNotFoundError(f"Expected trained weights file in {model_dir}.")
    weights_sha = sha256_file(weights)
    commercial_ok = bool(
        audit_data
        and audit_data.get("commercial_license_verified") is True
        and "commercial" in cfg.model_id
    )
    print("\n=== Registry Snippet for model_artifacts/registry.yaml ===")
    print(
        f"  nlp_credibility:\n"
        f"    model_id: {cfg.model_id}\n"
        f"    version: {cfg.version}\n"
        f"    task: credibility\n"
        f"    runtime: pytorch\n"
        f"    path: nlp/{cfg.model_id}\n"
        f"    weights_sha256: {weights_sha}\n"
        f"    base_model: {cfg.base_model}\n"
        f"    is_baseline: false\n"
        f"    calibrated: true\n"
        f"    license: {cfg.license}\n"
        f"    commercial_use_approved: {'true' if commercial_ok else 'false'}"
    )
    print(
        "Note: commercial_use_approved: true still requires explicit rights-review sign-off "
        "(docs/RIGHTS_REVIEW.md) and passing --commercial-nlp-credibility during registration."
    )

    if args.save_dir is not None:
        save_target = args.save_dir.expanduser().resolve()
        save_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model_dir, save_target, dirs_exist_ok=True)
        print(f"\nCopied trained checkpoint and evaluation reports to: {save_target}")

    if args.hf_repo:
        print(f"\nUploading trained checkpoint to Hugging Face Hub repo '{args.hf_repo}'...")
        repo_url = _upload_to_hf(model_dir, args.hf_repo, args.hf_token or None)
        print(f"Uploaded to: {repo_url}")


if __name__ == "__main__":
    main()
