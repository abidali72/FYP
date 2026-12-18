"""End-to-end Google Colab GPU pipeline (v4): dataset prep, train, calibrate, and eval."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ai.nlp.training.config import TrainingConfig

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
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float) and 0 <= value <= 1:
        return float(value)
    return None


def _extract_eval_summary(data: dict[str, Any]) -> dict[str, float | None]:
    polarity = data.get("polarity_metrics")
    macro_f1 = _as_float(polarity.get("macro_f1")) if isinstance(polarity, dict) else None
    length_gated = data.get("length_gated_selective") or {}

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
        "length_gated_coverage": _as_float(length_gated.get("coverage"))
        if isinstance(length_gated, dict)
        else None,
        "length_gated_accuracy": _as_float(length_gated.get("selective_accuracy"))
        if isinstance(length_gated, dict)
        else None,
        "selective_accuracy": selective_accuracy,
    }


def _resolve_model_id(artifact_dir: Path, default_name: str) -> str:
    for fname in (*_EVAL_FILES_FOR_PROMOTION, "probe_report.json", "model_card.json"):
        payload = _read_json_dict(artifact_dir / fname)
        if payload and isinstance(payload.get("model_id"), str) and payload["model_id"].strip():
            return payload["model_id"].strip()
    return default_name


def _comparison_issue(
    baseline: dict[str, Any] | None, candidate: dict[str, Any] | None, *, probe: bool = False
) -> str | None:
    """Require the same nonempty multiset and decision policy before computing any delta."""
    if baseline is None or candidate is None:
        return "Missing or unreadable report in baseline or candidate."
    count_key = "total_cases" if probe else "samples"
    for name, data in (("baseline", baseline), ("candidate", candidate)):
        digest = data.get("samples_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return f"Missing or invalid {name} samples_sha256. Re-evaluate both checkpoints."
        count = data.get(count_key)
        if type(count) is not int or count <= 0:
            return f"Invalid {name} {count_key}."
        threshold = _as_float(data.get("threshold"))
        if threshold is None or not 0.50 <= threshold <= 0.99:
            return f"Invalid {name} confidence threshold."
        if probe:
            correct, decisive = data.get("decisive_correct_count"), data.get("decisive_count")
            uncertain = data.get("uncertain_count")
            if (
                type(correct) is not int
                or type(decisive) is not int
                or not (0 <= correct <= decisive <= count)
                or type(uncertain) is not int
                or uncertain + decisive != count
            ):
                return f"Invalid {name} probe counts or missing predictions."
        elif data.get("task") != "credibility" or data.get("split") != "test":
            return f"Expected a credibility test split for {name}."
    if not probe and baseline.get("label_polarity") != candidate.get("label_polarity"):
        return "Different label polarity mappings."
    for field in (count_key, "samples_sha256", "threshold"):
        if baseline[field] != candidate[field]:
            return f"Different {field} in baseline and candidate."
    return None


def build_promotion_check(candidate_dir: Path, baseline_dir: Path) -> dict[str, Any]:
    """Compare verified report pairs only. An incomparable split blocks promotion."""
    cand_dir = Path(candidate_dir).resolve()
    base_dir = Path(baseline_dir).resolve()
    metrics: dict[str, dict[str, dict[str, float | int | None]]] = {}
    incomparable: dict[str, str] = {}
    matched: dict[str, dict[str, Any]] = {}
    gates: list[dict[str, Any]] = []
    regressions: list[str] = []
    missing: list[str] = []

    identities: dict[str, tuple[Any, ...]] = {}
    for fname in (*_EVAL_FILES_FOR_PROMOTION, "probe_report.json"):
        if fname in _EVAL_FILES_FOR_PROMOTION[1:] and not any(
            (directory / fname).exists() for directory in (cand_dir, base_dir)
        ):
            continue
        candidate = _read_json_dict(cand_dir / fname)
        baseline = _read_json_dict(base_dir / fname)
        probe = fname == "probe_report.json"
        issue = _comparison_issue(baseline, candidate, probe=probe)
        if issue:
            incomparable[fname] = issue
            continue
        assert baseline is not None and candidate is not None
        for name, data in (("baseline", baseline), ("candidate", candidate)):
            identity = (
                data.get("model_id"),
                data.get("version"),
                data.get("weights_sha256"),
                data.get("temperature"),
                data["threshold"],
            )
            if identity != identities.setdefault(name, identity):
                incomparable[fname] = f"Different {name} checkpoint or threshold across reports."
                break
        if fname in incomparable:
            continue
        matched[fname] = {
            "samples": baseline["total_cases" if probe else "samples"],
            "samples_sha256": baseline["samples_sha256"],
            "threshold": baseline["threshold"],
        }
        if probe:
            b_summary = _probe_summary(baseline)
            c_summary = _probe_summary(candidate)
        else:
            b_summary = _extract_eval_summary(baseline)
            c_summary = _extract_eval_summary(candidate)
        metrics[fname] = {}
        for key, b_val in b_summary.items():
            c_val = c_summary[key]
            delta = c_val - b_val if b_val is not None and c_val is not None else None
            metrics[fname][key] = {
                "baseline": b_val,
                "candidate": c_val,
                "delta": round(delta, 6) if delta is not None else None,
            }
            if key in ("macro_f1", "roc_auc"):
                if delta is None:
                    missing.append(f"{fname}:{key}")
                elif delta < -_MAX_EVAL_REGRESSION - 1e-9:
                    regressions.append(f"{fname}:{key} ({delta:+.4f})")

    primary = metrics.get("eval_test.json", {})
    gain = primary.get("macro_f1", {}).get("delta")
    ece = primary.get("ece", {}).get("candidate")
    probes = metrics.get("probe_report.json", {})
    correct = probes.get("decisive_correct_count", {}).get("delta")
    wrong = probes.get("decisive_wrong_count", {}).get("delta")

    gates.append(
        {
            "name": "comparable_inputs",
            "passed": not incomparable,
            "detail": " / ".join(f"{f} incomparable: {why}" for f, why in incomparable.items())
            or "Matched evaluated inputs, labels, sample counts and confidence thresholds.",
        }
    )
    gates.append(
        {
            "name": "eval_test_macro_f1_improvement",
            "passed": gain is not None and gain + 1e-9 >= _MIN_EVAL_MACRO_F1_GAIN,
            "detail": f"Delta {gain:+.4f} (min +{_MIN_EVAL_MACRO_F1_GAIN:.2f})"
            if gain is not None
            else "No comparable test macro-F1.",
        }
    )
    gates.append(
        {
            "name": "no_split_regression",
            "passed": bool(primary) and not regressions and not missing and not incomparable,
            "detail": " / ".join([*regressions, *missing, *incomparable])
            or f"All matched splits within -{_MAX_EVAL_REGRESSION:.3f}.",
        }
    )
    gates.append(
        {
            "name": "candidate_ece_calibrated",
            "passed": ece is not None and ece <= _MAX_CALIBRATED_ECE + 1e-9,
            "detail": f"Candidate ECE {ece:.4f} (max {_MAX_CALIBRATED_ECE:.2f})"
            if ece is not None
            else "No comparable test ECE.",
        }
    )
    gates.append(
        {
            "name": "probe_non_regression",
            "passed": correct is not None and wrong is not None and correct >= 0 and wrong <= 0,
            "detail": f"Decisive correct delta {correct:+d}, decisive wrong delta {wrong:+d}."
            if correct is not None and wrong is not None
            else "No comparable probe counts.",
        }
    )
    return {
        "candidate_model_id": _resolve_model_id(cand_dir, cand_dir.name),
        "baseline_model_id": _resolve_model_id(base_dir, base_dir.name),
        "matched": matched,
        "incomparable": incomparable,
        "metrics": metrics,
        "gates": gates,
        "recommend_promotion": all(g["passed"] for g in gates),
    }


def _probe_summary(data: dict[str, Any]) -> dict[str, int]:
    return {
        "decisive_correct_count": data["decisive_correct_count"],
        "decisive_wrong_count": data["decisive_count"] - data["decisive_correct_count"],
        "uncertain_count": data["uncertain_count"],
        "total_cases": data["total_cases"],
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
        *(
            f"- `{name}` matched {split['samples']} pairs at {split['threshold']} "
            f"(`{split['samples_sha256']}`)"
            for name, split in check.get("matched", {}).items()
        ),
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


def _test_configs(config: TrainingConfig, benchmarks_dir: Path) -> dict[str, TrainingConfig]:
    """Use the configured test split and any independent benchmarks present locally."""
    configs = {"eval_test.json": config}
    for name in ("liar2", "pubhealth"):
        path = benchmarks_dir.resolve() / "nlp_independent" / f"{name}_test.tsv"
        if not path.is_file():
            continue
        dataset = config.dataset.model_copy(
            update={
                "test_path": path,
                "id_field": None,
                "split_field": None,
                "source_dataset": f"{name}_test",
            }
        )
        configs[f"eval_{name}_test.json"] = config.model_copy(update={"dataset": dataset})
    return configs


def _write_probe(model_dir: Path, output_dir: Path) -> None:
    from scripts.benchmark_nlp_probe import render_probe_markdown, run_probe_benchmark

    probe = run_probe_benchmark(model_dir=model_dir, threshold=0.50)
    probe_md = render_probe_markdown(probe)
    (output_dir / "probe_report.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    (output_dir / "probe_report.md").write_text(probe_md, encoding="utf-8")
    print(probe_md)


def _write_promotion(candidate: Path, baseline: Path, output: Path) -> None:
    promotion = build_promotion_check(candidate, baseline)
    markdown = render_promotion_markdown(promotion)
    (output / "promotion_check.json").write_text(json.dumps(promotion, indent=2), encoding="utf-8")
    (output / "promotion_check.md").write_text(markdown, encoding="utf-8")
    print(markdown)


def _compare_checkpoints(args: argparse.Namespace) -> None:
    """Evaluate local checkpoints on the baseline tests minus overlaps with either model."""
    from ai.nlp.datasets.splits import text_fingerprint
    from ai.nlp.evaluation.evaluate import evaluate_model
    from ai.nlp.models.loader import find_weights_file
    from ai.nlp.models.model_card import NLPModelCard
    from ai.nlp.training.config import load_training_config, resolve_repo_path
    from ai.nlp.training.dataset_loader import load_training_splits

    out = args.save_dir.expanduser().resolve()
    candidate = load_training_config(args.config)
    baseline = load_training_config(args.baseline_config)
    checkpoints = (
        ("baseline", args.baseline_dir, baseline, args.baseline_sha256),
        ("candidate", args.compare_only, candidate, args.candidate_sha256),
    )
    if candidate.label_polarity != baseline.label_polarity:
        raise SystemExit("Both checkpoints must use the same credibility label mapping.")
    missing = []
    for role, directory, config, digest in checkpoints:
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit(f"Expected a trusted SHA-256 for {role} weights.")
        card = NLPModelCard.load(directory)
        if (card.task, card.model_id, card.version) != (
            "credibility",
            config.model_id,
            config.version,
        ):
            raise SystemExit(f"Provide the original credibility training config for {role}.")
        if find_weights_file(directory) is None:
            missing.append(f"{role} weights in {directory}")
        for path in (
            config.dataset.train_path,
            config.dataset.valid_path,
            config.dataset.test_path if role == "baseline" else None,
        ):
            if path is not None and not resolve_repo_path(path).is_file():
                missing.append(str(path))
    if missing:
        raise SystemExit("Missing local comparison inputs:\n  " + "\n  ".join(missing))

    training = load_training_splits(candidate, include_test=False)
    if not training.train or not training.valid:
        raise SystemExit("Cannot check candidate training or validation overlap on empty data.")
    seen = {
        text_fingerprint(row.text) for split in (training.train, training.valid) for row in split
    }
    # A fresh directory prevents an earlier run's optional splits influencing this gate.
    out.mkdir(parents=True, exist_ok=False)
    for filename, config in _test_configs(baseline, args.benchmarks_dir).items():
        splits = load_training_splits(config)
        if not splits.train or not splits.valid:
            raise SystemExit("Cannot check baseline training or validation overlap on empty data.")
        examples = [row for row in splits.test if text_fingerprint(row.text) not in seen]
        if not examples:
            raise SystemExit(f"No jointly held-out examples remain in {filename}.")
        print(f"{filename}: kept {len(examples)} of {len(splits.test)} clean baseline samples.")
        for role, directory, model_config, digest in checkpoints:
            evaluate_model(
                directory,
                model_config,
                examples=examples,
                expected_sha256=digest,
                output_path=out / role / filename,
            )
    for role, directory, _, _ in checkpoints:
        _write_probe(directory, out / role)
    _write_promotion(out / "candidate", out / "baseline", out)


def main() -> None:
    """Run the v4 pipeline or compare local checkpoints without training or publishing."""
    parser = argparse.ArgumentParser(description="Turnkey Colab GPU NLP v4 training runner.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-reports",
        type=Path,
        metavar="CANDIDATE_DIR",
        help="Check existing reports against --baseline-dir and exit without loading models.",
    )
    mode.add_argument(
        "--compare-only",
        type=Path,
        metavar="CANDIDATE_DIR",
        help="Evaluate two local checkpoints on shared held-out examples and exit.",
    )
    parser.add_argument("--baseline-config", type=Path, help="Original baseline training YAML.")
    parser.add_argument("--baseline-sha256", help="Trusted baseline weights SHA-256.")
    parser.add_argument("--candidate-sha256", help="Trusted candidate weights SHA-256.")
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
    if not args.compare_only and (
        args.candidate_sha256 or args.baseline_sha256 or args.baseline_config
    ):
        parser.error(
            "Use --compare-only CANDIDATE_DIR with checkpoint hashes and --baseline-config."
        )
    if args.compare_only or args.check_reports:
        if not args.baseline_dir:
            parser.error("Comparison requires --baseline-dir.")
        if args.check_reports:
            print(
                render_promotion_markdown(
                    build_promotion_check(args.check_reports, args.baseline_dir)
                )
            )
            return
        if not (
            args.save_dir
            and args.baseline_config
            and args.baseline_sha256
            and args.candidate_sha256
        ):
            parser.error(
                "--compare-only requires --save-dir, --baseline-config, "
                "--baseline-sha256 and --candidate-sha256."
            )
        _compare_checkpoints(args)
        return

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

    print("Steps 4-5/6: Evaluating configured and independent test splits at 0.50...")
    for name, test_cfg in _test_configs(cfg, args.benchmarks_dir).items():
        _, eval_md = evaluate_model(model_dir, test_cfg, output_path=model_dir / name)
        print(eval_md.read_text(encoding="utf-8"))

    print("Step 6/6: Running the fixed seven-case credibility probe...")
    _write_probe(model_dir, model_dir)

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

    if args.baseline_dir is not None:
        _write_promotion(model_dir, args.baseline_dir.expanduser().resolve(), model_dir)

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
