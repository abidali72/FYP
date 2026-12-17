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
    ]
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=hf_repo,
        repo_type="model",
        allow_patterns=allow_patterns,
        commit_message="Upload calibrated sentilliQ v4 DeBERTa-v3-base NLP credibility checkpoint",
    )
    return f"https://huggingface.co/{hf_repo}"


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
        / "credibility_strong_v4_deberta_gpu.yaml",
    )
    parser.add_argument("--epochs", type=int, default=None)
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
            print("Step 1/6: Building strictly commercial v4 NLP dataset...")
            ds_dir = build_commercial_v4_dataset(
                output_dir=REPO_ROOT / "datasets" / "processed" / "credibility_commercial_v4_gpu",
                liar2_per_class=3500,
                pubhealth_per_class=2400,
                intel_per_class=1800,
                debias_per_class_per_source=350,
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
    model_dir = train_from_config(cfg, epochs=args.epochs)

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

    weights = find_weights_file(model_dir)
    if weights is None:
        raise FileNotFoundError(f"Expected trained weights file in {model_dir}.")
    weights_sha = sha256_file(weights)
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
        f"    commercial_use_approved: false"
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
