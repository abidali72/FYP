"""End-to-end Google Colab GPU pipeline for commercial 3-way NLP media bias classification."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _upload_to_hf(model_dir: Path, hf_repo: str, hf_token: str | None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    allow_patterns = [
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "tokenizer*",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "model_card.json",
        "training_log.json",
        "calibration.json",
        "eval_*.json",
        "eval_*.md",
        "dataset_audit.json",
    ]
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=hf_repo,
        repo_type="model",
        allow_patterns=allow_patterns,
        commit_message="Upload calibrated sentilliQ commercial media-bias classifier checkpoint",
    )
    return f"https://huggingface.co/{hf_repo}"


def main() -> None:
    """Build Apache-2.0 media-bias splits, fine-tune, calibrate, evaluate, and export artifacts."""
    import torch

    from ai.base.registry import sha256_file
    from ai.nlp.evaluation.evaluate import evaluate_model
    from ai.nlp.models.loader import find_weights_file
    from ai.nlp.training.calibrate import calibrate_model
    from ai.nlp.training.config import load_training_config
    from ai.nlp.training.prepare_commercial_media_bias_dataset import (
        build_commercial_media_bias_dataset,
    )
    from ai.nlp.training.train_classifier import train_from_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT
        / "ai"
        / "nlp"
        / "training"
        / "configs"
        / "media_bias_commercial_v1_distilroberta_gpu.yaml",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--train-per-class", type=int, default=4500)
    parser.add_argument("--valid-per-class", type=int, default=600)
    parser.add_argument("--test-per-class", type=int, default=400)
    parser.add_argument("--skip-dataset-prep", action="store_true")
    parser.add_argument(
        "--hf-repo", type=str, default=os.getenv("NLP_MEDIA_BIAS_HF_REPO", "").strip()
    )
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
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " [CPU]")
    )

    cfg = load_training_config(args.config)
    if not args.skip_dataset_prep:
        print("Step 1/4: Building Apache-2.0 3-way media bias splits...")
        raw_train = Path(cfg.dataset.train_path) if cfg.dataset.train_path else None
        out_dir = (
            raw_train.parent
            if (raw_train is not None and raw_train.is_absolute())
            else (
                (REPO_ROOT / raw_train).parent
                if raw_train is not None
                else REPO_ROOT / "datasets" / "processed" / "media_bias_commercial_v1"
            )
        )
        ds_dir = build_commercial_media_bias_dataset(
            output_dir=out_dir,
            train_per_class=args.train_per_class,
            valid_per_class=args.valid_per_class,
            test_per_class=args.test_per_class,
            seed=cfg.seed,
        )
        print((ds_dir / "dataset_audit.json").read_text(encoding="utf-8"))

    print(f"Step 2/4: Fine-tuning {cfg.base_model} -> {cfg.model_id}...")
    model_dir = train_from_config(
        cfg,
        epochs=args.epochs,
        max_train_examples=args.max_train_examples,
    )

    print("Step 3/4: Fitting temperature calibration on media-source-disjoint valid split...")
    cal_path = calibrate_model(model_dir, cfg, split="valid")
    print(cal_path.read_text(encoding="utf-8"))

    print("Step 4/4: Evaluating on held-out test split...")
    _, eval_md = evaluate_model(model_dir, cfg, split="test", threshold=0.50)
    print(eval_md.read_text(encoding="utf-8"))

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
        f"  nlp_media_bias:\n"
        f"    model_id: {cfg.model_id}\n"
        f"    version: {cfg.version}\n"
        f"    task: media_bias\n"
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
        "Note: commercial_use_approved: true requires updating docs/RIGHTS_REVIEW.md "
        "and passing --commercial-nlp-media-bias during registration."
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
