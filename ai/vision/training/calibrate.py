"""Post-hoc temperature scaling calibration CLI minimizing validation NLL."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ai.vision.evaluation.metrics import (
    expected_calibration_error,
    negative_log_likelihood,
)
from ai.vision.models.loader import build_torchvision_backbone, find_vision_weights_file
from ai.vision.models.model_card import VisionModelCard
from ai.vision.preprocessing.image import preprocess_rgb_batch
from ai.vision.training.config import VisionTrainingConfig, load_vision_training_config
from ai.vision.training.datasets import load_rgb_for_training, load_vision_manifest


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def calibrate_vision_model(
    model_dir: Path,
    config: VisionTrainingConfig,
    *,
    split: Literal["valid", "test"] = "valid",
) -> Path:
    """Fit scalar temperature on validation logits and update model_card.json."""
    import torch

    resolved_dir = Path(model_dir).resolve()
    card = VisionModelCard.load(resolved_dir)
    splits = load_vision_manifest(
        config.dataset.manifest_path,
        require_disjoint_groups=config.dataset.require_disjoint_groups,
        valid_labels=set(card.labels),
    )
    samples = splits[split]
    if not samples:
        raise ValueError(f"Calibration split '{split}' is empty.")

    label2id = {lbl: idx for idx, lbl in enumerate(card.labels)}
    y_true = [label2id[s.label] for s in samples]
    device = "cuda" if (config.device in ("cuda", "auto") and torch.cuda.is_available()) else "cpu"

    processor: Any = None
    if card.architecture == "hf_vit":
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        processor = AutoImageProcessor.from_pretrained(str(resolved_dir), local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(
            str(resolved_dir),
            local_files_only=True,
        )
    else:
        weights_file = find_vision_weights_file(resolved_dir)
        if weights_file is None:
            raise FileNotFoundError(f"No weights file found in '{resolved_dir}'.")
        model = build_torchvision_backbone(
            card.architecture,
            num_labels=len(card.labels),
            pretrained_imagenet_stem=False,
        )
        if weights_file.suffix == ".safetensors":
            from safetensors.torch import load_file

            state_dict = load_file(str(weights_file), device=device)
        else:
            state_dict = torch.load(str(weights_file), map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()

    logit_batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(samples), config.eval_batch_size):
            batch = samples[start : start + config.eval_batch_size]
            rgb_list = [load_rgb_for_training(s.image_path) for s in batch]
            if card.architecture == "hf_vit":
                from PIL import Image

                pil_imgs = [Image.fromarray(rgb, mode="RGB") for rgb in rgb_list]
                encoded = processor(images=pil_imgs, return_tensors="pt")
                moved = {k: v.to(device) if hasattr(v, "to") else v for k, v in encoded.items()}
                logits = model(**moved).logits.detach().cpu().numpy()
            else:
                tensor = preprocess_rgb_batch(
                    rgb_list,
                    input_size=card.input_size,
                    mean=card.mean,
                    std=card.std,
                ).to(device)
                logits = model(tensor).detach().cpu().numpy()
            logit_batches.append(logits)

    all_logits = np.concatenate(logit_batches, axis=0)
    probs_before = _softmax(all_logits)
    nll_before = negative_log_likelihood(y_true, probs_before)
    ece_before = expected_calibration_error(y_true, probs_before)

    # Avoid over-sharpening (T < 1.0) when validation accuracy is already near 100%,
    # which inflates out-of-domain ECE.
    min_temp_step = 10 if nll_before < 0.05 else 0
    candidates = [round(0.50 + 0.05 * step, 2) for step in range(min_temp_step, 91)]
    best_temp = 1.0
    best_nll = float("inf")
    for temp in candidates:
        scaled = _softmax(all_logits / temp)
        nll = negative_log_likelihood(y_true, scaled)
        if nll < best_nll:
            best_nll = nll
            best_temp = temp

    probs_after = _softmax(all_logits / best_temp)
    nll_after = negative_log_likelihood(y_true, probs_after)
    ece_after = expected_calibration_error(y_true, probs_after)

    auth_indices = {
        idx for idx, lbl in enumerate(card.labels) if card.label_polarity[lbl] == "authentic"
    }
    pos_indices = [
        idx for idx, lbl in enumerate(card.labels) if card.label_polarity[lbl] != "authentic"
    ]
    p_pos_after = [sum(float(row[i]) for i in pos_indices) for row in probs_after]
    auth_y = [i for i, yt in enumerate(y_true) if yt in auth_indices]
    pos_y = [i for i, yt in enumerate(y_true) if yt not in auth_indices]
    auth_recall = (
        round(sum(1 for i in auth_y if p_pos_after[i] < 0.5) / float(len(auth_y)), 6)
        if auth_y
        else None
    )
    auth_fpr = round(1.0 - auth_recall, 6) if auth_recall is not None else None
    pos_recall = (
        round(sum(1 for i in pos_y if p_pos_after[i] >= 0.5) / float(len(pos_y)), 6)
        if pos_y
        else None
    )

    updated = card.model_copy(update={"temperature": best_temp, "calibrated": True})
    updated.save(resolved_dir)

    report = {
        "model_id": card.model_id,
        "split": split,
        "samples": len(samples),
        "best_temperature": best_temp,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "authentic_recall_at_050": auth_recall,
        "authentic_fpr_at_050": auth_fpr,
        "positive_recall_at_050": pos_recall,
        "calibrated_at": datetime.now(UTC).isoformat(),
    }
    cal_path = resolved_dir / "calibration.json"
    cal_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return cal_path


def main() -> None:
    """CLI entrypoint for Vision temperature calibration."""
    parser = argparse.ArgumentParser(description="Calibrate Vision model temperature.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Trained model directory.")
    parser.add_argument("--config", type=Path, required=True, help="Training YAML config.")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    args = parser.parse_args()

    cfg = load_vision_training_config(args.config)
    cal_path = calibrate_vision_model(args.model_dir, cfg, split=args.split)
    print(f"Vision calibration complete. Report written to {cal_path}")


if __name__ == "__main__":
    main()
