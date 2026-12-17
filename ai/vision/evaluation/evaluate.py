"""Offline Vision evaluation CLI reporting image, video-pooled, and JPEG-QF slices."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ai.vision.evaluation.metrics import (
    binary_roc_auc,
    brier_score,
    classification_report,
    expected_calibration_error,
    group_video_predictions,
    negative_log_likelihood,
)
from ai.vision.models.loader import load_vision_classifier
from ai.vision.training.config import VisionTrainingConfig, load_vision_training_config
from ai.vision.training.datasets import (
    load_rgb_for_training,
    load_vision_manifest,
    recompress_jpeg_rgb,
)


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Vision Evaluation Report: `{report['model_id']}` ({report['split']})",
        "",
        f"- **Task**: {report['task']}",
        f"- **Samples**: {report['samples']}",
        f"- **Accuracy**: {report['raw_metrics']['accuracy']}",
        f"- **Macro-F1**: {report['raw_metrics']['macro_f1']}",
        f"- **ROC-AUC**: {report['roc_auc']}",
        f"- **ECE**: {report['ece']}",
        f"- **Brier Score**: {report['brier_score']}",
        f"- **NLL**: {report['nll']}",
    ]
    if "video_top_k_mean" in report:
        lines.append(
            f"- **Video-Level Macro-F1 (top_k_mean)**: "
            f"{report['video_top_k_mean']['macro_f1']} "
            f"(ROC-AUC: {report['video_top_k_mean']['roc_auc']})"
        )
    per_class = (report.get("raw_metrics") or {}).get("per_class") or {}
    if per_class:
        lines.append("")
        lines.append("| Class | Precision | Recall | F1 | Support |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for cls_name, stats in per_class.items():
            lines.append(
                f"| `{cls_name}` | {stats.get('precision')} | {stats.get('recall')} "
                f"| {stats.get('f1')} | {stats.get('support')} |"
            )
    return "\n".join(lines) + "\n"


def evaluate_vision_model(
    model_dir: Path,
    config: VisionTrainingConfig,
    *,
    split: Literal["valid", "test"] = "test",
    threshold: float = 0.50,
    output_path: Path | None = None,
) -> tuple[Path, Path]:
    """Evaluate a local Vision model across native quality, JPEG QF slices, and group pooling."""
    resolved_dir = Path(model_dir).resolve()
    classifier = load_vision_classifier(
        resolved_dir,
        device=config.device,
        batch_size=config.eval_batch_size,
    )
    card = classifier.card
    splits = load_vision_manifest(
        config.dataset.manifest_path,
        require_disjoint_groups=config.dataset.require_disjoint_groups,
        valid_labels=set(card.labels),
    )
    samples = splits[split]
    if not samples:
        raise ValueError(f"Vision evaluation split '{split}' is empty.")

    pos_polarity = "manipulated" if card.task == "manipulation" else "deepfake"
    label2id = {lbl: idx for idx, lbl in enumerate(card.labels)}
    y_true = [label2id[s.label] for s in samples]
    y_true_bin = [1 if card.label_polarity[s.label] == pos_polarity else 0 for s in samples]

    rgb_images = [load_rgb_for_training(s.image_path) for s in samples]
    probs = classifier.predict_proba(rgb_images)
    y_pred = [int(max(range(len(card.labels)), key=lambda i: p[i])) for p in probs]
    pos_indices = [
        idx for idx, lbl in enumerate(card.labels) if card.label_polarity[lbl] == pos_polarity
    ]
    p_pos_scores = [sum(float(p[i]) for i in pos_indices) for p in probs]

    raw_metrics = classification_report(y_true, y_pred, card.labels)
    roc_auc = binary_roc_auc(y_true_bin, p_pos_scores)
    ece = expected_calibration_error(y_true, probs)
    brier = brier_score(y_true, probs)
    nll = negative_log_likelihood(y_true, probs)

    group_ids = [s.group_id for s in samples]
    video_top_k = group_video_predictions(
        group_ids,
        y_true_bin,
        p_pos_scores,
        method="top_k_mean",
        threshold=threshold,
        labels=("authentic", pos_polarity),
    )
    video_max = group_video_predictions(
        group_ids,
        y_true_bin,
        p_pos_scores,
        method="max_pool",
        threshold=threshold,
        labels=("authentic", pos_polarity),
    )

    jpeg_slices: dict[str, dict[str, Any]] = {}
    for qf in (70, 50):
        compressed_imgs = [recompress_jpeg_rgb(rgb, quality=qf) for rgb in rgb_images]
        q_probs = classifier.predict_proba(compressed_imgs)
        q_pred = [int(max(range(len(card.labels)), key=lambda i: p[i])) for p in q_probs]
        q_pos = [sum(float(p[i]) for i in pos_indices) for p in q_probs]
        q_report = classification_report(y_true, q_pred, card.labels)
        jpeg_slices[f"qf_{qf}"] = {
            "accuracy": q_report["accuracy"],
            "macro_f1": q_report["macro_f1"],
            "roc_auc": binary_roc_auc(y_true_bin, q_pos),
        }

    report: dict[str, Any] = {
        "model_id": card.model_id,
        "version": card.version,
        "task": card.task,
        "architecture": card.architecture,
        "split": split,
        "samples": len(samples),
        "temperature": card.temperature,
        "calibrated": card.calibrated,
        "threshold": threshold,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "raw_metrics": raw_metrics,
        "roc_auc": roc_auc,
        "ece": ece,
        "brier_score": brier,
        "nll": nll,
        "video_top_k_mean": video_top_k,
        "video_max_pool": video_max,
        "jpeg_robustness_slices": jpeg_slices,
    }

    json_path = (
        output_path.resolve() if output_path is not None else resolved_dir / f"eval_{split}.json"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = json_path.with_suffix(".md")
    md_path.write_text(_render_markdown(report), encoding="utf-8")

    if json_path.name not in card.metrics_files:
        updated = card.model_copy(update={"metrics_files": [*card.metrics_files, json_path.name]})
        updated.save(resolved_dir)

    return json_path, md_path


def main() -> None:
    """CLI entrypoint for evaluating a local Vision checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate a local Vision forensics model.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Model directory.")
    parser.add_argument("--config", type=Path, required=True, help="Training YAML config.")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_vision_training_config(args.config)
    json_path, md_path = evaluate_vision_model(
        args.model_dir,
        cfg,
        split=args.split,
        threshold=args.threshold,
        output_path=args.output,
    )
    print(f"Vision evaluation complete. Reports written to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
