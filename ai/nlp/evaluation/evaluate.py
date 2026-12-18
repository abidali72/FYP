"""Offline evaluation CLI producing JSON and Markdown evaluation reports."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ai.nlp.datasets.schema import TextExample
from ai.nlp.evaluation.fingerprint import samples_sha256
from ai.nlp.evaluation.metrics import (
    binary_roc_auc,
    brier_score,
    classification_report,
    expected_calibration_error,
    negative_log_likelihood,
    selective_metrics,
)
from ai.nlp.inference.decision import credibility_decision
from ai.nlp.models.loader import load_sequence_classifier
from ai.nlp.preprocessing.text import count_alphabetic_tokens
from ai.nlp.training.config import TrainingConfig, load_training_config
from ai.nlp.training.dataset_loader import load_training_splits
from shared.constants import MIN_NLP_ALPHA_TOKENS


def _length_bucket(token_count: int) -> str:
    if token_count < 15:
        return "<15"
    if token_count <= 30:
        return "15-30"
    if token_count <= 60:
        return "31-60"
    return ">60"


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        f"# Evaluation Report: `{report['model_id']}` ({report['split']})",
        "",
        f"- **Evaluated at**: {report['evaluated_at']}",
        f"- **Samples**: {report['samples']}",
        f"- **Evaluated pairs (SHA-256)**: `{report['samples_sha256']}`",
        f"- **Accuracy**: {report['raw_metrics']['accuracy']}",
        f"- **Macro-F1**: {report['raw_metrics']['macro_f1']}",
        f"- **Weighted-F1**: {report['raw_metrics']['weighted_f1']}",
        f"- **ECE**: {report['ece']}",
        f"- **Brier Score**: {report['brier_score']}",
        f"- **NLL**: {report['nll']}",
    ]
    if "polarity_metrics" in report:
        pol_f1 = report["polarity_metrics"]["macro_f1"]
        lines.extend(
            [
                f"- **Polarity Macro-F1 (reliable/fake)**: {pol_f1}",
                f"- **ROC-AUC (P(fake))**: {report['roc_auc_fake']}",
                f"- **Selective Coverage (@ {report['threshold']})**: "
                f"{report['selective']['coverage']}",
                f"- **Selective Accuracy (@ {report['threshold']})**: "
                f"{report['selective']['selective_accuracy']}",
                f"- **Coverage after {MIN_NLP_ALPHA_TOKENS}-token floor**: "
                f"{report['length_gated_selective']['coverage']}",
                f"- **Selective accuracy after length floor**: "
                f"{report['length_gated_selective']['selective_accuracy']}",
            ]
        )
    elif report.get("task") == "media_bias":
        per_class = report["raw_metrics"].get("per_class") or {}
        if per_class:
            lines.extend(
                [
                    "",
                    "## Per-Slant Metrics",
                    "",
                    "| Slant | Precision | Recall | F1 | Support |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for slant_label, stats in per_class.items():
                lines.append(
                    f"| `{slant_label}` | {stats.get('precision')} | {stats.get('recall')} "
                    f"| {stats.get('f1')} | {stats.get('support')} |"
                )
    return "\n".join(lines) + "\n"


def evaluate_model(
    model_dir: Path,
    config: TrainingConfig,
    *,
    split: Literal["valid", "test"] = "test",
    threshold: float = 0.50,
    output_path: Path | None = None,
    examples: Sequence[TextExample] | None = None,
    expected_sha256: str | None = None,
) -> tuple[Path, Path]:
    """Evaluate a local checkpoint on a configured split or shared, prefiltered examples."""
    if not 0.50 <= threshold <= 0.99:
        raise ValueError("Decision confidence threshold must be in [0.50, 0.99].")
    resolved_dir = Path(model_dir).resolve()
    classifier = load_sequence_classifier(
        resolved_dir,
        device=config.device,
        batch_size=config.eval_batch_size,
        expected_sha256=expected_sha256,
    )
    card = classifier.card
    if card.task != config.task or card.label_polarity != config.label_polarity:
        raise ValueError("Checkpoint task or label polarity disagrees with evaluation config.")
    if examples is None:
        splits = load_training_splits(config)
        examples = splits.valid if split == "valid" else splits.test
    if not examples:
        raise ValueError(f"Evaluation split '{split}' is empty.")

    label2id = {label: idx for idx, label in enumerate(card.labels)}
    y_true = [label2id[ex.label] for ex in examples]
    probs = classifier.predict_proba([ex.text for ex in examples])
    y_pred = [int(max(range(len(card.labels)), key=lambda i: p[i])) for p in probs]

    raw_metrics = classification_report(y_true, y_pred, card.labels)
    ece = expected_calibration_error(y_true, probs)
    brier = brier_score(y_true, probs)
    nll = negative_log_likelihood(y_true, probs)

    report: dict[str, Any] = {
        "model_id": card.model_id,
        "version": card.version,
        "task": card.task,
        "split": split,
        "samples": len(examples),
        "samples_sha256": samples_sha256((ex.text, ex.label) for ex in examples),
        "label_polarity": card.label_polarity,
        "weights_sha256": classifier.metadata.weights_sha256,
        "temperature": card.temperature,
        "calibrated": card.calibrated,
        "threshold": threshold,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "raw_metrics": raw_metrics,
        "ece": ece,
        "brier_score": brier,
        "nll": nll,
    }

    if card.task == "credibility" and card.label_polarity is not None:
        pol_labels = ["reliable", "fake"]
        pol2id = {"reliable": 0, "fake": 1}
        y_true_pol = [pol2id[card.label_polarity[ex.label]] for ex in examples]

        y_pred_pol: list[int] = []
        p_fake_scores: list[float] = []
        margins: list[float] = []
        length_gated_margins: list[float] = []
        verdict_counts: Counter[str] = Counter()
        correct_pol: list[bool] = []
        slice_buckets: dict[str, list[int]] = {
            "<15": [],
            "15-30": [],
            "31-60": [],
            ">60": [],
        }

        for idx, (ex, prob_vec) in enumerate(zip(examples, probs, strict=True)):
            decision = credibility_decision(
                prob_vec,
                card,
                decision_confidence_threshold=threshold,
            )
            p_fake = decision.credibility.risk_score
            pred_pol = 1 if p_fake > 0.5 else 0
            y_pred_pol.append(pred_pol)
            p_fake_scores.append(p_fake)
            margins.append(decision.confidence)
            verdict_counts[decision.verdict] += 1
            correct_pol.append(pred_pol == y_true_pol[idx])

            tok_count = count_alphabetic_tokens(ex.text)
            length_gated_margins.append(
                decision.confidence if tok_count >= MIN_NLP_ALPHA_TOKENS else 0.0
            )
            slice_buckets[_length_bucket(tok_count)].append(idx)

        length_slices: dict[str, dict[str, Any]] = {}
        for bucket, indices in slice_buckets.items():
            if not indices:
                length_slices[bucket] = {"count": 0, "accuracy": None, "macro_f1": None}
                continue
            sub_report = classification_report(
                [y_true_pol[i] for i in indices],
                [y_pred_pol[i] for i in indices],
                pol_labels,
            )
            length_slices[bucket] = {
                "count": len(indices),
                "accuracy": sub_report["accuracy"],
                "macro_f1": sub_report["macro_f1"],
            }

        report["polarity_metrics"] = classification_report(y_true_pol, y_pred_pol, pol_labels)
        report["roc_auc_fake"] = binary_roc_auc(y_true_pol, p_fake_scores)
        report["verdict_distribution"] = dict(verdict_counts)
        report["selective"] = selective_metrics(margins, correct_pol, threshold)
        report["length_gated_selective"] = selective_metrics(
            length_gated_margins, correct_pol, threshold
        )
        report["length_slices"] = length_slices

    json_path = (
        output_path.resolve() if output_path is not None else resolved_dir / f"eval_{split}.json"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = json_path.with_suffix(".md")
    md_path.write_text(_render_markdown_summary(report), encoding="utf-8")

    if json_path.parent == resolved_dir and json_path.name not in card.metrics_files:
        updated_card = card.model_copy(
            update={"metrics_files": [*card.metrics_files, json_path.name]}
        )
        updated_card.save(resolved_dir)

    return json_path, md_path


def main() -> None:
    """CLI entrypoint for evaluating a local NLP checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate a local NLP model against a split.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Model directory.")
    parser.add_argument("--config", type=Path, required=True, help="Training YAML config.")
    parser.add_argument(
        "--split",
        choices=["valid", "test"],
        default="test",
        help="Evaluation split.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Decision confidence threshold in [0.50, 0.99].",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    json_path, md_path = evaluate_model(
        args.model_dir,
        cfg,
        split=args.split,
        threshold=args.threshold,
        output_path=args.output,
    )
    print(f"Evaluation complete. Reports written to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
