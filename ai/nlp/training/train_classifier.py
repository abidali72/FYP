"""Fine-tuning CLI using a plain PyTorch training loop over Transformers encoders."""

import argparse
import json
import random
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ai.nlp.models.model_card import NLPModelCard
from ai.nlp.preprocessing.text import PREPROCESSING_VERSION
from ai.nlp.preprocessing.tokenization import tokenize_batch
from ai.nlp.training.config import TrainingConfig, load_training_config
from ai.nlp.training.dataset_loader import load_training_splits


def _set_seeds(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def _resolve_device(requested: str, torch_mod: Any) -> str:
    if requested in ("cuda", "auto") and torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


def _freeze_bottom_layers(model: Any, num_layers: int) -> int:
    """Optionally freeze encoder embedding + first N transformer layers."""
    if num_layers <= 0:
        return 0
    frozen = 0
    for name, param in model.named_parameters():
        if "embeddings." in name:
            param.requires_grad = False
            frozen += 1
            continue
        for idx in range(num_layers):
            if f".layer.{idx}." in name:
                param.requires_grad = False
                frozen += 1
                break
    return frozen


def _evaluate_split(
    model: Any,
    tokenizer: Any,
    examples: list[Any],
    label2id: dict[str, int],
    labels: list[str],
    *,
    max_length: int,
    batch_size: int,
    device: str,
    torch_mod: Any,
) -> dict[str, Any]:
    from ai.nlp.evaluation.metrics import classification_report

    if not examples:
        return {"total": 0, "accuracy": 0.0, "macro_f1": 0.0}

    model.eval()
    y_true = [label2id[ex.label] for ex in examples]
    y_pred: list[int] = []
    with torch_mod.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch_texts = [ex.text for ex in examples[start : start + batch_size]]
            encoded = tokenize_batch(tokenizer, batch_texts, max_length)
            moved = {
                key: val.to(device) if hasattr(val, "to") else val for key, val in encoded.items()
            }
            logits = model(**moved).logits
            preds = logits.argmax(dim=-1).detach().cpu().tolist()
            y_pred.extend(int(p) for p in preds)
    return classification_report(y_true, y_pred, labels)


def train_from_config(
    config: TrainingConfig,
    *,
    output_dir: Path | None = None,
    epochs: int | None = None,
    max_train_examples: int | None = None,
) -> Path:
    """Fine-tune a pretrained Transformer classifier and save weights, card, and training log."""
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    started_at = datetime.now(UTC)
    _set_seeds(config.seed, torch)
    device = _resolve_device(config.device, torch)

    splits = load_training_splits(config)
    train_cap = max_train_examples if max_train_examples is not None else config.max_train_examples
    train_examples = splits.train[:train_cap] if train_cap is not None else list(splits.train)
    valid_examples = list(splits.valid)

    if not train_examples:
        raise ValueError("Training split is empty after preprocessing and deduplication.")

    labels = list(config.labels)
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}

    local_only = Path(config.base_model).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        local_files_only=local_only,
    )
    model.to(device)

    label_counts = Counter(ex.label for ex in train_examples)
    class_weights_tensor = None
    if config.class_weighting:
        total_train = float(len(train_examples))
        num_classes = float(len(labels))
        weights = [
            (total_train / (num_classes * float(label_counts[lbl])))
            if label_counts[lbl] > 0
            else 1.0
            for lbl in labels
        ]
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    # Ensure master parameters start in fp32 (DeBERTa checkpoints may store fp16).
    model = model.float()
    frozen_tensors = _freeze_bottom_layers(model, config.freeze_encoder_layers)
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=config.label_smoothing,
    )
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    num_epochs = epochs if epochs is not None else config.epochs
    grad_accum = max(1, int(config.gradient_accumulation_steps))
    batches_per_epoch = max(1, (len(train_examples) + config.batch_size - 1) // config.batch_size)
    optim_steps_per_epoch = max(1, (batches_per_epoch + grad_accum - 1) // grad_accum)
    total_steps = max(1, optim_steps_per_epoch * num_epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        remaining = max(1, total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(remaining)
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_enabled = bool(config.use_amp and device == "cuda")
    amp_dtype = torch.float32
    scaler = None
    if amp_enabled:
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif (
            getattr(model.config, "model_type", "") in {"deberta-v2", "deberta"}
            or "deberta" in config.base_model.lower()
        ):
            amp_enabled = False
            print(
                "Disabling fp16 AMP for DeBERTa on non-bf16 GPU to prevent attention overflow; "
                "training in fp32.",
                flush=True,
            )
        else:
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=True)

    target_dir = (output_dir if output_dir is not None else config.resolved_output_dir()).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(config.seed)
    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    epoch_history: list[dict[str, Any]] = []

    for epoch_idx in range(1, num_epochs + 1):
        model.train()
        shuffled = list(train_examples)
        rng.shuffle(shuffled)
        # Group into megabatches and sort by length so short claims don't pad to article max_length.
        megabatch_size = config.batch_size * 16
        epoch_batches: list[list[Any]] = []
        for mb_start in range(0, len(shuffled), megabatch_size):
            megabatch = shuffled[mb_start : mb_start + megabatch_size]
            megabatch.sort(key=lambda ex: len(ex.text))
            for b_start in range(0, len(megabatch), config.batch_size):
                epoch_batches.append(megabatch[b_start : b_start + config.batch_size])
        rng.shuffle(epoch_batches)

        total_loss = 0.0
        batches_run = 0
        optimizer.zero_grad()

        for batch_step, batch in enumerate(epoch_batches, start=1):
            batch_texts = [ex.text for ex in batch]
            batch_targets = torch.tensor(
                [label2id[ex.label] for ex in batch],
                dtype=torch.long,
                device=device,
            )
            encoded = tokenize_batch(tokenizer, batch_texts, config.max_length)
            moved = {
                key: val.to(device) if hasattr(val, "to") else val for key, val in encoded.items()
            }

            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_enabled else nullcontext()
            with amp_ctx:
                logits = model(**moved).logits
                raw_loss = criterion(logits, batch_targets)
                scaled_loss = raw_loss / float(grad_accum)

            if not torch.isfinite(raw_loss).item():
                print(
                    f"WARNING: non-finite loss at epoch {epoch_idx} batch {batch_step}; "
                    "skipping batch.",
                    flush=True,
                )
                optimizer.zero_grad()
                continue

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            total_loss += float(raw_loss.detach().cpu().item())
            batches_run += 1

            if batch_step == 1 or batch_step % 25 == 0 or batch_step == batches_per_epoch:
                print(
                    f"Epoch {epoch_idx}/{num_epochs} batch {batch_step}/{batches_per_epoch}: "
                    f"train_loss={total_loss / batches_run:.4f}",
                    flush=True,
                )

            is_step_boundary = (batch_step % grad_accum == 0) or (batch_step == batches_per_epoch)
            if is_step_boundary:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_train_loss = round(total_loss / float(max(1, batches_run)), 6)
        val_report = _evaluate_split(
            model,
            tokenizer,
            valid_examples,
            label2id,
            labels,
            max_length=config.max_length,
            batch_size=config.eval_batch_size,
            device=device,
            torch_mod=torch,
        )
        val_macro_f1 = float(val_report.get("macro_f1", 0.0))
        epoch_history.append(
            {
                "epoch": epoch_idx,
                "train_loss": avg_train_loss,
                "valid_accuracy": val_report.get("accuracy", 0.0),
                "valid_macro_f1": val_macro_f1,
            }
        )
        print(
            f"Epoch {epoch_idx}/{num_epochs}: train_loss={avg_train_loss:.4f} "
            f"valid_acc={val_report.get('accuracy', 0.0):.4f} "
            f"valid_macro_f1={val_macro_f1:.4f}",
            flush=True,
        )

        if not valid_examples or val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            epochs_without_improvement = 0
            model.float().save_pretrained(str(target_dir))
            tokenizer.save_pretrained(str(target_dir))
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.early_stopping_patience:
                break

    finished_at = datetime.now(UTC)
    card = NLPModelCard(
        model_id=config.model_id,
        version=config.version,
        task=config.task,
        base_model=config.base_model,
        labels=labels,
        label_polarity=config.label_polarity,
        label_slant=config.label_slant,
        biased_label=config.biased_label,
        max_length=config.max_length,
        temperature=1.0,
        calibrated=False,
        is_baseline=False,
        training_datasets=config.training_datasets or [config.dataset.loader],
        dataset_label_scheme=config.dataset.label_scheme,
        license=config.license,
        preprocessing_version=PREPROCESSING_VERSION,
        created_at=finished_at,
        metrics_files=[],
    )
    card.save(target_dir)

    training_log = {
        "model_id": config.model_id,
        "version": config.version,
        "task": config.task,
        "base_model": config.base_model,
        "device": device,
        "amp_enabled": amp_enabled,
        "gradient_accumulation_steps": grad_accum,
        "label_smoothing": config.label_smoothing,
        "frozen_parameter_tensors": frozen_tensors,
        "seed": config.seed,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "split_sizes": {
            "train": len(train_examples),
            "valid": len(valid_examples),
            "test": len(splits.test),
        },
        "train_label_distribution": dict(label_counts),
        "leakage_counts": splits.leakage_counts,
        "epochs": epoch_history,
        "best_valid_macro_f1": best_macro_f1,
    }
    (target_dir / "training_log.json").write_text(
        json.dumps(training_log, indent=2),
        encoding="utf-8",
    )
    return target_dir


def main() -> None:
    """CLI entrypoint for fine-tuning NLP sequence classifiers."""
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained NLP classifier.")
    parser.add_argument("--config", type=Path, required=True, help="Path to training YAML config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument(
        "--max-train-examples",
        type=int,
        default=None,
        help="Optional cap on training examples for smoke runs.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional PyTorch intra-op CPU thread count.",
    )
    args = parser.parse_args()

    if args.threads is not None:
        import torch

        torch.set_num_threads(max(1, args.threads))

    cfg = load_training_config(args.config)
    saved_dir = train_from_config(
        cfg,
        output_dir=args.output_dir,
        epochs=args.epochs,
        max_train_examples=args.max_train_examples,
    )
    print(f"Training complete. Saved artifacts to {saved_dir}")


if __name__ == "__main__":
    main()
