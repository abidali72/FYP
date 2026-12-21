"""Local Transformers NLI cross-encoder for RAG evidence stance verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from ai.base.fetch import (
    ModelChecksumError,
    locate_weights_file,
    resolve_verified_ntfs_model_dir,
)
from ai.base.transformers_runtime import transformers_import_lock
from ai.nlp.models.errors import NLPModelUnavailableError
from shared.contracts.verification import NewsStanceHint


@dataclass(frozen=True, slots=True)
class NLIStanceScores:
    """Calibrated probability breakdown and mapped stance for one (evidence, claim) pair."""

    entailment: float
    contradiction: float
    neutral: float
    stance: NewsStanceHint
    confidence: float


class NLIStanceClassifierProtocol(Protocol):
    """Protocol for batched NLI stance scoring on (premise, hypothesis) text pairs."""

    def predict_stance_batch(self, pairs: Sequence[tuple[str, str]]) -> list[NLIStanceScores]:
        """Classify a batch of (evidence_premise, claim_hypothesis) pairs."""


def resolve_nli_label_indices(id2label: Mapping[int | str, str]) -> tuple[int, int, int]:
    """Resolve (entailment, contradiction, neutral) class indices from model config id2label."""
    entailment_idx: int | None = None
    contradiction_idx: int | None = None
    neutral_idx: int | None = None

    for raw_idx, raw_label in id2label.items():
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-integer id2label key: {raw_idx!r}") from exc

        label = str(raw_label).strip().lower()
        if "entail" in label:
            entailment_idx = idx
        elif "contradict" in label:
            contradiction_idx = idx
        elif "neutral" in label:
            neutral_idx = idx

    if entailment_idx is None or contradiction_idx is None or neutral_idx is None:
        raise ValueError(
            "NLI model id2label must define entailment, contradiction, and neutral labels; "
            f"got {dict(id2label)!r}."
        )
    return entailment_idx, contradiction_idx, neutral_idx


def scores_to_stance(
    entailment: float,
    contradiction: float,
    neutral: float,
    *,
    entailment_threshold: float = 0.55,
    contradiction_threshold: float = 0.55,
    margin: float = 0.10,
) -> NLIStanceScores:
    """Map NLI probabilities onto sentilliQ's corroborating / contradicting / related stance."""
    if contradiction >= contradiction_threshold and contradiction >= entailment + margin:
        stance: NewsStanceHint = "contradicting"
        confidence = contradiction
    elif entailment >= entailment_threshold and entailment >= contradiction + margin:
        stance = "corroborating"
        confidence = entailment
    else:
        stance = "related"
        confidence = max(neutral, 1.0 - max(entailment, contradiction))

    return NLIStanceScores(
        entailment=round(float(entailment), 4),
        contradiction=round(float(contradiction), 4),
        neutral=round(float(neutral), 4),
        stance=stance,
        confidence=round(min(1.0, max(0.0, float(confidence))), 4),
    )


def _resolve_device(requested: str, torch_mod: Any) -> str:
    if requested in ("cuda", "auto"):
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    return "cpu"


class TransformersNLIStanceClassifier:
    """Thread-safe, lazy-loading local NLI cross-encoder with SHA-256 verification."""

    # Encoder embeddings from an NLI cross-encoder share a strong common direction,
    # so corpus mean-centering is required before cosine similarity is meaningful.
    embedding_centering = True
    semantic_floor = 0.0

    def __init__(
        self,
        *,
        model_dir: Path,
        expected_sha256: str | None = None,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
        entailment_threshold: float = 0.55,
        contradiction_threshold: float = 0.55,
        margin: float = 0.10,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._expected_sha256 = expected_sha256
        self._requested_device = device
        self._batch_size = max(1, int(batch_size))
        self._max_length = max(64, int(max_length))
        self._entailment_threshold = float(entailment_threshold)
        self._contradiction_threshold = float(contradiction_threshold)
        self._margin = float(margin)

        self._load_lock = Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._label_indices: tuple[int, int, int] | None = None

    def is_available(self) -> bool:
        """Return True when local NLI weights exist on disk."""
        return locate_weights_file(self._model_dir, runtime="pytorch") is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return

            weights_path = locate_weights_file(self._model_dir, runtime="pytorch")
            if weights_path is None:
                raise NLPModelUnavailableError(
                    f"NLI stance model weights not found in '{self._model_dir}'."
                )

            load_dir, actual_sha = resolve_verified_ntfs_model_dir(
                self._model_dir, weights_path, self._expected_sha256
            )
            if self._expected_sha256 is not None and actual_sha != self._expected_sha256:
                raise ModelChecksumError(
                    f"SHA-256 mismatch for NLI stance model at '{weights_path}': "
                    f"expected {self._expected_sha256}, got {actual_sha}."
                )

            import torch

            with transformers_import_lock:
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )

            resolved_device = _resolve_device(self._requested_device, torch)
            tokenizer = AutoTokenizer.from_pretrained(str(load_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(load_dir),
                local_files_only=True,
            )
            label_indices = resolve_nli_label_indices(model.config.id2label)
            model.to(resolved_device)
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._device = resolved_device
            self._label_indices = label_indices

    def predict_stance_batch(self, pairs: Sequence[tuple[str, str]]) -> list[NLIStanceScores]:
        """Run batched NLI inference over (evidence_premise, claim_hypothesis) pairs."""
        if not pairs:
            return []

        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._label_indices is not None
        ent_idx, con_idx, neu_idx = self._label_indices

        results: list[NLIStanceScores] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self._batch_size):
                chunk = pairs[start : start + self._batch_size]
                premises = [str(p or "").strip() for p, _ in chunk]
                hypotheses = [str(h or "").strip() for _, h in chunk]
                encoded = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation="only_first",
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                moved = {
                    key: value.to(self._device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
                outputs = self._model(**moved)
                probs = torch.softmax(outputs.logits, dim=-1).detach().cpu().tolist()
                for row in probs:
                    results.append(
                        scores_to_stance(
                            entailment=float(row[ent_idx]),
                            contradiction=float(row[con_idx]),
                            neutral=float(row[neu_idx]),
                            entailment_threshold=self._entailment_threshold,
                            contradiction_threshold=self._contradiction_threshold,
                            margin=self._margin,
                        )
                    )
        return results

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Mean-pool the local encoder when no dedicated sentence embedder is available."""
        if not texts:
            return []
        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None and self._model is not None
        vectors: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                encoded = self._tokenizer(
                    list(texts[start : start + self._batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=min(self._max_length, 384),
                    return_special_tokens_mask=True,
                    return_tensors="pt",
                ).to(self._device)
                special = encoded.pop("special_tokens_mask")
                mask = (encoded["attention_mask"].bool() & ~special.bool()).unsqueeze(-1)
                hidden = self._model.base_model(**encoded).last_hidden_state.float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                vectors.extend(torch.nn.functional.normalize(pooled, dim=-1).cpu().tolist())
        return vectors


class CascadedNLIStanceClassifier:
    """Two-stage NLI cascade: fast screening (xsmall) verified by DeBERTa-v3-base."""

    def __init__(
        self,
        *,
        fast_classifier: NLIStanceClassifierProtocol,
        strong_classifier: NLIStanceClassifierProtocol,
        neutral_skip_threshold: float = 0.985,
    ) -> None:
        self._fast = fast_classifier
        self._strong = strong_classifier
        self._neutral_skip_threshold = float(neutral_skip_threshold)
        self.embedding_centering = bool(getattr(fast_classifier, "embedding_centering", True))
        self.semantic_floor = float(getattr(fast_classifier, "semantic_floor", 0.0))

    def is_available(self) -> bool:
        """Return True when the fast screening model is available (strong optional)."""
        return bool(self._fast.is_available())

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Delegate fallback sentence embeddings to the faster Stage-1 encoder."""
        embed_fn = getattr(self._fast, "embed_texts", None)
        if callable(embed_fn):
            return embed_fn(texts)
        embed_fn_strong = getattr(self._strong, "embed_texts", None)
        if callable(embed_fn_strong):
            return embed_fn_strong(texts)
        return []

    def predict_stance_batch(self, pairs: Sequence[tuple[str, str]]) -> list[NLIStanceScores]:
        """Screen all pairs with Stage 1 and escalate decisive or borderline pairs to Stage 2."""
        if not pairs:
            return []
        fast_scores = list(self._fast.predict_stance_batch(pairs))
        if not self._strong.is_available() or len(fast_scores) != len(pairs):
            return fast_scores

        escalate_indices = [
            idx
            for idx, score in enumerate(fast_scores)
            if score.stance in ("corroborating", "contradicting")
            or float(score.neutral) < self._neutral_skip_threshold
        ]
        if not escalate_indices:
            return fast_scores

        escalate_pairs = [pairs[idx] for idx in escalate_indices]
        strong_scores = list(self._strong.predict_stance_batch(escalate_pairs))
        if len(strong_scores) == len(escalate_indices):
            for idx, refined in zip(escalate_indices, strong_scores, strict=True):
                fast_scores[idx] = refined
        return fast_scores
