"""Local Transformers cross-encoder reranker for RAG evidence passage ranking."""

from __future__ import annotations

from collections.abc import Sequence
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


class CrossEncoderRerankerProtocol(Protocol):
    """Protocol for batched (query, passage) cross-encoder relevance scoring."""

    def is_available(self) -> bool:
        """Return True when local reranker weights exist on disk."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return relevance logits for each (query, passage) pair."""


class TransformersCrossEncoderReranker:
    """Thread-safe, lazy-loading local MS-MARCO cross-encoder with SHA-256 verification."""

    def __init__(
        self,
        *,
        model_dir: Path,
        expected_sha256: str | None = None,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 320,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._expected_sha256 = expected_sha256
        self._requested_device = device
        self._batch_size = max(1, int(batch_size))
        self._max_length = max(64, int(max_length))

        self._load_lock = Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def is_available(self) -> bool:
        """Return True when local reranker weights exist on disk."""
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
                    f"Cross-encoder reranker weights not found in '{self._model_dir}'."
                )

            load_dir, actual_sha = resolve_verified_ntfs_model_dir(
                self._model_dir, weights_path, self._expected_sha256
            )
            if self._expected_sha256 is not None and actual_sha != self._expected_sha256:
                raise ModelChecksumError(
                    f"SHA-256 mismatch for cross-encoder reranker at '{weights_path}': "
                    f"expected {self._expected_sha256}, got {actual_sha}."
                )

            import torch

            with transformers_import_lock:
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )

            resolved_device = (
                "cuda"
                if self._requested_device in ("cuda", "auto") and torch.cuda.is_available()
                else "cpu"
            )
            tokenizer = AutoTokenizer.from_pretrained(str(load_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(load_dir),
                local_files_only=True,
            )
            model.to(resolved_device)
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._device = resolved_device

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Compute relevance logits across (claim_query, candidate_passage) pairs."""
        if not pairs:
            return []

        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None
        assert self._model is not None

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self._batch_size):
                chunk = pairs[start : start + self._batch_size]
                queries = [str(q or "").strip() for q, _ in chunk]
                passages = [str(p or "").strip() for _, p in chunk]
                encoded = self._tokenizer(
                    queries,
                    passages,
                    padding=True,
                    truncation="only_second",
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                moved = {
                    key: value.to(self._device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
                logits = self._model(**moved).logits.squeeze(-1).detach().cpu().tolist()
                if isinstance(logits, float):
                    scores.append(logits)
                else:
                    scores.extend(float(val) for val in logits)
        return scores
