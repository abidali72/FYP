"""Local BERT sentence embedder for semantic RAG ranking and event clustering."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from ai.base.fetch import (
    ModelChecksumError,
    locate_weights_file,
    stage_local_ntfs_model_dir,
)
from ai.base.registry import sha256_file
from ai.base.transformers_runtime import transformers_import_lock
from ai.nlp.models.errors import NLPModelUnavailableError

DEFAULT_SENTENCE_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class TextEmbedderProtocol(Protocol):
    """Structural protocol for dense sentence/passage embedders used in RAG and clustering."""

    embedding_centering: bool
    semantic_floor: float

    def is_available(self) -> bool: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class TransformersSentenceEmbedder:
    """Thread-safe, lazy-loading BERT sentence embedder with mean pooling."""

    # MiniLM embeddings are already well calibrated; no corpus-centering is needed.
    embedding_centering = False
    # Cosine similarities above this floor are treated as semantically relevant.
    semantic_floor = 0.42

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        model_id: str = DEFAULT_SENTENCE_MODEL_ID,
        expected_sha256: str | None = None,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 256,
    ) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._model_id = model_id
        self._expected_sha256 = expected_sha256
        self._requested_device = device
        self._batch_size = max(1, int(batch_size))
        self._max_length = max(32, int(max_length))

        self._load_lock = Lock()
        self._inference_lock = Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def is_available(self) -> bool:
        """Return True when local weights or a cached Hugging Face snapshot exist."""
        if self._model_dir is not None:
            return locate_weights_file(self._model_dir, runtime="pytorch") is not None
        try:
            from huggingface_hub import try_to_load_from_cache

            config = try_to_load_from_cache(self._model_id, "config.json")
            if not isinstance(config, str) or not Path(config).is_file():
                return False
            for filename in _WEIGHT_FILES:
                cached = try_to_load_from_cache(self._model_id, filename)
                if isinstance(cached, str) and Path(cached).is_file():
                    return True
            return False
        except (ImportError, OSError, ValueError):
            return False

    def _resolve_load_dir(self) -> tuple[str, str | None]:
        if self._model_dir is None:
            return self._model_id, None
        weights_path = locate_weights_file(self._model_dir, runtime="pytorch")
        if weights_path is None:
            raise NLPModelUnavailableError(
                f"Sentence embedding weights not found in '{self._model_dir}'."
            )
        actual_sha = self._expected_sha256
        if self._expected_sha256 is not None:
            actual_sha = sha256_file(weights_path)
            if actual_sha != self._expected_sha256:
                raise ModelChecksumError(
                    f"SHA-256 mismatch for sentence embedding model at '{weights_path}': "
                    f"expected {self._expected_sha256}, got {actual_sha}."
                )
        return str(stage_local_ntfs_model_dir(self._model_dir, actual_sha)), actual_sha

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return

            load_dir, _ = self._resolve_load_dir()

            import torch

            with transformers_import_lock:
                from transformers import AutoModel, AutoTokenizer

            if self._requested_device in ("cuda", "auto") and torch.cuda.is_available():
                resolved_device = "cuda"
            else:
                resolved_device = "cpu"
            tokenizer = AutoTokenizer.from_pretrained(load_dir, local_files_only=True)
            model = AutoModel.from_pretrained(load_dir, local_files_only=True)
            model.to(resolved_device)
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._device = resolved_device

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return L2-normalized mean-pooled BERT sentence vectors."""
        if not texts:
            return []
        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None and self._model is not None
        vectors: list[list[float]] = []
        # Publisher fetches run concurrently. Avoid simultaneous padded batches
        # and concurrent mutation of the shared tokenizer's padding settings.
        with self._inference_lock, torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                encoded = self._tokenizer(
                    list(texts[start : start + self._batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                moved = {
                    key: value.to(self._device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
                hidden = self._model(**moved).last_hidden_state.float()
                mask = moved["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                vectors.extend(torch.nn.functional.normalize(pooled, dim=-1).cpu().tolist())
        return vectors
