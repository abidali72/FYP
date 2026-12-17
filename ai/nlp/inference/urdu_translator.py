"""Local MarianMT Urdu-to-English translator for cross-lingual news clustering."""

from __future__ import annotations

import re
from collections import OrderedDict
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

DEFAULT_URDU_TRANSLATION_MODEL_ID = "Helsinki-NLP/opus-mt-ur-en"
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def contains_urdu_script(text: str | None) -> bool:
    """Return True when text contains Arabic/Urdu script characters."""
    if not text:
        return False
    return len(_URDU_SCRIPT_RE.findall(text)) >= 2


class UrduTranslatorProtocol(Protocol):
    """Structural protocol for Urdu-to-English translation used before RAG & clustering."""

    def is_available(self) -> bool: ...

    def translate_texts(self, texts: Sequence[str]) -> list[str]: ...


class TransformersUrduTranslator:
    """Thread-safe, lazy-loading local MarianMT translator (Urdu -> English)."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        model_id: str = DEFAULT_URDU_TRANSLATION_MODEL_ID,
        expected_sha256: str | None = None,
        device: str = "auto",
        batch_size: int = 16,
        max_input_length: int = 144,
        max_new_tokens: int = 96,
        cache_max_entries: int = 2048,
    ) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._model_id = model_id
        self._expected_sha256 = expected_sha256
        self._requested_device = device
        self._batch_size = max(1, int(batch_size))
        self._max_input_length = max(32, int(max_input_length))
        self._max_new_tokens = max(32, int(max_new_tokens))
        self._cache_max_entries = max(0, int(cache_max_entries))

        self._load_lock = Lock()
        self._infer_lock = Lock()
        self._cache_lock = Lock()
        self._cache: OrderedDict[str, str] = OrderedDict()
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

    def _resolve_load_dir(self) -> str:
        if self._model_dir is None:
            return self._model_id
        weights_path = locate_weights_file(self._model_dir, runtime="pytorch")
        if weights_path is None:
            raise NLPModelUnavailableError(
                f"Urdu translator weights not found in '{self._model_dir}'."
            )
        actual_sha = self._expected_sha256
        if self._expected_sha256 is not None:
            actual_sha = sha256_file(weights_path)
            if actual_sha != self._expected_sha256:
                raise ModelChecksumError(
                    f"SHA-256 mismatch for Urdu translator at '{weights_path}': "
                    f"expected {self._expected_sha256}, got {actual_sha}."
                )
        return str(stage_local_ntfs_model_dir(self._model_dir, actual_sha))

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return
            load_dir = self._resolve_load_dir()
            import torch

            with transformers_import_lock:
                from transformers import MarianMTModel, MarianTokenizer

            resolved_device = (
                "cuda"
                if self._requested_device in ("cuda", "auto") and torch.cuda.is_available()
                else "cpu"
            )
            tokenizer = MarianTokenizer.from_pretrained(load_dir, local_files_only=True)
            model = MarianMTModel.from_pretrained(load_dir, local_files_only=True)
            model.to(resolved_device)
            model.eval()
            gen_cfg = getattr(model, "generation_config", None)
            if gen_cfg is not None and hasattr(gen_cfg, "max_length"):
                gen_cfg.max_length = None
            self._tokenizer = tokenizer
            self._model = model
            self._device = resolved_device

    def translate_texts(self, texts: Sequence[str]) -> list[str]:
        """Translate Urdu strings to English while passing non-Urdu strings through untouched."""
        if not texts:
            return []

        results: list[str | None] = [None] * len(texts)
        pending_indices: list[int] = []
        pending_texts: list[str] = []

        for index, raw in enumerate(texts):
            cleaned = " ".join((raw or "").split())
            if not cleaned or not contains_urdu_script(cleaned):
                results[index] = raw
                continue
            key = cleaned[:800]
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    results[index] = cached
                    continue
            pending_indices.append(index)
            pending_texts.append(key)

        if pending_texts:
            self._ensure_loaded()
            assert self._model is not None and self._tokenizer is not None
            import torch

            for start in range(0, len(pending_texts), self._batch_size):
                batch = pending_texts[start : start + self._batch_size]
                with self._infer_lock:
                    encoded = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self._max_input_length,
                        return_tensors="pt",
                    )
                    encoded = {k: v.to(self._device) for k, v in encoded.items()}
                    with torch.inference_mode():
                        generated = self._model.generate(
                            **encoded,
                            max_new_tokens=self._max_new_tokens,
                            num_beams=1,
                        )
                    decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
                for offset, translated in enumerate(decoded):
                    pos = pending_indices[start + offset]
                    src_key = pending_texts[start + offset]
                    clean_out = " ".join(translated.split()) or src_key
                    results[pos] = clean_out
                    if self._cache_max_entries > 0:
                        with self._cache_lock:
                            self._cache[src_key] = clean_out
                            self._cache.move_to_end(src_key)
                            while len(self._cache) > self._cache_max_entries:
                                self._cache.popitem(last=False)

        return [item if item is not None else "" for item in results]
