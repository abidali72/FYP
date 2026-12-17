"""Unit tests for the local MarianMT Urdu-to-English translator."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai.base.fetch import ModelChecksumError, locate_weights_file
from ai.nlp.inference.urdu_translator import (
    TransformersUrduTranslator,
    contains_urdu_script,
)
from ai.nlp.models.errors import NLPModelUnavailableError


def test_contains_urdu_script_detects_arabic_urdu_text() -> None:
    assert contains_urdu_script(None) is False
    assert contains_urdu_script("") is False
    assert contains_urdu_script("Prime Minister addressed parliament in Islamabad.") is False
    assert contains_urdu_script("ا") is False
    assert contains_urdu_script("خیبر پختونخوا میں اسکولوں کی تعطیلات") is True


def test_translator_unavailable_on_empty_directory(tmp_path: Path) -> None:
    translator = TransformersUrduTranslator(model_dir=tmp_path)
    assert translator.is_available() is False
    with pytest.raises(NLPModelUnavailableError):
        translator.translate_texts(["خیبر پختونخوا میں بارش"])


def test_translator_passes_through_non_urdu_without_loading(tmp_path: Path) -> None:
    translator = TransformersUrduTranslator(model_dir=tmp_path)
    inputs = ["", "   ", "Dawn reported winter holidays in KP."]
    assert translator.translate_texts(inputs) == inputs


def test_translator_rejects_sha256_mismatch(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"fake-weights")
    translator = TransformersUrduTranslator(
        model_dir=tmp_path,
        expected_sha256="0" * 64,
    )
    assert translator.is_available() is True
    with pytest.raises(ModelChecksumError):
        translator.translate_texts(["حکومت نے نئی پالیسی کا اعلان کیا"])


def test_translator_smoke_when_local_weights_installed() -> None:
    model_dir = Path(__file__).resolve().parents[3] / "model_artifacts" / "nlp" / "urdu-translator"
    if locate_weights_file(model_dir, runtime="pytorch") is None:
        pytest.skip("Local urdu-translator weights are not downloaded.")
    translator = TransformersUrduTranslator(model_dir=model_dir)
    out = translator.translate_texts(
        [
            "خیبر پختونخوا حکومت نے دسمبر میں اسکولوں کی تعطیلات کا اعلان کیا",
            "Already English sentence.",
        ]
    )
    assert len(out) == 2
    assert out[1] == "Already English sentence."
    assert out[0].strip()
    assert not contains_urdu_script(out[0])
