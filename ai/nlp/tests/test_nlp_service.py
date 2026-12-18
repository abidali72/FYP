"""Unit and integration tests for NLPService orchestration and lazy imports."""

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ai.base.registry import RegistryEntry, register_model, sha256_file
from ai.nlp.config import REPO_ROOT, NLPConfig
from ai.nlp.inference.service import LINGUISTIC_DISCLAIMER, NLPService
from ai.nlp.models.loader import find_weights_file
from ai.nlp.models.model_card import NLPModelCard
from ai.nlp.tests.conftest import StubClassifier
from shared.contracts.enums import ErrorCode, ModelRuntime, ModuleStatus, RiskTier
from shared.contracts.nlp import NLPResult


def _make_cred_card() -> NLPModelCard:
    return NLPModelCard(
        model_id="stub-cred",
        version="1.0.0",
        task="credibility",
        base_model="deberta",
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        created_at=datetime.now(UTC),
    )


def test_empty_registry_returns_unavailable_model_while_preserving_entities(
    tmp_path: Path,
    ruler_extractor,
) -> None:
    """With no credibility model registered, NLPService emits unavailable_model + NER entities."""
    empty_reg = tmp_path / "registry.yaml"
    cfg = NLPConfig(registry_path=empty_reg)
    service = NLPService(cfg, entity_extractor=ruler_extractor)

    result = service.analyze(
        user_text=(
            "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain "
            "above seasonal targets despite circulating rumors."
        )
    )
    assert isinstance(result, NLPResult)
    assert result.status == ModuleStatus.UNAVAILABLE_MODEL
    assert result.verdict is None
    assert result.credibility is None
    assert "nlp_credibility" in (result.status_reason or "")
    assert [e.text for e in NLPService.geographic_entities(result)] == ["Geneva"]


def test_insufficient_input_skips_classifier_and_preserves_ner(ruler_extractor) -> None:
    """Fewer than 15 alphabetic tokens yields insufficient_input without calling classifier."""
    stub = StubClassifier(_make_cred_card(), fixed_probs=[0.1, 0.9])
    service = NLPService(credibility_classifier=stub, entity_extractor=ruler_extractor)

    result = service.analyze(user_text="Short Geneva alert today.")
    assert result.status == ModuleStatus.INSUFFICIENT_INPUT
    assert result.verdict == "insufficient_information"
    assert stub.calls == []
    assert [e.text for e in NLPService.geographic_entities(result)] == ["Geneva"]


def test_low_confidence_never_emits_potentially_fake(ruler_extractor) -> None:
    """Low-margin output (0.60 fake vs 0.40 reliable) produces low_confidence and uncertain."""
    stub = StubClassifier(_make_cred_card(), fixed_probs=[0.40, 0.60])
    service = NLPService(credibility_classifier=stub, entity_extractor=ruler_extractor)

    result = service.analyze(
        user_text=(
            "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain "
            "above seasonal targets despite ongoing winter demand across the region."
        )
    )
    assert result.status == ModuleStatus.LOW_CONFIDENCE
    assert result.verdict == "uncertain"
    assert result.verdict != "potentially_fake"
    assert result.credibility is not None
    assert result.credibility.risk_tier == RiskTier.MODERATE


def test_nlp_service_exact_050_confidence_threshold_boundary(ruler_extractor) -> None:
    """Decisive verdict requires margin confidence >= 0.50; < 0.50 resolves to uncertain."""
    claim = (
        "Municipal inspectors in Geneva completed scheduled substation upgrades across three "
        "western transit corridors without interrupting morning commuter rail operations."
    )
    below_threshold = NLPService(
        credibility_classifier=StubClassifier(_make_cred_card(), fixed_probs=[0.26, 0.74]),
        entity_extractor=ruler_extractor,
    ).analyze(user_text=claim)
    assert below_threshold.confidence == pytest.approx(0.48)
    assert below_threshold.status == ModuleStatus.LOW_CONFIDENCE
    assert below_threshold.verdict == "uncertain"

    at_threshold = NLPService(
        credibility_classifier=StubClassifier(_make_cred_card(), fixed_probs=[0.25, 0.75]),
        entity_extractor=ruler_extractor,
    ).analyze(user_text=claim)
    assert at_threshold.confidence == pytest.approx(0.50)
    assert at_threshold.status == ModuleStatus.SUCCESS
    assert at_threshold.verdict == "potentially_fake"

    reliable_at_threshold = NLPService(
        credibility_classifier=StubClassifier(_make_cred_card(), fixed_probs=[0.75, 0.25]),
        entity_extractor=ruler_extractor,
    ).analyze(user_text=claim)
    assert reliable_at_threshold.confidence == pytest.approx(0.50)
    assert reliable_at_threshold.status == ModuleStatus.SUCCESS
    assert reliable_at_threshold.verdict == "potentially_reliable"


def test_high_confidence_fake_emits_evidence_spans_and_disclaimer(ruler_extractor) -> None:
    """High-confidence prediction emits evidence spans via occlusion and linguistic disclaimer."""
    card = _make_cred_card()

    def probs_fn(text: str) -> list[float]:
        return [0.08, 0.92] if "SHOCKING" in text else [0.65, 0.35]

    stub = StubClassifier(card, probs_fn=probs_fn)
    service = NLPService(credibility_classifier=stub, entity_extractor=ruler_extractor)

    result = service.analyze(
        user_text=(
            "Officials in Geneva published standard monthly statistics on Tuesday morning. "
            "SHOCKING secret plot exposed across Paris and London immediately without evidence!"
        )
    )
    assert result.status == ModuleStatus.SUCCESS
    assert result.verdict == "potentially_fake"
    assert result.credibility is not None
    assert result.credibility.risk_tier == RiskTier.HIGH
    assert LINGUISTIC_DISCLAIMER in result.warnings
    assert len(result.evidence_spans) >= 1
    assert any("SHOCKING" in span.text for span in result.evidence_spans)


def test_main_and_occlusion_predictions_share_one_batch() -> None:
    """The main prediction and explanation variants use one classifier call."""
    card = _make_cred_card()

    def probs_fn(text: str) -> list[float]:
        return [0.08, 0.92] if "SHOCKING" in text else [0.65, 0.35]

    stub = StubClassifier(card, probs_fn=probs_fn)
    service = NLPService(
        NLPConfig(ner_model_fallback=None),
        credibility_classifier=stub,
    )
    result = service.analyze(
        user_text=(
            "Officials in Geneva published standard monthly statistics on Tuesday morning. "
            "SHOCKING secret plot exposed across Paris and London immediately without evidence!"
        )
    )

    assert len(stub.calls) == 1
    assert len(stub.calls[0]) == 3
    assert any("SHOCKING" in span.text for span in result.evidence_spans)


def test_explanation_batch_failure_falls_back_to_main_prediction() -> None:
    """An explanation-only batch failure does not make the main credibility result fail."""
    card = _make_cred_card()

    class ExplanationBatchFailure(StubClassifier):
        def predict_proba(self, texts):
            if len(texts) > 1:
                self.calls.append(list(texts))
                raise RuntimeError("batch unavailable")
            return super().predict_proba(texts)

    stub = ExplanationBatchFailure(
        card,
        probs_fn=lambda _text: [0.08, 0.92],
    )
    service = NLPService(
        NLPConfig(ner_model_fallback=None),
        credibility_classifier=stub,
    )
    result = service.analyze(
        user_text=(
            "Officials in Geneva published standard monthly statistics on Tuesday morning. "
            "SHOCKING secret plot exposed across Paris and London immediately without evidence!"
        )
    )

    assert result.status == ModuleStatus.SUCCESS
    assert result.verdict == "potentially_fake"
    assert "explanation_generation_failed" in result.warnings


@pytest.mark.parametrize(
    "probs",
    [
        [float("nan"), 0.01],
        [0.01, float("inf")],
        [float("-inf"), 0.9],
        [False, True],
        [-0.1, 1.1],
        [0.0, 0.0],
        [0.01, 0.2],
        [0.8, 0.8],
    ],
)
def test_invalid_credibility_probabilities_never_produce_a_verdict(
    probs: list[float], tmp_path: Path
) -> None:
    service = NLPService(
        NLPConfig(registry_path=tmp_path / "empty.yaml", ner_model_fallback=None),
        credibility_classifier=StubClassifier(_make_cred_card(), fixed_probs=probs),
    )
    result = service.analyze(
        user_text=(
            "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain "
            "above seasonal targets despite circulating rumors."
        )
    )
    assert result.status == ModuleStatus.FAILURE
    assert result.error is not None and result.error.code == ErrorCode.INFERENCE_FAILURE
    assert result.verdict is None and result.credibility is None
    assert result.label_probabilities == {}


def test_classifier_runtime_error_isolated_as_failure_status(ruler_extractor) -> None:
    """Unexpected classifier exceptions map to ModuleStatus.FAILURE and INFERENCE_FAILURE."""
    stub = StubClassifier(_make_cred_card(), raise_exc=RuntimeError("boom"))
    service = NLPService(credibility_classifier=stub, entity_extractor=ruler_extractor)

    result = service.analyze(
        user_text=(
            "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain "
            "above seasonal targets despite rumors circulating online."
        )
    )
    assert result.status == ModuleStatus.FAILURE
    assert result.error is not None
    assert result.error.code == ErrorCode.INFERENCE_FAILURE
    assert len(result.entities) >= 1


def test_tiny_random_model_end_to_end_via_tmp_registry(
    tiny_classifier_factory,
    tmp_path: Path,
    ruler_extractor,
) -> None:
    """Registered tiny model runs end-to-end returning a valid NLPResult (no verdict check)."""
    model_dir = tiny_classifier_factory()
    weights = find_weights_file(model_dir)
    assert weights is not None

    reg_path = tmp_path / "registry.yaml"
    register_model(
        reg_path,
        "nlp_credibility",
        RegistryEntry(
            model_id="test-tiny-random",
            version="0.0.1",
            task="credibility",
            runtime=ModelRuntime.PYTORCH,
            path=str(model_dir),
            weights_sha256=sha256_file(weights),
            is_baseline=True,
        ),
    )

    cfg = NLPConfig(registry_path=reg_path, enable_explanations=True)
    service = NLPService(cfg, entity_extractor=ruler_extractor)
    result = service.analyze(
        user_text=(
            "Officials in Geneva confirmed that emergency reserves remain above seasonal targets "
            "despite rumors circulating online across Paris and London today."
        )
    )
    assert isinstance(result, NLPResult)
    assert result.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}
    assert result.model_meta is not None
    assert result.model_meta.model_id == "test-tiny-random"
    assert set(result.label_probabilities.keys()) == {"reliable", "fake"}
    assert service.describe_models()["nlp_credibility"] == "loaded"


def test_importing_nlp_service_does_not_import_heavy_ml_packages() -> None:
    """Importing ai.nlp.inference.service does not eagerly import torch, transformers, or spacy."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import sys, ai.nlp.inference.service; "
        "bad = [m for m in ('torch', 'transformers', 'spacy') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, check=True)
