"""Unit tests for credibility_decision, bias_decision, and NLPResult contract validity."""

from datetime import UTC, datetime

import pytest

from ai.nlp.datasets.label_schemes import DEFAULT_CREDIBILITY_POLARITIES
from ai.nlp.inference.decision import (
    bias_decision,
    credibility_decision,
    loaded_language_probability,
)
from ai.nlp.models.model_card import NLPModelCard
from shared.contracts.enums import BiasSlant, ModuleStatus, RiskTier
from shared.contracts.nlp import NLPResult


def _binary_card() -> NLPModelCard:
    return NLPModelCard(
        model_id="test-cred",
        version="1.0.0",
        task="credibility",
        base_model="deberta",
        labels=["reliable", "fake"],
        label_polarity={"reliable": "reliable", "fake": "fake"},
        created_at=datetime.now(UTC),
    )


def _sixway_card() -> NLPModelCard:
    labels = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
    return NLPModelCard(
        model_id="test-liar-6",
        version="1.0.0",
        task="credibility",
        base_model="deberta",
        labels=labels,
        label_polarity=DEFAULT_CREDIBILITY_POLARITIES["LIAR_SIXWAY"],
        created_at=datetime.now(UTC),
    )


def test_credibility_decision_outcomes_and_uncertainty_threshold() -> None:
    """Decision logic maps polarity probabilities and enforces confidence threshold."""
    card = _binary_card()

    fake_res = credibility_decision([0.1, 0.9], card)
    assert fake_res.module_status == ModuleStatus.SUCCESS
    assert fake_res.verdict == "potentially_fake"
    assert fake_res.credibility.risk_tier == RiskTier.HIGH
    assert fake_res.confidence == 0.8

    rel_res = credibility_decision([0.9, 0.1], card)
    assert rel_res.module_status == ModuleStatus.SUCCESS
    assert rel_res.verdict == "potentially_reliable"
    assert rel_res.credibility.risk_tier == RiskTier.LOW

    low_conf = credibility_decision([0.4, 0.6], card)
    assert low_conf.module_status == ModuleStatus.LOW_CONFIDENCE
    assert low_conf.verdict == "uncertain"
    assert low_conf.credibility.risk_tier == RiskTier.MODERATE

    tie_res = credibility_decision([0.5, 0.5], card)
    assert tie_res.module_status == ModuleStatus.LOW_CONFIDENCE
    assert tie_res.verdict == "uncertain"

    rounded = credibility_decision([0.499, 0.499], card)
    assert rounded.label_probabilities == {"reliable": 0.5, "fake": 0.5}
    assert rounded.verdict == "uncertain"

    high_thresh = credibility_decision([0.2, 0.8], card, decision_confidence_threshold=0.70)
    assert high_thresh.module_status == ModuleStatus.SUCCESS
    assert high_thresh.verdict == "uncertain"
    assert high_thresh.credibility.risk_tier == RiskTier.MODERATE

    built = NLPResult(
        status=high_thresh.module_status,
        confidence=high_thresh.confidence,
        alphabetic_token_count=20,
        verdict=high_thresh.verdict,
        predicted_label=high_thresh.predicted_label,
        label_probabilities=high_thresh.label_probabilities,
        credibility=high_thresh.credibility,
    )
    assert built.verdict == "uncertain"


def test_sixway_credibility_aggregation_and_bias_decision() -> None:
    """Six-way LIAR probabilities aggregate by polarity; bias and loaded language map cleanly."""
    six_card = _sixway_card()
    probs = [0.40, 0.30, 0.10, 0.10, 0.05, 0.05]
    decision = credibility_decision(probs, six_card)
    assert decision.predicted_label == "pants-fire"
    assert decision.credibility.risk_score == 0.8
    assert decision.confidence == 0.6
    assert decision.verdict == "potentially_fake"

    bias_card = NLPModelCard(
        model_id="bias",
        version="1.0.0",
        task="media_bias",
        base_model="bert-base-cased",
        labels=["left", "center", "right"],
        label_slant={
            "left": BiasSlant.LEFT,
            "center": BiasSlant.CENTER,
            "right": BiasSlant.RIGHT,
        },
        created_at=datetime.now(UTC),
    )
    bias_pred = bias_decision([0.1, 0.7, 0.2], bias_card, loaded_language_score=None)
    assert bias_pred.slant == BiasSlant.CENTER
    assert bias_pred.confidence == 0.5
    assert bias_pred.loaded_language_score is None
    with pytest.raises(ValueError, match="probabilities"):
        bias_decision([0.1, float("nan"), 0.9], bias_card)

    ll_card = NLPModelCard(
        model_id="ll",
        version="1.0.0",
        task="loaded_language",
        base_model="deberta",
        labels=["non_biased", "biased"],
        biased_label="biased",
        created_at=datetime.now(UTC),
    )
    assert loaded_language_probability([0.25, 0.75], ll_card) == 0.75
    with pytest.raises(ValueError, match="probabilities"):
        loaded_language_probability([float("inf"), 0.75], ll_card)
