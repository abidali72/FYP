"""Pure decision logic mapping classifier probabilities to NLPResult sub-predictions."""

from collections.abc import Sequence
from dataclasses import dataclass

from ai.nlp.models.model_card import NLPModelCard
from shared.contracts.base import LOW_CONFIDENCE_THRESHOLD
from shared.contracts.enums import BiasSlant, ModuleStatus, RiskTier
from shared.contracts.nlp import (
    BiasProbabilities,
    CredibilityPrediction,
    MediaBiasPrediction,
    NLPVerdict,
)


@dataclass(frozen=True, slots=True)
class CredibilityDecision:
    """Structured credibility outcome derived from a model's training-label probabilities."""

    module_status: ModuleStatus
    verdict: NLPVerdict
    predicted_label: str
    label_probabilities: dict[str, float]
    credibility: CredibilityPrediction
    confidence: float


def _normalized_probabilities(probs: Sequence[float], labels: Sequence[str]) -> list[float]:
    """Reject invalid model output before aggregation, allowing the NLP contract's sum tolerance."""
    if len(probs) != len(labels):
        raise ValueError(f"Expected {len(labels)} probabilities, got {len(probs)}.")
    if not all(not isinstance(prob, bool) and 0.0 <= prob <= 1.0 for prob in probs):
        raise ValueError("Class probabilities must be finite and in [0, 1].")
    total = sum(probs)
    if not 0.99 <= total <= 1.01:
        raise ValueError("Class probabilities must sum to 1.0 (±0.01).")
    return [float(prob / total) for prob in probs]


def _round_probabilities(probs: Sequence[float], labels: Sequence[str]) -> dict[str, float]:
    rounded = [round(val, 4) for val in probs]
    diff = round(1.0 - sum(rounded), 4)
    if abs(diff) > 0:
        max_idx = max(range(len(rounded)), key=lambda idx: rounded[idx])
        rounded[max_idx] = round(min(1.0, max(0.0, rounded[max_idx] + diff)), 4)
    return dict(zip(labels, rounded, strict=True))


def credibility_decision(
    probs: Sequence[float],
    card: NLPModelCard,
    decision_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> CredibilityDecision:
    """Map credibility model probabilities into status, verdict, risk_tier, and margin conf."""
    if card.task != "credibility" or card.label_polarity is None:
        raise ValueError("credibility_decision requires a credibility model card.")

    normalized = _normalized_probabilities(probs, card.labels)
    label_probs = _round_probabilities(normalized, card.labels)
    p_fake = sum(
        prob for label, prob in label_probs.items() if card.label_polarity[label] == "fake"
    )
    p_reliable = sum(
        prob for label, prob in label_probs.items() if card.label_polarity[label] == "reliable"
    )

    confidence = round(min(1.0, max(0.0, abs(p_fake - p_reliable))), 4)
    risk_score = round(min(1.0, max(0.0, p_fake)), 4)

    module_status = (
        ModuleStatus.SUCCESS
        if confidence >= LOW_CONFIDENCE_THRESHOLD
        else ModuleStatus.LOW_CONFIDENCE
    )
    if confidence < decision_confidence_threshold:
        verdict: NLPVerdict = "uncertain"
        risk_tier = RiskTier.MODERATE
    elif p_fake > p_reliable:
        verdict = "potentially_fake"
        risk_tier = RiskTier.HIGH
    else:
        verdict = "potentially_reliable"
        risk_tier = RiskTier.LOW

    predicted_idx = max(range(len(card.labels)), key=lambda idx: probs[idx])
    predicted_label = card.labels[predicted_idx]

    return CredibilityDecision(
        module_status=module_status,
        verdict=verdict,
        predicted_label=predicted_label,
        label_probabilities=label_probs,
        credibility=CredibilityPrediction(
            risk_score=risk_score,
            risk_tier=risk_tier,
            confidence=confidence,
        ),
        confidence=confidence,
    )


def bias_decision(
    probs: Sequence[float],
    card: NLPModelCard,
    loaded_language_score: float | None = None,
) -> MediaBiasPrediction:
    """Aggregate media-bias probabilities by BiasSlant and compute margin confidence."""
    if card.task != "media_bias" or card.label_slant is None:
        raise ValueError("bias_decision requires a media_bias model card.")
    normalized = _normalized_probabilities(probs, card.labels)

    slant_totals: dict[BiasSlant, float] = {
        BiasSlant.LEFT: 0.0,
        BiasSlant.CENTER: 0.0,
        BiasSlant.RIGHT: 0.0,
    }
    for label, prob in zip(card.labels, normalized, strict=True):
        slant = card.label_slant[label]
        slant_totals[slant] += prob

    slant_order = (BiasSlant.LEFT, BiasSlant.CENTER, BiasSlant.RIGHT)
    rounded_map = _round_probabilities(
        [slant_totals[s] for s in slant_order],
        [s.value for s in slant_order],
    )
    sorted_slants = sorted(slant_order, key=lambda s: rounded_map[s.value], reverse=True)
    top_slant = sorted_slants[0]
    gap = rounded_map[sorted_slants[0].value] - rounded_map[sorted_slants[1].value]
    margin = round(min(1.0, max(0.0, gap)), 4)

    return MediaBiasPrediction(
        slant=top_slant,
        probabilities=BiasProbabilities(
            left=rounded_map[BiasSlant.LEFT.value],
            center=rounded_map[BiasSlant.CENTER.value],
            right=rounded_map[BiasSlant.RIGHT.value],
        ),
        loaded_language_score=(
            round(loaded_language_score, 4) if loaded_language_score is not None else None
        ),
        confidence=margin,
    )


def loaded_language_probability(probs: Sequence[float], card: NLPModelCard) -> float:
    """Return P(biased_label) from a loaded-language binary classifier."""
    if card.task != "loaded_language" or not card.biased_label:
        raise ValueError("loaded_language_probability requires a loaded_language model card.")
    normalized = _normalized_probabilities(probs, card.labels)
    idx = card.labels.index(card.biased_label)
    return round(normalized[idx], 4)
