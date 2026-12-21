"""NLP configuration schema with conservative defaults."""

from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field

from shared.constants import MIN_NLP_ALPHA_TOKENS
from shared.contracts.base import ContractBaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]


class NLPConfig(ContractBaseModel):
    """Runtime configuration for NLP inference, NER, and explainability."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        validate_assignment=True,
    )

    registry_path: Path = Field(
        default_factory=lambda: REPO_ROOT / "model_artifacts" / "registry.yaml"
    )
    credibility_role: str = "nlp_credibility"
    require_commercial_classifiers: bool = False
    media_bias_role: str = "nlp_media_bias"
    loaded_language_role: str = "nlp_loaded_language"
    ner_role: str = "nlp_ner"

    min_alpha_tokens: int = Field(default=MIN_NLP_ALPHA_TOKENS, ge=1)
    decision_confidence_threshold: float = Field(default=0.50, ge=0.50, le=0.99)
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    batch_size: int = Field(default=16, ge=1, le=256)

    enable_explanations: bool = True
    load_optional_classifiers: bool = True
    max_explanation_sentences: int = Field(default=8, ge=1, le=32)
    max_evidence_spans: int = Field(default=5, ge=1, le=10)

    max_entities: int = Field(default=100, ge=1, le=100)
    ner_model_fallback: str | None = "en_core_web_sm"
    geo_entity_labels: tuple[str, ...] = ("GPE", "LOC", "FAC")
    min_entity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    max_input_chars: int = Field(default=20_000, ge=100, le=200_000)
    long_input_alpha_tokens_warning: int = Field(default=120, ge=15)
