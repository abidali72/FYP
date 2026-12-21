"""NLPService orchestrating preprocessing, NER, classification, and explainability."""

import re
import time
from threading import Lock

from ai.base.registry import ModelRegistry, RegistryError
from ai.nlp.config import NLPConfig
from ai.nlp.inference.decision import (
    bias_decision,
    credibility_decision,
    loaded_language_probability,
)
from ai.nlp.inference.explain import prepare_sentence_occlusions, sentence_occlusion_spans
from ai.nlp.inference.urdu_translator import contains_urdu_script
from ai.nlp.models.errors import ModelCardError, ModelIntegrityError, NLPModelUnavailableError
from ai.nlp.models.loader import SequenceClassifierProtocol, load_from_registry
from ai.nlp.models.ner import EntityExtractorProtocol, load_entity_extractor
from ai.nlp.preprocessing.text import prepare_input
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ErrorCode, ModuleStatus
from shared.contracts.errors import ErrorDetail
from shared.contracts.nlp import MediaBiasPrediction, NamedEntity, NLPResult

LINGUISTIC_DISCLAIMER = (
    "Scores reflect linguistic patterns learned from the training data; "
    "they are not factual verification."
)


class NLPService:
    """Complete modular NLP intelligence service implementing NLPServiceProtocol."""

    def __init__(
        self,
        config: NLPConfig | None = None,
        *,
        registry: ModelRegistry | None = None,
        credibility_classifier: SequenceClassifierProtocol | None = None,
        bias_classifier: SequenceClassifierProtocol | None = None,
        loaded_language_classifier: SequenceClassifierProtocol | None = None,
        entity_extractor: EntityExtractorProtocol | None = None,
    ) -> None:
        self.config = config or NLPConfig()
        self._explicit_registry = registry

        self._injected_credibility = credibility_classifier
        self._injected_bias = bias_classifier
        self._injected_loaded_language = loaded_language_classifier
        self._injected_ner = entity_extractor

        self._lock = Lock()
        self._loaded = False
        self._credibility: SequenceClassifierProtocol | None = credibility_classifier
        self._bias: SequenceClassifierProtocol | None = bias_classifier
        self._loaded_language: SequenceClassifierProtocol | None = loaded_language_classifier
        self._ner: EntityExtractorProtocol | None = entity_extractor
        self._model_states: dict[str, str] = {}
        self._load_warnings: list[str] = []

    def reload(self) -> None:
        """Clear cached lazy-loaded models so the next call reloads from registry."""
        with self._lock:
            self._loaded = False
            self._credibility = self._injected_credibility
            self._bias = self._injected_bias
            self._loaded_language = self._injected_loaded_language
            self._ner = self._injected_ner
            self._model_states = {}
            self._load_warnings = []

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return

            warnings: list[str] = []
            states: dict[str, str] = {}
            try:
                registry = (
                    self._explicit_registry
                    if self._explicit_registry is not None
                    else ModelRegistry.load(self.config.registry_path)
                )
            except RegistryError as exc:
                warnings.append(f"registry_error:{type(exc).__name__}")
                registry = ModelRegistry(
                    schema_version="1.0",
                    models={},
                    artifacts_root=self.config.registry_path.parent,
                )

            self._credibility, states[self.config.credibility_role] = self._resolve_classifier(
                injected=self._injected_credibility,
                registry=registry,
                role=self.config.credibility_role,
                warnings=warnings,
            )
            if self.config.load_optional_classifiers:
                self._bias, states[self.config.media_bias_role] = self._resolve_classifier(
                    injected=self._injected_bias,
                    registry=registry,
                    role=self.config.media_bias_role,
                    warnings=warnings,
                )
                self._loaded_language, states[self.config.loaded_language_role] = (
                    self._resolve_classifier(
                        injected=self._injected_loaded_language,
                        registry=registry,
                        role=self.config.loaded_language_role,
                        warnings=warnings,
                    )
                )
            else:
                self._bias = self._injected_bias
                self._loaded_language = self._injected_loaded_language
                states[self.config.media_bias_role] = (
                    "loaded" if self._injected_bias is not None else "disabled_low_memory"
                )
                states[self.config.loaded_language_role] = (
                    "loaded"
                    if self._injected_loaded_language is not None
                    else "disabled_low_memory"
                )

            if self._injected_ner is not None:
                self._ner = self._injected_ner
                states[self.config.ner_role] = "loaded"
            else:
                self._ner = load_entity_extractor(registry, self.config)
                states[self.config.ner_role] = "loaded" if self._ner is not None else "missing"

            self._model_states = states
            self._load_warnings = warnings
            self._loaded = True

    def _resolve_classifier(
        self,
        *,
        injected: SequenceClassifierProtocol | None,
        registry: ModelRegistry,
        role: str,
        warnings: list[str],
    ) -> tuple[SequenceClassifierProtocol | None, str]:
        if injected is not None:
            return injected, "loaded"
        entry = registry.get(role)
        if (
            self.config.require_commercial_classifiers
            and entry is not None
            and not entry.approved_for_release
        ):
            warnings.append(f"commercial_use_unverified:{role}")
            return None, "missing"
        try:
            loaded = load_from_registry(registry, role, self.config)
        except (
            NLPModelUnavailableError,
            ModelCardError,
            ModelIntegrityError,
            OSError,
            RuntimeError,
        ) as exc:
            warnings.append(f"model_load_error:{role}:{type(exc).__name__}")
            return None, "error"
        if loaded is None:
            return None, "missing"
        return loaded, "loaded"

    def describe_models(self) -> dict[str, str]:
        """Return availability state ('loaded', 'missing', or 'error') per NLP role."""
        self._ensure_loaded()
        return dict(self._model_states)

    @staticmethod
    def geographic_entities(result: NLPResult) -> list[NamedEntity]:
        """Filter geographic NamedEntity entries (GPE, LOC, FAC) from an NLPResult."""
        return [entity for entity in result.entities if entity.is_geographic]

    def analyze(self, *, user_text: str | None, ocr_text: str | None = None) -> NLPResult:
        """Analyze user and/or OCR text and return a validated NLPResult."""
        started = time.perf_counter()
        self._ensure_loaded()

        prepared = prepare_input(
            user_text,
            ocr_text,
            max_chars=self.config.max_input_chars,
        )
        warnings: list[str] = list(self._load_warnings)
        if prepared.truncated:
            warnings.append(f"input_truncated_to_{self.config.max_input_chars}_chars")

        entities: list[NamedEntity] = []
        sub_models: list[ModelMetadata] = []
        if self._ner is not None:
            try:
                ner_started = time.perf_counter()
                entities = self._ner.extract(prepared)
                ner_ms = int((time.perf_counter() - ner_started) * 1000)
                sub_models.append(self._ner.metadata.model_copy(update={"latency_ms": ner_ms}))
                warnings.extend(self._ner.last_warnings)
            except Exception:
                warnings.append("ner_failed")
        else:
            warnings.append("ner_model_unavailable")

        latin_token_count = len(re.findall(r"[A-Za-z]+", prepared.text))
        if contains_urdu_script(prepared.text) and latin_token_count < self.config.min_alpha_tokens:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            warnings.append("untranslated_urdu_input")
            return NLPResult(
                status=ModuleStatus.INSUFFICIENT_INPUT,
                status_reason=(
                    "Urdu/Arabic-script input requires English translation before English "
                    "linguistic credibility scoring; rely on external evidence verification."
                ),
                alphabetic_token_count=prepared.alphabetic_token_count,
                verdict="insufficient_information",
                sub_models=sub_models,
                warnings=warnings,
                entities=entities,
                processing_ms=elapsed_ms,
            )

        if prepared.alphabetic_token_count < self.config.min_alpha_tokens:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return NLPResult(
                status=ModuleStatus.INSUFFICIENT_INPUT,
                status_reason=(
                    f"Input contains {prepared.alphabetic_token_count} alphabetic tokens, "
                    f"below the minimum threshold of {self.config.min_alpha_tokens}."
                ),
                alphabetic_token_count=prepared.alphabetic_token_count,
                verdict="insufficient_information",
                sub_models=sub_models,
                warnings=warnings,
                entities=entities,
                processing_ms=elapsed_ms,
            )

        if self._credibility is None:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return NLPResult(
                status=ModuleStatus.UNAVAILABLE_MODEL,
                status_reason=(
                    "The credibility classifier is disabled pending commercial approval."
                    if f"commercial_use_unverified:{self.config.credibility_role}" in warnings
                    else f"Classifier {self.config.credibility_role} is unavailable."
                ),
                alphabetic_token_count=prepared.alphabetic_token_count,
                verdict=None,
                sub_models=sub_models,
                warnings=warnings,
                entities=entities,
                processing_ms=elapsed_ms,
            )

        try:
            cred_started = time.perf_counter()
            token_count = self._credibility.count_tokens(prepared.text)
            if token_count > self._credibility.card.max_length:
                warnings.append(f"input_truncated_to_{self._credibility.card.max_length}_tokens")
            if prepared.alphabetic_token_count > self.config.long_input_alpha_tokens_warning:
                warnings.append("long_input_exceeds_short_claim_training_domain")

            explanation_inputs = (
                [
                    text
                    for _, text in prepare_sentence_occlusions(
                        prepared,
                        max_sentences=self.config.max_explanation_sentences,
                    )
                ]
                if self.config.enable_explanations
                else []
            )
            try:
                prediction_batch = self._credibility.predict_proba(
                    [prepared.text, *explanation_inputs]
                )
            except Exception:
                if not explanation_inputs:
                    raise
                warnings.append("explanation_generation_failed")
                explanation_inputs = []
                prediction_batch = self._credibility.predict_proba([prepared.text])
            if not prediction_batch:
                raise ValueError("Credibility classifier returned no predictions.")
            cred_probs = prediction_batch[0]
            explanation_probs = prediction_batch[1:]
            if explanation_inputs and len(explanation_probs) != len(explanation_inputs):
                warnings.append("explanation_generation_failed")
                explanation_probs = []
            cred_ms = int((time.perf_counter() - cred_started) * 1000)
            cred_meta = self._credibility.metadata.model_copy(update={"latency_ms": cred_ms})
            decision = credibility_decision(
                cred_probs,
                self._credibility.card,
                decision_confidence_threshold=self.config.decision_confidence_threshold,
            )
        except Exception:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return NLPResult(
                status=ModuleStatus.FAILURE,
                status_reason="Unexpected error during NLP credibility classification.",
                alphabetic_token_count=prepared.alphabetic_token_count,
                verdict=None,
                sub_models=sub_models,
                warnings=warnings,
                error=ErrorDetail(
                    code=ErrorCode.INFERENCE_FAILURE,
                    message="NLP credibility inference failed.",
                    retryable=True,
                ),
                entities=entities,
                processing_ms=elapsed_ms,
            )

        loaded_lang_score: float | None = None
        if self._loaded_language is not None:
            try:
                ll_started = time.perf_counter()
                ll_probs = self._loaded_language.predict_proba([prepared.text])[0]
                ll_ms = int((time.perf_counter() - ll_started) * 1000)
                loaded_lang_score = loaded_language_probability(
                    ll_probs,
                    self._loaded_language.card,
                )
                sub_models.append(
                    self._loaded_language.metadata.model_copy(update={"latency_ms": ll_ms})
                )
            except Exception:
                warnings.append("loaded_language_inference_failed")

        bias_pred: MediaBiasPrediction | None = None
        if self._bias is not None:
            try:
                bias_started = time.perf_counter()
                bias_probs = self._bias.predict_proba([prepared.text])[0]
                bias_ms = int((time.perf_counter() - bias_started) * 1000)
                bias_pred = bias_decision(
                    bias_probs,
                    self._bias.card,
                    loaded_language_score=loaded_lang_score,
                )
                sub_models.append(self._bias.metadata.model_copy(update={"latency_ms": bias_ms}))
            except Exception:
                warnings.append("media_bias_inference_failed")

        evidence_spans = []
        if self.config.enable_explanations:
            try:
                evidence_spans = sentence_occlusion_spans(
                    self._credibility,
                    self._credibility.card,
                    prepared,
                    decision.credibility.risk_score,
                    max_sentences=self.config.max_explanation_sentences,
                    top_k=self.config.max_evidence_spans,
                    precomputed_probs=explanation_probs,
                )
            except Exception:
                warnings.append("explanation_generation_failed")

        warnings.append(LINGUISTIC_DISCLAIMER)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return NLPResult(
            status=decision.module_status,
            status_reason=(
                "Confidence below decision threshold; surfaced as uncertain."
                if decision.verdict == "uncertain"
                else None
            ),
            confidence=decision.confidence,
            model_meta=cred_meta,
            sub_models=sub_models,
            warnings=warnings,
            alphabetic_token_count=prepared.alphabetic_token_count,
            verdict=decision.verdict,
            predicted_label=decision.predicted_label,
            label_probabilities=decision.label_probabilities,
            credibility=decision.credibility,
            bias=bias_pred,
            sensationalism_score=None,
            evidence_spans=evidence_spans,
            entities=entities,
            processing_ms=elapsed_ms,
        )
