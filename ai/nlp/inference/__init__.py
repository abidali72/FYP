"""NLP inference predictors."""

from ai.nlp.inference.nli_stance import (
    NLIStanceClassifierProtocol,
    NLIStanceScores,
    TransformersNLIStanceClassifier,
)
from ai.nlp.inference.sentence_embedding import (
    DEFAULT_SENTENCE_MODEL_ID,
    TextEmbedderProtocol,
    TransformersSentenceEmbedder,
)
from ai.nlp.inference.urdu_translator import (
    DEFAULT_URDU_TRANSLATION_MODEL_ID,
    TransformersUrduTranslator,
    UrduTranslatorProtocol,
    contains_urdu_script,
)

__all__ = [
    "DEFAULT_SENTENCE_MODEL_ID",
    "DEFAULT_URDU_TRANSLATION_MODEL_ID",
    "NLIStanceClassifierProtocol",
    "NLIStanceScores",
    "TextEmbedderProtocol",
    "TransformersNLIStanceClassifier",
    "TransformersSentenceEmbedder",
    "TransformersUrduTranslator",
    "UrduTranslatorProtocol",
    "contains_urdu_script",
]
