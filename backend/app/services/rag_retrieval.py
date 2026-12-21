"""Claim extraction, lexical and semantic evidence ranking, and grounded synthesis."""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from textwrap import wrap
from typing import Protocol
from urllib.parse import urlsplit

from ai.base.fetch import ModelChecksumError
from app.services.event_clustering import (
    cluster_events,
    different_event_date,
    extract_primary_event_date,
)
from shared.contracts.nlp import NamedEntity
from shared.contracts.verification import (
    ClaimVerificationItem,
    ClaimVerificationStatus,
    EventClusterStance,
    EventClusterSummary,
    EvidencePassage,
    EvidenceSourceType,
    EvidenceVerdict,
    NewsStanceHint,
)

STOP_WORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "against",
        "all",
        "also",
        "although",
        "among",
        "and",
        "another",
        "any",
        "are",
        "around",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "breaking",
        "but",
        "can",
        "could",
        "dear",
        "did",
        "does",
        "doing",
        "during",
        "each",
        "either",
        "even",
        "every",
        "few",
        "follow",
        "for",
        "from",
        "further",
        "get",
        "got",
        "had",
        "has",
        "have",
        "having",
        "hello",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "however",
        "into",
        "its",
        "itself",
        "just",
        "like",
        "made",
        "make",
        "many",
        "may",
        "might",
        "more",
        "most",
        "much",
        "must",
        "neither",
        "newsletter",
        "nor",
        "not",
        "now",
        "off",
        "often",
        "once",
        "one",
        "only",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "per",
        "same",
        "says",
        "said",
        "share",
        "she",
        "should",
        "since",
        "some",
        "subscribe",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "today",
        "told",
        "too",
        "two",
        "under",
        "until",
        "update",
        "very",
        "via",
        "was",
        "way",
        "welcome",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "you",
        "your",
        "yours",
        "yesterday",
        "tomorrow",
    }
)

_ABBREVIATIONS: tuple[tuple[str, str], ...] = (
    ("U.S.", "U<DOT>S<DOT>"),
    ("U.K.", "U<DOT>K<DOT>"),
    ("E.U.", "E<DOT>U<DOT>"),
    ("U.N.", "U<DOT>N<DOT>"),
    ("Dr.", "Dr<DOT>"),
    ("Mr.", "Mr<DOT>"),
    ("Mrs.", "Mrs<DOT>"),
    ("Ms.", "Ms<DOT>"),
    ("Prof.", "Prof<DOT>"),
    ("Sen.", "Sen<DOT>"),
    ("Rep.", "Rep<DOT>"),
    ("St.", "St<DOT>"),
    ("Fig.", "Fig<DOT>"),
    ("vs.", "vs<DOT>"),
    ("e.g.", "e<DOT>g<DOT>"),
    ("i.e.", "i<DOT>e<DOT>"),
)

_ASSERTION_VERBS: frozenset[str] = frozenset(
    {
        "allocated",
        "announced",
        "approved",
        "arrested",
        "banned",
        "blocked",
        "built",
        "caused",
        "charged",
        "claimed",
        "closed",
        "collapsed",
        "confirmed",
        "cut",
        "declared",
        "denied",
        "died",
        "discovered",
        "dropped",
        "elected",
        "enacted",
        "established",
        "exceeded",
        "failed",
        "fell",
        "founded",
        "funded",
        "increased",
        "investigated",
        "issued",
        "killed",
        "launched",
        "linked",
        "lost",
        "ordered",
        "passed",
        "published",
        "raised",
        "reached",
        "reduced",
        "rejected",
        "released",
        "reported",
        "resigned",
        "revealed",
        "rose",
        "ruled",
        "signed",
        "suspended",
        "tested",
        "triggered",
        "voted",
        "warned",
        "won",
    }
)

_ATTRIBUTION_PHRASES: tuple[str, ...] = (
    "according to",
    "data shows",
    "officials said",
    "officials confirmed",
    "records show",
    "report found",
    "study found",
    "ministry announced",
    "spokesperson",
    "court ruled",
)

_OPINION_PHRASES: tuple[str, ...] = (
    "i think",
    "in my opinion",
    "believe it or not",
    "subscribe",
    "click here",
    "follow us",
    "read more",
    "share this",
)

_FALSE_RATING_HINTS: tuple[str, ...] = (
    "pants on fire",
    "mostly false",
    "half true",
    "partly false",
    "altered",
    "debunk",
    "disputed",
    "fabricated",
    "fake",
    "false",
    "hoax",
    "incorrect",
    "manipulated",
    "misattributed",
    "miscaptioned",
    "misleading",
    "no evidence",
    "satire",
    "unfounded",
    "untrue",
)

_TRUE_RATING_HINTS: tuple[str, ...] = (
    "mostly true",
    "accurate",
    "authentic",
    "confirmed",
    "correct",
    "factual",
    "true",
    "verified",
)

_NEGATED_FALSE_GUARDS: tuple[str, ...] = (
    "not false",
    "not fake",
    "not a hoax",
    "not fabricated",
    "not manipulated",
    "not misleading",
    "confirms claim is true",
    "confirmed true",
    "confirmed accurate",
    "claim is true",
    "claims are true",
    "report is true",
    "is accurate",
)

_REFUTATION_CUES: tuple[str, ...] = (
    "claim is false",
    "claims are false",
    "claim is fake",
    "claims are fake",
    "is false",
    "is fake",
    "is a hoax",
    "is untrue",
    "is fabricated",
    "is baseless",
    "is unfounded",
    "hoax report",
    "fake post claiming",
    "false post claiming",
    "false report",
    "falsehood",
    "fabricated",
    "debunk",
    "debunked",
    "did not happen",
    "never happened",
    "no evidence",
    "no scientific evidence",
    "discredited",
    "disproved",
    "disproven",
    "not true",
    "pants on fire",
    "pseudoscience",
    "quackery",
    "untrue",
    "doctored",
)

_QUERY_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "according",
        "actually",
        "allegedly",
        "anywhere",
        "breaking",
        "claim",
        "claimed",
        "claiming",
        "claims",
        "completely",
        "confirm",
        "confirmed",
        "confirms",
        "corrupt",
        "established",
        "every",
        "exclusive",
        "exist",
        "exists",
        "expose",
        "exposed",
        "facebook",
        "forever",
        "image",
        "leaked",
        "measurements",
        "media",
        "message",
        "miracle",
        "new",
        "news",
        "official",
        "officially",
        "officials",
        "people",
        "photo",
        "picture",
        "post",
        "really",
        "report",
        "reported",
        "reports",
        "rumor",
        "rumors",
        "rumour",
        "rumours",
        "scientist",
        "scientists",
        "secret",
        "shocking",
        "showing",
        "silenced",
        "social",
        "studies",
        "textbooks",
        "totally",
        "truth",
        "tweet",
        "urgent",
        "video",
        "viral",
        "watch",
        "whatsapp",
    }
)

_RUMOR_HEADLINE_CUES: tuple[str, ...] = (
    "wild claims",
    "viral claims",
    "unverified claims",
    "social media claims",
    "rumor spreads",
    "conspiracy about",
)

_COPULAR_LOCATIVE_TERMS: frozenset[str] = frozenset(
    {
        "locat",
        "situat",
        "base",
        "born",
        "call",
        "know",
        "part",
        "member",
        "capital",
        "consist",
    }
)

_OPEN_QUESTION_RE = re.compile(
    r"^\s*(?:(?:can|could|would)\s+you\s+(?:please\s+)?(?:tell\s+me|explain)\s+|"
    r"do\s+you\s+know\s+|please\s+tell\s+me\s+|tell\s+me\s+)?"
    r"(?:who|what|where|when|why|how|which)\b",
    re.IGNORECASE,
)

_POLAR_WRAPPER_RE = re.compile(
    r"^\s*(?:is\s+it\s+(?:true|accurate|correct|a\s+fact)\s+(?:that\s+)?|"
    r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:confirm|tell\s+me|check|verify)\s+(?:whether|if)\s+|"
    r"do\s+you\s+know\s+(?:whether|if)\s+|please\s+(?:tell\s+me|confirm)\s+(?:whether|if)\s+)",
    re.IGNORECASE,
)

_POLAR_AUX_RE = re.compile(
    r"^\s*(is|are|was|were|did|does|do|has|have|had|can|could|will|would|should)\b\s+(.+?)\s*[?؟]*\s*$",
    re.IGNORECASE,
)

_QUESTION_SCAFFOLD_RE = re.compile(
    r"^\s*(?:(?:can|could|would)\s+you\s+(?:please\s+)?(?:confirm|tell\s+me|explain|check|verify)\s+|"
    r"do\s+you\s+know\s+|please\s+(?:tell\s+me|confirm)\s+|is\s+it\s+(?:true|accurate|correct)\s+)?"
    r"(?:that|whether|if)?\s*(?:who|what|where|when|why|how|which|is|are|was|were|did|does|do|has|have|had|can|could|will|would|should)?\b",
    re.IGNORECASE,
)

_GENERIC_CORROBORATION_TERMS: frozenset[str] = frozenset(
    {
        "alleged",
        "allegedly",
        "article",
        "break",
        "breaking",
        "claim",
        "confirm",
        "day",
        "event",
        "example",
        "find",
        "found",
        "leak",
        "leaked",
        "make",
        "media",
        "new",
        "news",
        "official",
        "people",
        "photo",
        "post",
        "public",
        "report",
        "sample",
        "scientist",
        "show",
        "state",
        "story",
        "test",
        "time",
        "today",
        "truth",
        "update",
        "video",
        "viral",
        "year",
    }
)

_NEGATION_MARKERS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "neither",
        "without",
        "denied",
        "denies",
        "refuted",
        "refutes",
    }
)

_ANTONYM_PAIRS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"collapsed", "collapse", "destroyed", "closed", "closure", "shut"}),
        frozenset(
            {
                "open",
                "opened",
                "reopen",
                "reopened",
                "normally",
                "normal",
                "intact",
                "operating",
                "operates",
            }
        ),
    ),
    (
        frozenset({"banned", "ban", "prohibited", "outlawed", "halted", "suspended"}),
        frozenset({"allowed", "permitted", "approved", "legal", "active", "resumed"}),
    ),
    (
        frozenset({"died", "dead", "killed", "deceased"}),
        frozenset({"alive", "survived", "survives", "recovered"}),
    ),
    (
        frozenset(
            {
                "increased",
                "increase",
                "raised",
                "raises",
                "raise",
                "rose",
                "surged",
                "spiked",
                "hike",
                "hiked",
            }
        ),
        frozenset(
            {
                "decreased",
                "decrease",
                "fell",
                "dropped",
                "declined",
                "unchanged",
                "flat",
                "cut",
                "slash",
                "slashed",
            }
        ),
    ),
    (
        frozenset({"ceased", "stopped", "halted", "ended", "discontinued"}),
        frozenset({"continued", "continuing", "resumed", "persisted"}),
    ),
    (
        frozenset({"smaller", "smallest"}),
        frozenset({"larger", "largest"}),
    ),
    (
        frozenset({"flat"}),
        frozenset({"spheroid", "spherical", "round"}),
    ),
    (
        frozenset({"underwater", "submerged", "sunken"}),
        frozenset({"hilltop", "inland"}),
    ),
)

_PRIORITY_SHORT_ACRONYMS: frozenset[str] = frozenset(
    {
        "AI",
        "BBC",
        "CDC",
        "CNN",
        "CO2",
        "EU",
        "FBI",
        "FDA",
        "GDP",
        "IMF",
        "NASA",
        "NATO",
        "UK",
        "UN",
        "US",
        "USA",
        "WHO",
        "WTO",
    }
)

_SOURCE_PRIOR: dict[EvidenceSourceType, float] = {
    "fact_check": 0.08,
    "wikipedia": 0.05,
    "news": 0.04,
}


@dataclass(slots=True)
class RawCandidatePassage:
    """Intermediate passage extracted from any retrieval provider before BM25 ranking."""

    source_type: EvidenceSourceType
    provider: str
    title: str
    snippet: str
    url: str | None
    publisher: str | None
    published_at: str | None
    rating: str | None = None
    explicit_stance: NewsStanceHint | None = None


def _normalize_token(token: str) -> str:
    low = token.lower()
    if len(low) <= 4 or low.isdigit():
        return low
    for suffix in ("ingly", "edly", "ies", "ing", "ied", "ed", "es", "s"):
        if low.endswith(suffix) and len(low) - len(suffix) >= 3:
            if suffix in {"ies", "ied"}:
                return low[:-3] + "y"
            return low[: -len(suffix)]
    return low


_GROUPED_NUMBER = re.compile(r"(?<![\w,])\d{1,3}(?:,\d{3})+(?![\w,])")
_SEARCH_TOKEN = re.compile(rf"{_GROUPED_NUMBER.pattern}|[A-Za-z0-9-]+")


def tokenize_terms(text: str) -> list[str]:
    """Extract normalized index/query terms while keeping short acronyms and numbers."""
    tokens: list[str] = []
    text = _GROUPED_NUMBER.sub(lambda match: match[0].replace(",", ""), text)
    for raw in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", text):
        if raw.upper() in _PRIORITY_SHORT_ACRONYMS:
            tokens.append(raw.lower())
            continue
        if raw.isdigit() and len(raw) >= 2:
            tokens.append(raw)
            continue
        low = raw.lower()
        if len(low) < 3 or low in STOP_WORDS:
            continue
        tokens.append(_normalize_token(raw))
    return tokens


def _is_sentence_initial(text: str, pos: int) -> bool:
    prefix = text[:pos].rstrip()
    return not prefix or prefix[-1] in ".!?\n"


def extract_surface_query_tokens(
    text: str,
    *,
    title: str | None = None,
    entities: Sequence[NamedEntity] | None = None,
    max_terms: int = 7,
) -> list[str]:
    """Select clean search keywords prioritizing named entities, acronyms, and numbers."""
    ordered: list[str] = []
    seen_lower: set[str] = set()

    def _add_candidate(term: str, *, allow_noise: bool = False) -> None:
        cleaned = term.strip(".,:;!?\"'()[]{}")
        low = cleaned.lower()
        if not cleaned or low in seen_lower or low in STOP_WORDS:
            return
        if not allow_noise and low in _QUERY_NOISE_WORDS:
            return
        if cleaned.isdigit() or cleaned.upper() in _PRIORITY_SHORT_ACRONYMS or len(cleaned) >= 3:
            seen_lower.add(low)
            ordered.append(cleaned)

    if entities:
        sorted_entities = sorted(
            entities,
            key=lambda ent: (
                0 if ent.label in {"GPE", "LOC", "ORG", "PERSON", "EVENT"} else 1,
                ent.start_char,
            ),
        )
        for ent in sorted_entities:
            for part in _SEARCH_TOKEN.findall(ent.text):
                _add_candidate(part, allow_noise=True)
                if len(ordered) >= max_terms:
                    return ordered

    if title:
        for part in _SEARCH_TOKEN.findall(title):
            _add_candidate(part)
            if len(ordered) >= max_terms:
                return ordered

    for match in _SEARCH_TOKEN.finditer(text):
        part = match.group(0)
        mid_sentence_proper = (
            len(part) >= 2 and part[0].isupper() and not _is_sentence_initial(text, match.start())
        )
        if (
            mid_sentence_proper
            or part.upper() in _PRIORITY_SHORT_ACRONYMS
            or part.replace(",", "").isdigit()
        ):
            _add_candidate(part)
            if len(ordered) >= max_terms:
                return ordered
    for part in _SEARCH_TOKEN.findall(text):
        _add_candidate(part)
        if len(ordered) >= max_terms:
            return ordered
    return ordered


_META_CLAIM_PREFIX_RE = re.compile(
    r"^\s*(?:(?:a\s+)?(?:viral\s+)?(?:social\s+media\s+)?(?:message|post|tweet|video|photo|picture|image|rumor|rumour|report)\s+"
    r"(?:on\s+\w+\s+)?(?:claims?|says?|shows?|showing|alleges?|claiming)\s+(?:that\s+)?|"
    r"according\s+to\s+(?:viral|social\s+media|unverified)\s+(?:posts?|claims?|reports?)[,:]?\s*)",
    re.IGNORECASE,
)

_SPECULATION_PATTERNS = re.compile(
    r"\b(?:may|might|could|would|risks?|warn(?:ed|s|ing)?|project(?:ed|s|ing)?|"
    r"forecast(?:ed|s)?|propos(?:ed|es|ing)?|drafting|considering|weighing|"
    r"plans?\s+to|could\s+be|urges?\s+readiness|set\s+to\s+announce|coming\s+today|"
    r"likely\s+to\s+(?:hold|cut|raise|keep|announce|remain)|"
    r"by\s+20(?:2[7-9]|3\d|4\d))\b",
    re.IGNORECASE,
)

_ALLEGATION_ONLY_PATTERNS = re.compile(
    r"\b(?:without\s+evidence|unsubstantiated|unconfirmed|unnamed\s+(?:sources?|commentators?|officials?)|"
    r"blogger\s+wrote|critics\s+(?:were\s+)?demand(?:ing|ed)|speculated\s+online|"
    r"(?:viral|social\s+media)\s+post\s+claim(?:ed|s)?|"
    r"(?:opposition|spokesperson|critic|witness)\s+alleged|"
    r"defense\s+counsel\s+(?:alleged|stated|claimed|said|argued|insisted)|"
    r"alleged\s+(?:without|that|at\s+(?:a|the)\s+(?:press|media|briefing|rally)))\b",
    re.IGNORECASE,
)

_SINCE_CESSATION_RE = re.compile(
    r"\b(?:ceased|stopped|ended|halted|discontinued|banned|outlawed|shut\s+down|"
    r"never\s+(?:happened|occurred|burned|operated)|no\s+longer)\b.*\bsince\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def _is_temporal_continuity_contradiction(claim_text: str, passage_text: str) -> bool:
    """Return True when a 'ceased/stopped since YYYY' claim meets continued action in >YYYY."""
    match = _SINCE_CESSATION_RE.search(claim_text)
    if match is None:
        return False
    since_year = int(match.group(1))
    passage_years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", passage_text)}
    return any(year > since_year for year in passage_years)


_ARCHIVE_FOOTAGE_RE = re.compile(
    r"\b(?:archive\s+(?:footage|video|photo|image)|file\s+(?:photo|footage|image)|"
    r"old\s+(?:video|photo|image)|resurfaced)\b",
    re.IGNORECASE,
)

_CURRENT_CLAIM_TIME_RE = re.compile(
    r"\b(?:today|tonight|yesterday|this\s+morning|breaking|right\s+now|new\s+202[4-9]|current)\b",
    re.IGNORECASE,
)

_DISTINCT_ENTITY_SYNONYMS: dict[str, str] = {
    "u.s.": "usa",
    "u.s": "usa",
    "us": "usa",
    "usa": "usa",
    "united states": "usa",
    "america": "usa",
    "american": "usa",
    "u.k.": "uk",
    "uk": "uk",
    "united kingdom": "uk",
    "britain": "uk",
    "british": "uk",
    "england": "uk",
    "u.n.": "un",
    "un": "un",
    "united nations": "un",
    "who": "who",
    "world health organization": "who",
    "ecb": "ecb",
    "european central bank": "ecb",
    "sbp": "sbp",
    "state bank of pakistan": "sbp",
    "pakistan": "pakistan",
    "pakistani": "pakistan",
    "china": "china",
    "chinese": "china",
    "india": "india",
    "indian": "india",
    "nigeria": "nigeria",
    "nigerian": "nigeria",
    "switzerland": "switzerland",
    "swiss": "switzerland",
    "france": "france",
    "french": "france",
    "texas": "texas",
}

_MONTH_AND_DAY_PROPER: frozenset[str] = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "fact",
        "check",
        "false",
        "true",
        "fake",
        "hoax",
        "breaking",
        "update",
        "report",
        "news",
        "viral",
        "post",
        "source",
        "claims",
        "claim",
        "supreme",
        "court",
        "ministry",
        "government",
        "federal",
        "national",
        "state",
        "city",
        "province",
        "district",
        "the",
    }
)


def _strip_meta_claim_prefix(text: str) -> str:
    stripped = _META_CLAIM_PREFIX_RE.sub("", text).strip()
    return stripped if len(stripped) >= 12 else text


def split_candidate_sentences(
    text: str, *, minimum_chars: int = 20, maximum_chars: int | None = 300
) -> list[str]:
    """Split text into clean sentences while protecting abbreviations and decimals."""
    cleaned = re.sub(r"https?://\S+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []

    protected = cleaned
    for abbr, token in _ABBREVIATIONS:
        protected = protected.replace(abbr, token)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)

    chunks = re.split(r"(?<=[.!?])\s+|\n+|\s*;\s+", protected)
    results: list[str] = []
    seen: set[str] = set()
    for raw in chunks:
        restored = raw.replace("<DOT>", ".").strip(" -•\t\r\n")
        if len(restored) < minimum_chars:
            continue
        if maximum_chars is not None and len(restored) > maximum_chars:
            restored = restored[: maximum_chars - 3].rstrip() + "..."
        key = restored.lower()
        if key not in seen:
            seen.add(key)
            results.append(restored)
    return results


def score_check_worthiness(
    sentence: str,
    entities: Sequence[NamedEntity] | None = None,
) -> float:
    """Estimate factual check-worthiness in [0.05, 0.99] using deterministic signals."""
    low = sentence.lower()
    words = re.findall(r"[A-Za-z0-9'-]+", sentence)
    word_count = len(words)
    score = 0.28

    if re.search(r"\d+(?:\.\d+)?%?|\$\d+|\b(?:19|20)\d{2}\b", sentence):
        score += 0.20

    proper_nouns = sum(
        1
        for idx, tok in enumerate(words)
        if (idx > 0 and tok[:1].isupper() and tok.lower() not in STOP_WORDS)
        or tok.upper() in _PRIORITY_SHORT_ACRONYMS
    )
    if entities:
        ent_hits = sum(1 for ent in entities if ent.text.lower() in low)
        proper_nouns = max(proper_nouns, ent_hits)
    score += min(0.22, proper_nouns * 0.08)

    normalized_words = {_normalize_token(w) for w in words} | {w.lower() for w in words}
    if normalized_words & _ASSERTION_VERBS:
        score += 0.22

    if any(phrase in low for phrase in _ATTRIBUTION_PHRASES):
        score += 0.12

    if 7 <= word_count <= 34:
        score += 0.08

    if sentence.strip().endswith("?") or any(phrase in low for phrase in _OPINION_PHRASES):
        score -= 0.26

    return round(min(0.99, max(0.05, score)), 4)


def extract_prioritized_claims(
    text: str,
    *,
    title: str | None = None,
    entities: Sequence[NamedEntity] | None = None,
    external_scores: dict[str, float] | None = None,
    limit: int = 3,
    minimum_chars: int = 20,
) -> list[tuple[str, float]]:
    """Extract and rank check-worthy claims cleanly without external API dependency."""
    candidates = split_candidate_sentences(text, minimum_chars=minimum_chars)
    if title and title.strip():
        clean_title = re.sub(r"\s+", " ", title).strip()
        if 15 <= len(clean_title) <= 220 and clean_title.lower() not in {
            c.lower() for c in candidates
        }:
            candidates.append(clean_title)
    if not candidates:
        fallback = re.sub(r"\s+", " ", (title or text)).strip()[:220]
        return [(fallback, score_check_worthiness(fallback, entities))] if fallback else []

    scored: list[tuple[str, float]] = []
    single_question = len(candidates) == 1 and is_any_question(candidates[0])
    for sent in candidates:
        base_score = score_check_worthiness(sent, entities)
        if single_question:
            base_score = max(base_score, 0.58)
        if external_scores:
            ext = external_scores.get(sent.lower())
            if ext is None:
                for key, val in external_scores.items():
                    if key in sent.lower() or sent.lower() in key:
                        ext = val
                        break
            if ext is not None:
                base_score = round(min(0.99, max(base_score, (0.4 * base_score) + (0.6 * ext))), 4)
        scored.append((sent, base_score))

    scored.sort(key=lambda item: item[1], reverse=True)
    selected: list[tuple[str, float]] = []
    selected_terms: list[set[str]] = []
    for sentence, confidence in scored:
        terms = set(tokenize_terms(sentence))
        if any(_jaccard_similarity(terms, prior) >= 0.80 for prior in selected_terms):
            continue
        selected.append((sentence, confidence))
        selected_terms.append(terms)
        if len(selected) >= limit:
            break
    return selected


def build_search_queries(
    text: str,
    *,
    title: str | None = None,
    entities: Sequence[NamedEntity] | None = None,
) -> tuple[str, list[str]]:
    """Construct clean news and Wikipedia queries preserving entities and acronyms."""
    core_text = _strip_meta_claim_prefix(text)
    if is_any_question(core_text):
        core_text = _strip_question_scaffolding(core_text)
    news_terms = extract_surface_query_tokens(
        core_text, title=title, entities=entities, max_terms=6
    )
    news_query = " ".join(news_terms)

    wiki_queries: list[str] = []
    seen_wiki: set[str] = set()

    if entities:
        entity_phrases: list[str] = []
        for ent in sorted(
            entities,
            key=lambda e: 0 if e.label in {"ORG", "EVENT", "GPE", "PERSON", "FAC"} else 1,
        ):
            clean_ent = re.sub(r"\s+", " ", ent.text).strip()
            if len(clean_ent) >= 2 and clean_ent.lower() not in seen_wiki:
                seen_wiki.add(clean_ent.lower())
                entity_phrases.append(clean_ent)
            if len(entity_phrases) >= 2:
                break
        if entity_phrases:
            extra_topic = [
                t for t in news_terms if t.lower() not in " ".join(entity_phrases).lower()
            ][:2]
            wiki_queries.append(" ".join([*entity_phrases[:1], *extra_topic]).strip())
            if len(entity_phrases) >= 2:
                wiki_queries.append(" ".join(entity_phrases[:2]))

    if not wiki_queries and news_terms:
        non_num_primary = [
            tok for tok in news_terms if not re.fullmatch(r"\d+(?:\.\d+)?", tok.replace(",", ""))
        ]
        wiki_queries.append(" ".join((non_num_primary or news_terms)[:4]))

    if len(wiki_queries) == 1:
        primary_tokens = [tok for tok in wiki_queries[0].split() if tok]
        non_numeric_news = [
            tok for tok in news_terms if not re.fullmatch(r"\d+(?:\.\d+)?", tok.replace(",", ""))
        ]
        non_numeric_tokens = [
            tok
            for tok in primary_tokens
            if not re.fullmatch(r"\d+(?:\.\d+)?", tok.replace(",", ""))
        ]
        if len(news_terms) >= 4 and len(non_numeric_news) >= 4:
            topic_terms = non_numeric_news[1:4]
        elif len(primary_tokens) >= 4 or len(non_numeric_tokens) < len(primary_tokens):
            topic_terms = non_numeric_tokens[:3] or primary_tokens[:3]
        else:
            topic_terms = []
        if topic_terms:
            topic_query = " ".join(topic_terms).strip()
            if topic_query and topic_query.lower() != wiki_queries[0].lower():
                wiki_queries.append(topic_query)

    dedup_wiki: list[str] = []
    for query in wiki_queries:
        norm = query.strip()
        if norm and norm.lower() not in {q.lower() for q in dedup_wiki}:
            dedup_wiki.append(norm[:140])
    return news_query[:180], dedup_wiki[:2]


def chunk_extract_passages(
    extract: str,
    *,
    max_chars: int = 380,
    max_chunks: int = 3,
    overlap_sentences: int = 0,
) -> list[str]:
    """Chunk longer article or Wikipedia extracts into coherent multi-sentence passages."""
    if not extract or not extract.strip():
        return []
    normalized_extract = re.sub(
        r"\n?\s*={2,}\s*([^=\n]+?)\s*={2,}\s*\n?",
        "\n\n",
        extract,
    )
    cleaned = re.sub(r"\s+", " ", normalized_extract).strip()
    if not cleaned:
        return []
    sentences = [
        part
        for paragraph in re.split(r"\n\s*\n", normalized_extract)
        for sentence in split_candidate_sentences(paragraph, minimum_chars=8, maximum_chars=None)
        for part in wrap(sentence, width=max_chars, break_on_hyphens=False)
    ]
    if not sentences:
        return [cleaned[:max_chars]]

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    overlap = max(0, int(overlap_sentences))
    for sent in sentences:
        projected = buf_len + (1 if buf else 0) + len(sent)
        if buf and projected > max_chars:
            chunks.append(" ".join(buf))
            if len(chunks) >= max_chunks:
                buf = []
                break
            carry = buf[-overlap:] if (overlap > 0 and len(buf) > 1) else []
            while carry and (sum(len(s) for s in carry) + len(carry) + len(sent) > max_chars):
                carry = carry[1:]
            buf = [*carry, sent]
            buf_len = sum(len(s) for s in buf) + max(0, len(buf) - 1)
        else:
            buf.append(sent)
            buf_len = projected
    if buf and len(chunks) < max_chunks:
        chunks.append(" ".join(buf))
    return chunks[:max_chunks]


def normalize_fact_check_rating(rating: str | None) -> NewsStanceHint:
    """Map publisher textual rating strings into corroborating / contradicting / related."""
    if not rating:
        return "related"
    low = rating.lower().strip()
    if any(guard in low for guard in _NEGATED_FALSE_GUARDS):
        return "corroborating"
    if any(hint in low for hint in _FALSE_RATING_HINTS):
        return "contradicting"
    if any(hint in low for hint in _TRUE_RATING_HINTS):
        return "corroborating"
    return "related"


_UNCHANGED_STATE_WORDS: frozenset[str] = frozenset(
    {
        "unchanged",
        "steady",
        "held",
        "holds",
        "hold",
        "kept",
        "keeps",
        "keep",
        "maintained",
        "maintains",
        "remain",
        "remains",
        "remained",
        "flat",
    }
)
_MOVEMENT_TO_WORDS: frozenset[str] = frozenset(
    {
        "raised",
        "raises",
        "raise",
        "hiked",
        "hike",
        "increased",
        "increase",
        "cut",
        "slashed",
        "slash",
        "decreased",
        "decrease",
        "lowered",
        "lower",
        "rose",
        "fell",
        "dropped",
    }
)


def _is_same_target_unchanged_transition(claim_text: str, passage_text: str) -> bool:
    """True when claim says a metric held unchanged at X and passage reports a prior move to X."""
    c_words = set(re.findall(r"[a-z]+", claim_text.lower()))
    p_words = set(re.findall(r"[a-z]+", passage_text.lower()))
    if not (c_words & _UNCHANGED_STATE_WORDS and p_words & _MOVEMENT_TO_WORDS):
        return False
    c_nums = _extract_numeric_tokens(claim_text)
    p_nums = _extract_numeric_tokens(passage_text)
    return bool(c_nums and p_nums and c_nums.issubset(p_nums))


def _has_antonym_conflict(claim_words: set[str], passage_words: set[str]) -> bool:
    for left, right in _ANTONYM_PAIRS:
        if (claim_words & left and passage_words & right) or (
            claim_words & right and passage_words & left
        ):
            return True
    return False


def _infer_proper_noun_terms(claim_text: str, entities: Sequence[NamedEntity] | None) -> set[str]:
    inferred: set[str] = set()
    if entities:
        for ent in entities:
            inferred.update(tokenize_terms(ent.text))
    for match in re.finditer(r"[A-Za-z0-9-]+", claim_text):
        word = match.group(0)
        if (
            len(word) >= 2
            and word[0].isupper()
            and not _is_sentence_initial(claim_text, match.start())
        ):
            inferred.update(tokenize_terms(word))
    return inferred


def is_open_question(text: str) -> bool:
    """Return True when input is an open-ended WH-question rather than a declarative claim."""
    stripped = text.strip()
    if not stripped:
        return False
    if _OPEN_QUESTION_RE.match(stripped):
        if stripped.endswith(("?", "؟")):
            return True
        tokens = set(tokenize_terms(stripped))
        if not (tokens & _ASSERTION_VERBS):
            return True
    return False


_SUBJECT_DETERMINERS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "my",
        "our",
        "their",
        "his",
        "her",
        "its",
        "all",
        "some",
        "many",
        "most",
        "no",
        "any",
        "such",
    }
)
_SUBJECT_PRONOUNS: frozenset[str] = frozenset({"there", "it", "he", "she", "they", "we", "you"})
_PREDICATE_BREAK_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "not",
        "never",
        "still",
        "already",
        "really",
        "actually",
        "currently",
        "in",
        "on",
        "at",
        "from",
        "to",
        "for",
        "with",
        "by",
        "under",
        "over",
        "near",
        "between",
        "among",
        "part",
        "located",
        "situated",
        "based",
        "headquartered",
        "alive",
        "dead",
        "closed",
        "open",
        "banned",
        "legal",
        "illegal",
        "true",
        "false",
        "real",
        "fake",
        "available",
        "safe",
        "effective",
        "responsible",
    }
)
_COPULAR_AUX_SET: frozenset[str] = frozenset(
    {"is", "are", "was", "were", "has", "have", "had", "can", "could", "will", "would", "should"}
)


def is_polar_question(text: str) -> bool:
    """Return True when input is a Yes/No question rather than an open WH-question."""
    stripped = text.strip()
    if not stripped or is_open_question(stripped):
        return False
    if _POLAR_WRAPPER_RE.match(stripped):
        return True
    return bool(stripped.endswith(("?", "؟")) and _POLAR_AUX_RE.match(stripped))


def is_any_question(text: str) -> bool:
    """Return True for either an open WH-question or a polar Yes/No question."""
    return is_open_question(text) or is_polar_question(text)


def _strip_question_scaffolding(text: str) -> str:
    stripped = _POLAR_WRAPPER_RE.sub("", text.strip())
    stripped = _QUESTION_SCAFFOLD_RE.sub("", stripped).strip(" ?؟")
    return stripped or text.strip().rstrip("?؟")


def polar_question_to_hypothesis(text: str) -> str:
    """Rewrite a Yes/No question into an affirmative declarative hypothesis for NLI."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    wrapped = _POLAR_WRAPPER_RE.match(cleaned)
    if wrapped is not None:
        inner = cleaned[wrapped.end() :].strip(" ?؟")
        if inner and not _POLAR_AUX_RE.match(inner):
            return (inner[0].upper() + inner[1:]).rstrip(".") + "."
        cleaned = inner

    match = _POLAR_AUX_RE.match(cleaned)
    if match is None:
        return cleaned.rstrip("?؟.") + "."

    aux = match.group(1).lower()
    body = match.group(2).strip(" ?؟.")
    tokens = body.split()
    if len(tokens) < 2:
        return body + "."

    split_idx = 1
    seen_head_noun = False
    for idx, tok in enumerate(tokens):
        low = tok.lower().strip(",.;:")
        if idx == 0 and low in _SUBJECT_PRONOUNS:
            split_idx = 1
            break
        if low in _SUBJECT_DETERMINERS and idx == 0:
            split_idx = idx + 1
            continue
        if seen_head_noun and (
            low in _PREDICATE_BREAK_WORDS
            or low in _ASSERTION_VERBS
            or (
                tok[:1].islower()
                and low not in {"of", "and", "for", "the", "in"}
                and (low.endswith(("ing", "ed", "en")) or low in STOP_WORDS)
            )
        ):
            split_idx = idx
            break
        if low not in _SUBJECT_DETERMINERS and low not in {"of", "and", "for", "the"}:
            seen_head_noun = True
        split_idx = idx + 1
        if idx >= 5 and seen_head_noun:
            break

    if split_idx <= 0 or split_idx >= len(tokens):
        return body + "."

    subject = " ".join(tokens[:split_idx])
    predicate = " ".join(tokens[split_idx:])
    if aux in _COPULAR_AUX_SET or aux in {"did", "does", "do"}:
        # "Does Water boil..." -> "Water does boil..." keeps tense/grammar sound for DeBERTa NLI.
        if predicate.lower().startswith("not "):
            rebuilt = f"{subject} {aux} {predicate}"
        elif aux in {"did", "do"} and predicate.split()[0].lower() in _ASSERTION_VERBS:
            rebuilt = f"{subject} {predicate}"
        else:
            rebuilt = f"{subject} {aux} {predicate}"
    else:
        rebuilt = f"{subject} {aux} {predicate}"
    rebuilt = rebuilt.strip().rstrip(".") + "."
    return rebuilt[0].upper() + rebuilt[1:]


def _effective_claim_hypothesis(claim_text: str) -> str:
    """Use declarative hypothesis for Yes/No questions while keeping WH/claims intact."""
    if is_polar_question(claim_text):
        return polar_question_to_hypothesis(claim_text)
    return claim_text


_PREVENTIVE_CLAIM_VERBS: frozenset[str] = frozenset(
    {"avoid", "avoided", "avoids", "avert", "averted", "averts", "prevent", "prevented", "prevents"}
)


def _has_targeted_negation(
    passage_text: str,
    substantive_shared: set[str],
    claim_terms: set[str],
    *,
    predicate_terms: set[str] | None = None,
) -> bool:
    """Return True only when a negation marker sits near a shared substantive claim term."""
    if not substantive_shared:
        return False
    substantive_claim_count = max(1, len(claim_terms - _GENERIC_CORROBORATION_TERMS))
    shared_ratio = len(substantive_shared) / substantive_claim_count
    if shared_ratio < 0.30:
        return False

    raw_words = re.findall(r"[a-z0-9]+", passage_text.lower())
    if not raw_words:
        return False
    norm_words = [_normalize_token(w) for w in raw_words]
    for idx, word in enumerate(raw_words):
        if word not in _NEGATION_MARKERS:
            continue
        start = max(0, idx - 3)
        end = min(len(raw_words), idx + 6)
        for pos in range(start, end):
            if pos == idx:
                continue
            token_hit = (
                raw_words[pos] in substantive_shared or norm_words[pos] in substantive_shared
            )
            if not token_hit:
                continue
            if shared_ratio >= 0.45:
                return True
            if predicate_terms and (
                raw_words[pos] in predicate_terms or norm_words[pos] in predicate_terms
            ):
                return True
    return False


def _has_incompatible_metric_contradiction(
    claim_text: str,
    passage_text: str,
    *,
    substantive_shared: set[str],
    coverage: float,
) -> bool:
    """Detect conflicting non-year metrics on tightly overlapping claim/passage subjects."""
    c_pct = "%" in _normalize_percent_phrasing(claim_text)
    p_pct = "%" in _normalize_percent_phrasing(passage_text)
    relaxed_pct_overlap = c_pct and p_pct and len(substantive_shared) >= 3 and coverage >= 0.25
    if not relaxed_pct_overlap and (coverage < 0.35 or len(substantive_shared) < 2):
        return False
    c_vals = [float(n) for n in _extract_numeric_tokens(claim_text)]
    p_vals = [float(n) for n in _extract_numeric_tokens(passage_text)]
    if not c_vals or not p_vals:
        return False
    if set(c_vals) & set(p_vals):
        return False
    min_rel_diff = min(abs(a - b) / max(1e-6, max(abs(a), abs(b))) for a in c_vals for b in p_vals)
    return min_rel_diff > 0.25 and not _is_approximate_quantity_match(claim_text, passage_text)


_CALENDAR_MONTH_TERMS: frozenset[str] = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)


def _has_topic_terms(shared: set[str]) -> bool:
    """Dates and numbers can refine a match but cannot identify its subject."""
    return any(re.search(r"[a-z]", term) for term in shared - _CALENDAR_MONTH_TERMS)


def classify_stance(
    claim_or_query: str,
    passage_text: str,
    *,
    entities: Sequence[NamedEntity] | None = None,
    source_type: EvidenceSourceType = "news",
    title: str = "",
) -> NewsStanceHint:
    """Classify passage stance with negation, antonym, and background-context guards."""
    haystack = re.sub(r"\s+", " ", passage_text).lower().strip()
    if not haystack:
        return "related"

    if is_open_question(claim_or_query):
        return "related"

    negated_false = any(guard in haystack for guard in _NEGATED_FALSE_GUARDS)
    if not negated_false and any(cue in haystack for cue in _REFUTATION_CUES):
        return "contradicting"

    if source_type == "news":
        lead_sentence = haystack.split(".")[0]
        if "?" in lead_sentence or any(cue in haystack for cue in _RUMOR_HEADLINE_CUES):
            return "related"

    claim_terms = set(tokenize_terms(claim_or_query))
    entity_terms = _infer_proper_noun_terms(claim_or_query, entities)
    passage_terms = set(tokenize_terms(passage_text))
    shared_terms = claim_terms & passage_terms
    substantive_shared = shared_terms - _GENERIC_CORROBORATION_TERMS
    overlap = len(shared_terms)
    title_affirms = bool(
        title
        and source_type == "news"
        and _title_affirms_claim_core(claim_or_query, title, entities=entities)
    )
    if not title_affirms and (overlap < 2 or not _has_topic_terms(substantive_shared)):
        return "related"

    claim_raw_words = set(re.findall(r"[a-z]+", claim_or_query.lower()))
    passage_raw_words = set(re.findall(r"[a-z]+", haystack))
    if (
        not title_affirms
        and _has_antonym_conflict(claim_raw_words, passage_raw_words)
        and not _is_same_target_unchanged_transition(claim_or_query, passage_text)
    ):
        return "contradicting"

    predicate_terms = (claim_terms - entity_terms) - _GENERIC_CORROBORATION_TERMS
    substantive_claim_count = max(1, len(claim_terms - _GENERIC_CORROBORATION_TERMS))
    coverage = len(substantive_shared) / substantive_claim_count

    claim_neg = bool(claim_raw_words & _NEGATION_MARKERS) or bool(
        claim_raw_words & _PREVENTIVE_CLAIM_VERBS
    )
    passage_neg = bool(passage_raw_words & _NEGATION_MARKERS)
    if (
        not title_affirms
        and not negated_false
        and not claim_neg
        and passage_neg
        and _has_targeted_negation(
            haystack,
            substantive_shared,
            claim_terms,
            predicate_terms=predicate_terms,
        )
    ):
        return "contradicting"

    # Only block corroboration when both claim and passage cite conflicting event years,
    # unless a "ceased/stopped since YYYY" claim is refuted by later continued action.
    claim_years = set(re.findall(r"\b(?:19|20)\d{2}\b", claim_or_query))
    passage_years = set(re.findall(r"\b(?:19|20)\d{2}\b", passage_text))
    if (
        len(claim_years) == 1
        and len(passage_years) == 1
        and claim_years != passage_years
        and not _is_temporal_continuity_contradiction(claim_or_query, passage_text)
    ):
        return "related"

    # Require substantive domain overlap (exclude generic words like 'leaked'/'confirm').
    if not title_affirms and len(substantive_shared) < 2:
        return "related"

    if (
        source_type == "news"
        and not title_affirms
        and _has_incompatible_metric_contradiction(
            claim_or_query,
            passage_text,
            substantive_shared=substantive_shared,
            coverage=coverage,
        )
    ):
        return "contradicting"

    # Catch competing winner outcomes on the same competition (e.g. "X won final" vs "Y defeated Z")
    if (
        source_type == "news"
        and bool({"won", "win", "winner"} & claim_raw_words)
        and bool({"won", "win", "defeated", "defeat", "beat"} & passage_raw_words)
        and _has_entity_or_location_conflict(claim_or_query, passage_text, for_contradiction=False)
    ):
        return "contradicting"

    # Distinguish encyclopedic entity mentions from predicate/event corroboration.
    predicate_hits = len(predicate_terms & passage_terms)

    if source_type == "wikipedia":
        if (len(substantive_shared) >= 3 and predicate_hits >= 2) or (
            len(substantive_shared) >= 4 and predicate_hits >= 1
        ):
            return "corroborating"
        if (
            predicate_terms
            and predicate_terms <= _COPULAR_LOCATIVE_TERMS
            and len(substantive_shared) >= 3
            and coverage >= 0.60
        ):
            return "corroborating"
        return "related"

    if predicate_terms and predicate_hits == 0:
        return "related"

    non_date_predicates = predicate_terms - _CALENDAR_MONTH_TERMS
    if not title_affirms and len(non_date_predicates) >= 4:
        non_date_hits = len(non_date_predicates & passage_terms)
        if non_date_hits / len(non_date_predicates) < 0.28:
            return "related"

    if not title_affirms and len(substantive_shared) < 3 and coverage < 0.30:
        return "related"

    return "corroborating"


def compute_bm25_scores(
    query_terms: list[str],
    documents: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 relevance scores across a small retrieved passage corpus."""
    if not query_terms or not documents:
        return [0.0 for _ in documents]

    tokenized_docs = [tokenize_terms(doc) for doc in documents]
    doc_count = len(tokenized_docs)
    avgdl = sum(len(doc) for doc in tokenized_docs) / max(1, doc_count)
    if avgdl <= 0.0:
        return [0.0 for _ in documents]

    df: Counter[str] = Counter()
    for doc in tokenized_docs:
        df.update(set(doc))

    unique_q = list(dict.fromkeys(query_terms))
    scores: list[float] = []
    for doc_tokens in tokenized_docs:
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        total = 0.0
        for term in unique_q:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (doc_count - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            total += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(total)
    return scores


logger = logging.getLogger(__name__)


class _NLIStanceScoreProtocol(Protocol):
    stance: NewsStanceHint


class NLIStancePredictorProtocol(Protocol):
    """Structural protocol for batched NLI cross-encoder stance scoring."""

    def is_available(self) -> bool: ...

    def predict_stance_batch(
        self, pairs: Sequence[tuple[str, str]]
    ) -> Sequence[_NLIStanceScoreProtocol]: ...


class SentenceEmbedderProtocol(Protocol):
    """Structural protocol for local BERT sentence embeddings."""

    embedding_centering: bool
    semantic_floor: float

    def is_available(self) -> bool: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


def _select_sentence_embedder(
    sentence_embedder: SentenceEmbedderProtocol | None,
    nli_classifier: NLIStancePredictorProtocol | None,
) -> SentenceEmbedderProtocol | None:
    """Prefer the dedicated MiniLM embedder; fall back to the NLI encoder."""
    for candidate in (sentence_embedder, nli_classifier):
        if candidate is None or not callable(getattr(candidate, "embed_texts", None)):
            continue
        try:
            if candidate.is_available():
                return candidate
        except Exception:
            continue
    return None


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _candidate_text(title: str, snippet: str) -> str:
    """Read a story headline and body without duplicating the title text."""
    clean_title = re.sub(r"\s+", " ", title).strip()
    clean_snippet = re.sub(r"\s+", " ", snippet).strip()
    if not clean_snippet:
        return clean_title
    if not clean_title:
        return clean_snippet
    title_low = clean_title.casefold()
    snippet_low = clean_snippet.casefold()
    if snippet_low == title_low or snippet_low.startswith(title_low):
        return clean_snippet
    return f"{clean_title}. {clean_snippet}"


def _has_topical_overlap(
    claim_text: str,
    passage_text: str,
    entities: Sequence[NamedEntity] | None = None,
) -> bool:
    """Require substantive shared terms before a cross-encoder may override stance."""
    claim_terms = set(tokenize_terms(claim_text))
    passage_terms = set(tokenize_terms(passage_text))
    shared = (claim_terms & passage_terms) - _GENERIC_CORROBORATION_TERMS
    if entities:
        entity_terms = {tok for ent in entities for tok in tokenize_terms(ent.text)}
        shared |= (entity_terms & passage_terms) - _GENERIC_CORROBORATION_TERMS
    if not _has_topic_terms(shared):
        return False
    substantive = claim_terms - _GENERIC_CORROBORATION_TERMS
    if len(shared) >= 2:
        return True
    if len(shared) == 1:
        c_roots = {t[:5] for t in substantive if len(t) >= 5 and t not in shared}
        p_roots = {
            t[:5]
            for t in (passage_terms - _GENERIC_CORROBORATION_TERMS)
            if len(t) >= 5 and t not in shared
        }
        if c_roots & p_roots:
            return True
    return bool(substantive) and (len(shared) / len(substantive)) >= 0.30


def _anchors_headline_rating(claim: str, passage: str) -> bool:
    """Check that a headline rating applies to the same claim."""
    claim_terms = set(tokenize_terms(claim)) - _GENERIC_CORROBORATION_TERMS
    passage_terms = set(tokenize_terms(passage))
    shared = len(claim_terms.intersection(passage_terms))
    years = r"\b(?:19|20)\d{2}\b"
    claim_years = set(re.findall(years, claim))
    evidence_years = set(re.findall(years, passage))
    if len(claim_years) == len(evidence_years) == 1 and claim_years != evidence_years:
        return False

    def quantities(text: str) -> set[int]:
        matches = re.findall(r"(?<!\w)(\d{1,3}(?:,\d{3})+|\d+)([km]?)(?!\w)", text.lower())
        values = {
            int(digits.replace(",", "")) * {"": 1, "k": 1_000, "m": 1_000_000}[suffix]
            for digits, suffix in matches
            if len(digits) <= 12
        }
        return {value for value in values if value >= 1000 and not 1900 <= value <= 2099}

    claim_q = quantities(claim)
    passage_q = quantities(passage)
    if claim_q and passage_q and not (claim_q & passage_q):
        return False

    if shared >= max(min(3, len(claim_terms)), math.ceil(0.45 * len(claim_terms))):
        return True
    if re.search(r"\b(?:fact[- ]?check\s*:|claim\s+about)\b", passage, re.IGNORECASE):
        proper_claim_terms = {
            _normalize_token(tok)
            for tok in re.findall(r"\b[A-Z][A-Za-z'-]{2,}\b", claim)
            if tok.lower() not in STOP_WORDS
            and _normalize_token(tok) not in _GENERIC_CORROBORATION_TERMS
        }
        if len(proper_claim_terms & passage_terms) >= 2:
            return True
    if shared < 3:
        return False

    return bool(claim_q & passage_q)


def _headline_declares_false(title: str) -> bool:
    """Recognize explicit false/hoax verdicts while ignoring topical uses like 'fake bank cards'."""
    return bool(
        re.search(
            r"^\s*(?:(?:quick\s+)?fact[ -]?check\s*:\s*)?"
            r"(?:false|fake|hoax|debunked|fabricated)\s*:",
            title,
            re.IGNORECASE,
        )
        or re.search(
            r"^\s*(?:(?:quick\s+)?fact[ -]?check\s*:\s*)?(?:hoax|fake|fabricated)\s+"
            r"(?:report|post|claim|claims|news|story|video|message)\b",
            title,
            re.IGNORECASE,
        )
        or re.search(
            r"\b(?:is\s+(?:FALSE|FAKE|HOAX|UNTRUE|FABRICATED|DEBUNKED)|"
            r"FALSE|FAKE|HOAX|PANTS ON FIRE)\b"
            r"(?=\s*(?:$|[|–—\-:]|(?:[A-Z][A-Za-z.&']*(?:\s+[A-Z][A-Za-z.&']*){0,3})\s*$))",
            title,
        )
    )


def _headline_declares_true(title: str) -> bool:
    """Recognize explicit true/verified fact-check verdicts without colliding with false ratings."""
    if _headline_declares_false(title):
        return False
    return bool(
        re.search(
            r"^\s*(?:(?:quick\s+)?fact[ -]?check\s*:\s*)?(?:true|verified|confirmed)\s*:",
            title,
            re.IGNORECASE,
        )
        or re.search(
            r"\bis\s+(?:TRUE|ACCURATE|AUTHENTIC|CONFIRMED)\b"
            r"(?=\s*(?:$|[|–—\-:]|(?:[A-Z][A-Za-z.&']*(?:\s+[A-Z][A-Za-z.&']*){0,3})\s*$))",
            title,
        )
    )


def respect_news_headline_rating(
    claim: str, title: str, snippet: str, stance: NewsStanceHint
) -> NewsStanceHint:
    """Honor explicit headline veracity verdicts and keep mismatched numbers untouched."""
    combined = f"{title} {snippet}".strip()
    low = combined.lower()
    if _headline_declares_false(title) and not any(g in low for g in _NEGATED_FALSE_GUARDS):
        if stance in {"corroborating", "related"} and _anchors_headline_rating(claim, combined):
            return "contradicting"
    elif _headline_declares_true(title) and _anchors_headline_rating(claim, combined):
        if stance in {"related", "contradicting"}:
            return "corroborating"
    elif _headline_declares_true(title) and stance == "contradicting":
        claim_terms = set(tokenize_terms(claim)) - _GENERIC_CORROBORATION_TERMS
        if claim_terms and len(claim_terms.intersection(tokenize_terms(combined))) >= 2:
            return "related"
    return stance


_NON_PROPER_ENTITY_WORDS: frozenset[str] = frozenset(
    {
        "administration",
        "authorities",
        "council",
        "curfew",
        "defense",
        "drug",
        "food",
        "government",
        "health",
        "industrial",
        "local",
        "mayor",
        "ministry",
        "official",
        "officials",
        "opposition",
        "original",
        "police",
        "protesters",
        "provincial",
        "regulators",
        "senator",
        "spacecraft",
        "spanning",
        "suspect",
        "union",
    }
)


def _extract_distinct_entities(text: str) -> set[str]:
    """Extract normalized proper entity tokens and multi-word named spans for conflict checks."""
    entities: set[str] = set()
    # Multi-word capitalized spans
    for match in re.finditer(r"\b([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+){1,3})\b", text):
        span_low = match.group(1).lower()
        canonical = _DISTINCT_ENTITY_SYNONYMS.get(span_low, span_low)
        words = [w for w in canonical.split() if w not in _MONTH_AND_DAY_PROPER]
        while words and (words[0] in STOP_WORDS or words[0] in _NON_PROPER_ENTITY_WORDS):
            words = words[1:]
        while words and (words[-1] in STOP_WORDS or words[-1] in _NON_PROPER_ENTITY_WORDS):
            words = words[:-1]
        if words:
            joined = " ".join(words)
            if joined not in _NON_PROPER_ENTITY_WORDS:
                entities.add(joined)
    # Single capitalized / acronym tokens (skip sentence-initial non-acronym common words)
    for match in re.finditer(r"\b([A-Z][A-Za-z.-]{1,24}|[A-Z]{2,6})\b", text):
        tok = match.group(1).strip(".")
        low = tok.lower()
        if (
            low in _MONTH_AND_DAY_PROPER
            or low in STOP_WORDS
            or low in _NON_PROPER_ENTITY_WORDS
            or len(low) < 2
        ):
            continue
        if _is_sentence_initial(text, match.start()) and not tok.isupper() and len(tok) <= 6:
            # Keep sentence-initial capitalized tokens only when clear proper entities
            if low in _QUERY_NOISE_WORDS or low in {
                "when",
                "there",
                "these",
                "those",
                "after",
                "while",
                "some",
                "many",
            }:
                continue
        canonical = _DISTINCT_ENTITY_SYNONYMS.get(low, low)
        entities.add(canonical)
    return entities


def _normalize_percent_phrasing(text: str) -> str:
    """Normalize '12pc', '12 pct', '12 per cent', and '12 percent' to '12%'."""
    return re.sub(
        r"(?<!\w)(\d+(?:\.\d+)?)\s*(?:%|pc\.?|pct\.?|per\s+cent|percent)(?!\w)",
        r"\1%",
        text,
        flags=re.IGNORECASE,
    )


def _extract_numeric_tokens(text: str) -> set[str]:
    """Normalize standalone numbers/percentages and spelled scales for compatibility checks."""
    nums: set[str] = set()
    normalized = _normalize_percent_phrasing(text.lower())
    pattern = re.compile(
        r"(?<!\w)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:([km])|(thousand|million|billion)\b)?(%?)(?!\w)",
        re.IGNORECASE,
    )
    scale_map = {
        "k": 1_000,
        "thousand": 1_000,
        "m": 1_000_000,
        "million": 1_000_000,
        "billion": 1_000_000_000,
    }
    for match in pattern.finditer(normalized):
        raw, short_mult, word_mult, _pct = match.groups()
        mult = short_mult or word_mult or ""
        clean = raw.replace(",", "")
        try:
            val = float(clean)
        except ValueError:
            continue
        if 1900 <= val <= 2099 and not mult:
            continue
        if mult in scale_map:
            val *= scale_map[mult]
        nums.add(str(int(val)) if val.is_integer() else f"{val:.2f}")
    return nums


_APPROX_MODIFIER_RE = re.compile(
    r"\b(?:approximately|approx\.?|about|around|nearly|almost|roughly|estimated\s+at)\b",
    re.IGNORECASE,
)


def _is_approximate_quantity_match(claim_text: str, passage_text: str) -> bool:
    """Return True when an approximate claim number agrees closely (<=15%) with passage value."""
    if not _APPROX_MODIFIER_RE.search(claim_text):
        return False
    c_vals = [float(n) for n in _extract_numeric_tokens(claim_text)]
    p_vals = [float(n) for n in _extract_numeric_tokens(passage_text)]
    if not c_vals or not p_vals:
        return False
    for cv in c_vals:
        if cv == 0.0:
            continue
        for pv in p_vals:
            if abs(cv - pv) / max(1.0, abs(cv)) <= 0.15:
                return True
    return False


_LOCATION_TO_COUNTRY: dict[str, str] = {
    "afghanistan": "afghanistan",
    "afghan": "afghanistan",
    "kabul": "afghanistan",
    "argentina": "argentina",
    "argentine": "argentina",
    "australia": "australia",
    "australian": "australia",
    "sydney": "australia",
    "canberra": "australia",
    "austria": "austria",
    "vienna": "austria",
    "bangladesh": "bangladesh",
    "dhaka": "bangladesh",
    "belgium": "belgium",
    "brussels": "belgium",
    "brazil": "brazil",
    "brazilian": "brazil",
    "canada": "canada",
    "canadian": "canada",
    "ottawa": "canada",
    "toronto": "canada",
    "chile": "chile",
    "chilean": "chile",
    "china": "china",
    "chinese": "china",
    "beijing": "china",
    "shanghai": "china",
    "colombia": "colombia",
    "colombian": "colombia",
    "denmark": "denmark",
    "danish": "denmark",
    "egypt": "egypt",
    "egyptian": "egypt",
    "cairo": "egypt",
    "ethiopia": "ethiopia",
    "ethiopian": "ethiopia",
    "france": "france",
    "french": "france",
    "germany": "germany",
    "german": "germany",
    "berlin": "germany",
    "ghana": "ghana",
    "ghanaian": "ghana",
    "greece": "greece",
    "greek": "greece",
    "athens": "greece",
    "hungary": "hungary",
    "hungarian": "hungary",
    "india": "india",
    "indian": "india",
    "delhi": "india",
    "mumbai": "india",
    "new delhi": "india",
    "indonesia": "indonesia",
    "indonesian": "indonesia",
    "jakarta": "indonesia",
    "iran": "iran",
    "iranian": "iran",
    "tehran": "iran",
    "iraq": "iraq",
    "iraqi": "iraq",
    "baghdad": "iraq",
    "ireland": "ireland",
    "irish": "ireland",
    "dublin": "ireland",
    "israel": "israel",
    "israeli": "israel",
    "italy": "italy",
    "italian": "italy",
    "rome": "italy",
    "japan": "japan",
    "japanese": "japan",
    "tokyo": "japan",
    "jordan": "jordan",
    "jordanian": "jordan",
    "kazakhstan": "kazakhstan",
    "kenya": "kenya",
    "kenyan": "kenya",
    "nairobi": "kenya",
    "kuwait": "kuwait",
    "kuwaiti": "kuwait",
    "lebanon": "lebanon",
    "lebanese": "lebanon",
    "beirut": "lebanon",
    "malaysia": "malaysia",
    "malaysian": "malaysia",
    "mexico": "mexico",
    "mexican": "mexico",
    "morocco": "morocco",
    "moroccan": "morocco",
    "nepal": "nepal",
    "nepali": "nepal",
    "kathmandu": "nepal",
    "netherlands": "netherlands",
    "dutch": "netherlands",
    "amsterdam": "netherlands",
    "new zealand": "new zealand",
    "nigeria": "nigeria",
    "nigerian": "nigeria",
    "lagos": "nigeria",
    "abuja": "nigeria",
    "norway": "norway",
    "norwegian": "norway",
    "oslo": "norway",
    "oman": "oman",
    "omani": "oman",
    "pakistan": "pakistan",
    "pakistani": "pakistan",
    "islamabad": "pakistan",
    "karachi": "pakistan",
    "lahore": "pakistan",
    "peshawar": "pakistan",
    "quetta": "pakistan",
    "rawalpindi": "pakistan",
    "sindh": "pakistan",
    "punjab": "pakistan",
    "balochistan": "pakistan",
    "kurram": "pakistan",
    "sbp": "pakistan",
    "state bank of pakistan": "pakistan",
    "palestine": "palestine",
    "palestinian": "palestine",
    "gaza": "palestine",
    "peru": "peru",
    "peruvian": "peru",
    "philippines": "philippines",
    "philippine": "philippines",
    "manila": "philippines",
    "poland": "poland",
    "polish": "poland",
    "warsaw": "poland",
    "portugal": "portugal",
    "portuguese": "portugal",
    "qatar": "qatar",
    "qatari": "qatar",
    "doha": "qatar",
    "romania": "romania",
    "romanian": "romania",
    "russia": "russia",
    "russian": "russia",
    "moscow": "russia",
    "saudi arabia": "saudi arabia",
    "saudi": "saudi arabia",
    "riyadh": "saudi arabia",
    "singapore": "singapore",
    "south africa": "south africa",
    "south african": "south africa",
    "south korea": "south korea",
    "korean": "south korea",
    "seoul": "south korea",
    "spain": "spain",
    "spanish": "spain",
    "madrid": "spain",
    "sri lanka": "sri lanka",
    "colombo": "sri lanka",
    "sudan": "sudan",
    "sudanese": "sudan",
    "sweden": "sweden",
    "swedish": "sweden",
    "switzerland": "switzerland",
    "swiss": "switzerland",
    "geneva": "switzerland",
    "zurich": "switzerland",
    "syria": "syria",
    "syrian": "syria",
    "damascus": "syria",
    "taiwan": "taiwan",
    "taiwanese": "taiwan",
    "tanzania": "tanzania",
    "tanzanian": "tanzania",
    "thailand": "thailand",
    "thai": "thailand",
    "bangkok": "thailand",
    "turkey": "turkey",
    "turkish": "turkey",
    "turkiye": "turkey",
    "ankara": "turkey",
    "istanbul": "turkey",
    "uae": "uae",
    "united arab emirates": "uae",
    "dubai": "uae",
    "abu dhabi": "uae",
    "ukraine": "ukraine",
    "ukrainian": "ukraine",
    "kyiv": "ukraine",
    "united kingdom": "uk",
    "uk": "uk",
    "britain": "uk",
    "british": "uk",
    "england": "uk",
    "london": "uk",
    "united states": "usa",
    "usa": "usa",
    "america": "usa",
    "american": "usa",
    "texas": "usa",
    "california": "usa",
    "uruguay": "uruguay",
    "uruguayan": "uruguay",
    "montevideo": "uruguay",
    "venezuela": "venezuela",
    "venezuelan": "venezuela",
    "vietnam": "vietnam",
    "vietnamese": "vietnam",
    "yemen": "yemen",
    "yemeni": "yemen",
    "zimbabwe": "zimbabwe",
}

_COUNTRY_TOKEN_RE = re.compile(
    r"\b("
    + "|".join(re.escape(k) for k in sorted(_LOCATION_TO_COUNTRY, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)

_HEADLINE_NON_ENTITY_WORDS: frozenset[str] = frozenset(
    {
        "announces",
        "announce",
        "announced",
        "bank",
        "benchmark",
        "businesses",
        "central",
        "coming",
        "decision",
        "expansive",
        "final",
        "holds",
        "holding",
        "interest",
        "keep",
        "keeping",
        "keeps",
        "kept",
        "key",
        "last",
        "leave",
        "leaves",
        "leaving",
        "likely",
        "maintain",
        "maintained",
        "maintains",
        "meeting",
        "monetary",
        "new",
        "officials",
        "percent",
        "policy",
        "rate",
        "rates",
        "says",
        "slam",
        "slams",
        "unchanged",
        "urges",
        "warns",
    }
)

_HOLD_RATE_SYNONYMS: frozenset[str] = frozenset(
    {
        "hold",
        "holds",
        "held",
        "keep",
        "keeps",
        "kept",
        "maintain",
        "maintains",
        "maintained",
        "unchanged",
        "left",
        "steady",
        "status",
        "quo",
    }
)


def _extract_countries(text: str) -> set[str]:
    """Extract canonical country identifiers from country names, demonyms, and major cities."""
    found: set[str] = set()
    for match in _COUNTRY_TOKEN_RE.finditer(text):
        key = match.group(1).lower()
        # Require uppercase for bare 'us' if checked separately; here only unambiguous keys exist.
        found.add(_LOCATION_TO_COUNTRY[key])
    # Distinguish Paris, Texas vs Paris, France only via explicit qualifiers handled elsewhere.
    return found


def _title_affirms_claim_core(
    claim_text: str,
    title: str,
    *,
    entities: Sequence[NamedEntity] | None = None,
) -> bool:
    """Return True when a news headline affirms the claim's core entity, action, and numbers."""
    clean_title = re.sub(r"\s+", " ", title or "").strip()
    if not clean_title or "?" in clean_title:
        return False
    t_low = clean_title.lower()
    if _headline_declares_false(clean_title):
        return False
    if any(cue in t_low for cue in _REFUTATION_CUES):
        return False
    if any(cue in t_low for cue in _RUMOR_HEADLINE_CUES):
        return False
    if _SPECULATION_PATTERNS.search(clean_title) and not _SPECULATION_PATTERNS.search(claim_text):
        return False
    t_words = set(re.findall(r"[a-z]+", t_low))
    c_words = set(re.findall(r"[a-z]+", claim_text.lower()))
    if (t_words & _NEGATION_MARKERS) and not (c_words & _NEGATION_MARKERS):
        return False

    c_cty = _extract_countries(claim_text)
    t_cty = _extract_countries(clean_title)
    if c_cty and t_cty and c_cty.isdisjoint(t_cty):
        return False

    if _has_antonym_conflict(c_words, t_words):
        return False

    # Require numeric agreement when the claim specifies concrete quantities.
    c_nums = _extract_numeric_tokens(claim_text)
    if c_nums:
        t_nums = _extract_numeric_tokens(clean_title)
        if not t_nums or not c_nums.issubset(t_nums):
            return False

    def _canon_core(txt: str) -> set[str]:
        norm = txt.lower()
        for syn, can in _DISTINCT_ENTITY_SYNONYMS.items():
            if len(syn) >= 3 and syn in norm:
                norm = re.sub(rf"\b{re.escape(syn)}\b", can, norm)
        norm = _normalize_percent_phrasing(norm)
        raw = set(tokenize_terms(norm)) - _GENERIC_CORROBORATION_TERMS
        if raw & _HOLD_RATE_SYNONYMS:
            raw = (raw - _HOLD_RATE_SYNONYMS) | {"hold_unchanged"}
        return raw

    c_core = _canon_core(claim_text)
    t_core = _canon_core(clean_title)
    shared = c_core & t_core
    ent_terms = _infer_proper_noun_terms(claim_text, entities)
    # Require >= 3 overlapping core concepts (or >= 2 when backed by matching numeric tokens).
    needed = 2 if c_nums else 3
    if len(shared) < needed:
        return False
    if not _has_topic_terms(shared):
        return False
    # Guard against matching solely on a shared country/person name with no action/predicate term.
    pred_shared = shared - ent_terms - c_cty - t_cty
    return len(pred_shared) >= 1


def _has_entity_or_location_conflict(
    claim_text: str,
    passage_text: str,
    *,
    for_contradiction: bool = False,
) -> bool:
    """Detect when claim and passage center on incompatible named locations, orgs, or people."""
    c_countries = _extract_countries(claim_text)
    p_countries = _extract_countries(passage_text)
    if c_countries and p_countries and c_countries.isdisjoint(p_countries):
        return True

    c_ents = _extract_distinct_entities(claim_text)
    p_ents = _extract_distinct_entities(passage_text)
    if not c_ents or not p_ents:
        return False

    # Expand passage entity string matches including synonym canonicalization
    p_low = passage_text.lower()
    for syn, can in _DISTINCT_ENTITY_SYNONYMS.items():
        if re.search(rf"\b{re.escape(syn)}\b", p_low):
            p_ents.add(can)
    c_low = claim_text.lower()
    for syn, can in _DISTINCT_ENTITY_SYNONYMS.items():
        if re.search(rf"\b{re.escape(syn)}\b", c_low):
            c_ents.add(can)

    # Known organization/agency equivalence allowances (e.g. WHO <-> UN agency)
    if ("who" in c_ents or "world health" in c_ents) and ("un" in p_ents or "un agency" in p_low):
        return False

    # Check token-level containment inside entity sets
    def _covered(ent: str, target_ents: set[str], target_low: str) -> bool:
        if ent in target_ents:
            return True
        parts = ent.split()
        if all(part in target_low or part in target_ents for part in parts):
            return True
        return False

    missing_c = [e for e in c_ents if not _covered(e, p_ents, p_low)]
    extra_p = [e for e in p_ents if not _covered(e, c_ents, c_low)]
    if not (missing_c and extra_p):
        return False

    overlap_ents = [e for e in c_ents if _covered(e, p_ents, p_low)]
    # Complete entity substitution (no shared named entity) is always incompatible
    if not overlap_ents:
        return True

    claim_toks = set(tokenize_terms(claim_text)) - _GENERIC_CORROBORATION_TERMS
    pass_toks = set(tokenize_terms(passage_text)) - _GENERIC_CORROBORATION_TERMS
    shared_non_ent = (claim_toks & pass_toks) - {t for e in c_ents for t in tokenize_terms(e)}

    # When contradicting on a shared multi-word named landmark, organization, or competition
    # with factual attribution/outcome verbs (e.g. "located in", "won", "defeated"),
    # differing answer entities are genuine contradictions rather than homonym mismatches.
    if for_contradiction and any(len(e.split()) >= 2 for e in overlap_ents):
        has_attribute_or_outcome = bool(
            shared_non_ent & {"locat", "situat", "born", "capital", "found", "final", "cup"}
        ) or (
            bool({"won", "win", "winner"} & claim_toks)
            and bool({"won", "win", "defeated", "defeat", "beat"} & pass_toks)
        )
        if has_attribute_or_outcome:
            return False

    # Homonym city disambiguation (e.g. Paris, Texas vs Paris, France) even with sparse verb overlap
    qualifiers = {
        "texas",
        "france",
        "canada",
        "uk",
        "india",
        "pakistan",
        "karachi",
        "lahore",
        "islamabad",
        "peshawar",
        "kurram",
        "quetta",
        "kenya",
        "europe",
        "european",
        "fifa",
        "uefa",
        "pfizer",
        "moderna",
        "boeing",
        "airbus",
        "tanzania",
        "australia",
        "africa",
    }
    pakistan_subregions = {
        "islamabad",
        "karachi",
        "lahore",
        "peshawar",
        "quetta",
        "rawalpindi",
        "sindh",
        "punjab",
        "balochistan",
        "khyber pakhtunkhwa",
        "kurram",
    }
    non_homonym_org_suffixes = {
        "division",
        "ministry",
        "department",
        "authority",
        "board",
        "committee",
        "commission",
        "council",
        "court",
        "agency",
    }
    if shared_non_ent or len(overlap_ents) == 1:
        for mc in missing_c:
            mc_words = set(mc.split())
            if mc_words and mc_words <= _HEADLINE_NON_ENTITY_WORDS:
                continue
            for ep in extra_p:
                ep_words = set(ep.split())
                if ep_words and ep_words <= _HEADLINE_NON_ENTITY_WORDS:
                    continue
                if (mc == "pakistan" and ep in pakistan_subregions) or (
                    ep == "pakistan" and mc in pakistan_subregions
                ):
                    continue
                if any(s in mc.split() for s in non_homonym_org_suffixes) or any(
                    s in ep.split() for s in non_homonym_org_suffixes
                ):
                    continue
                # Avoid treating Title-Case headline clauses with common verbs as entity conflicts.
                if len(ep.split()) >= 2 and (ep_words & _HEADLINE_NON_ENTITY_WORDS):
                    continue
                if len(mc.split()) >= 2 and (mc_words & _HEADLINE_NON_ENTITY_WORDS):
                    continue
                if (mc in qualifiers or len(mc.split()) >= 2) and (
                    ep in qualifiers or len(ep.split()) >= 2
                ):
                    return True
    return False


_TOPIC_UMBRELLA_TERMS: frozenset[str] = frozenset(
    {
        "covid",
        "covid-19",
        "coronavirus",
        "pandem",
        "virus",
    }
)


def _has_contradiction_subject_overlap(claim_text: str, passage_text: str) -> bool:
    """Require substantive shared subject/predicate overlap before NLI contradiction can stand."""
    c_terms = set(tokenize_terms(claim_text)) - _GENERIC_CORROBORATION_TERMS
    p_terms = set(tokenize_terms(passage_text)) - _GENERIC_CORROBORATION_TERMS
    if not c_terms or not p_terms:
        return False
    shared = c_terms & p_terms
    substantive_shared = {
        tok
        for tok in shared
        if tok not in _TOPIC_UMBRELLA_TERMS and not (tok.isdigit() and len(tok) == 4)
    }
    if len(substantive_shared) >= 2:
        return True
    # Catch morphological derivatives on shared core subject (e.g. gravity vs gravitational)
    if substantive_shared:
        c_roots = {t[:5] for t in c_terms if len(t) >= 5} - {t[:5] for t in shared if len(t) >= 5}
        p_roots = {t[:5] for t in p_terms if len(t) >= 5} - {t[:5] for t in shared if len(t) >= 5}
        if c_roots & p_roots:
            return True
    if substantive_shared and _has_antonym_conflict(
        set(re.findall(r"[a-z]+", claim_text.lower())),
        set(re.findall(r"[a-z]+", passage_text.lower())),
    ):
        return True
    return False


def apply_factual_stance_guards(
    claim_text: str,
    passage_text: str,
    *,
    title: str = "",
    stance: NewsStanceHint,
    entailment: float | None = None,
    contradiction: float | None = None,
    neutral: float | None = None,
    explicit_stance: NewsStanceHint | None = None,
    has_explicit_refute: bool = False,
) -> NewsStanceHint:
    """Enforce semantic, temporal, spatial, entity, speculation, and headline-verdict guards."""
    del entailment, contradiction, neutral
    if explicit_stance is not None:
        return explicit_stance

    resolved = stance
    title_str = title or passage_text
    if title_str:
        resolved = respect_news_headline_rating(claim_text, title_str, passage_text, resolved)

    explicit_false_headline = bool(title_str and _headline_declares_false(title_str))
    explicit_true_headline = bool(title_str and _headline_declares_true(title_str))
    is_explicit_verdict = explicit_false_headline or explicit_true_headline or has_explicit_refute

    if resolved == "related":
        return "related"

    if is_open_question(claim_text):
        return "related"

    # Historical or dated event mismatch must remain neutral unless debunking verbatim claim
    # or refuting a "ceased/stopped since YYYY" claim with later-year continued action.
    if (
        different_event_date(claim_text, passage_text)
        and not explicit_false_headline
        and not (
            resolved == "contradicting"
            and _is_temporal_continuity_contradiction(claim_text, passage_text)
        )
    ):
        return "related"
    if _CURRENT_CLAIM_TIME_RE.search(claim_text) and (
        _ARCHIVE_FOOTAGE_RE.search(passage_text)
        or (
            re.search(r"\b(?:19\d{2}|20(?:0\d|1\d|2[0-3]))\b", passage_text)
            and not re.search(r"\b(?:19\d{2}|20(?:0\d|1\d|2[0-3]))\b", claim_text)
        )
    ):
        return "related"

    # Speculative future projections and uncorroborated allegations cannot support or refute facts
    if (
        not explicit_false_headline
        and _SPECULATION_PATTERNS.search(passage_text)
        and not _SPECULATION_PATTERNS.search(claim_text)
    ):
        return "related"
    if not explicit_false_headline and _ALLEGATION_ONLY_PATTERNS.search(passage_text):
        return "related"

    # Conflicting named entities/locations cannot corroborate or contradict unrelated targets
    if not is_explicit_verdict and _has_entity_or_location_conflict(
        claim_text, passage_text, for_contradiction=(resolved == "contradicting")
    ):
        return "related"

    # Unrelated numeric or encyclopedic background cannot stand as a contradiction
    if resolved == "contradicting" and not explicit_false_headline and not has_explicit_refute:
        if title_str and _title_affirms_claim_core(claim_text, title_str):
            return "related"
        if _is_same_target_unchanged_transition(claim_text, passage_text):
            return "related"
        if not _has_contradiction_subject_overlap(claim_text, passage_text):
            return "related"
        if _is_approximate_quantity_match(claim_text, passage_text):
            return "related"

    # A conflicting value cannot corroborate even a single-quantity claim.
    if resolved == "corroborating" and not explicit_true_headline:
        c_nums = _extract_numeric_tokens(claim_text)
        if c_nums:
            p_nums = _extract_numeric_tokens(passage_text)
            if len(c_nums) >= 2:
                if not c_nums.issubset(p_nums):
                    return "related"
            elif p_nums and c_nums.isdisjoint(p_nums):
                if not _is_approximate_quantity_match(claim_text, passage_text):
                    return "related"

    return resolved


_QA_SHORT_ANSWER_RE = re.compile(
    r"^(.*?\?)\s+(Yes|No)\.?\s*$",
    re.IGNORECASE,
)


def _normalize_qa_premise_for_nli(text: str) -> str:
    """Clarify bare Yes/No FAQ answers without altering normal declarative passages."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    match = _QA_SHORT_ANSWER_RE.match(cleaned)
    if match is None:
        return cleaned
    prefix, ans = match.groups()
    if ans.lower() == "yes":
        return f"{prefix} Answer: Yes, confirmed true."
    return f"{prefix} Answer: No, it is not the case."


def _has_explicit_negation_cue(claim_text: str, title: str, body_full: str) -> bool:
    doc_low = body_full.lower()
    if any(guard in doc_low for guard in _NEGATED_FALSE_GUARDS):
        return False
    if (
        title
        and not _headline_declares_false(title)
        and _title_affirms_claim_core(claim_text, title)
    ):
        return False
    return (
        _headline_declares_false(title)
        or any(cue in doc_low for cue in _REFUTATION_CUES)
        or (
            _has_antonym_conflict(
                set(re.findall(r"[a-z]+", claim_text.lower())),
                set(re.findall(r"[a-z]+", doc_low)),
            )
            and not _is_same_target_unchanged_transition(claim_text, body_full)
        )
    )


def _lift_score_with_nli_confidence(
    rel_score: float,
    nli_conf: float,
    source_type: EvidenceSourceType,
) -> float:
    lifted = round(
        min(0.99, max(rel_score, (0.45 * rel_score) + (0.55 * nli_conf))),
        4,
    )
    if source_type in {"wikipedia", "fact_check"} and nli_conf >= 0.85:
        lifted = max(lifted, round(min(0.92, 0.90 * nli_conf), 4))
    return lifted


class CrossEncoderRerankerProtocol(Protocol):
    def is_available(self) -> bool: ...
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


def rerank_evidence_passages(
    claims: list[tuple[str, float]],
    candidates: Sequence[RawCandidatePassage],
    *,
    entities: Sequence[NamedEntity] | None = None,
    limit: int = 8,
    nli_classifier: NLIStancePredictorProtocol | None = None,
    sentence_embedder: SentenceEmbedderProtocol | None = None,
    cross_encoder_reranker: CrossEncoderRerankerProtocol | None = None,
    coherence_out: dict[int, float] | None = None,
    deadline: float | None = None,
) -> list[EvidencePassage]:
    """Rank evidence, group related stories, and score stance against the matched claim."""
    if not candidates or not claims:
        return []

    claim_hypotheses = [_effective_claim_hypothesis(claim_text) for claim_text, _ in claims]
    corpus_texts = [_candidate_text(cand.title, cand.snippet) for cand in candidates]
    corpus_terms = [set(tokenize_terms(text)) for text in corpus_texts]
    story_keys = [cand.url or f"{cand.publisher}:{cand.title.casefold()}" for cand in candidates]
    claim_term_sets = [tokenize_terms(hyp_text) for hyp_text in claim_hypotheses]
    entity_terms = {tok for ent in (entities or ()) for tok in tokenize_terms(ent.text)}

    embedder = _select_sentence_embedder(sentence_embedder, nli_classifier)
    events = None
    semantic_floor = 0.50
    claim_vectors: Sequence[Sequence[float]] | None = None
    passage_vectors: Sequence[Sequence[float]] | None = None
    if embedder is not None:
        try:
            vectors = embedder.embed_texts([*claim_hypotheses, *corpus_texts])
            if len(vectors) == len(claims) + len(corpus_texts):
                claim_vectors = vectors[: len(claims)]
                passage_vectors = vectors[len(claims) :]
                semantic_floor = float(getattr(embedder, "semantic_floor", 0.50))
                events = cluster_events(
                    claim_vectors,
                    passage_vectors,
                    corpus_texts,
                    story_keys,
                    corpus_terms,
                    center_embeddings=bool(getattr(embedder, "embedding_centering", False)),
                )
            else:
                logger.warning("Event grouping skipped: embedder returned misaligned vectors.")
        except ModelChecksumError:
            raise
        except Exception as exc:
            logger.warning("Event grouping unavailable.", extra={"error_type": type(exc).__name__})

    clusters = dict(zip(story_keys, events.groups, strict=True)) if events is not None else {}
    cluster_coherence_map: dict[int, float] = (
        dict(events.cluster_coherence) if events is not None else {}
    )
    use_centering = bool(getattr(embedder, "embedding_centering", False)) if embedder else False
    per_claim_bm25 = [compute_bm25_scores(q_terms, corpus_texts) for q_terms in claim_term_sets]

    # Track original candidate index alongside score so selected passages can re-cluster cleanly.
    scored_rows: list[
        tuple[float, int, NewsStanceHint, float | None, int, RawCandidatePassage]
    ] = []
    for cand_idx, cand in enumerate(candidates):
        doc_text = corpus_texts[cand_idx]
        doc_terms = corpus_terms[cand_idx]
        best_claim_idx = 0
        best_raw_score = -1.0
        best_semantic: float | None = None

        for claim_idx, q_terms in enumerate(claim_term_sets):
            if not q_terms:
                continue
            bm25_raw = per_claim_bm25[claim_idx][cand_idx]
            bm25_norm = bm25_raw / (bm25_raw + 2.2) if bm25_raw > 0 else 0.0
            q_set = set(q_terms)
            coverage = len(q_set & doc_terms) / max(1, len(q_set))
            ent_cov = (
                len(entity_terms & doc_terms) / max(1, len(entity_terms))
                if entity_terms
                else coverage
            )
            prior = _SOURCE_PRIOR.get(cand.source_type, 0.03)
            claim_weight = 0.05 * claims[claim_idx][1]
            combined = min(
                0.99,
                (0.55 * bm25_norm) + (0.24 * coverage) + (0.11 * ent_cov) + prior + claim_weight,
            )
            semantic_for_claim: float | None = None
            if events is not None:
                semantic = float(events.claim_similarity[claim_idx, cand_idx])
                semantic_for_claim = round(max(0.0, min(1.0, semantic)), 4)
                scaled_semantic = max(
                    0.0,
                    min(1.0, (semantic - semantic_floor) / max(0.05, 1.0 - semantic_floor)),
                )
                lexical_support = len(q_set & doc_terms) >= min(2, len(q_set))
                if lexical_support or (not use_centering and scaled_semantic >= 0.18):
                    group_bonus = (
                        0.03 if events.groups[cand_idx] and scaled_semantic >= 0.22 else 0.0
                    )
                    combined = min(0.99, combined + (0.24 * scaled_semantic) + group_bonus)
                if not use_centering and semantic < 0.26:
                    combined *= 0.65

            if cand.source_type == "wikipedia":
                title_lower = cand.title.strip().lower()
                if "(disambiguation)" in title_lower:
                    combined = max(0.0, combined - 0.22)
                elif re.fullmatch(r"\d+(?:\s*\([^)]+\))?", title_lower):
                    combined = max(0.0, combined - 0.30)
                else:
                    paren_match = re.search(r"\(([^)]+)\)", cand.title)
                    if paren_match is not None:
                        qual_terms = set(tokenize_terms(paren_match.group(1)))
                        extra_qual = qual_terms - q_set - entity_terms
                        if extra_qual:
                            combined = max(0.0, combined - 0.18)
                    elif (
                        len(cand.title.strip()) >= 4 and title_lower in claims[claim_idx][0].lower()
                    ):
                        combined = min(0.99, combined + 0.10)
            if cand.explicit_stance is None and different_event_date(
                claim_hypotheses[claim_idx], doc_text
            ):
                combined *= 0.72
            if combined > best_raw_score:
                best_raw_score = combined
                best_claim_idx = claim_idx
                best_semantic = semantic_for_claim

        best_claim_text = claim_hypotheses[best_claim_idx]
        if cand.explicit_stance is not None:
            stance = cand.explicit_stance
        else:
            stance = classify_stance(
                best_claim_text,
                doc_text,
                entities=entities,
                source_type=cand.source_type,
                title=cand.title if cand.source_type == "news" else "",
            )
            has_explicit_refute = _headline_declares_false(cand.title) or any(
                cue in doc_text.lower() for cue in _REFUTATION_CUES
            )
            if (
                events is not None
                and not use_centering
                and best_semantic is not None
                and best_semantic < 0.36
                and stance in ("corroborating", "contradicting")
                and not has_explicit_refute
            ):
                stance = "related"

        final_score = round(max(0.05, best_raw_score), 4)
        if final_score < 0.25:
            continue
        if (
            cand.explicit_stance is None
            and not _has_topical_overlap(best_claim_text, doc_text, entities)
            and (best_semantic is None or best_semantic < semantic_floor)
        ):
            continue
        scored_rows.append((final_score, best_claim_idx, stance, best_semantic, cand_idx, cand))

    scored_rows.sort(key=lambda row: row[0], reverse=True)

    # Optional MS-MARCO style cross-encoder passage reranking on top candidates before MMR
    if (
        cross_encoder_reranker is not None
        and len(scored_rows) > 1
        and (deadline is None or (deadline - time.perf_counter()) >= 1.5)
        and cross_encoder_reranker.is_available()
    ):
        try:
            top_k = min(len(scored_rows), max(limit * 3, 18))
            ce_pairs = [
                (claim_hypotheses[row[1]], _candidate_text(row[5].title, row[5].snippet))
                for row in scored_rows[:top_k]
            ]
            ce_logits = cross_encoder_reranker.score_pairs(ce_pairs)
            if len(ce_logits) == top_k:
                reranked_head: list[
                    tuple[float, int, NewsStanceHint, float | None, int, RawCandidatePassage]
                ] = []
                for row, logit in zip(scored_rows[:top_k], ce_logits, strict=True):
                    ce_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit)))))
                    boost = 0.10 * max(0.0, ce_prob - 0.55)
                    blended = round(min(0.99, (0.80 * row[0]) + (0.20 * ce_prob) + boost), 4)
                    reranked_head.append((blended, row[1], row[2], row[3], row[4], row[5]))
                scored_rows = reranked_head + scored_rows[top_k:]
                scored_rows.sort(key=lambda row: row[0], reverse=True)
        except Exception as exc:
            logger.debug(
                "Cross-encoder reranker skipped cleanly.",
                extra={"error_type": type(exc).__name__},
            )

    # MMR-style duplicate suppression across high-overlap snippets while keeping
    # distinct outlets covering the same event so HDBSCAN can cluster multi-source coverage.
    selected: list[tuple[float, int, NewsStanceHint, float | None, int, RawCandidatePassage]] = []
    selected_entries: list[tuple[set[str], str, str]] = []
    selected_story_claims: set[tuple[str, int]] = set()
    for row in scored_rows:
        candidate = row[5]
        doc = _candidate_text(candidate.title, candidate.snippet)
        cand_terms = set(tokenize_terms(doc))
        pub_key = (candidate.publisher or candidate.provider or "").casefold()
        key = (candidate.url or f"{candidate.publisher}:{candidate.title.casefold()}", row[1])
        if key in selected_story_claims:
            continue
        duplicate = False
        for prev_terms, prev_doc, prev_pub in selected_entries:
            if different_event_date(doc, prev_doc):
                continue
            jaccard = _jaccard_similarity(cand_terms, prev_terms)
            same_source = bool(pub_key and pub_key == prev_pub)
            if jaccard >= 0.88 or (same_source and jaccard >= 0.72):
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(row)
        selected_entries.append((cand_terms, doc, pub_key))
        selected_story_claims.add(key)
        if len(selected) >= limit:
            break

    # Refine stance on final non-explicit passages with local NLI cross-encoder when available.
    if (
        nli_classifier is not None
        and selected
        and (deadline is None or (deadline - time.perf_counter()) >= 1.5)
    ):
        try:
            if nli_classifier.is_available():
                nli_indices: list[int] = []
                nli_pairs: list[tuple[str, str]] = []
                for idx, (rel_score, claim_idx, old_stance, sem_score, orig_idx, cand) in enumerate(
                    selected
                ):
                    if cand.explicit_stance is not None:
                        continue
                    claim_text = claim_hypotheses[claim_idx]
                    if is_open_question(claim_text):
                        continue
                    body = _candidate_text(cand.title, cand.snippet)
                    if different_event_date(claim_text, cand.title) or different_event_date(
                        claim_text, body
                    ):
                        continue
                    if not _has_topical_overlap(claim_text, body, entities):
                        continue
                    has_explicit_refute = _headline_declares_false(cand.title) or any(
                        cue in body.lower() for cue in _REFUTATION_CUES
                    )
                    if (
                        events is not None
                        and not use_centering
                        and sem_score is not None
                        and sem_score < 0.36
                        and not has_explicit_refute
                    ):
                        if old_stance in ("corroborating", "contradicting"):
                            selected[idx] = (
                                rel_score,
                                claim_idx,
                                "related",
                                sem_score,
                                orig_idx,
                                cand,
                            )
                        continue
                    if cand.source_type == "wikipedia":
                        paren_match = re.search(r"\(([^)]+)\)", cand.title)
                        if paren_match is not None:
                            q_set = set(tokenize_terms(claim_text))
                            qual_terms = set(tokenize_terms(paren_match.group(1)))
                            if qual_terms - q_set - entity_terms:
                                continue
                    if cand.source_type == "news":
                        lead_title = cand.title.strip().split(".")[0]
                        cand_low = f"{cand.title} {cand.snippet}".lower()
                        if "?" in lead_title and not any(
                            cue in cand_low for cue in _REFUTATION_CUES
                        ):
                            continue
                        nli_premise = _normalize_qa_premise_for_nli(body)
                        if cand.published_at:
                            claim_years = set(re.findall(r"\b(?:19|20)\d{2}\b", claim_text))
                            body_years = set(re.findall(r"\b(?:19|20)\d{2}\b", body))
                            pub_raw = cand.published_at.strip()
                            pub_year_match = re.match(r"((?:19|20)\d{2})", pub_raw)
                            if len(claim_years) == 1 and pub_year_match is not None:
                                target_year = int(next(iter(claim_years)))
                                pub_year = int(pub_year_match.group(1))
                                has_refute = _headline_declares_false(cand.title) or any(
                                    cue in body.lower() for cue in _REFUTATION_CUES
                                )
                                if (
                                    pub_year > target_year
                                    and str(target_year) not in body_years
                                    and not has_refute
                                ):
                                    continue
                            pub_date_match = re.match(r"(\d{4}-\d{2}-\d{2})", pub_raw)
                            if pub_date_match is not None:
                                nli_premise = f"Published {pub_date_match.group(1)}. {nli_premise}"
                    else:
                        nli_premise = _normalize_qa_premise_for_nli(body)
                    nli_indices.append(idx)
                    nli_pairs.append((nli_premise, claim_text))

                if nli_pairs:
                    nli_results = nli_classifier.predict_stance_batch(nli_pairs)
                    if len(nli_results) == len(nli_indices):
                        # Preserve the original conflict across both NLI passes. A focused
                        # sentence may omit the negation that triggered it.
                        conflicts = {
                            pos for pos in nli_indices if selected[pos][2] == "contradicting"
                        }
                        for pos, nli_score in zip(nli_indices, nli_results, strict=True):
                            rel_score, claim_idx, old_stance, sem_score, orig_idx, cand = selected[
                                pos
                            ]
                            body_full = _candidate_text(cand.title, cand.snippet)
                            claim_text = claim_hypotheses[claim_idx]
                            explicit_neg = _has_explicit_negation_cue(
                                claim_text, cand.title, body_full
                            )
                            ent = float(getattr(nli_score, "entailment", 0.0))
                            con = float(getattr(nli_score, "contradiction", 0.0))
                            if nli_score.stance in ("corroborating", "contradicting"):
                                resolved_stance: NewsStanceHint = nli_score.stance
                                if resolved_stance == "corroborating" and (
                                    explicit_neg or pos in conflicts
                                ):
                                    resolved_stance = "related"
                            else:
                                has_metric_conflict = (
                                    cand.source_type == "news"
                                    and _has_incompatible_metric_contradiction(
                                        claim_text,
                                        body_full,
                                        substantive_shared=(
                                            set(tokenize_terms(claim_text))
                                            & set(tokenize_terms(body_full))
                                        )
                                        - _GENERIC_CORROBORATION_TERMS,
                                        coverage=(
                                            len(
                                                (
                                                    set(tokenize_terms(claim_text))
                                                    & set(tokenize_terms(body_full))
                                                )
                                                - _GENERIC_CORROBORATION_TERMS
                                            )
                                            / max(
                                                1,
                                                len(
                                                    set(tokenize_terms(claim_text))
                                                    - _GENERIC_CORROBORATION_TERMS
                                                ),
                                            )
                                        ),
                                    )
                                )
                                has_explicit_neg_signal = (
                                    explicit_neg or con >= 0.25 or has_metric_conflict
                                )
                                title_confirms = (
                                    cand.source_type == "news"
                                    and _title_affirms_claim_core(
                                        claim_text, cand.title, entities=entities
                                    )
                                )
                                if (
                                    old_stance == "contradicting"
                                    and ent < 0.35
                                    and has_explicit_neg_signal
                                    and not title_confirms
                                ):
                                    resolved_stance = "contradicting"
                                elif (
                                    old_stance == "corroborating"
                                    and not explicit_neg
                                    and (
                                        (ent >= 0.28 and ent > (con + 0.15) and rel_score >= 0.35)
                                        or (title_confirms and con < 0.15 and rel_score >= 0.45)
                                        or (
                                            sem_score is not None
                                            and sem_score >= 0.78
                                            and rel_score >= 0.70
                                            and con < 0.08
                                            and ent >= 0.14
                                        )
                                    )
                                ):
                                    resolved_stance = "corroborating"
                                else:
                                    resolved_stance = "related"
                            resolved_stance = apply_factual_stance_guards(
                                claim_text,
                                body_full,
                                title=cand.title,
                                stance=resolved_stance,
                                entailment=ent,
                                contradiction=con,
                                explicit_stance=cand.explicit_stance,
                                has_explicit_refute=explicit_neg,
                            )
                            nli_conf = float(getattr(nli_score, "confidence", 0.0))
                            # Only apply the confidence boost to the predicted stance.
                            if (
                                resolved_stance in ("corroborating", "contradicting")
                                and resolved_stance == nli_score.stance
                                and nli_conf >= 0.75
                            ):
                                rel_score = _lift_score_with_nli_confidence(
                                    rel_score, nli_conf, cand.source_type
                                )
                            selected[pos] = (
                                rel_score,
                                claim_idx,
                                resolved_stance,
                                sem_score,
                                orig_idx,
                                cand,
                            )

                        # Retry top sentence with NLI when multi-sentence snippet returns neutral.
                        sent_retry_pos: list[int] = []
                        sent_retry_pairs: list[tuple[str, str]] = []
                        for pos in nli_indices:
                            rel_score, claim_idx, cur_stance, _sem, _orig, cand = selected[pos]
                            if cur_stance != "related":
                                continue
                            snippet_sents = split_candidate_sentences(
                                cand.snippet, minimum_chars=18, maximum_chars=None
                            )
                            if len(snippet_sents) < 2:
                                continue
                            claim_text = claim_hypotheses[claim_idx]
                            best_sent = _select_best_evidence_sentence(claim_text, cand.snippet)
                            if not best_sent:
                                continue
                            clean_title = re.sub(r"\s+", " ", cand.title).strip()
                            if clean_title and clean_title.casefold() not in best_sent.casefold():
                                focused = f"{clean_title}. {best_sent}"
                            else:
                                focused = best_sent
                            if cand.source_type == "news" and cand.published_at:
                                pub_date_match = re.match(
                                    r"(\d{4}-\d{2}-\d{2})", cand.published_at.strip()
                                )
                                if pub_date_match is not None:
                                    focused = f"Published {pub_date_match.group(1)}. {focused}"
                            sent_retry_pos.append(pos)
                            sent_retry_pairs.append((focused, claim_text))

                        if sent_retry_pairs and (
                            deadline is None or (deadline - time.perf_counter()) >= 2.2
                        ):
                            sent_retry_pos = sent_retry_pos[:4]
                            sent_retry_pairs = sent_retry_pairs[:4]
                            sent_results = nli_classifier.predict_stance_batch(sent_retry_pairs)
                            if len(sent_results) == len(sent_retry_pos):
                                for pos, sent_nli in zip(sent_retry_pos, sent_results, strict=True):
                                    if sent_nli.stance not in ("corroborating", "contradicting"):
                                        continue
                                    sent_conf = float(getattr(sent_nli, "confidence", 0.0))
                                    if sent_conf < 0.72:
                                        continue
                                    rel_score, claim_idx, _old, sem_score, orig_idx, cand = (
                                        selected[pos]
                                    )
                                    body_full = _candidate_text(cand.title, cand.snippet)
                                    claim_text = claim_hypotheses[claim_idx]
                                    explicit_neg = _has_explicit_negation_cue(
                                        claim_text, cand.title, body_full
                                    )
                                    if sent_nli.stance == "corroborating" and (
                                        explicit_neg or pos in conflicts
                                    ):
                                        continue
                                    guarded = apply_factual_stance_guards(
                                        claim_text,
                                        body_full,
                                        title=cand.title,
                                        stance=sent_nli.stance,
                                        entailment=float(getattr(sent_nli, "entailment", 0.0)),
                                        contradiction=float(
                                            getattr(sent_nli, "contradiction", 0.0)
                                        ),
                                        explicit_stance=cand.explicit_stance,
                                        has_explicit_refute=explicit_neg,
                                    )
                                    if guarded in ("corroborating", "contradicting"):
                                        if sent_conf >= 0.75 and guarded == sent_nli.stance:
                                            rel_score = _lift_score_with_nli_confidence(
                                                rel_score, sent_conf, cand.source_type
                                            )
                                        selected[pos] = (
                                            rel_score,
                                            claim_idx,
                                            guarded,
                                            sem_score,
                                            orig_idx,
                                            cand,
                                        )
                    selected.sort(key=lambda row: row[0], reverse=True)
        except ModelChecksumError:
            raise
        except Exception as exc:
            logger.warning(
                "NLI stance refinement failed cleanly; keeping heuristic stance.",
                extra={"error_type": type(exc).__name__},
            )

    # Second-stage HDBSCAN clustering on selected passages avoids discarded-noise splits.
    if claim_vectors is not None and passage_vectors is not None and len(selected) >= 2:
        try:
            sel_indices = [row[4] for row in selected]
            sel_docs = [corpus_texts[i] for i in sel_indices]
            sel_keys = [story_keys[i] for i in sel_indices]
            sel_terms = [corpus_terms[i] for i in sel_indices]
            sel_vecs = [passage_vectors[i] for i in sel_indices]
            sel_events = cluster_events(
                claim_vectors,
                sel_vecs,
                sel_docs,
                sel_keys,
                sel_terms,
                center_embeddings=use_centering,
            )
            clusters = dict(zip(sel_keys, sel_events.groups, strict=True))
            cluster_coherence_map = dict(sel_events.cluster_coherence)
        except Exception as exc:
            logger.debug(
                "Selected-passage HDBSCAN clustering fell back to initial groups.",
                extra={"error_type": type(exc).__name__},
            )

    raw_passages_out: list[EvidencePassage] = []
    for idx, (rel_score, claim_idx, stance, sem_score, _orig_idx, cand) in enumerate(
        selected, start=1
    ):
        claim_text = claim_hypotheses[claim_idx]
        body_full = _candidate_text(cand.title, cand.snippet)
        stance = apply_factual_stance_guards(
            claim_text,
            body_full,
            title=cand.title if cand.source_type == "news" else "",
            stance=stance,
            explicit_stance=cand.explicit_stance,
        )
        raw_passages_out.append(
            EvidencePassage(
                id=f"E{idx}",
                source_type=cand.source_type,
                provider=cand.provider,
                title=cand.title[:500],
                snippet=cand.snippet[:1000],
                url=cand.url[:2048] if cand.url else None,
                publisher=cand.publisher[:255] if cand.publisher else None,
                published_at=cand.published_at[:64] if cand.published_at else None,
                relevance_score=rel_score,
                semantic_score=sem_score,
                stance=stance,
                matched_claim_index=claim_idx,
                event_cluster=clusters.get(cand.url or f"{cand.publisher}:{cand.title.casefold()}"),
                rating=cand.rating[:255] if cand.rating else None,
            )
        )

    # Drop orphan singleton event IDs after top-N filtering and renumber contiguously 1, 2, ...
    cluster_counts = Counter(
        p.event_cluster for p in raw_passages_out if p.event_cluster is not None
    )
    cluster_remap: dict[int, int] = {}
    passages: list[EvidencePassage] = []
    for passage in raw_passages_out:
        cid = passage.event_cluster
        if cid is None or cluster_counts[cid] < 2:
            cleaned_cid = None
        else:
            if cid not in cluster_remap:
                cluster_remap[cid] = len(cluster_remap) + 1
            cleaned_cid = cluster_remap[cid]
        if cleaned_cid != cid:
            passages.append(passage.model_copy(update={"event_cluster": cleaned_cid}))
        else:
            passages.append(passage)
    if coherence_out is not None:
        coherence_out.clear()
        for old_cid, new_cid in cluster_remap.items():
            if old_cid in cluster_coherence_map:
                coherence_out[new_cid] = cluster_coherence_map[old_cid]
    return passages


def _select_best_evidence_sentence(claim_text: str, snippet: str) -> str:
    """Pick the highest-overlap sentence from a passage snippet for grounded synthesis."""
    cleaned = re.sub(r"\s+", " ", snippet).strip()
    if not cleaned:
        return ""
    sentences = split_candidate_sentences(cleaned, minimum_chars=15)
    if not sentences:
        return cleaned[:280].rstrip()

    claim_terms = set(tokenize_terms(claim_text))
    best = sentences[0]
    best_key = (-1, -len(best))
    for sent in sentences:
        overlap = len(claim_terms & set(tokenize_terms(sent)))
        score_key = (overlap, min(len(sent), 240))
        if score_key > best_key:
            best_key = score_key
            best = sent
    if len(best) > 280:
        return best[:277].rstrip() + "..."
    return best


def _unique_evidence_count(
    passages: Sequence[EvidencePassage], stance: NewsStanceHint | None = None
) -> int:
    seen: set[str] = set()
    for passage in passages:
        if stance is not None and passage.stance != stance:
            continue
        seen.add(passage.url or f"{passage.publisher}:{passage.title.casefold()}")
    return len(seen)


_WAYBACK_HOST_RE = re.compile(
    r"^/(?:web/\d+(?:[a-z_]+)?)/(https?://.+)$",
    re.IGNORECASE,
)


def _effective_citation_host(raw_url: str) -> str | None:
    """Resolve HTTP(S) host while unwrapping Wayback/archive mirror paths."""
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        return None
    host = (parsed.hostname or "").removeprefix("www.")
    if parsed.scheme not in {"http", "https"} or not host or parsed.username is not None:
        return None
    if host in {"web.archive.org", "archive.ph", "archive.is", "archive.today"}:
        full_tail = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        inner_match = _WAYBACK_HOST_RE.match(full_tail)
        if inner_match is not None:
            try:
                inner = urlsplit(inner_match.group(1))
                inner_host = (inner.hostname or "").removeprefix("www.")
                if inner.scheme in {"http", "https"} and inner_host and inner.username is None:
                    return inner_host
            except ValueError:
                pass
    return host


def has_decisive_citations(claim: str, passages: Sequence[EvidencePassage]) -> bool:
    """Require a closely matched published rating or two distinct, well-matched documents."""
    claim_terms = set(tokenize_terms(claim))
    sources: list[tuple[str, str, set[str], float]] = []
    for passage in passages:
        if passage.relevance_score < 0.42 or not passage.url:
            continue
        host = _effective_citation_host(passage.url)
        if not host:
            continue
        raw_pub = (passage.publisher or "").strip()
        if host == "news.google.com":
            if not raw_pub or raw_pub.casefold() in {"google news", "news.google.com"}:
                continue
            publisher = " ".join(raw_pub.casefold().split())
            host_key = f"news.google.com:{publisher}"
        else:
            if not raw_pub or raw_pub.casefold() in {
                "web.archive.org",
                "archive.today",
                "archive.is",
            }:
                publisher = host.casefold()
            else:
                publisher = " ".join(raw_pub.casefold().split())
            host_key = host
        if passage.source_type == "fact_check" and passage.relevance_score >= 0.55:
            match = re.match(r'Claim checked: "([^"]+)"', passage.snippet)
            if (
                match
                and normalize_fact_check_rating(passage.rating) == passage.stance
                and _jaccard_similarity(claim_terms, set(tokenize_terms(match[1]))) >= 0.80
            ):
                return True
        passage_terms = set(tokenize_terms(passage.snippet))
        if not passage_terms:
            continue
        if any(
            host_key == old_host
            or publisher == old_publisher
            or _jaccard_similarity(passage_terms, old_terms) >= 0.82
            for old_host, old_publisher, old_terms, _ in sources
        ):
            continue
        sources.append((host_key, publisher, passage_terms, float(passage.relevance_score)))
    return len(sources) >= 2 and max((rel for _, _, _, rel in sources), default=0.0) >= 0.60


def build_event_clusters(
    claims: list[tuple[str, float]],
    passages: Sequence[EvidencePassage],
    *,
    cluster_coherence: Mapping[int, float] | None = None,
) -> list[EventClusterSummary]:
    """Build structured event/narrative summaries from HDBSCAN-clustered evidence passages."""
    grouped: dict[int, list[EvidencePassage]] = {}
    for passage in passages:
        if passage.event_cluster is not None:
            grouped.setdefault(passage.event_cluster, []).append(passage)

    if not grouped:
        return []

    lead_claim = claims[0][0] if claims else ""
    summaries: list[EventClusterSummary] = []
    for cluster_id in sorted(grouped):
        members = grouped[cluster_id]
        anchor = max(members, key=lambda p: p.relevance_score)
        raw_title = re.sub(r"\s+", " ", anchor.title).strip()
        if anchor.publisher and raw_title.endswith(f" - {anchor.publisher}"):
            raw_title = raw_title[: -len(f" - {anchor.publisher}")].strip()
        label = (raw_title or anchor.provider or f"Event cluster {cluster_id}")[:300]

        combined_text = " ".join(_candidate_text(p.title, p.snippet) for p in members)
        explicit_date = extract_primary_event_date(combined_text)
        # Bare years inside long background articles (e.g., "IHR 2005") can misdate 2026 news;
        # prefer full dates or month-year from text, then publication date, then bare year.
        pub_dates = sorted(
            p.published_at[:10] for p in members if p.published_at and len(p.published_at) >= 10
        )
        if explicit_date and "-" in explicit_date:
            event_date = explicit_date
        elif pub_dates:
            event_date = pub_dates[0]
        else:
            event_date = explicit_date

        stances = {p.stance for p in members}
        if "corroborating" in stances and "contradicting" in stances:
            cluster_stance: EventClusterStance = "contested"
        elif "contradicting" in stances:
            cluster_stance = "contradicting"
        elif "corroborating" in stances:
            cluster_stance = "corroborating"
        else:
            cluster_stance = "related"

        publishers = list(
            dict.fromkeys(
                (p.publisher or p.provider).strip()[:120]
                for p in members
                if (p.publisher or p.provider)
            )
        )[:6]
        source_count = _unique_evidence_count(members)

        coherence: float | None = None
        if cluster_coherence and cluster_id in cluster_coherence:
            coherence = round(max(0.0, min(1.0, float(cluster_coherence[cluster_id]))), 4)
        else:
            sem_vals = [p.semantic_score for p in members if p.semantic_score is not None]
            if sem_vals:
                coherence = round(sum(sem_vals) / len(sem_vals), 4)
            else:
                coherence = round(sum(p.relevance_score for p in members) / len(members), 4)

        best_sent = _select_best_evidence_sentence(
            claims[anchor.matched_claim_index][0]
            if anchor.matched_claim_index is not None and anchor.matched_claim_index < len(claims)
            else lead_claim,
            anchor.snippet,
        )

        summaries.append(
            EventClusterSummary(
                cluster_id=cluster_id,
                label=label,
                event_date=event_date[:64] if event_date else None,
                stance=cluster_stance,
                passage_ids=[p.id for p in members[:12]],
                source_count=source_count,
                publishers=publishers,
                coherence_score=coherence,
                summary=best_sent[:500] if best_sent else None,
            )
        )
    return summaries[:8]


def extract_best_question_answer(
    question: str,
    passages: Sequence[EvidencePassage],
    *,
    cross_encoder_reranker: CrossEncoderRerankerProtocol | None = None,
) -> tuple[str, EvidencePassage] | None:
    """Select the most direct factual sentence answering a question from ranked passages."""
    if not passages:
        return None
    q_low = question.strip().lower()
    wh_match = re.search(r"\b(who|what|where|when|why|how|which)\b", q_low)
    wh_type = wh_match.group(1) if wh_match else "what"
    how_quantity = bool(re.search(r"\bhow\s+(?:many|much|old|long|tall|far|high|often)\b", q_low))
    core_query = _strip_question_scaffolding(question)
    query_terms = set(tokenize_terms(core_query)) - {
        "who",
        "what",
        "where",
        "when",
        "why",
        "how",
        "which",
        "tell",
        "current",
    }

    candidates_scored: list[tuple[float, str, EvidencePassage]] = []
    for passage in passages[:6]:
        sents = split_candidate_sentences(passage.snippet, minimum_chars=18, maximum_chars=280)
        if not sents:
            cleaned = re.sub(r"\s+", " ", passage.snippet).strip()[:280]
            if cleaned:
                sents = [cleaned]
        for sent in sents:
            sent_low = sent.lower()
            if sent.strip().endswith(("?", "؟")):
                continue
            sent_terms = set(tokenize_terms(sent))
            overlap = len(query_terms & sent_terms) / max(1, len(query_terms))
            score = (
                (0.45 * float(passage.relevance_score))
                + (0.20 * float(passage.semantic_score or passage.relevance_score))
                + (0.25 * overlap)
            )
            if passage.source_type in {"wikipedia", "fact_check"}:
                score += 0.08
            if wh_type == "who" and re.search(
                r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b|\b(?:president|prime minister|minister|"
                r"king|queen|governor|chief|director|ceo|founder|leader)\b",
                sent,
            ):
                score += 0.14
            elif wh_type == "when" and re.search(
                r"\b(?:19|20)\d{2}\b|\b(?:january|february|march|april|may|june|july|august|"
                r"september|october|november|december)\b",
                sent_low,
            ):
                score += 0.16
            elif wh_type == "where" and re.search(
                r"\b(?:in|at|near|located|situated|capital\s+of)\s+[A-Z][a-z]+\b", sent
            ):
                score += 0.14
            elif (how_quantity or wh_type == "how") and re.search(
                r"\b\d+(?:\.\d+)?%?\b|\b(?:million|billion|thousand|rupees|dollars)\b",
                sent_low,
            ):
                score += 0.14
            elif wh_type in {"what", "which"} and re.search(
                r"\b(?:is|are|was|were|refers\s+to|means)\b", sent_low
            ):
                score += 0.08
            elif wh_type == "why" and re.search(
                r"\b(?:because|due\s+to|after|since|following|to\s+prevent|to\s+address)\b",
                sent_low,
            ):
                score += 0.14
            candidates_scored.append((score, sent, passage))

    if not candidates_scored:
        top = passages[0]
        fallback = _select_best_evidence_sentence(question, top.snippet)
        return (fallback, top) if fallback else None

    candidates_scored.sort(key=lambda row: row[0], reverse=True)
    top_pool = candidates_scored[:12]
    if cross_encoder_reranker is not None and len(top_pool) > 1:
        try:
            if cross_encoder_reranker.is_available():
                ce_pairs = [(question, sent) for _score, sent, _p in top_pool]
                ce_logits = cross_encoder_reranker.score_pairs(ce_pairs)
                if len(ce_logits) == len(top_pool):
                    rescored = []
                    for (base_score, sent, passage), logit in zip(top_pool, ce_logits, strict=True):
                        ce_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit)))))
                        rescored.append(((0.65 * base_score) + (0.35 * ce_prob), sent, passage))
                    top_pool = rescored
                    top_pool.sort(key=lambda row: row[0], reverse=True)
        except Exception:
            pass

    _, best_sent, best_passage = top_pool[0]
    return best_sent, best_passage


def evaluate_claims_and_synthesize(
    claims: list[tuple[str, float]],
    passages: Sequence[EvidencePassage],
    *,
    event_clusters: Sequence[EventClusterSummary] | None = None,
    enable_decisive_verdicts: bool = True,
    cross_encoder_reranker: CrossEncoderRerankerProtocol | None = None,
) -> tuple[list[ClaimVerificationItem], EvidenceVerdict, float | None, str | None]:
    """Aggregate passage stances per claim and synthesize a strictly grounded RAG summary."""
    if not claims:
        return [], "unverified", None, None

    claim_items: list[ClaimVerificationItem] = []
    refuted_count = 0
    contested_count = 0
    supported_count = 0

    for claim_idx, (claim_text, cw_score) in enumerate(claims):
        linked = [p for p in passages if p.matched_claim_index == claim_idx]
        verdict_evidence = [p for p in linked if p.relevance_score >= 0.32]
        sup = [p for p in verdict_evidence if p.stance == "corroborating"]
        con = [p for p in verdict_evidence if p.stance == "contradicting"]
        rel = [p for p in linked if p not in sup and p not in con]

        if con and sup:
            c_status: ClaimVerificationStatus = "contested"
            contested_count += 1
        elif enable_decisive_verdicts and has_decisive_citations(claim_text, con):
            c_status = "refuted"
            refuted_count += 1
        elif enable_decisive_verdicts and has_decisive_citations(claim_text, sup):
            c_status = "supported"
            supported_count += 1
        else:
            c_status = "unverified"

        evidence_ids = list(dict.fromkeys(p.id for p in [*sup[:1], *con[:1], *linked]))[:4]
        refs = ", ".join(f"[{eid}]" for eid in evidence_ids)
        if c_status == "refuted":
            rationale = (
                f"Contradicted by retrieved evidence ({refs}); no corroborating sources matched."
                if refs
                else "Contradicted by retrieved fact-check/news evidence."
            )
        elif c_status == "contested":
            rationale = (
                f"Conflicting signals across retrieved evidence ({refs}): "
                f"{_unique_evidence_count(sup)} supporting and "
                f"{_unique_evidence_count(con)} contradicting document(s)."
            )
        elif c_status == "supported":
            rationale = (
                f"Retrieved {len(sup)} supporting passage(s) ({refs}) "
                f"from {_unique_evidence_count(sup)} document(s)."
            )
        elif sup or con:
            rationale = (
                f"Retrieved passages with a possible stance ({refs}). "
                "Automatic decisive assessments are disabled in this environment."
                if not enable_decisive_verdicts
                else f"Retrieved passages with a possible stance ({refs}). "
                "The citations did not meet the corroboration requirement "
                "for a decisive assessment."
            )
        elif refs:
            rationale = (
                f"Retrieved background/related coverage ({refs}), but none directly "
                "confirmed or refuted the core assertion."
            )
        else:
            rationale = "No directly matching external evidence passages were retrieved."

        claim_items.append(
            ClaimVerificationItem(
                claim_text=claim_text[:1000],
                check_worthiness=cw_score,
                status=c_status,
                supporting_count=len(sup),
                contradicting_count=len(con),
                related_count=len(rel),
                evidence_ids=evidence_ids,
                rationale=rationale[:600],
            )
        )

    if contested_count > 0 or (refuted_count > 0 and supported_count > 0):
        overall: EvidenceVerdict = "contested"
    elif refuted_count > 0:
        overall = "refuted"
    elif supported_count == len(claim_items) and supported_count > 0:
        overall = "supported"
    elif supported_count > 0:
        overall = "partially_supported"
    else:
        overall = "unverified"

    if not passages:
        return (
            claim_items,
            overall,
            None,
            (
                f"Extracted {len(claim_items)} claim(s), but external retrieval returned no "
                "matching passages to corroborate or refute them."
            ),
        )

    cluster_ids = {p.event_cluster for p in passages if p.event_cluster is not None}

    lead_refs = ", ".join(f"[{p.id}]" for p in passages[:3])
    providers = ", ".join(dict.fromkeys((p.publisher or p.provider)[:80] for p in passages[:4]))
    if event_clusters:
        total_clustered_sources = sum(cluster.source_count for cluster in event_clusters)
        event_note = (
            f" Grouped into {len(event_clusters)} event cluster(s) "
            f"across {total_clustered_sources} source(s)."
        )
    elif len(cluster_ids) > 1:
        event_note = f" Evidence spans {len(cluster_ids)} distinct event cluster(s)."
    else:
        event_note = ""
    top_p = passages[0]
    lead_note = (
        f"Top match [{top_p.id}] ({top_p.publisher or top_p.provider}"
        + (f", rated '{top_p.rating}'" if top_p.rating else f", stance: {top_p.stance}")
        + f"): {top_p.title[:160]}"
    )

    lead_claim_text = claims[0][0]
    open_q = len(claim_items) == 1 and is_open_question(lead_claim_text)
    polar_q = len(claim_items) == 1 and is_polar_question(lead_claim_text)
    direct_answer: tuple[str, EvidencePassage] | None = None
    if open_q:
        direct_answer = extract_best_question_answer(
            lead_claim_text,
            passages,
            cross_encoder_reranker=cross_encoder_reranker,
        )
        if direct_answer is not None:
            ans_sent, ans_p = direct_answer
            prioritized_ids = list(dict.fromkeys([ans_p.id, *claim_items[0].evidence_ids]))[:4]
            claim_items[0] = claim_items[0].model_copy(
                update={
                    "evidence_ids": prioritized_ids,
                    "rationale": (
                        f'Answered from retrieved reference coverage ([{ans_p.id}]): "{ans_sent}"'
                    )[:600],
                }
            )

    quote_stances: tuple[NewsStanceHint, ...]
    if overall == "refuted":
        prefix = "Answer: No — " if polar_q else ""
        verdict_phrase = (
            f"{prefix}Retrieved sources refute {refuted_count} of {len(claim_items)} claims."
        )
        quote_stances = ("contradicting",)
    elif overall == "contested":
        prefix = "Answer: Disputed — " if polar_q else ""
        verdict_phrase = (
            f"{prefix}Retrieved sources disagree on {contested_count} of {len(claim_items)} claims."
            if contested_count
            else f"{prefix}Retrieved sources support {supported_count} claim(s) and refute "
            f"{refuted_count} other claim(s)."
        )
        quote_stances = ("corroborating", "contradicting")
    elif overall in {"supported", "partially_supported"}:
        prefix = "Answer: Yes — " if polar_q else ""
        verdict_phrase = (
            f"{prefix}Retrieved sources support {supported_count} of {len(claim_items)} claims."
        )
        quote_stances = ("corroborating",)
    elif open_q and direct_answer is not None:
        ans_sent, ans_p = direct_answer
        ans_src = ans_p.publisher or ans_p.provider
        verdict_phrase = (
            f'Direct answer from retrieved sources ([{ans_p.id}], {ans_src}): "{ans_sent}"'
        )
        quote_stances = ()
    elif polar_q:
        directional = max(
            (
                p
                for p in passages
                if p.stance in {"corroborating", "contradicting"} and p.relevance_score >= 0.55
            ),
            key=lambda p: p.relevance_score,
            default=None,
        )
        if directional is not None:
            dir_sent = _select_best_evidence_sentence(lead_claim_text, directional.snippet)
            likely_label = "Yes" if directional.stance == "corroborating" else "No"
            verdict_phrase = (
                f"Answer: Likely {likely_label} (single-source signal [{directional.id}]; "
                f'requires independent corroboration): "{dir_sent}"'
            )
        else:
            fallback_ans = extract_best_question_answer(
                lead_claim_text,
                passages,
                cross_encoder_reranker=cross_encoder_reranker,
            )
            if fallback_ans is not None:
                ans_sent, ans_p = fallback_ans
                verdict_phrase = (
                    f'Answer: Inconclusive from retrieved coverage ([{ans_p.id}]): "{ans_sent}"'
                )
            else:
                verdict_phrase = (
                    "Retrieved material did not establish a Yes/No answer to the question."
                )
        quote_stances = ()
    else:
        verdict_phrase = "Retrieved material did not establish a verdict on any extracted claim."
        quote_stances = ()

    anchors: list[EvidencePassage] = []
    contested_index = next(
        (index for index, claim in enumerate(claim_items) if claim.status == "contested"),
        None,
    )
    for stance in quote_stances:
        claim_status = "supported" if stance == "corroborating" else "refuted"
        anchor = max(
            (
                p
                for p in passages
                if p.stance == stance
                and p.relevance_score >= 0.32
                and p.matched_claim_index is not None
                and p.matched_claim_index < len(claim_items)
                and (contested_index is None or p.matched_claim_index == contested_index)
                and claim_items[p.matched_claim_index].status in {claim_status, "contested"}
            ),
            key=lambda p: p.relevance_score,
            default=None,
        )
        if anchor is not None:
            anchors.append(anchor)
    if not quote_stances:
        anchors.append(top_p)

    evidence_quotes: list[str] = []
    for anchor in anchors:
        claim_index = anchor.matched_claim_index
        if claim_index is None or claim_index >= len(claims):
            continue
        best_sent = _select_best_evidence_sentence(claims[claim_index][0], anchor.snippet)
        if best_sent:
            evidence_quotes.append(
                f'Key evidence [{anchor.id}] for claim {claim_index + 1} reads "{best_sent}"'
            )

    summary = (
        f"{verdict_phrase} Reviewed {len(passages)} ranked passage(s) from {providers} "
        f"({lead_refs}). {lead_note}.{event_note} {' '.join(evidence_quotes)}"
    ).rstrip()[:1500]
    return claim_items, overall, None, summary
