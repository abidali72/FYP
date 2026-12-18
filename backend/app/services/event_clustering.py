"""Group retrieved stories and detect evidence about a different dated event."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_MONTHS = (
    "january february march april may june july august september october november december"
).split()
_MONTH = "|".join([*_MONTHS, *(month[:3] for month in _MONTHS if month != "may")])
_DATES = re.compile(
    rf"\b(?:(?P<iso>(?:19|20)\d{{2}}-\d{{2}}-\d{{2}})|"
    rf"(?P<english>(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}})|"
    rf"(?P<intl>\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})\s+(?:19|20)\d{{2}}))\b",
    re.IGNORECASE,
)
_MONTH_YEAR = re.compile(
    rf"\b(?P<month>{_MONTH}),?\s+(?P<year>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_MONTH_DAY = re.compile(
    rf"\b(?:(?P<english>(?:{_MONTH})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?)|"
    rf"(?P<intl>\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})\.?))\b",
    re.IGNORECASE,
)
_CAP_PHRASE = re.compile(r"\b([A-Z][a-z]{1,24}(?:\s+(?:of|and|for|the|[A-Z][a-z]{1,24})){1,5})\b")

# Combined distance at or below this value means two stories describe one event.
_GROUP_DISTANCE = 0.46
_SEMANTIC_WEIGHT = 0.66
_LEXICAL_WEIGHT = 1.0 - _SEMANTIC_WEIGHT

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_HYPHEN_NUM_RE = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s]+(one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)

_NON_GPE_EVENT_CAP_WORDS: frozenset[str] = frozenset(
    {
        *_MONTHS,
        *(m[:3] for m in _MONTHS if m != "may"),
        "congress",
        "parliament",
        "senate",
        "assembly",
        "mayor",
        "governor",
        "senator",
        "blast",
        "blasts",
        "explosion",
        "explosions",
        "fire",
        "wildfire",
        "earthquake",
        "floodwaters",
        "demonstrators",
        "militants",
        "investigators",
        "protestors",
        "strikes",
        "strike",
        "airstrikes",
        "clashes",
        "shooting",
        "gunmen",
        "suspects",
        "sources",
        "witnesses",
        "reports",
        "update",
        "breaking",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "the",
        "a",
        "an",
        "on",
        "in",
        "at",
        "after",
        "following",
        "severe",
        "heavy",
        "highway",
        "rescue",
        "officials",
        "police",
        "protesters",
        "security",
        "traffic",
        "urban",
        "flooding",
        "central",
        "regional",
        "municipal",
        "twelve",
        "forty",
        "passengers",
        "govt",
        "government",
        "cabinet",
        "federal",
        "provincial",
        "ministry",
        "minister",
        "division",
        "department",
        "finance",
        "petrol",
        "diesel",
        "news",
        "report",
        "reported",
        "confirmed",
        "authorities",
        "agency",
        "committee",
        "board",
        "directors",
        "dawn",
        "geo",
        "ary",
        "tribune",
        "express",
        "dunya",
        "samaa",
        "aaj",
        "bol",
        "nation",
        "business",
        "recorder",
        "brecorder",
        "propakistani",
        "urdupoint",
        "minutemirror",
        "pakistantoday",
        "reuters",
        "bbc",
        "cnn",
        "jazeera",
        "analysts",
        "commuters",
        "court",
        "doctors",
        "economists",
        "engineers",
        "farmers",
        "inspectors",
        "judges",
        "lawmakers",
        "leaders",
        "markets",
        "president",
        "premier",
        "prime",
        "residents",
        "senators",
        "spokesperson",
        "students",
        "traders",
        "voters",
        "workers",
        "bank",
        "state",
        "supreme",
        "high",
        "national",
        "international",
    }
)
_WIRE_DATELINE_RE = re.compile(r"(?:^|\.\s+)[A-Z]{3,20}(?:\s+[A-Z]{2,15})?:\s+")
_CHANNEL_NUMBER_RE = re.compile(
    r"\b(?:(?:24|42|92|7|5|1)\s+news(?:\s+hd|\s+digital|\s+tv)?|city\s*42|channel\s+\d+|tv\s+\d+)\b",
    re.IGNORECASE,
)
_CLOCK_TIME_RE = re.compile(
    r"\b(?:\d{1,2}:\d{2}(?:\s*(?:a\.?m\.?|p\.?m\.?|pkt|gmt|utc))?|\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?))\b",
    re.IGNORECASE,
)
_EVENT_PHRASE_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bstate\s+bank\s+of\s+pakistan\b", re.IGNORECASE), "sbp"),
    (re.compile(r"\binternational\s+monetary\s+fund\b", re.IGNORECASE), "imf"),
    (re.compile(r"\beuropean\s+central\s+bank\b", re.IGNORECASE), "ecb"),
    (re.compile(r"\bworld\s+health\s+organization\b", re.IGNORECASE), "who"),
    (re.compile(r"\bunited\s+nations\b", re.IGNORECASE), "un"),
    (re.compile(r"\bunited\s+states(?:\s+of\s+america)?\b", re.IGNORECASE), "usa"),
    (re.compile(r"\bunited\s+kingdom\b", re.IGNORECASE), "uk"),
    (re.compile(r"\bkhyber\s+pakhtunkhwa\b", re.IGNORECASE), "kpk"),
)
_ENTITY_CANONICAL_MAP: dict[str, str] = {
    "sbp": "sbp",
    "imf": "imf",
    "ecb": "ecb",
    "who": "who",
    "un": "un",
    "us": "usa",
    "usa": "usa",
    "uk": "uk",
    "kp": "kpk",
    "kpk": "kpk",
}


_BROAD_REGION_OR_COUNTRY_ENTITIES: frozenset[str] = frozenset(
    {
        "pakistan",
        "india",
        "usa",
        "uk",
        "china",
        "russia",
        "ukraine",
        "iran",
        "israel",
        "palestine",
        "afghanistan",
        "europe",
        "asia",
        "africa",
        "middle",
        "east",
        "america",
        "britain",
        "england",
        "un",
    }
)
_IDENTIFIER_NUMBER_RE = re.compile(
    r"\b(?:highway|motorway|route|road|sector|phase|stage|tier|article|section|clause|ward|block)\s*[-]?\s*\d+\b",
    re.IGNORECASE,
)


def _strip_dates_for_quantities(text: str) -> str:
    cleaned = _CHANNEL_NUMBER_RE.sub(" ", text)
    cleaned = _CLOCK_TIME_RE.sub(" ", cleaned)
    cleaned = _IDENTIFIER_NUMBER_RE.sub(" ", cleaned)
    cleaned = _DATES.sub(" ", cleaned)
    cleaned = _MONTH_YEAR.sub(" ", cleaned)
    cleaned = _MONTH_DAY.sub(" ", cleaned)
    return _YEAR.sub(" ", cleaned)


def _extract_event_quantities(text: str) -> set[float]:
    """Extract non-date numerical quantities (normalizing number words and basis points)."""
    scrubbed = _strip_dates_for_quantities(text).lower()
    quantities: set[float] = set()

    def _consume_hyphen(match: re.Match[str]) -> str:
        val = _NUMBER_WORDS[match.group(1).lower()] + _NUMBER_WORDS[match.group(2).lower()]
        quantities.add(float(val))
        return " "

    scrubbed = _HYPHEN_NUM_RE.sub(_consume_hyphen, scrubbed)
    for word, val in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", scrubbed):
            quantities.add(float(val))

    for match in re.finditer(
        r"(?<!\w)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|percent(?:age\s+points?)?|bps|basis\s+points?|[km]\b|million\b|billion\b)?",
        scrubbed,
    ):
        raw_num, unit = match.groups()
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        unit_low = (unit or "").strip().lower()
        if "basis" in unit_low or unit_low == "bps":
            val = round(val * 0.01, 4)
        elif unit_low == "k":
            val *= 1_000.0
        elif unit_low in {"m", "million"}:
            val *= 1_000_000.0
        elif unit_low == "billion":
            val *= 1_000_000_000.0
        quantities.add(round(val, 4))
    return quantities


def _extract_event_proper_entities(text: str) -> set[str]:
    """Extract distinctive proper location/org tokens for incompatible-incident detection."""
    scrubbed = _WIRE_DATELINE_RE.sub(" ", text)
    scrubbed = _DATES.sub(" ", scrubbed)
    scrubbed = _MONTH_YEAR.sub(" ", scrubbed)
    scrubbed = _MONTH_DAY.sub(" ", scrubbed)
    entities: set[str] = set()
    for pattern, canon in _EVENT_PHRASE_SYNONYMS:
        if pattern.search(scrubbed):
            entities.add(canon)
    mid_sentence_caps = {
        re.sub(r"['’]s$", "", match.group(1)).lower()
        for match in re.finditer(r"\b([A-Z][A-Za-z'’-]{1,28})\b", scrubbed)
        if match.start() > 0 and not re.search(r"[.!?]\s*$", scrubbed[: match.start()])
    }
    lowercase_words = {word.lower() for word in re.findall(r"\b([a-z][a-z'’-]{1,28})\b", scrubbed)}
    for match in re.finditer(r"\b([A-Z][A-Za-z'’-]{1,28})\b", scrubbed):
        raw = match.group(1)
        tok = re.sub(r"['’]s$", "", raw).lower()
        canonical = _ENTITY_CANONICAL_MAP.get(tok, tok)
        if canonical in _ENTITY_CANONICAL_MAP.values():
            entities.add(canonical)
            continue
        if canonical in _NON_GPE_EVENT_CAP_WORDS or len(canonical) < 3:
            continue
        is_initial = match.start() == 0 or bool(re.search(r"[.!?]\s*$", scrubbed[: match.start()]))
        if (
            is_initial
            and not raw.isupper()
            and canonical not in mid_sentence_caps
            and tok in lowercase_words
        ):
            continue
        entities.add(canonical)
    return entities


def _extract_event_phrase_initialisms(text: str) -> set[str]:
    """Derive 2-6 letter acronyms from capitalized org/place phrases (e.g. ECB)."""
    scrubbed = _DATES.sub(" ", text)
    scrubbed = _MONTH_YEAR.sub(" ", scrubbed)
    scrubbed = _MONTH_DAY.sub(" ", scrubbed)
    acronyms: set[str] = set()
    for match in _CAP_PHRASE.finditer(scrubbed):
        words = [w for w in match.group(1).split() if w.lower() not in {"of", "and", "for", "the"}]
        if len(words) >= 2:
            acronym = "".join(w[0].lower() for w in words if w[0].isupper())
            if 2 <= len(acronym) <= 6:
                acronyms.add(acronym)
    return acronyms


def _extract_event_uppercase_acronyms(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in re.findall(r"\b([A-Z]{2,6})\b", text)
        if tok.lower() not in _NON_GPE_EVENT_CAP_WORDS
    }


def _entities_shared(
    left_text: str, right_text: str, left_ents: set[str], right_ents: set[str]
) -> bool:
    left_specific = left_ents - _BROAD_REGION_OR_COUNTRY_ENTITIES
    right_specific = right_ents - _BROAD_REGION_OR_COUNTRY_ENTITIES
    left_upper = _extract_event_uppercase_acronyms(left_text) - _BROAD_REGION_OR_COUNTRY_ENTITIES
    right_upper = _extract_event_uppercase_acronyms(right_text) - _BROAD_REGION_OR_COUNTRY_ENTITIES

    if left_specific and right_specific:
        if left_specific & right_specific:
            return True
        if left_upper & _extract_event_phrase_initialisms(right_text):
            return True
        if right_upper & _extract_event_phrase_initialisms(left_text):
            return True
        return False

    if left_ents & right_ents:
        return True
    all_left_upper = _extract_event_uppercase_acronyms(left_text)
    all_right_upper = _extract_event_uppercase_acronyms(right_text)
    if all_left_upper & _extract_event_phrase_initialisms(right_text):
        return True
    if all_right_upper & _extract_event_phrase_initialisms(left_text):
        return True
    return False


def _event_month_days(text: str) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = {(d.month, d.day) for d in _event_dates(text)}
    for match in _MONTH_DAY.finditer(text):
        try:
            if match["english"]:
                month_s, day_s = match["english"].lower().split()
                pairs.add((_month_to_int(month_s), int(re.sub(r"\D", "", day_s))))
            elif match["intl"]:
                day_s, month_s = match["intl"].lower().split()
                pairs.add((_month_to_int(month_s), int(re.sub(r"\D", "", day_s))))
        except (ValueError, StopIteration):
            continue
    return pairs


def _has_same_event_date(left: str, right: str) -> bool:
    ld, rd = _event_dates(left), _event_dates(right)
    if ld and rd and (ld & rd):
        return True
    lym, rym = _event_year_months(left), _event_year_months(right)
    if lym and rym and (lym & rym):
        return True
    ly, ry = set(_YEAR.findall(left)), set(_YEAR.findall(right))
    if not (ly and ry):
        lmd, rmd = _event_month_days(left), _event_month_days(right)
        return bool(lmd and rmd and (lmd & rmd))
    return False


def _month_to_int(raw_month: str) -> int:
    low = raw_month.strip().lower().rstrip(".")
    return next(i for i, name in enumerate(_MONTHS, 1) if name.startswith(low[:3]))


def _event_dates(text: str) -> set[date]:
    dates = set()
    for match in _DATES.finditer(text):
        try:
            if match["iso"]:
                dates.add(date.fromisoformat(match["iso"]))
            elif match["english"]:
                month, day, year = match["english"].lower().split()
                dates.add(date(int(year), _month_to_int(month), int(re.sub(r"\D", "", day))))
            elif match["intl"]:
                day, month, year = match["intl"].lower().split()
                dates.add(date(int(year), _month_to_int(month), int(re.sub(r"\D", "", day))))
        except (ValueError, StopIteration):
            continue
    return dates


def _event_year_months(text: str) -> set[tuple[int, int]]:
    year_months: set[tuple[int, int]] = {(d.year, d.month) for d in _event_dates(text)}
    for match in _MONTH_YEAR.finditer(text):
        try:
            year_months.add((int(match["year"]), _month_to_int(match["month"])))
        except (ValueError, StopIteration):
            continue
    return year_months


def different_event_date(claim: str, passage: str) -> bool:
    """Compare dates stated in the text, never the article's publication timestamp."""
    claim_years = set(_YEAR.findall(claim))
    passage_years = set(_YEAR.findall(passage))
    if claim_years and passage_years and not (claim_years & passage_years):
        return True
    claim_dates = _event_dates(claim)
    passage_dates = _event_dates(passage)
    if claim_dates and passage_dates and not (claim_dates & passage_dates):
        return True
    claim_ym = _event_year_months(claim)
    passage_ym = _event_year_months(passage)
    if claim_ym and passage_ym and not (claim_ym & passage_ym):
        return True
    claim_md = _event_month_days(claim)
    passage_md = _event_month_days(passage)
    return bool(claim_md and passage_md and not (claim_md & passage_md))


def extract_primary_event_date(text: str) -> str | None:
    """Extract the clearest canonical event date (YYYY-MM-DD, YYYY-MM, or YYYY) from text."""
    full_dates = _event_dates(text)
    if full_dates:
        return min(full_dates).isoformat()
    year_months = _event_year_months(text)
    if year_months:
        year, month = min(year_months)
        return f"{year:04d}-{month:02d}"
    years = _YEAR.findall(text)
    if years:
        return min(years)
    return None


@dataclass(frozen=True, slots=True)
class EventFeatures:
    claim_similarity: np.ndarray
    groups: tuple[int | None, ...]
    cluster_coherence: dict[int, float] = field(default_factory=dict)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _passage_features(claims: np.ndarray, passages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit passage vectors and each claim's cosine similarity to every excerpt."""
    vectors = _normalize_rows(passages)
    return vectors, np.clip(_normalize_rows(claims) @ vectors.T, -1.0, 1.0)


def has_conflicting_event_details(left_text: str, right_text: str) -> bool:
    """Return True when dates, quantities, or core proper entities indicate distinct events."""
    if different_event_date(left_text, right_text):
        return True

    # Conflicting non-year event quantities (e.g. "12 died" vs "41 died") indicate distinct events.
    left_q = _extract_event_quantities(left_text)
    right_q = _extract_event_quantities(right_text)
    if left_q and right_q and not (left_q & right_q):
        min_rel_diff = min(
            abs(a - b) / max(1e-6, max(abs(a), abs(b))) for a in left_q for b in right_q
        )
        if min_rel_diff > 0.25:
            return True

    # Mutually exclusive proper entities/cities indicate distinct local incidents.
    left_ents = _extract_event_proper_entities(left_text)
    right_ents = _extract_event_proper_entities(right_text)
    return bool(
        left_ents
        and right_ents
        and not _entities_shared(left_text, right_text, left_ents, right_ents)
    )


def _pair_distance(
    semantic_distance: float,
    left_terms: set[str],
    right_terms: set[str],
    left_text: str,
    right_text: str,
) -> float:
    if has_conflicting_event_details(left_text, right_text):
        return 2.0

    left_ents = _extract_event_proper_entities(left_text)
    right_ents = _extract_event_proper_entities(right_text)
    ents_overlap = _entities_shared(left_text, right_text, left_ents, right_ents)

    shared = len(left_terms & right_terms)
    min_len = min(len(left_terms), len(right_terms))
    # Overlap coefficient prevents long extracted passages from being penalized vs. headlines.
    overlap = (shared / min_len) if min_len > 0 else 1.0
    distance = (_SEMANTIC_WEIGHT * max(0.0, semantic_distance)) + (
        _LEXICAL_WEIGHT * (1.0 - overlap)
    )
    if _has_same_event_date(left_text, right_text) and left_ents and ents_overlap:
        # Co-dated reports naming the same core city/institution receive modest distance relief.
        if semantic_distance <= 0.62:
            distance = max(0.0, distance - 0.14)
    if semantic_distance > 0.65:
        distance = max(distance, _GROUP_DISTANCE + 0.12)
    if min_len >= 2 and shared < 2:
        distance = max(distance, _GROUP_DISTANCE + 0.08)
    return distance


def _assign_groups(
    labels: np.ndarray,
    distances: np.ndarray,
    semantic_distances: np.ndarray,
    document_keys: Sequence[str],
    indices: Sequence[int],
) -> tuple[tuple[int | None, ...], dict[int, float]]:
    """Turn HDBSCAN labels into strict, deterministic same-event cliques.

    Form cliques within each label first, then attach compatible noise and
    recover tight pairs HDBSCAN can miss on small corpora. Within each step
    consider the closest pairs first, breaking ties by canonical story order.
    """
    positions = range(len(indices))
    buckets = {pos: [pos] for pos in positions}
    owner = list(positions)
    noise = (labels == -1).astype(int)
    links = sorted(
        (noise[i] + noise[j], distances[i, j], i, j)
        for i in positions
        for j in range(i)
        if distances[i, j] <= _GROUP_DISTANCE
    )
    for _, _, i, j in links:
        left, right = owner[i], owner[j]
        if left == right:
            continue
        # Keep a labeled owner so noise can never bridge two distinct HDBSCAN labels.
        if noise[left]:
            left, right = right, left
        if not noise[right] and labels[left] != labels[right]:
            continue
        if all(distances[a, b] <= _GROUP_DISTANCE for a in buckets[left] for b in buckets[right]):
            for pos in buckets.pop(right):
                owner[pos] = left
                buckets[left].append(pos)

    groups: dict[str, int] = {}
    coherence: dict[int, float] = {}
    next_group = 1
    # Order buckets by their content keys (not input positions) so identical
    # evidence sets yield stable event numbers across re-runs and workers.
    for bucket in sorted(
        (bucket for bucket in buckets.values() if len(bucket) >= 2),
        key=lambda group: min(document_keys[indices[pos]] for pos in group),
    ):
        for pos in bucket:
            groups[document_keys[indices[pos]]] = next_group
        pair_sims = [
            1.0 - float(semantic_distances[bucket[a], bucket[b]])
            for a in range(len(bucket))
            for b in range(a + 1, len(bucket))
        ]
        coherence[next_group] = round(
            max(0.0, min(1.0, sum(pair_sims) / max(1, len(pair_sims)))),
            4,
        )
        next_group += 1
    return tuple(groups.get(key) for key in document_keys), coherence


def cluster_events(
    claim_embeddings: Sequence[Sequence[float]],
    passage_embeddings: Sequence[Sequence[float]],
    documents: Sequence[str],
    document_keys: Sequence[str],
    document_terms: Sequence[set[str]],
    *,
    center_embeddings: bool = False,
) -> EventFeatures:
    """Compute semantic similarity and HDBSCAN groups from unique story representatives."""
    from sklearn.cluster import HDBSCAN

    claims = np.asarray(claim_embeddings, dtype=np.float64)
    passages = np.asarray(passage_embeddings, dtype=np.float64)
    if (
        claims.ndim != 2
        or passages.ndim != 2
        or claims.shape[1] != passages.shape[1]
        or len(passages) != len(documents)
        or len(documents) != len(document_keys)
        or len(documents) != len(document_terms)
        or not np.isfinite(claims).all()
        or not np.isfinite(passages).all()
    ):
        raise ValueError("Invalid event embedding dimensions or values.")

    # Pick the closest excerpt per story before duplicate rows can shift the center.
    # Canonical key order also makes HDBSCAN and equal-distance ties reproducible.
    vectors, similarity = _passage_features(claims, passages)
    scores = similarity.max(axis=0)
    representatives: dict[str, int] = {}
    for index in sorted(
        range(len(documents)), key=lambda i: (document_keys[i], -scores[i], documents[i])
    ):
        representatives.setdefault(document_keys[index], index)
    indices = list(representatives.values())
    if center_embeddings and len(claims) + len(indices) >= 3:
        center = np.vstack([claims, passages[indices]]).mean(axis=0)
        vectors, similarity = _passage_features(claims - center, passages - center)
    if len(indices) < 2:
        return EventFeatures(similarity, (None,) * len(documents))

    vectors = vectors[indices]
    semantic = np.clip(1.0 - vectors @ vectors.T, 0.0, 2.0)
    distances = np.zeros_like(semantic)
    for i, left in enumerate(indices):
        for j in range(i):
            right = indices[j]
            distances[i, j] = distances[j, i] = _pair_distance(
                float(semantic[i, j]),
                document_terms[left],
                document_terms[right],
                documents[left],
                documents[right],
            )
    np.fill_diagonal(distances, 0.0)
    try:
        labels = HDBSCAN(
            min_cluster_size=2,
            min_samples=2,
            metric="precomputed",
            allow_single_cluster=True,
            cluster_selection_epsilon=0.50,
            copy=True,
        ).fit_predict(distances)
    except (TypeError, ValueError):
        try:
            labels = HDBSCAN(
                min_cluster_size=2,
                min_samples=2,
                metric="precomputed",
                allow_single_cluster=True,
                copy=True,
            ).fit_predict(distances)
        except (TypeError, ValueError):
            labels = np.full(len(indices), -1, dtype=int)
    groups, coherence = _assign_groups(labels, distances, semantic, document_keys, indices)
    return EventFeatures(similarity, groups, coherence)
