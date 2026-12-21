"""Text normalization, conservative UI-chrome stripping, and token counting."""

import re
import unicodedata
from difflib import SequenceMatcher

from shared.contracts.enums import InputType
from shared.contracts.ocr import BoundingBox

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_ALPHA_TOKEN_RE = re.compile(r"[^\W\d_]+")
_URDU_MARKER_RE = re.compile(r"[ٹپچڈڑژکگںھہۂۃے]")
_URDU_VARIANT_MAP = str.maketrans({"\u064a": "\u06cc", "\u0643": "\u06a9"})
_UI_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9.:%]+")
_COMPACT_COUNT_RE = re.compile(r"^\d+(?:[.,]\d+)?[kmbt]?$")

_SOCIAL_UI_KEYWORDS: tuple[str, ...] = (
    "reply",
    "replies",
    "retweet",
    "retweets",
    "repost",
    "reposts",
    "quote",
    "quotes",
    "like",
    "likes",
    "share",
    "shares",
    "bookmark",
    "follow",
    "following",
    "subscribe",
    "subscribed",
    "sponsored",
    "promoted",
    "comment",
    "comments",
    "views",
    "followers",
)

_CLOCK_ONLY_RE = re.compile(r"^(?:\d{1,2}:\d{2}(?:\s?[APap][Mm])?|\d{1,2}\.\d{2}\s?[APap][Mm])$")
_LEADING_CLOCK_RE = re.compile(
    r"^(?:\d{1,2}:\d{2}(?:\s?[APap][Mm])?|\d{1,2}\.\d{2}\s?[APap][Mm])\s+(?=\S)"
)
_CARRIER_BADGE_RE = re.compile(r"^(?:5G|4G|3G|LTE|VoLTE|Wi-?Fi)$", re.IGNORECASE)
_BATTERY_BADGE_RE = re.compile(r"^\d{1,3}%$")
_SOCIAL_ACTION_RE = re.compile(
    r"^(?:reply|replies|retweet|retweets|repost|reposts|quote|quotes|like|likes|"
    r"share|shares|bookmark|follow|following|subscribe|subscribed|sponsored|promoted|"
    r"translate post|see translation|view all(?:\s+\d+)?\s+comments?|"
    r"add a comment\.{0,3})$",
    re.IGNORECASE,
)
_COMPOSITE_UI_TOKEN_RE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?[KkMmBb]?\s+(?:likes?|retweets?|reposts?|views?|comments?|"
    r"shares?|replies|followers|following)|"
    r"(?:likes?|retweets?|reposts?|views?|comments?|shares?|replies|followers|following)\s+\d+(?:[.,]\d+)?[KkMmBb]?|"
    r"\d+\s*(?:s|m|h|d|w|mo|yr|sec|secs|min|mins|hr|hrs|days?)(?:\s+ago)?|"
    r"reply|replies|retweets?|reposts?|quotes?|likes?|shares?|bookmark|subscribe[sd]?|"
    r"sponsored|promoted|follow(?:ing)?)\b",
    re.IGNORECASE,
)
_TRAILING_COMPOSITE_UI_RE = re.compile(
    r"(?:\s+[-|•·]?\s*(?:\d+(?:[.,]\d+)?[KkMmBb]?\s+(?:likes?|retweets?|reposts?|views?|comments?|shares?|replies|followers|following)|"
    r"(?:likes?|retweets?|reposts?|views?|comments?|shares?|replies|followers|following)\s+\d+(?:[.,]\d+)?[KkMmBb]?|"
    r"reply|replies|retweets?|reposts?|quotes?|likes?|shares?|bookmark|subscribe[sd]?|sponsored|promoted|follow(?:ing)?)){2,}$"
    r"|(?:\s+[-|•·]?\s*(?:\d+(?:[.,]\d+)?[KkMmBb]?\s+(?:likes?|retweets?|reposts?|views?|comments?|shares?|replies|followers|following)|"
    r"(?:likes?|retweets?|reposts?|views?|comments?|shares?|replies|followers|following)\s+\d+(?:[.,]\d+)?[KkMmBb]?))+$",
    re.IGNORECASE,
)
_ENGAGEMENT_COUNT_RE = re.compile(
    r"^\d+(?:[.,]\d+)?[KkMmBb]?\s+(?:likes?|retweets?|reposts?|views?|comments?|"
    r"shares?|replies|followers|following)$",
    re.IGNORECASE,
)
_RELATIVE_TIME_RE = re.compile(
    r"^\d+\s*(?:s|m|h|d|w|mo|yr|sec|secs|min|mins|hr|hrs|days?|hrs?)"
    r"(?:\s+ago)?$",
    re.IGNORECASE,
)
_TRAILING_ACTION_RE = re.compile(
    r"(?:\s+[-|•·]?\s*(?:reply|retweet|repost|like|share|sponsored|promoted))+$",
    re.IGNORECASE,
)


def normalize_ocr_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse control/repeated whitespace."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = _CTRL_RE.sub(" ", normalized)
    normalized = normalized.replace("\u200b", "").replace("\ufeff", "")
    normalized = _SPACE_RE.sub(" ", normalized)
    return normalized.strip()


def contains_urdu_specific_chars(text: str) -> bool:
    """Return True when text contains Urdu-specific Perso-Arabic letters."""
    return bool(_URDU_MARKER_RE.search(text))


def normalize_urdu_script_variants(text: str) -> str:
    """Fold Arabic yeh/kaf codepoints (U+064A/U+0643) to Urdu forms (U+06CC/U+06A9)."""
    return text.translate(_URDU_VARIANT_MAP)


def _normalize_ocr_confusables(word: str) -> str:
    """Fold common bitmap-OCR glyph substitutions (iv/vv->w, rn->m, cl->d)."""
    return word.lower().replace("iv", "w").replace("vv", "w").replace("rn", "m").replace("cl", "d")


def _matches_social_ui_keyword(token: str) -> bool:
    """Return True when a short token matches a known social-UI action or OCR near-typo."""
    low = token.lower()
    if len(low) < 4:
        return False
    norm = _normalize_ocr_confusables(low)
    return any(
        low == kw
        or SequenceMatcher(None, low, kw).ratio() >= 0.74
        or SequenceMatcher(None, norm, kw).ratio() >= 0.74
        for kw in _SOCIAL_UI_KEYWORDS
    )


def _is_fuzzy_social_chrome(
    cleaned: str,
    *,
    bbox: BoundingBox,
    image_height: int,
) -> bool:
    """Detect short top/bottom UI chrome lines containing OCR-garbled action keywords."""
    tokens = _UI_TOKEN_SPLIT_RE.findall(cleaned)
    if not tokens or len(tokens) > 8:
        return False

    in_chrome_band = (
        image_height <= 0
        or (bbox.y_max / float(image_height)) <= 0.16
        or (bbox.y_min / float(image_height)) >= 0.78
    )

    matched = 0
    raw_words: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if _COMPACT_COUNT_RE.match(low):
            continue
        if re.fullmatch(r"[A-Za-z]+", low):
            raw_words.append(low)

    # Greedily check joined adjacent pairs first (e.g. ["subocri", "be"] -> "subocribe")
    # when the trailing fragment is short (<= 3 chars), then match single words.
    alpha_tokens: list[str] = []
    idx = 0
    while idx < len(raw_words):
        if (
            idx + 1 < len(raw_words)
            and len(raw_words[idx + 1]) <= 3
            and _matches_social_ui_keyword(raw_words[idx] + raw_words[idx + 1])
        ):
            matched += 1
            idx += 2
        elif _matches_social_ui_keyword(raw_words[idx]):
            matched += 1
            idx += 1
        else:
            alpha_tokens.append(raw_words[idx])
            idx += 1

    return bool(matched >= 1 and not alpha_tokens and (in_chrome_band or matched >= 2))


def is_ui_chrome_region(
    text: str,
    *,
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
    input_type: InputType,
) -> bool:
    """Return True when a standalone box represents social-media or device UI chrome."""
    cleaned = normalize_ocr_text(text)
    if not cleaned:
        return True

    if _CLOCK_ONLY_RE.match(cleaned):
        return True
    if _CARRIER_BADGE_RE.match(cleaned):
        return True
    if _SOCIAL_ACTION_RE.match(cleaned):
        return True
    if _ENGAGEMENT_COUNT_RE.match(cleaned):
        return True
    if _RELATIVE_TIME_RE.match(cleaned):
        return True
    if _COMPOSITE_UI_TOKEN_RE.search(cleaned):
        remainder = _COMPOSITE_UI_TOKEN_RE.sub(" ", cleaned).strip(" -|•·.,:/\\()[]{}")
        if not remainder:
            return True

    if _is_fuzzy_social_chrome(cleaned, bbox=bbox, image_height=image_height):
        return True

    # Only treat bare percentage tokens (e.g. "98%") as battery chrome in the top bar.
    if (
        input_type in {InputType.SCREENSHOT, InputType.IMAGE}
        and image_height > 0
        and image_width > 0
        and len(cleaned) <= 4
        and _BATTERY_BADGE_RE.match(cleaned)
        and (bbox.y_max / float(image_height)) <= 0.12
    ):
        return True

    return False


def strip_inline_ui_chrome(text: str) -> tuple[str, int]:
    """Strip obvious leading clock stamps or trailing social UI chrome from a line."""
    cleaned = normalize_ocr_text(text)
    if not cleaned:
        return "", 0

    stripped_count = 0
    candidate = _LEADING_CLOCK_RE.sub("", cleaned, count=1).strip()
    if candidate != cleaned:
        stripped_count += 1
        cleaned = candidate

    candidate = _TRAILING_COMPOSITE_UI_RE.sub("", cleaned).strip()
    if candidate and candidate != cleaned:
        stripped_count += 1
        cleaned = candidate

    candidate = _TRAILING_ACTION_RE.sub("", cleaned).strip()
    if candidate and candidate != cleaned:
        stripped_count += 1
        cleaned = candidate

    return cleaned, stripped_count


def count_alphabetic_tokens(text: str) -> int:
    """Count Unicode alphabetic word tokens to align with NLP short-text guardrails."""
    return len(_ALPHA_TOKEN_RE.findall(text))
