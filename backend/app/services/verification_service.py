"""Multi-source external evidence retrieval and grounded RAG verification service."""

from __future__ import annotations

import hashlib
import html
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from threading import Lock
from urllib.parse import parse_qs, quote, urlparse

import httpx

from ai.base.fetch import ModelChecksumError
from ai.nlp.inference.urdu_translator import UrduTranslatorProtocol, contains_urdu_script
from app.core.logging import get_logger
from app.services.news_scraper import PublisherNewsScraper, news_story_key
from app.services.outbound_http import PublicHTTPTransport, parse_external_xml, read_external_json
from app.services.rag_retrieval import (
    CrossEncoderRerankerProtocol,
    NLIStancePredictorProtocol,
    RawCandidatePassage,
    SentenceEmbedderProtocol,
    build_event_clusters,
    build_search_queries,
    chunk_extract_passages,
    classify_stance,
    evaluate_claims_and_synthesize,
    extract_prioritized_claims,
    has_decisive_citations,
    normalize_fact_check_rating,
    rerank_evidence_passages,
    tokenize_terms,
)
from shared.contracts.nlp import NamedEntity
from shared.contracts.verification import (
    ClaimBusterClaimScore,
    ClaimBusterSourceResult,
    EvidencePassage,
    EvidenceVerificationResult,
    FactCheckMatch,
    FactCheckSourceResult,
    KnowledgeArticle,
    KnowledgeSourceResult,
    NewsCoverageArticle,
    NewsStanceHint,
    NewsVerificationSourceResult,
)

logger = get_logger(__name__)

_GOOGLE_FACT_CHECK_ENDPOINT = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
_CLAIMBUSTER_ENDPOINT = "https://idir.uta.edu/claimbuster/api/v2/score/text/"
_NEWSAPI_ENDPOINT = "https://newsapi.org/v2/everything"
_WIKIPEDIA_API_ENDPOINT = "https://en.wikipedia.org/w/api.php"
_GDELT_DOC_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"
_GOOGLE_NEWS_RSS_ENDPOINT = "https://news.google.com/rss/search"
_BING_NEWS_RSS_ENDPOINT = "https://www.bing.com/news/search"
_DDG_LITE_ENDPOINT = "https://lite.duckduckgo.com/lite/"
_USER_AGENT = "sentilliQ-EvidenceVerifier/1.0 (+https://sentilliq.netlify.app)"
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_NEWS_PROVIDER_LABELS = {
    "newsapi": "NewsAPI",
    "gdelt": "GDELT News",
    "google_news_rss": "Google News",
    "bing_news_rss": "Bing News",
    "duckduckgo_lite": "DuckDuckGo Web",
    "publisher_rss": "Publisher RSS",
}


def _unwrap_bing_url(raw_url: str | None) -> str | None:
    """Decode direct publisher URL from Bing News redirect wrappers when present."""
    safe = _safe_http_url(raw_url)
    if not safe:
        return None
    parsed = urlparse(safe)
    host = (parsed.hostname or "").lower()
    if host.endswith("bing.com") and "apiclick" in parsed.path.lower():
        params = parse_qs(parsed.query)
        target = (params.get("url") or params.get("u") or [None])[0]
        decoded = _safe_http_url(target)
        if decoded:
            return decoded
    return safe


def _is_title_only_description(title: str, description: str | None) -> bool:
    """Return True when an article lacks substantial paragraph text beyond its headline."""
    desc = re.sub(r"\s+", " ", description or "").strip()
    if len(desc) < 40:
        return True
    t_low = re.sub(r"\s+", " ", title).strip().casefold().split(" - ")[0]
    d_low = desc.casefold()
    if not t_low:
        return len(desc) < 80
    return d_low == t_low or (t_low in d_low and len(d_low) <= len(t_low) + 45)


def _safe_http_url(raw_url: str | None) -> str | None:
    """Validate an untrusted external URL allowing only HTTP(S) destinations."""
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if (
        not cleaned
        or len(cleaned) > 2048
        or any(ch.isspace() or ord(ch) < 32 or ch in "<>`\\\"'" for ch in cleaned)
    ):
        return None
    try:
        parsed = urlparse(cleaned)
        port = parsed.port
    except ValueError:
        return None
    default_port = {"http": 80, "https": 443}.get(parsed.scheme.lower())
    if (
        default_port is None
        or not parsed.hostname
        or parsed.username is not None
        or port not in (None, default_port)
    ):
        return None
    return cleaned


def _normalize_compare_url(raw_url: str | None) -> str | None:
    safe = _safe_http_url(raw_url)
    return news_story_key(safe) if safe else None


def _mask_secrets(message: str, secrets: Sequence[str | None]) -> str:
    redacted = message
    for secret in secrets:
        if secret and len(secret) >= 3:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = re.sub(r"([?&](?:key|apiKey|token)=)[^&\s]+", r"\1[REDACTED]", redacted)
    return redacted


def _format_gdelt_seendate(raw_date: object) -> str | None:
    if not isinstance(raw_date, str):
        return None
    cleaned = raw_date.strip()
    if re.fullmatch(r"\d{8}T\d{6}Z", cleaned):
        try:
            dt = datetime.strptime(cleaned, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            return None
    return cleaned[:64] or None


def _format_rss_pubdate(raw_date: str | None) -> str | None:
    if not raw_date:
        return None
    cleaned = raw_date.strip()
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        else:
            dt = dt.astimezone(UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, IndexError):
        return cleaned[:64] or None


_BLOCK_SEP_RE = re.compile(r"</(?:li|p|div)\s*>|<br\s*/?>", re.IGNORECASE)


def _unwrap_ddg_href(raw_href: str) -> str:
    if "uddg=" in raw_href:
        return (parse_qs(urlparse(raw_href).query).get("uddg") or [raw_href])[0]
    return raw_href


class _DDGLiteHTMLParser(HTMLParser):
    """Lightweight stdlib parser extracting DDG Lite result links and snippets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[tuple[str, str, str | None]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_href = ""
        self._link_buf: list[str] = []
        self._snip_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_href = str(attr_map.get("href") or "").strip()
            self._link_buf.clear()
        elif tag == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._snip_buf.clear()

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = re.sub(r"\s+", " ", "".join(self._link_buf)).strip()
            if self._cur_href and title:
                self.items.append((self._cur_href, title, None))
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            snip = re.sub(r"\s+", " ", "".join(self._snip_buf)).strip()[:1000]
            if self.items and snip:
                href, title, _ = self.items[-1]
                self.items[-1] = (href, title, snip)

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._link_buf.append(data)
        elif self._in_snippet:
            self._snip_buf.append(data)


class _ArticleParagraphParser(HTMLParser):
    """Lightweight stdlib parser extracting clean article paragraphs while skipping chrome."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "footer", "header", "aside"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._skip_depth = 0
        self._in_p = False
        self._p_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif low == "p" and self._skip_depth == 0:
            self._in_p = True
            self._p_buf.clear()

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif low == "p" and self._in_p:
            self._in_p = False
            txt = re.sub(r"\s+", " ", "".join(self._p_buf)).strip()
            if len(txt) >= 50 and not txt.lower().startswith(
                ("subscribe", "sign up", "read more", "copyright", "all rights reserved")
            ):
                self.paragraphs.append(txt)

    def handle_data(self, data: str) -> None:
        if self._in_p and self._skip_depth == 0:
            self._p_buf.append(data)


def _extract_article_paragraphs_html(raw_html: str) -> list[str]:
    parser = _ArticleParagraphParser()
    parser.feed(raw_html[:350_000])
    parser.close()
    out: list[str] = []
    total_chars = 0
    for txt in parser.paragraphs:
        out.append(txt)
        total_chars += len(txt)
        if total_chars >= 1600 or len(out) >= 8:
            break
    return out


def _clean_html_snippet(raw_html: str | None) -> str | None:
    if not raw_html:
        return None
    unescaped = html.unescape(raw_html)
    separated = _BLOCK_SEP_RE.sub(". ", unescaped)
    stripped = _TAG_STRIP_RE.sub(" ", separated)
    normalized = re.sub(r"\s+", " ", stripped).strip()
    normalized = re.sub(r"([.!?])\s*\.", r"\1", normalized).strip()
    return normalized[:1000] or None


def _classify_news_stance(
    query_terms: set[str],
    title: str,
    description: str | None,
) -> NewsStanceHint:
    """Thin public compatibility wrapper over negation-aware stance classification."""
    query_text = " ".join(sorted(query_terms))
    passage_text = f"{title} {description or ''}".strip()
    return classify_stance(query_text, passage_text)


class EvidenceVerificationService:
    """Queries public RAG and optional keyed verification APIs with strict fault isolation."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        enable_google_fact_check: bool = True,
        google_fact_check_api_key: str | None = None,
        enable_claimbuster: bool = True,
        claimbuster_api_key: str | None = None,
        enable_newsapi: bool = True,
        newsapi_api_key: str | None = None,
        enable_wikipedia_rag: bool = False,
        enable_open_news_rag: bool = False,
        cache_ttl_seconds: int = 600,
        cache_max_entries: int = 256,
        client_factory: Callable[[], httpx.Client] | None = None,
        nli_classifier: NLIStancePredictorProtocol | None = None,
        sentence_embedder: SentenceEmbedderProtocol | None = None,
        cross_encoder_reranker: CrossEncoderRerankerProtocol | None = None,
        urdu_translator: UrduTranslatorProtocol | None = None,
        publisher_scraper: PublisherNewsScraper | None = None,
        enable_adaptive_news: bool = False,
        enable_decisive_verdicts: bool = True,
        low_memory_inference: bool = False,
    ) -> None:
        self._timeout_seconds = max(1.0, float(timeout_seconds))
        self._low_memory = low_memory_inference
        self._enable_google_fact_check = bool(enable_google_fact_check)
        self._google_fact_check_api_key = (google_fact_check_api_key or "").strip() or None
        self._enable_claimbuster = bool(enable_claimbuster)
        self._claimbuster_api_key = (claimbuster_api_key or "").strip() or None
        self._enable_newsapi = bool(enable_newsapi)
        self._newsapi_api_key = (newsapi_api_key or "").strip() or None
        self._enable_wikipedia_rag = bool(enable_wikipedia_rag)
        self._enable_open_news_rag = bool(enable_open_news_rag)
        self._enable_decisive_verdicts = enable_decisive_verdicts
        self._cache_ttl_seconds = max(0, int(cache_ttl_seconds))
        self._cache_max_entries = max(0, int(cache_max_entries))
        self._client_factory = client_factory
        self._nli_classifier = nli_classifier
        self._sentence_embedder = sentence_embedder
        self._cross_encoder_reranker = cross_encoder_reranker
        self._urdu_translator = urdu_translator
        self._publisher_scraper = publisher_scraper
        self._enable_adaptive_news = enable_adaptive_news and self._enable_open_news_rag
        self._cache_lock = Lock()
        self._cache: OrderedDict[str, tuple[float, EvidenceVerificationResult]] = OrderedDict()

    def _create_client(self, *, timeout_override: float | None = None) -> httpx.Client:
        if self._client_factory is not None:
            return self._client_factory()
        cap = min(self._timeout_seconds, 4.0)
        per_call_timeout = max(0.8, min(cap, timeout_override)) if timeout_override else cap
        return httpx.Client(
            timeout=httpx.Timeout(per_call_timeout, connect=min(2.5, per_call_timeout)),
            trust_env=False,
            transport=PublicHTTPTransport(timeout_seconds=per_call_timeout),
            follow_redirects=False,
            headers={"User-Agent": _USER_AGENT},
        )

    def _build_cache_key(
        self,
        *,
        text: str,
        title: str | None,
        entities: Sequence[NamedEntity] | None,
        source_url: str | None,
        include_title_as_claim: bool,
    ) -> str:
        ent_sig = "|".join(
            sorted({e.text.strip().lower() for e in (entities or ()) if e.text.strip()})[:12]
        )
        has_nli = bool(self._nli_classifier and self._nli_classifier.is_available())
        has_reranker = bool(
            self._cross_encoder_reranker and self._cross_encoder_reranker.is_available()
        )
        has_embedder = bool(self._sentence_embedder and self._sentence_embedder.is_available())
        has_urdu = bool(self._urdu_translator and self._urdu_translator.is_available())
        source_sig = (
            f"fc={int(self._enable_google_fact_check and bool(self._google_fact_check_api_key))},"
            f"cb={int(self._enable_claimbuster and bool(self._claimbuster_api_key))},"
            f"newsapi={int(self._enable_newsapi and bool(self._newsapi_api_key))},"
            f"wiki={int(self._enable_wikipedia_rag)},"
            f"opennews={int(self._enable_open_news_rag)},"
            f"publisher={int(self._publisher_scraper is not None)},"
            f"adaptive={int(self._enable_adaptive_news)},"
            f"nli={int(has_nli)},"
            f"ce={int(has_reranker)},"
            f"embedder={int(has_embedder)},"
            f"urdu={int(has_urdu)}"
        )
        raw = "\n".join(
            [
                source_sig,
                "article" if include_title_as_claim else "submitted_claim",
                (title or "").strip().lower(),
                ent_sig,
                _normalize_compare_url(source_url) or "",
                re.sub(r"\s+", " ", text).strip(),
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_cached(self, key: str) -> EvidenceVerificationResult | None:
        if self._cache_ttl_seconds <= 0 or self._cache_max_entries <= 0:
            return None
        now = time.monotonic()
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return value

    def _put_cached(self, key: str, value: EvidenceVerificationResult) -> None:
        if self._cache_ttl_seconds <= 0 or self._cache_max_entries <= 0:
            return
        if value.status == "unavailable":
            return
        now = time.monotonic()
        with self._cache_lock:
            self._cache[key] = (now + self._cache_ttl_seconds, value)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max_entries:
                self._cache.popitem(last=False)

    def _run_claimbuster(self, text: str) -> ClaimBusterSourceResult:
        if not self._enable_claimbuster:
            return ClaimBusterSourceResult(
                status="disabled",
                status_reason="ClaimBuster source is disabled by configuration.",
            )
        if not self._claimbuster_api_key:
            return ClaimBusterSourceResult(
                status="unavailable",
                status_reason=(
                    "ClaimBuster API key not configured; built-in claim extractor used instead."
                ),
            )

        snippet = text[:1500].strip()
        try:
            with self._create_client() as client:
                response = client.post(
                    _CLAIMBUSTER_ENDPOINT,
                    headers={"x-api-key": self._claimbuster_api_key},
                    json={"input_text": snippet},
                )
            if response.status_code == 429:
                return ClaimBusterSourceResult(
                    status="error",
                    status_reason="ClaimBuster rate-limited (HTTP 429); using built-in claims.",
                )
            if response.status_code != 200:
                return ClaimBusterSourceResult(
                    status="error",
                    status_reason=f"ClaimBuster API returned HTTP {response.status_code}.",
                )
            payload = read_external_json(response)
            raw_results = payload.get("results") if isinstance(payload, dict) else None
            if not isinstance(raw_results, list):
                return ClaimBusterSourceResult(
                    status="available",
                    status_reason="ClaimBuster returned no check-worthy sentence scores.",
                )
            scored: list[ClaimBusterClaimScore] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                sentence = str(item.get("text") or "").strip()
                raw_score = item.get("score")
                if not sentence or not isinstance(raw_score, (int, float)):
                    continue
                clamped = min(1.0, max(0.0, float(raw_score)))
                scored.append(
                    ClaimBusterClaimScore(sentence=sentence[:1000], score=round(clamped, 4))
                )
            scored.sort(key=lambda c: c.score, reverse=True)
            if not scored:
                return ClaimBusterSourceResult(
                    status="available",
                    status_reason="ClaimBuster scored text with zero factual sentences.",
                )
            scores = [c.score for c in scored]
            return ClaimBusterSourceResult(
                status="available",
                status_reason=f"Scored {len(scored)} sentence(s) via ClaimBuster.",
                max_score=round(max(scores), 4),
                mean_score=round(sum(scores) / len(scores), 4),
                top_claims=scored[:5],
            )
        except Exception as exc:
            logger.warning(
                "ClaimBuster lookup failed cleanly.",
                extra={"error_type": type(exc).__name__},
            )
            return ClaimBusterSourceResult(
                status="error",
                status_reason=_mask_secrets(
                    f"ClaimBuster lookup failed ({type(exc).__name__}).",
                    (self._claimbuster_api_key,),
                ),
            )

    def _run_fact_check(self, queries: list[str]) -> FactCheckSourceResult:
        if not self._enable_google_fact_check:
            return FactCheckSourceResult(
                status="disabled",
                status_reason="Google Fact Check source is disabled by configuration.",
            )
        if not self._google_fact_check_api_key:
            return FactCheckSourceResult(
                status="unavailable",
                status_reason="Optional GOOGLE_FACT_CHECK_API_KEY is not configured.",
            )
        if not queries:
            return FactCheckSourceResult(
                status="available",
                status_reason="No claim queries extracted for fact-check search.",
            )

        searched: list[str] = []
        matches: list[FactCheckMatch] = []
        seen_keys: set[tuple[str, str | None]] = set()
        last_error: str | None = None

        try:
            with self._create_client() as client:
                for query in queries[:2]:
                    searched.append(query)
                    response = client.get(
                        _GOOGLE_FACT_CHECK_ENDPOINT,
                        params={
                            "query": query,
                            "languageCode": "en",
                            "pageSize": 5,
                            "key": self._google_fact_check_api_key,
                        },
                    )
                    if response.status_code == 429:
                        last_error = "Google Fact Check API rate-limited (HTTP 429)."
                        continue
                    if response.status_code != 200:
                        last_error = f"Google Fact Check API returned HTTP {response.status_code}."
                        continue
                    payload = read_external_json(response)
                    claims = payload.get("claims") if isinstance(payload, dict) else None
                    if not isinstance(claims, list):
                        continue
                    for claim in claims:
                        if not isinstance(claim, dict):
                            continue
                        claim_text = str(claim.get("text") or "").strip()
                        claimant = (
                            str(claim.get("claimant")).strip()[:255]
                            if claim.get("claimant")
                            else None
                        )
                        reviews = claim.get("claimReview")
                        if not claim_text or not isinstance(reviews, list) or not reviews:
                            continue
                        review = reviews[0] if isinstance(reviews[0], dict) else {}
                        publisher = review.get("publisher")
                        pub_name = (
                            str(publisher.get("name")).strip()[:255]
                            if isinstance(publisher, dict) and publisher.get("name")
                            else None
                        )
                        pub_site = (
                            str(publisher.get("site")).strip()[:255]
                            if isinstance(publisher, dict) and publisher.get("site")
                            else None
                        )
                        review_url = _safe_http_url(review.get("url"))
                        dedup_key = (claim_text.lower(), review_url)
                        if dedup_key in seen_keys:
                            continue
                        seen_keys.add(dedup_key)
                        matches.append(
                            FactCheckMatch(
                                claim_text=claim_text[:1000],
                                claimant=claimant,
                                textual_rating=(
                                    str(review.get("textualRating")).strip()[:255]
                                    if review.get("textualRating")
                                    else None
                                ),
                                publisher_name=pub_name,
                                publisher_site=pub_site,
                                review_url=review_url,
                                title=(
                                    str(review.get("title")).strip()[:500]
                                    if review.get("title")
                                    else None
                                ),
                                review_date=(
                                    str(review.get("reviewDate")).strip()[:64]
                                    if review.get("reviewDate")
                                    else None
                                ),
                            )
                        )
                        if len(matches) >= 10:
                            break
                    if len(matches) >= 10:
                        break

            if last_error and not matches:
                return FactCheckSourceResult(
                    status="error",
                    status_reason=last_error,
                    queries_searched=searched,
                )
            reason = (
                f"Matched {len(matches)} fact-check review(s)."
                if matches
                else "No matching published fact-checks found."
            )
            return FactCheckSourceResult(
                status="available",
                status_reason=reason,
                queries_searched=searched,
                matches=matches,
            )
        except Exception as exc:
            logger.warning(
                "Google Fact Check lookup failed cleanly.",
                extra={"error_type": type(exc).__name__},
            )
            return FactCheckSourceResult(
                status="error",
                status_reason=_mask_secrets(
                    f"Google Fact Check lookup failed ({type(exc).__name__}).",
                    (self._google_fact_check_api_key,),
                ),
                queries_searched=searched,
            )

    def _run_wikipedia(self, wiki_queries: list[str]) -> KnowledgeSourceResult:
        if not self._enable_wikipedia_rag:
            return KnowledgeSourceResult(
                status="disabled",
                status_reason="Wikipedia RAG retrieval is disabled.",
            )
        if not wiki_queries:
            return KnowledgeSourceResult(
                status="available",
                status_reason="No salient entities or topic keywords found for Wikipedia lookup.",
            )

        searched: list[str] = []
        articles: list[KnowledgeArticle] = []
        seen_titles: set[str] = set()
        last_error: str | None = None

        try:
            with self._create_client() as client:
                for query in wiki_queries[:2]:
                    searched.append(query)
                    response = client.get(
                        _WIKIPEDIA_API_ENDPOINT,
                        params={
                            "action": "query",
                            "generator": "search",
                            "gsrsearch": query,
                            "gsrlimit": 5,
                            "prop": "extracts|info",
                            "explaintext": 1,
                            "exchars": 3800,
                            "inprop": "url",
                            "format": "json",
                            "formatversion": 2,
                        },
                    )
                    if response.status_code == 429:
                        last_error = "Wikipedia API rate-limited (HTTP 429)."
                        continue
                    if response.status_code != 200:
                        last_error = f"Wikipedia API returned HTTP {response.status_code}."
                        continue
                    payload = read_external_json(response)
                    query_obj = payload.get("query") if isinstance(payload, dict) else None
                    raw_pages = query_obj.get("pages") if isinstance(query_obj, dict) else None
                    if isinstance(raw_pages, dict):
                        page_iter = list(raw_pages.values())
                    elif isinstance(raw_pages, list):
                        page_iter = raw_pages
                    else:
                        page_iter = []

                    page_iter.sort(
                        key=lambda p: int(p.get("index", 999)) if isinstance(p, dict) else 999
                    )
                    for page in page_iter:
                        if not isinstance(page, dict):
                            continue
                        page_title = str(page.get("title") or "").strip()
                        raw_extract = str(page.get("extract") or "")
                        raw_extract = re.sub(
                            r"\n?\s*={2,}\s*([^=\n]+?)\s*={2,}\s*\n?",
                            "\n\n",
                            raw_extract,
                        )
                        paragraphs = [
                            re.sub(r"[ \t]+", " ", para).strip()
                            for para in re.split(r"\n\s*\n", raw_extract)
                        ]
                        extract = "\n\n".join(para for para in paragraphs if para)
                        if not page_title or not extract:
                            continue
                        norm_title = page_title.lower()
                        if norm_title in seen_titles:
                            continue
                        seen_titles.add(norm_title)
                        raw_url = page.get("canonicalurl") or page.get("fullurl")
                        slug = quote(page_title.replace(" ", "_"))
                        fallback_url = f"https://en.wikipedia.org/wiki/{slug}"
                        safe_url = _safe_http_url(str(raw_url) if raw_url else fallback_url)
                        if not safe_url:
                            continue
                        articles.append(
                            KnowledgeArticle(
                                title=page_title[:500],
                                extract=extract[:4000],
                                url=safe_url,
                                source_name="Wikipedia",
                            )
                        )
                        if len(articles) >= 6:
                            break
                    if len(articles) >= 6:
                        break

            if last_error and not articles:
                return KnowledgeSourceResult(
                    status="error",
                    status_reason=last_error,
                    queries_searched=searched,
                )
            reason = (
                f"Retrieved {len(articles)} Wikipedia reference summary page(s)."
                if articles
                else "No matching Wikipedia reference articles found."
            )
            return KnowledgeSourceResult(
                status="available",
                status_reason=reason,
                queries_searched=searched,
                articles=articles,
            )
        except Exception as exc:
            logger.warning(
                "Wikipedia RAG lookup failed cleanly.",
                extra={"error_type": type(exc).__name__},
            )
            return KnowledgeSourceResult(
                status="error",
                status_reason=f"Wikipedia lookup failed ({type(exc).__name__}).",
                queries_searched=searched,
            )

    def _run_newsapi(
        self,
        news_query: str,
        *,
        claim_text: str,
        exclude_url: str | None = None,
        broad_query: str | None = None,
    ) -> NewsVerificationSourceResult:
        exclude_norm = _normalize_compare_url(exclude_url)
        try:
            with self._create_client() as client:
                response = client.get(
                    _NEWSAPI_ENDPOINT,
                    headers={"x-api-key": self._newsapi_api_key or ""},
                    params={
                        "q": news_query,
                        "language": "en",
                        "sortBy": "relevancy",
                        "pageSize": 6,
                    },
                )
            if response.status_code == 429:
                return NewsVerificationSourceResult(
                    status="error",
                    status_reason="NewsAPI rate-limited (HTTP 429).",
                    provider="newsapi",
                    query=news_query,
                )
            if response.status_code != 200:
                return NewsVerificationSourceResult(
                    status="error",
                    status_reason=f"NewsAPI returned HTTP {response.status_code}.",
                    provider="newsapi",
                    query=news_query,
                )
            payload = read_external_json(response)
            raw_articles = payload.get("articles") if isinstance(payload, dict) else None
            total_results = (
                int(payload.get("totalResults") or 0) if isinstance(payload, dict) else 0
            )
            articles: list[NewsCoverageArticle] = []
            if isinstance(raw_articles, list):
                for raw in raw_articles:
                    if not isinstance(raw, dict):
                        continue
                    art_url = _safe_http_url(raw.get("url"))
                    art_title = str(raw.get("title") or "").strip()
                    if not art_url or not art_title or art_title == "[Removed]":
                        continue
                    if exclude_norm and _normalize_compare_url(art_url) == exclude_norm:
                        continue
                    source_obj = raw.get("source")
                    source_name = (
                        str(source_obj.get("name")).strip()[:255]
                        if isinstance(source_obj, dict) and source_obj.get("name")
                        else None
                    )
                    description = (
                        str(raw.get("description")).strip()[:1000]
                        if raw.get("description")
                        else None
                    )
                    stance = classify_stance(claim_text, f"{art_title} {description or ''}")
                    raw_author = raw.get("author")
                    author = str(raw_author).strip()[:255] if raw_author else None
                    articles.append(
                        NewsCoverageArticle(
                            title=art_title[:500],
                            source_name=source_name,
                            author=author,
                            url=art_url,
                            published_at=(
                                str(raw.get("publishedAt")).strip()[:64]
                                if raw.get("publishedAt")
                                else None
                            ),
                            description=description,
                            stance_hint=stance,
                        )
                    )
                    if len(articles) >= 6:
                        break
            reason = (
                f"Retrieved {len(articles)} NewsAPI article(s)."
                if articles
                else "No matching NewsAPI articles found."
            )
            return NewsVerificationSourceResult(
                status="available",
                status_reason=reason,
                provider="newsapi",
                query=news_query,
                total_results=max(0, total_results),
                articles=articles,
            )
        except Exception as exc:
            logger.warning(
                "NewsAPI lookup failed cleanly.",
                extra={"error_type": type(exc).__name__},
            )
            return NewsVerificationSourceResult(
                status="error",
                status_reason=_mask_secrets(
                    f"NewsAPI lookup failed ({type(exc).__name__}).",
                    (self._newsapi_api_key,),
                ),
                provider="newsapi",
                query=news_query,
            )

    def _query_gdelt(
        self,
        news_query: str,
        *,
        claim_text: str,
        exclude_norm: str | None,
    ) -> NewsVerificationSourceResult:
        with self._create_client() as client:
            response = client.get(
                _GDELT_DOC_ENDPOINT,
                params={
                    "query": f"{news_query} sourcelang:english",
                    "mode": "ArtList",
                    "format": "json",
                    "maxrecords": 8,
                    "sort": "HybridRel",
                },
            )
        if response.status_code == 429:
            return NewsVerificationSourceResult(
                status="error",
                status_reason="GDELT Doc API rate-limited (HTTP 429).",
                provider="gdelt",
                query=news_query,
            )
        if response.status_code != 200:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"GDELT Doc API returned HTTP {response.status_code}.",
                provider="gdelt",
                query=news_query,
            )
        payload = read_external_json(response)
        raw_articles = payload.get("articles") if isinstance(payload, dict) else None
        articles: list[NewsCoverageArticle] = []
        seen_urls: set[str] = set()
        if isinstance(raw_articles, list):
            for raw in raw_articles:
                if not isinstance(raw, dict):
                    continue
                art_url = _safe_http_url(raw.get("url"))
                art_title = str(raw.get("title") or "").strip()
                if not art_url or not art_title:
                    continue
                norm = _normalize_compare_url(art_url) or art_url.lower()
                if (exclude_norm and norm == exclude_norm) or norm in seen_urls:
                    continue
                seen_urls.add(norm)
                domain = str(raw.get("domain") or "").strip()[:255] or None
                stance = classify_stance(claim_text, art_title)
                articles.append(
                    NewsCoverageArticle(
                        title=art_title[:500],
                        source_name=domain,
                        author=None,
                        url=art_url,
                        published_at=_format_gdelt_seendate(raw.get("seendate")),
                        description=None,
                        stance_hint=stance,
                    )
                )
                if len(articles) >= 6:
                    break
        return NewsVerificationSourceResult(
            status="available",
            status_reason=(
                f"Retrieved {len(articles)} open-web news article(s) via GDELT."
                if articles
                else "GDELT returned no matching English news articles."
            ),
            provider="gdelt",
            query=news_query,
            total_results=len(articles),
            articles=articles,
        )

    def _query_google_news_rss(
        self,
        news_query: str,
        *,
        claim_text: str,
        exclude_norm: str | None,
    ) -> NewsVerificationSourceResult:
        with self._create_client() as client:
            response = client.get(
                _GOOGLE_NEWS_RSS_ENDPOINT,
                params={
                    "q": news_query,
                    "hl": "en-US",
                    "gl": "US",
                    "ceid": "US:en",
                },
            )
        if response.status_code == 429:
            return NewsVerificationSourceResult(
                status="error",
                status_reason="Google News RSS rate-limited (HTTP 429).",
                provider="google_news_rss",
                query=news_query,
            )
        if response.status_code != 200:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"Google News RSS returned HTTP {response.status_code}.",
                provider="google_news_rss",
                query=news_query,
            )

        xml_text = response.text or ""
        upper_head = xml_text[:2048].upper()
        if "<!DOCTYPE" in upper_head or "<!ENTITY" in upper_head:
            return NewsVerificationSourceResult(
                status="error",
                status_reason="Rejected unsafe XML DTD/ENTITY declarations in RSS feed.",
                provider="google_news_rss",
                query=news_query,
            )

        root = parse_external_xml(response.content)
        articles: list[NewsCoverageArticle] = []
        seen_urls: set[str] = set()
        for item in root.findall("./channel/item"):
            art_url = _safe_http_url(item.findtext("link"))
            art_title = re.sub(r"\s+", " ", item.findtext("title") or "").strip()
            if not art_url or not art_title:
                continue
            norm = _normalize_compare_url(art_url) or art_url.lower()
            if (exclude_norm and norm == exclude_norm) or norm in seen_urls:
                continue
            seen_urls.add(norm)
            source_el = item.find("source")
            source_name = (
                source_el.text.strip()[:255] if source_el is not None and source_el.text else None
            )
            description = _clean_html_snippet(item.findtext("description"))
            stance = classify_stance(claim_text, f"{art_title} {description or ''}")
            articles.append(
                NewsCoverageArticle(
                    title=art_title[:500],
                    source_name=source_name,
                    author=None,
                    url=art_url,
                    published_at=_format_rss_pubdate(item.findtext("pubDate")),
                    description=description,
                    stance_hint=stance,
                )
            )
            if len(articles) >= 6:
                break

        return NewsVerificationSourceResult(
            status="available",
            status_reason=(
                f"Retrieved {len(articles)} open-web news article(s) via Google News RSS."
                if articles
                else "Google News RSS returned no matching articles."
            ),
            provider="google_news_rss",
            query=news_query,
            total_results=len(articles),
            articles=articles,
        )

    def _query_bing_news_rss(
        self,
        news_query: str,
        *,
        claim_text: str,
        exclude_norm: str | None,
    ) -> NewsVerificationSourceResult:
        try:
            with self._create_client() as client:
                response = client.get(
                    _BING_NEWS_RSS_ENDPOINT,
                    params={"q": news_query, "format": "rss", "mkt": "en-US"},
                )
        except Exception as exc:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"Bing News RSS lookup failed ({type(exc).__name__}).",
                provider="bing_news_rss",
                query=news_query,
            )
        if response.status_code != 200:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"Bing News RSS returned HTTP {response.status_code}.",
                provider="bing_news_rss",
                query=news_query,
            )
        upper_head = (response.text or "")[:2048].upper()
        if "<!DOCTYPE" in upper_head or "<!ENTITY" in upper_head:
            return NewsVerificationSourceResult(
                status="error",
                status_reason="Rejected unsafe XML DTD/ENTITY declarations in Bing RSS feed.",
                provider="bing_news_rss",
                query=news_query,
            )
        try:
            root = parse_external_xml(response.content)
        except Exception as exc:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"Bing News RSS XML parse failed ({type(exc).__name__}).",
                provider="bing_news_rss",
                query=news_query,
            )

        articles: list[NewsCoverageArticle] = []
        seen_urls: set[str] = set()
        for item in root.findall("./channel/item"):
            art_url = _unwrap_bing_url(item.findtext("link"))
            art_title = re.sub(r"\s+", " ", item.findtext("title") or "").strip()
            if not art_url or not art_title:
                continue
            norm = _normalize_compare_url(art_url) or art_url.lower()
            if (exclude_norm and norm == exclude_norm) or norm in seen_urls:
                continue
            seen_urls.add(norm)
            source_name: str | None = None
            for child in item:
                if child.tag.endswith("Source") and child.text and child.text.strip():
                    source_name = child.text.strip()[:255]
                    break
            if not source_name:
                host = (urlparse(art_url).hostname or "").removeprefix("www.")
                source_name = host[:255] or None
            description = _clean_html_snippet(item.findtext("description"))
            stance = classify_stance(claim_text, f"{art_title} {description or ''}")
            articles.append(
                NewsCoverageArticle(
                    title=art_title[:500],
                    source_name=source_name,
                    author=None,
                    url=art_url,
                    published_at=_format_rss_pubdate(item.findtext("pubDate")),
                    description=description,
                    stance_hint=stance,
                )
            )
            if len(articles) >= 6:
                break

        return NewsVerificationSourceResult(
            status="available",
            status_reason=(
                f"Retrieved {len(articles)} direct news article(s) via Bing News RSS."
                if articles
                else "Bing News RSS returned no matching articles."
            ),
            provider="bing_news_rss",
            query=news_query,
            total_results=len(articles),
            articles=articles,
        )

    def _query_ddg_lite(
        self,
        search_query: str,
        *,
        claim_text: str,
        exclude_norm: str | None,
    ) -> NewsVerificationSourceResult:
        try:
            with self._create_client() as client:
                response = client.get(
                    _DDG_LITE_ENDPOINT,
                    params={"q": search_query, "kl": "wt-wt"},
                )
        except Exception as exc:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"DuckDuckGo Lite lookup failed ({type(exc).__name__}).",
                provider="duckduckgo_lite",
                query=search_query,
            )
        if response.status_code != 200 or not response.text:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"DuckDuckGo Lite returned HTTP {response.status_code}.",
                provider="duckduckgo_lite",
                query=search_query,
            )

        articles: list[NewsCoverageArticle] = []
        seen_urls: set[str] = set()
        try:
            parser = _DDGLiteHTMLParser()
            parser.feed(response.text)
            parser.close()
            for raw_href, art_title, snippet_text in parser.items:
                art_url = _safe_http_url(_unwrap_ddg_href(raw_href))
                if not art_url or not art_title:
                    continue
                host = (urlparse(art_url).hostname or "").removeprefix("www.")
                if not host or "duckduckgo.com" in host or host == "news.google.com":
                    continue
                norm = _normalize_compare_url(art_url) or art_url.lower()
                if (exclude_norm and norm == exclude_norm) or norm in seen_urls:
                    continue
                seen_urls.add(norm)
                stance = classify_stance(claim_text, f"{art_title} {snippet_text or ''}")
                articles.append(
                    NewsCoverageArticle(
                        title=art_title[:500],
                        source_name=host[:255],
                        author=None,
                        url=art_url,
                        published_at=None,
                        description=snippet_text,
                        stance_hint=stance,
                    )
                )
                if len(articles) >= 6:
                    break
        except Exception as exc:
            return NewsVerificationSourceResult(
                status="error",
                status_reason=f"DuckDuckGo Lite parse failed ({type(exc).__name__}).",
                provider="duckduckgo_lite",
                query=search_query,
            )

        return NewsVerificationSourceResult(
            status="available",
            status_reason=(
                f"Retrieved {len(articles)} web article(s) via DuckDuckGo Lite."
                if articles
                else "DuckDuckGo Lite returned no matching results."
            ),
            provider="duckduckgo_lite",
            query=search_query,
            total_results=len(articles),
            articles=articles,
        )

    def _enrich_direct_article_passages(
        self,
        articles: Sequence[NewsCoverageArticle],
        *,
        started: float,
        deadline: float | None = None,
        existing_bodies: int = 0,
    ) -> dict[str, tuple[str, ...]]:
        """Best-effort parallel lead paragraph extraction for thin direct publisher URLs."""
        effective_deadline = deadline if deadline is not None else (started + self._timeout_seconds)
        remaining = effective_deadline - time.perf_counter()
        if remaining < 4.0 or not articles:
            return {}
        if self._low_memory and existing_bodies >= 2:
            return {}

        targets: list[NewsCoverageArticle] = []
        max_targets = 3 if self._low_memory else 5
        for art in articles:
            host = (urlparse(art.url).hostname or "").lower()
            if not host or host == "news.google.com":
                continue
            if _is_title_only_description(art.title, art.description):
                targets.append(art)
            if len(targets) >= max_targets:
                break
        if not targets:
            return {}

        fetch_timeout = min(1.8, max(0.8, remaining - 1.5))
        stage_budget = min(1.8, max(0.8, remaining - 1.5))

        def _fetch_one(art: NewsCoverageArticle) -> tuple[str, tuple[str, ...]] | None:
            try:
                with self._create_client(timeout_override=fetch_timeout) as client:
                    resp = client.get(art.url, timeout=fetch_timeout)
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if resp.status_code != 200 or ("html" not in ctype and ctype):
                        return None
                    paras = _extract_article_paragraphs_html(resp.text)
                    if paras:
                        chunks = chunk_extract_passages(
                            "\n\n".join(paras),
                            max_chars=460,
                            max_chunks=2,
                            overlap_sentences=0,
                        )
                        if chunks:
                            return art.url, tuple(chunks)
            except Exception:
                return None
            return None

        passages_out: dict[str, tuple[str, ...]] = {}
        pool = ThreadPoolExecutor(max_workers=min(4, len(targets)))
        try:
            futures = [pool.submit(_fetch_one, art) for art in targets]
            done, _ = wait(futures, timeout=stage_budget)
            for fut in futures:
                if fut not in done:
                    continue
                try:
                    item = fut.result()
                except Exception:
                    continue
                if item is not None:
                    passages_out[item[0]] = item[1]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return passages_out

    def _run_news(
        self,
        news_query: str,
        *,
        claim_text: str,
        exclude_url: str | None = None,
        broad_query: str | None = None,
    ) -> NewsVerificationSourceResult:
        if not news_query:
            return NewsVerificationSourceResult(
                status="available",
                status_reason="Insufficient keywords to query external news sources.",
                query=None,
            )

        if self._enable_newsapi and self._newsapi_api_key:
            api_res = self._run_newsapi(news_query, claim_text=claim_text, exclude_url=exclude_url)
            if api_res.articles or not self._enable_open_news_rag:
                return api_res

        if not self._enable_open_news_rag:
            if not self._enable_newsapi:
                return NewsVerificationSourceResult(
                    status="disabled",
                    status_reason="News search is disabled by configuration.",
                )
            return NewsVerificationSourceResult(
                status="unavailable",
                status_reason="Optional NEWSAPI_API_KEY is not configured.",
            )

        exclude_norm = _normalize_compare_url(exclude_url)

        def _fetch_google_rss() -> NewsVerificationSourceResult:
            try:
                return self._query_google_news_rss(
                    news_query, claim_text=claim_text, exclude_norm=exclude_norm
                )
            except Exception as exc:
                logger.warning(
                    "Google News RSS lookup failed; trying multi-source open web fallback.",
                    extra={"error_type": type(exc).__name__},
                )
                return NewsVerificationSourceResult(
                    status="error",
                    status_reason=f"Google News RSS lookup failed ({type(exc).__name__}).",
                    provider="google_news_rss",
                    query=news_query,
                )

        def _fetch_gdelt_safe() -> NewsVerificationSourceResult | None:
            try:
                return self._query_gdelt(
                    news_query, claim_text=claim_text, exclude_norm=exclude_norm
                )
            except Exception:
                return None

        def _fetch_broad_rss() -> NewsVerificationSourceResult | None:
            if not broad_query:
                return None
            try:
                return self._query_google_news_rss(
                    broad_query, claim_text=claim_text, exclude_norm=exclude_norm
                )
            except Exception:
                return None

        # Query open news providers concurrently and exit early once usable results arrive.
        news_started = time.perf_counter()
        news_budget = min(self._timeout_seconds, 3.2) if self._client_factory is None else 10.0
        news_deadline = news_started + news_budget
        rss_res: NewsVerificationSourceResult | None = None
        broad_res: NewsVerificationSourceResult | None = None
        bing_res = NewsVerificationSourceResult(
            status="error",
            status_reason="Bing News RSS lookup timed out.",
            provider="bing_news_rss",
            query=news_query,
        )
        gdelt_res: NewsVerificationSourceResult | None = None
        pool = ThreadPoolExecutor(max_workers=4 if broad_query else 3)
        try:
            f_google = pool.submit(_fetch_google_rss)
            f_bing = pool.submit(
                self._query_bing_news_rss,
                news_query,
                claim_text=claim_text,
                exclude_norm=exclude_norm,
            )
            f_gdelt = pool.submit(_fetch_gdelt_safe)
            f_broad = pool.submit(_fetch_broad_rss) if broad_query else None
            pending_news: set[Future[object]] = {  # type: ignore[assignment]
                f for f in (f_google, f_bing, f_gdelt, f_broad) if f is not None
            }
            done_news: set[Future[object]] = set()
            while pending_news:
                rem = news_deadline - time.perf_counter()
                if rem <= 0:
                    break
                step_done, pending_news = wait(
                    pending_news,
                    timeout=rem,
                    return_when=FIRST_COMPLETED if self._client_factory is None else ALL_COMPLETED,
                )
                done_news.update(step_done)
                if not step_done:
                    break
                if self._client_factory is None:
                    broad_settled = f_broad is None or f_broad in done_news
                    if f_google in done_news and broad_settled:
                        g_out = f_google.result()
                        if g_out.status == "error" and "DTD/ENTITY" in (g_out.status_reason or ""):
                            break
                        if g_out.status == "available" and any(
                            urlparse(art.url).hostname not in {None, "news.google.com"}
                            for art in g_out.articles
                        ):
                            break
                    elapsed_news = time.perf_counter() - news_started
                    if elapsed_news >= 1.6 and broad_settled:
                        fast_direct = 0
                        if f_bing in done_news:
                            fast_direct += len(f_bing.result().articles)
                        if f_gdelt in done_news and f_gdelt.result() is not None:
                            fast_direct += len(f_gdelt.result().articles)  # type: ignore[union-attr]
                        if fast_direct >= 3:
                            break
            if f_google in done_news:
                rss_res = f_google.result()
            else:
                rss_res = NewsVerificationSourceResult(
                    status="error",
                    status_reason="Google News RSS lookup timed out.",
                    provider="google_news_rss",
                    query=news_query,
                )
            if f_broad is not None and f_broad in done_news:
                broad_res = f_broad.result()
            if f_bing in done_news:
                bing_res = f_bing.result()
            if f_gdelt in done_news:
                gdelt_res = f_gdelt.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if rss_res is not None:
            if rss_res.status == "error" and "DTD/ENTITY" in (rss_res.status_reason or ""):
                return rss_res
            if rss_res.status == "available" and rss_res.articles:
                has_direct_urls = any(
                    urlparse(article.url).hostname not in {None, "news.google.com"}
                    for article in rss_res.articles
                )
                if has_direct_urls and broad_res is None:
                    return rss_res

        # Multi-source direct-URL retrieval: Bing RSS + GDELT (+ optional fact-check)
        combined: list[NewsCoverageArticle] = []
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        direct_providers: list[str] = []

        def _append_articles(
            source_res: NewsVerificationSourceResult | None,
            *,
            direct_first: bool = True,
        ) -> None:
            if source_res is None or source_res.status != "available" or not source_res.articles:
                return
            added_any = False
            for art in source_res.articles:
                if direct_first and urlparse(art.url).hostname == "news.google.com":
                    continue
                url_norm = _normalize_compare_url(art.url) or art.url.lower()
                title_norm = art.title.casefold().split(" - ")[0].strip()
                if url_norm in seen_urls or (title_norm and title_norm in seen_titles):
                    continue
                seen_urls.add(url_norm)
                if title_norm:
                    seen_titles.add(title_norm)
                combined.append(art)
                added_any = True
                if len(combined) >= 10:
                    break
            if added_any and source_res.provider and source_res.provider not in direct_providers:
                direct_providers.append(source_res.provider)

        _append_articles(bing_res)
        _append_articles(gdelt_res)
        _append_articles(broad_res)

        if (
            len(combined) < (2 if self._low_memory else 5)
            and "fact" not in news_query.lower()
            and self._timeout_seconds >= 6.0
        ):
            bing_fc_res = self._query_bing_news_rss(
                f"{news_query} fact check",
                claim_text=claim_text,
                exclude_norm=exclude_norm,
            )
            _append_articles(bing_fc_res)

        # Keep remaining direct articles from rss_res first, then fallback wrapper items
        if rss_res is not None and rss_res.status == "available" and rss_res.articles:
            _append_articles(rss_res, direct_first=True)
            if len(combined) < 6:
                _append_articles(rss_res, direct_first=False)

        if combined:
            if rss_res is not None and rss_res.status == "available" and rss_res.articles:
                primary_provider = "google_news_rss"
            elif direct_providers:
                primary_provider = direct_providers[0]
            else:
                primary_provider = "gdelt"
            return NewsVerificationSourceResult(
                status="available",
                status_reason=(
                    f"Retrieved {len(combined)} news/web item(s) across "
                    f"{', '.join(direct_providers or [primary_provider])}."
                ),
                provider=primary_provider,
                query=news_query,
                total_results=len(combined),
                articles=combined,
            )

        if rss_res is not None and rss_res.status == "available":
            return rss_res
        if bing_res.status == "available":
            return bing_res
        if gdelt_res is not None and gdelt_res.status == "available":
            return gdelt_res
        return (
            rss_res
            if rss_res is not None
            else NewsVerificationSourceResult(
                status="error",
                status_reason="Open news lookup failed across providers.",
                provider="gdelt",
                query=news_query,
            )
        )

    def _try_adaptive_news(
        self,
        *,
        claims: list[tuple[str, float]],
        passages: list[EvidencePassage],
        result: NewsVerificationSourceResult,
        initial_query: str,
        source_url: str | None,
        started: float,
        ranking_reserve: float = 0.0,
        deadline: float | None = None,
    ) -> NewsVerificationSourceResult | None:
        """Make one targeted search when the leading claims lack direct evidence."""
        # Providers run concurrently inside _run_news(), so budget is one parallel wave.
        effective_deadline = deadline if deadline is not None else (started + self._timeout_seconds)
        if self._client_factory is None and len(passages) >= 2:
            return None
        lookup_budget = min(self._timeout_seconds, 3.2) + ranking_reserve
        if not (
            self._enable_adaptive_news
            and claims
            and (effective_deadline - time.perf_counter()) > lookup_budget + 1.0
        ):
            return None
        if result.status == "error" and "DTD/ENTITY" in (result.status_reason or ""):
            return None

        first_claims = list(enumerate(claims[:2]))
        evidence_by_claim = {
            index: [
                passage
                for passage in passages
                if passage.matched_claim_index == index
                and passage.relevance_score >= 0.32
                and passage.stance in {"corroborating", "contradicting"}
            ]
            for index, _ in first_claims
        }
        # Search for claims without relevant evidence before expanding single-source coverage.
        first_claims.sort(key=lambda item: bool(evidence_by_claim[item[0]]))
        primary_terms = set(tokenize_terms(initial_query))
        shorter_lead: tuple[str, str] | None = None
        for index, (claim, _) in first_claims:
            evidence = evidence_by_claim[index]
            if len({p.stance for p in evidence}) > 1 or has_decisive_citations(claim, evidence):
                continue
            targeted, _ = build_search_queries(claim)
            targeted_terms = set(tokenize_terms(targeted))
            if len(targeted_terms) < 2:
                continue
            if targeted_terms != primary_terms:
                return self._run_news(targeted, claim_text=claim, exclude_url=source_url)
            shorter_query = " ".join(targeted.split()[:4])
            shorter_terms = set(tokenize_terms(shorter_query))
            if 2 <= len(shorter_terms) < len(primary_terms) and shorter_lead is None:
                shorter_lead = (shorter_query, claim)
        if shorter_lead:
            return self._run_news(
                shorter_lead[0], claim_text=shorter_lead[1], exclude_url=source_url
            )
        return None

    def _compute_overall_status(
        self,
        *,
        fact_check_res: FactCheckSourceResult,
        claimbuster_res: ClaimBusterSourceResult,
        news_res: NewsVerificationSourceResult,
        knowledge_res: KnowledgeSourceResult | None,
    ) -> tuple[str, str]:
        eligible: list[tuple[str, str]] = []
        if self._enable_google_fact_check and self._google_fact_check_api_key:
            eligible.append(("Google Fact Check", fact_check_res.status))
        if self._enable_claimbuster and self._claimbuster_api_key:
            eligible.append(("ClaimBuster", claimbuster_res.status))
        if (self._enable_newsapi and self._newsapi_api_key) or self._enable_open_news_rag:
            eligible.append(("News cross-check", news_res.status))
        if self._enable_wikipedia_rag and knowledge_res is not None:
            eligible.append(("Wikipedia RAG", knowledge_res.status))

        if not eligible:
            return (
                "unavailable",
                "External verification sources are unconfigured; numerical risk score unaffected.",
            )

        available_names = [name for name, st in eligible if st == "available"]
        error_names = [name for name, st in eligible if st == "error"]
        if not available_names:
            return (
                "unavailable",
                f"External verification sources returned no live data ({', '.join(error_names)}).",
            )
        if not error_names and len(available_names) == len(eligible):
            return (
                "completed",
                f"Live RAG verification completed across {', '.join(available_names)}.",
            )
        return (
            "partial",
            f"Live verification succeeded for {', '.join(available_names)} "
            f"({len(error_names)} source error(s)).",
        )

    def verify(
        self,
        *,
        text: str | None,
        title: str | None = None,
        entities: Sequence[NamedEntity] | None = None,
        source_url: str | None = None,
        skip_cache: bool = False,
        include_title_as_claim: bool = True,
        timeout_seconds: float | None = None,
    ) -> EvidenceVerificationResult:
        """Run concurrent multi-source RAG verification without throwing to callers."""
        started = time.perf_counter()
        effective_timeout = (
            max(1.0, min(self._timeout_seconds, float(timeout_seconds)))
            if timeout_seconds is not None
            else self._timeout_seconds
        )
        deadline = started + effective_timeout
        cleaned_text = (text or "").strip()
        if not cleaned_text:
            return EvidenceVerificationResult(
                status="unavailable",
                status_reason="No text available for external evidence verification.",
                processing_ms=0,
                fact_check=FactCheckSourceResult(
                    status="unavailable",
                    status_reason="No claim text extracted.",
                ),
                claimbuster=ClaimBusterSourceResult(
                    status="unavailable",
                    status_reason="No claim text extracted.",
                ),
                news_coverage=NewsVerificationSourceResult(
                    status="unavailable",
                    status_reason="No claim text extracted.",
                ),
                knowledge_base=(
                    KnowledgeSourceResult(
                        status="unavailable",
                        status_reason="No claim text extracted.",
                    )
                    if self._enable_wikipedia_rag
                    else None
                ),
            )

        cache_key = self._build_cache_key(
            text=cleaned_text,
            title=title,
            entities=entities,
            source_url=source_url,
            include_title_as_claim=include_title_as_claim,
        )
        cached = None if skip_cache else self._get_cached(cache_key)
        if cached is not None:
            elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
            return cached.model_copy(update={"cache_hit": True, "processing_ms": elapsed_ms})

        verify_text = cleaned_text
        verify_title = title
        if (
            (contains_urdu_script(cleaned_text) or contains_urdu_script(title))
            and self._urdu_translator is not None
            and self._urdu_translator.is_available()
        ):
            try:
                inputs = [cleaned_text[:1200]] + ([title[:500]] if title else [])
                translated = self._urdu_translator.translate_texts(inputs)
                if translated and translated[0].strip():
                    verify_text = translated[0].strip()
                if title and len(translated) > 1 and translated[1].strip():
                    verify_title = translated[1].strip()
            except ModelChecksumError:
                raise
            except Exception as exc:
                logger.warning(
                    "Urdu claim translation failed cleanly.",
                    extra={"error_type": type(exc).__name__},
                )

        claim_title = verify_title if include_title_as_claim else None
        minimum_claim_chars = 20 if include_title_as_claim else 10
        local_claims = extract_prioritized_claims(
            verify_text,
            title=claim_title,
            entities=entities,
            minimum_chars=minimum_claim_chars,
        )
        claim_queries = [claim_text for claim_text, _ in local_claims[:2]]
        news_query, wiki_queries = build_search_queries(
            verify_text, title=verify_title, entities=entities
        )
        lead_claim = claim_queries[0] if claim_queries else (verify_title or news_query)
        broad_news_query: str | None = None
        if self._client_factory is None and any(ch.isdigit() for ch in news_query):
            _skip_broad = {
                "percent",
                "pct",
                "cent",
                "cut",
                "set",
                "hit",
                "won",
                "lost",
                "kept",
                "held",
                "left",
                "rose",
                "fell",
                "made",
                "paid",
                "said",
                "says",
                "today",
                "yesterday",
                "tomorrow",
                "late",
                "early",
                "evening",
                "morning",
                "night",
                "new",
                "bps",
                "million",
                "billion",
                "thousand",
            }
            broad_toks: list[str] = []
            seen_broad: set[str] = set()
            for ent in entities or ():
                for part in re.findall(r"[A-Za-z]{3,}", ent.text):
                    pl = part.lower()
                    if pl not in seen_broad and pl not in {"the", "and", "for", "with", "from"}:
                        seen_broad.add(pl)
                        broad_toks.append(part)
                    if len(broad_toks) >= 4:
                        break
                if len(broad_toks) >= 4:
                    break
            for part in re.findall(r"[A-Za-z]{3,}", lead_claim):
                pl = part.lower()
                if (
                    pl in seen_broad
                    or pl in _skip_broad
                    or pl
                    in {
                        "the",
                        "and",
                        "for",
                        "its",
                        "his",
                        "her",
                        "their",
                        "with",
                        "from",
                        "into",
                        "over",
                        "after",
                        "before",
                        "that",
                        "this",
                        "have",
                        "has",
                        "had",
                        "was",
                        "were",
                        "are",
                    }
                    or (part[0].islower() and re.fullmatch(r"[a-z]{4,}(?:ed|ing)", pl))
                ):
                    continue
                seen_broad.add(pl)
                broad_toks.append(part)
                if len(broad_toks) >= 6:
                    break
            candidate_broad = " ".join(broad_toks).strip()
            if len(broad_toks) >= 3 and candidate_broad.lower() != news_query.lower():
                broad_news_query = candidate_broad[:160]

        lookup_budget = (
            min(4.5, max(3.0, effective_timeout * 0.30))
            if self._client_factory is None
            else max(1.0, effective_timeout - 0.5)
        )
        lookup_deadline = min(deadline - 2.0, time.perf_counter() + lookup_budget)
        if lookup_deadline <= time.perf_counter():
            lookup_deadline = deadline

        pool = ThreadPoolExecutor(max_workers=5)
        try:
            cb_future = pool.submit(self._run_claimbuster, verify_text)
            fc_future = pool.submit(self._run_fact_check, claim_queries)
            if broad_news_query is not None:
                news_future = pool.submit(
                    self._run_news,
                    news_query,
                    claim_text=lead_claim,
                    exclude_url=source_url,
                    broad_query=broad_news_query,
                )
            else:
                news_future = pool.submit(
                    self._run_news,
                    news_query,
                    claim_text=lead_claim,
                    exclude_url=source_url,
                )
            wiki_future = (
                pool.submit(self._run_wikipedia, wiki_queries)
                if self._enable_wikipedia_rag
                else None
            )
            publisher_future: Future[list[NewsCoverageArticle]] | None = None
            if self._publisher_scraper and claim_queries:
                if self._client_factory is None:
                    publisher_future = pool.submit(
                        self._publisher_scraper.discover,
                        claim_queries,
                        original=cleaned_text,
                        deadline=lookup_deadline,
                    )
                else:
                    publisher_future = pool.submit(
                        self._publisher_scraper.discover,
                        claim_queries,
                        original=cleaned_text,
                    )

            pending_futs: set[Future[object]] = {  # type: ignore[assignment]
                f for f in (cb_future, fc_future, news_future, wiki_future, publisher_future) if f
            }
            done: set[Future[object]] = set()
            while pending_futs:
                rem = lookup_deadline - time.perf_counter()
                if rem <= 0:
                    break
                step_done, pending_futs = wait(
                    pending_futs,
                    timeout=rem,
                    return_when=FIRST_COMPLETED if self._client_factory is None else ALL_COMPLETED,
                )
                done.update(step_done)
                if not step_done:
                    break
                if self._client_factory is None:
                    elapsed_lookup = time.perf_counter() - started
                    has_news = news_future in done and bool(news_future.result().articles)
                    has_pub = (
                        publisher_future is not None
                        and publisher_future in done
                        and bool(publisher_future.result())
                    )
                    wiki_ready = wiki_future is None or wiki_future in done
                    cb_ready = cb_future in done
                    fc_ready = fc_future in done
                    # Return early once fast live sources form a quorum instead of waiting.
                    if (
                        elapsed_lookup >= 1.8
                        and (has_news or has_pub)
                        and wiki_ready
                        and cb_ready
                        and fc_ready
                    ):
                        break
                    if (
                        elapsed_lookup >= 2.8
                        and news_future in done
                        and (publisher_future is None or publisher_future in done)
                    ):
                        break

            claimbuster_res = (
                cb_future.result()
                if cb_future in done
                else ClaimBusterSourceResult(
                    status="unavailable" if not self._claimbuster_api_key else "error",
                    status_reason=(
                        "ClaimBuster API key not configured; built-in claim extractor used instead."
                        if not self._claimbuster_api_key
                        else "ClaimBuster lookup timed out."
                    ),
                )
            )
            fact_check_res = (
                fc_future.result()
                if fc_future in done
                else FactCheckSourceResult(
                    status="unavailable" if not self._google_fact_check_api_key else "error",
                    status_reason=(
                        "Optional GOOGLE_FACT_CHECK_API_KEY is not configured."
                        if not self._google_fact_check_api_key
                        else "Google Fact Check lookup timed out."
                    ),
                )
            )
            news_res = (
                news_future.result()
                if news_future in done
                else NewsVerificationSourceResult(
                    status="error",
                    status_reason="Open news lookup exceeded the retrieval time budget.",
                    provider="google_news_rss",
                    query=news_query,
                )
            )
            knowledge_res = (
                wiki_future.result()
                if wiki_future is not None and wiki_future in done
                else (
                    KnowledgeSourceResult(
                        status="error",
                        status_reason="Wikipedia lookup exceeded the retrieval time budget.",
                    )
                    if wiki_future is not None
                    else None
                )
            )
            discovered = (
                publisher_future.result()
                if publisher_future is not None and publisher_future in done
                else []
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        lookup_finished = time.perf_counter()
        publisher_labels: dict[str, str] = {}
        publisher_passages: dict[str, tuple[str, ...]] = {}
        if self._publisher_scraper and claim_queries and (deadline - time.perf_counter()) >= 3.0:
            rich_descriptions = sum(
                1
                for art in (*discovered, *news_res.articles)
                if art.description and len(art.description.strip()) >= 120
            )
            if self._client_factory is None:
                if not (self._low_memory and rich_descriptions >= 4):
                    enrich_deadline = min(deadline - 3.0, time.perf_counter() + 2.5)
                    news_res, publisher_labels, publisher_passages = self._publisher_scraper.enrich(
                        news_res, discovered, claim_queries, source_url, deadline=enrich_deadline
                    )
            else:
                news_res, publisher_labels, publisher_passages = self._publisher_scraper.enrich(
                    news_res, discovered, claim_queries, source_url
                )

        external_scores = {c.sentence.lower(): c.score for c in claimbuster_res.top_claims}
        prioritized_claims = extract_prioritized_claims(
            verify_text,
            title=claim_title,
            entities=entities,
            external_scores=external_scores or None,
            minimum_chars=minimum_claim_chars,
        )

        raw_passages: list[RawCandidatePassage] = []
        for match in fact_check_res.matches:
            snippet_parts = [f'Claim checked: "{match.claim_text}"']
            if match.textual_rating:
                snippet_parts.append(f"Rating: {match.textual_rating}.")
            if match.title and match.title != match.claim_text:
                snippet_parts.append(match.title)
            raw_passages.append(
                RawCandidatePassage(
                    source_type="fact_check",
                    provider="Google Fact Check",
                    title=match.title or match.claim_text,
                    snippet=" ".join(snippet_parts)[:1000],
                    url=match.review_url,
                    publisher=match.publisher_name or match.publisher_site,
                    published_at=match.review_date,
                    rating=match.textual_rating,
                    explicit_stance=normalize_fact_check_rating(match.textual_rating),
                )
            )

        if knowledge_res is not None:
            for wiki_art in knowledge_res.articles:
                chunks = chunk_extract_passages(
                    wiki_art.extract,
                    max_chars=460,
                    max_chunks=3 if self._low_memory else 8,
                    overlap_sentences=1,
                )
                for chunk in chunks:
                    raw_passages.append(
                        RawCandidatePassage(
                            source_type="wikipedia",
                            provider="Wikipedia",
                            title=wiki_art.title,
                            snippet=chunk,
                            url=wiki_art.url,
                            publisher="Wikipedia",
                            published_at=None,
                        )
                    )

        def add_news_passages(
            articles: Sequence[NewsCoverageArticle], provider: str | None
        ) -> None:
            provider_label = _NEWS_PROVIDER_LABELS.get(provider or "", provider or "News")
            for article in articles:
                snippets = publisher_passages.get(article.url) or (
                    article.description or article.title,
                )
                for snippet in snippets:
                    raw_passages.append(
                        RawCandidatePassage(
                            source_type="news",
                            provider=publisher_labels.get(article.url, provider_label),
                            title=article.title,
                            snippet=snippet,
                            url=article.url,
                            publisher=article.source_name,
                            published_at=article.published_at,
                        )
                    )

        if news_res.articles:
            direct_snippets = self._enrich_direct_article_passages(
                news_res.articles,
                started=started,
                deadline=deadline,
                existing_bodies=len(publisher_passages),
            )
            for url_key, chunks in direct_snippets.items():
                publisher_passages.setdefault(url_key, chunks)

        add_news_passages(news_res.articles, news_res.provider)
        ranking_started = time.perf_counter()
        cluster_coherence: dict[int, float] = {}
        evidence_passages = rerank_evidence_passages(
            prioritized_claims,
            raw_passages,
            entities=entities,
            limit=6 if self._low_memory else 12,
            nli_classifier=self._nli_classifier,
            sentence_embedder=self._sentence_embedder,
            cross_encoder_reranker=self._cross_encoder_reranker,
            coherence_out=cluster_coherence,
            deadline=deadline,
        )
        ranking_finished = time.perf_counter()
        logger.info(
            "Evidence retrieval and initial ranking completed",
            extra={
                "lookup_ms": int(1000 * (lookup_finished - started)),
                "enrichment_ms": int(1000 * (ranking_started - lookup_finished)),
                "ranking_ms": int(1000 * (ranking_finished - ranking_started)),
                "candidate_count": len(raw_passages),
            },
        )
        # A follow-up can trigger a second full ranking pass. Reserve time for it.
        followup = self._try_adaptive_news(
            claims=prioritized_claims,
            passages=evidence_passages,
            result=news_res,
            initial_query=news_query,
            source_url=source_url,
            started=started,
            ranking_reserve=ranking_finished - ranking_started,
            deadline=deadline,
        )
        if followup and followup.articles:
            if self._publisher_scraper and claim_queries and (deadline - time.perf_counter()) > 8.0:
                if self._client_factory is None:
                    followup_enrich_deadline = min(deadline - 3.0, time.perf_counter() + 2.2)
                    followup, labels, snippets = self._publisher_scraper.enrich(
                        followup,
                        (),
                        claim_queries,
                        source_url,
                        deadline=followup_enrich_deadline,
                    )
                else:
                    followup, labels, snippets = self._publisher_scraper.enrich(
                        followup, (), claim_queries, source_url
                    )
                publisher_labels.update(labels)
                publisher_passages.update(snippets)
            seen = {news_story_key(article.url) for article in news_res.articles}
            extra_articles = []
            for article in followup.articles:
                key = news_story_key(article.url)
                if key not in seen:
                    extra_articles.append(article)
                    seen.add(key)
                if len(news_res.articles) + len(extra_articles) >= 10:
                    break
            if extra_articles:
                add_news_passages(extra_articles, followup.provider)
                articles = [*news_res.articles, *extra_articles]
                news_res = news_res.model_copy(
                    update={
                        "status": "available",
                        "provider": news_res.provider if news_res.articles else followup.provider,
                        "query": news_res.query if news_res.articles else followup.query,
                        "total_results": max(
                            news_res.total_results, followup.total_results, len(articles)
                        ),
                        "articles": articles,
                        "status_reason": (
                            f"Retrieved {len(articles)} news result(s), including "
                            f"{len(extra_articles)} from the targeted follow-up search."
                        ),
                    }
                )
                evidence_passages = rerank_evidence_passages(
                    prioritized_claims,
                    raw_passages,
                    entities=entities,
                    limit=6 if self._low_memory else 12,
                    nli_classifier=self._nli_classifier,
                    sentence_embedder=self._sentence_embedder,
                    cross_encoder_reranker=self._cross_encoder_reranker,
                    coherence_out=cluster_coherence,
                    deadline=deadline,
                )

        # Backfill passage-derived relevance/stance onto structured source items.
        passage_by_url = {}
        for passage in evidence_passages:
            if passage.url:
                passage_by_url.setdefault(passage.url, passage)
        if news_res.articles:
            updated_articles: list[NewsCoverageArticle] = []
            for article in news_res.articles:
                matched_p = passage_by_url.get(article.url)
                if matched_p is not None:
                    updated_articles.append(
                        article.model_copy(
                            update={
                                "relevance_score": matched_p.relevance_score,
                                "stance_hint": matched_p.stance,
                                "description": (
                                    matched_p.snippet
                                    if article.url in publisher_passages
                                    else article.description
                                ),
                            }
                        )
                    )
                else:
                    updated_articles.append(article)
            news_res = news_res.model_copy(update={"articles": updated_articles})

        if knowledge_res is not None and knowledge_res.articles:
            updated_wiki: list[KnowledgeArticle] = []
            for wiki_art in knowledge_res.articles:
                best_rel = max(
                    (p.relevance_score for p in evidence_passages if p.url == wiki_art.url),
                    default=wiki_art.relevance_score,
                )
                updated_wiki.append(wiki_art.model_copy(update={"relevance_score": best_rel}))
            knowledge_res = knowledge_res.model_copy(update={"articles": updated_wiki})

        event_clusters = build_event_clusters(
            prioritized_claims,
            evidence_passages,
            cluster_coherence=cluster_coherence or None,
        )
        claims, overall_verdict, _, grounded_summary = evaluate_claims_and_synthesize(
            prioritized_claims,
            evidence_passages,
            event_clusters=event_clusters,
            enable_decisive_verdicts=self._enable_decisive_verdicts,
            cross_encoder_reranker=self._cross_encoder_reranker,
        )
        overall_status, status_reason = self._compute_overall_status(
            fact_check_res=fact_check_res,
            claimbuster_res=claimbuster_res,
            news_res=news_res,
            knowledge_res=knowledge_res,
        )

        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        result = EvidenceVerificationResult(
            status=overall_status,  # type: ignore[arg-type]
            status_reason=status_reason,
            processing_ms=elapsed_ms,
            cache_hit=False,
            overall_verdict=overall_verdict,
            grounded_summary=grounded_summary,
            fact_check=fact_check_res,
            claimbuster=claimbuster_res,
            news_coverage=news_res,
            knowledge_base=knowledge_res,
            claims=claims,
            evidence_passages=evidence_passages,
            event_clusters=event_clusters,
        )
        self._put_cached(cache_key, result)
        return result


def build_verification_key_findings(verification: EvidenceVerificationResult) -> list[str]:
    """Generate concise fusion key-finding lines for retrieved external RAG evidence."""
    findings: list[str] = []
    if verification.grounded_summary and verification.evidence_passages:
        verdict_label = verification.overall_verdict.replace("_", " ").title()
        findings.append(
            f"Live RAG verification ({verdict_label}): {verification.grounded_summary}"[:300]
        )

    if verification.fact_check.status == "available" and verification.fact_check.matches:
        top = verification.fact_check.matches[0]
        rating = f" ({top.textual_rating})" if top.textual_rating else ""
        publisher = f" by {top.publisher_name}" if top.publisher_name else ""
        findings.append(
            f"Google Fact Check match(es): {len(verification.fact_check.matches)} review(s) "
            f"found, including rating{rating}{publisher}."
        )
    if (
        verification.claimbuster.status == "available"
        and verification.claimbuster.max_score is not None
    ):
        peak_pct = round(verification.claimbuster.max_score * 100.0)
        findings.append(f"ClaimBuster peak check-worthiness score: {peak_pct}%.")
    if verification.news_coverage.status == "available" and verification.news_coverage.articles:
        count = len(verification.news_coverage.articles)
        provider_name = verification.news_coverage.provider or "news search"
        corroborating = sum(
            1 for item in verification.news_coverage.articles if item.stance_hint == "corroborating"
        )
        contradicting = sum(
            1 for item in verification.news_coverage.articles if item.stance_hint == "contradicting"
        )
        findings.append(
            f"News cross-check ({provider_name}) retrieved {count} article(s) "
            f"({corroborating} corroborating, {contradicting} contradicting/fact-check)."
        )
    if (
        verification.knowledge_base is not None
        and verification.knowledge_base.status == "available"
        and verification.knowledge_base.articles
    ):
        titles = ", ".join(art.title for art in verification.knowledge_base.articles[:2])
        findings.append(
            f"Wikipedia reference retrieval matched {len(verification.knowledge_base.articles)} "
            f"page(s): {titles}."
        )
    return findings[:5]


_VERDICT_LABELS: dict[str, str] = {
    "supported": "Corroborated / Supported",
    "partially_supported": "Partially Supported",
    "contested": "Contested Evidence",
    "refuted": "Refuted / Contradicted",
    "unverified": "Insufficient Evidence",
}


def _markdown_text(text: str) -> str:
    escaped = html.escape(" ".join(text.split()), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#+.!|~])", r"\\\1", escaped)


def build_proof_markdown(claim: str, verification: EvidenceVerificationResult) -> str:
    """Format the claim and retrieved evidence as a cited Markdown report."""
    verdict_label = _VERDICT_LABELS.get(verification.overall_verdict, "Insufficient Evidence")
    lines: list[str] = [
        "# Claim Investigation Report",
        "",
        f"**Submitted Claim:** {_markdown_text(claim)}",
        f"**Verdict:** {verdict_label}",
        "",
        "Review the cited passages and check whether the documents share an original source.",
        "",
    ]

    if verification.grounded_summary:
        lines.extend(
            [
                "## Evidence Summary",
                _markdown_text(verification.grounded_summary),
                "",
            ]
        )

    if verification.claims:
        lines.append("## Claim-by-Claim Evaluation")
        for idx, item in enumerate(verification.claims, start=1):
            refs = ", ".join(f"[{_markdown_text(eid)}]" for eid in item.evidence_ids) or "None"
            lines.append(
                f'{idx}. **{item.status.title()}** — "{_markdown_text(item.claim_text)}" '
                f"(Supporting: {item.supporting_count}, Contradicting: {item.contradicting_count}, "
                f"Related: {item.related_count}; Citations: {refs})"
            )
            lines.append(f"   - {_markdown_text(item.rationale)}")
        lines.append("")

    if verification.event_clusters:
        lines.append("## Detected Event Clusters")
        for cluster in verification.event_clusters:
            refs = ", ".join(f"[{_markdown_text(eid)}]" for eid in cluster.passage_ids)
            pubs = ", ".join(_markdown_text(pub) for pub in cluster.publishers)
            date_part = (
                f" | Date: {_markdown_text(cluster.event_date)}" if cluster.event_date else ""
            )
            coh_part = (
                f" | Coherence: {round(cluster.coherence_score * 100)}%"
                if cluster.coherence_score is not None
                else ""
            )
            pub_part = f" | Sources: {pubs}" if pubs else ""
            lines.append(
                f"- **Event #{cluster.cluster_id}: {_markdown_text(cluster.label)}** "
                f"(Stance: {cluster.stance}{date_part}{coh_part}{pub_part}; "
                f"Passages: {refs})"
            )
            if cluster.summary:
                lines.append(f"  > {_markdown_text(cluster.summary)}")
        lines.append("")

    lines.append("## Evidence Citations")
    if verification.evidence_passages:
        for p in verification.evidence_passages:
            source_name = _markdown_text(p.publisher or p.provider)
            rel_pct = round(p.relevance_score * 100)
            rating_part = f" | Rating: {_markdown_text(p.rating)}" if p.rating else ""
            date_part = f" | Published: {_markdown_text(p.published_at)}" if p.published_at else ""
            event_part = f" | Event #{p.event_cluster}" if p.event_cluster else ""
            lines.append(
                f"- **[{_markdown_text(p.id)}] {_markdown_text(p.title)}** "
                f"({source_name} · Stance: {p.stance} · "
                f"Relevance: {rel_pct}%{rating_part}{date_part}{event_part})"
            )
            lines.append(f"  > {_markdown_text(p.snippet)}")
            if source_url := _safe_http_url(p.url):
                lines.append(f"  Source: <{source_url}>")
    else:
        lines.append("- No matching external evidence passages were retrieved from live sources.")
    return "\n".join(lines)
