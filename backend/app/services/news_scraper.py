"""Discover publisher stories and extract relevant, citable article passages."""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from threading import Lock
from urllib.parse import parse_qsl, quote_plus, urlencode, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
import numpy as np

from ai.base.fetch import ModelChecksumError
from ai.nlp.inference.urdu_translator import UrduTranslatorProtocol, contains_urdu_script
from app.core.exceptions import AppError
from app.services.outbound_http import PublicHTTPTransport, clean_external_text, parse_external_xml
from app.services.rag_retrieval import (
    chunk_extract_passages,
    compute_bm25_scores,
    extract_surface_query_tokens,
    tokenize_terms,
)
from app.services.url_fetcher import UrlFetcherService
from shared.contracts.verification import NewsCoverageArticle, NewsVerificationSourceResult

logger = logging.getLogger(__name__)


# Publisher coverage adapted from Jamil255/new_scraper_pipeline (faa99f0)
# and expanded across major Pakistani news channels for multi-source clustering.
@dataclass(frozen=True, slots=True)
class PakistaniChannelSpec:
    """Public metadata and feed/sitemap endpoints for a Pakistani news outlet."""

    domain: str
    name: str
    listing_urls: tuple[str, ...] = ()
    language: str = "en"


_DAWN_SECTION_URL = "https://www.dawn.com/pakistan"
_DAWN_STORY_PATH = re.compile(r"^(/news/[0-9]+)(?:/[^/]*)?/?$")

PAKISTANI_NEWS_CHANNELS: tuple[PakistaniChannelSpec, ...] = (
    PakistaniChannelSpec(
        domain="dawn.com",
        name="Dawn",
        listing_urls=(
            "https://www.dawn.com/feeds/pakistan",
            "https://www.dawn.com/feeds/home",
            "https://www.dawn.com/feeds/latest-news",
            _DAWN_SECTION_URL,
            "https://www.dawn.com/feeds/sitemap",
        ),
    ),
    PakistaniChannelSpec(
        domain="geo.tv",
        name="Geo News",
        listing_urls=(
            "https://www.geo.tv/rss/1/1",
            "https://www.geo.tv/rss/1/2",
        ),
    ),
    PakistaniChannelSpec(
        domain="arynews.tv",
        name="ARY News",
        listing_urls=("https://arynews.tv/feed",),
    ),
    PakistaniChannelSpec(
        domain="tribune.com.pk",
        name="The Express Tribune",
        listing_urls=(
            "https://tribune.com.pk/feed/pakistan",
            "https://tribune.com.pk/feed/home",
        ),
    ),
    PakistaniChannelSpec(
        domain="thenews.com.pk",
        name="The News International",
        listing_urls=(
            "https://www.thenews.com.pk/rss/1/1",
            "https://www.thenews.com.pk/rss/1/2",
        ),
    ),
    PakistaniChannelSpec(
        domain="english.aaj.tv",
        name="Aaj News",
        listing_urls=(
            "https://english.aaj.tv/feeds/pakistan",
            "https://english.aaj.tv/feeds/latest-news",
        ),
    ),
    PakistaniChannelSpec(
        domain="brecorder.com",
        name="Business Recorder",
        listing_urls=(
            "https://www.brecorder.com/feeds/pakistan",
            "https://www.brecorder.com/feeds/latest-news",
        ),
    ),
    PakistaniChannelSpec(
        domain="92newshd.tv",
        name="92 News HD",
        listing_urls=("https://92newshd.tv/feed/",),
    ),
    PakistaniChannelSpec(
        domain="24newshd.tv",
        name="24 News HD",
        listing_urls=("https://www.24newshd.tv/sitemap_news.xml",),
    ),
    PakistaniChannelSpec(
        domain="dunyanews.tv",
        name="Dunya News",
        listing_urls=("https://dunyanews.tv/sitemap.xml",),
    ),
    PakistaniChannelSpec(
        domain="bolnews.com",
        name="BOL News",
        listing_urls=("https://www.bolnews.com/news-sitemap.xml",),
    ),
    PakistaniChannelSpec(
        domain="nation.com.pk",
        name="The Nation",
        listing_urls=("https://www.nation.com.pk/sitemap_news.xml",),
    ),
    PakistaniChannelSpec(
        domain="pakistantoday.com.pk",
        name="Pakistan Today",
        listing_urls=("https://www.pakistantoday.com.pk/sitemaps/sitemap-articles-1.xml",),
    ),
    PakistaniChannelSpec(
        domain="app.com.pk",
        name="Associated Press of Pakistan",
        listing_urls=("https://www.app.com.pk/feed/",),
    ),
    PakistaniChannelSpec(
        domain="dailytimes.com.pk",
        name="Daily Times",
        listing_urls=("https://dailytimes.com.pk/feed/",),
    ),
    PakistaniChannelSpec(
        domain="propakistani.pk",
        name="ProPakistani",
        listing_urls=("https://propakistani.pk/feed/",),
    ),
    PakistaniChannelSpec(
        domain="suchtv.pk",
        name="Such TV",
        listing_urls=("https://www.suchtv.pk/pakistan.feed?type=rss",),
    ),
    PakistaniChannelSpec(
        domain="minutemirror.com.pk",
        name="Minute Mirror",
        listing_urls=("https://minutemirror.com.pk/feed/",),
    ),
    PakistaniChannelSpec(
        domain="urdupoint.com",
        name="UrduPoint",
        listing_urls=("https://www.urdupoint.com/en/sitemap/sitemap-news.xml",),
    ),
    PakistaniChannelSpec(
        domain="dawnnews.tv",
        name="Dawn News Urdu",
        listing_urls=(
            "https://www.dawnnews.tv/feeds/pakistan",
            "https://www.dawnnews.tv/feeds/latest-news",
        ),
        language="ur",
    ),
    PakistaniChannelSpec(
        domain="aaj.tv",
        name="Aaj News Urdu",
        listing_urls=(
            "https://www.aaj.tv/feeds/pakistan",
            "https://www.aaj.tv/feeds/latest-news",
        ),
        language="ur",
    ),
    PakistaniChannelSpec(
        domain="humnews.pk",
        name="Hum News",
        listing_urls=(
            "https://www.humnews.pk/feeds/pakistan",
            "https://www.humnews.pk/feeds/home",
        ),
        language="ur",
    ),
    PakistaniChannelSpec(
        domain="express.pk",
        name="Express News",
        listing_urls=("https://www.express.pk/feed/",),
        language="ur",
    ),
    PakistaniChannelSpec(
        domain="jang.com.pk",
        name="Daily Jang",
        listing_urls=("https://jang.com.pk/rss/1/1",),
        language="ur",
    ),
    PakistaniChannelSpec(domain="samaa.tv", name="Samaa TV"),
    PakistaniChannelSpec(domain="gnnhd.tv", name="GNN"),
    PakistaniChannelSpec(domain="express.com.pk", name="Express News"),
    PakistaniChannelSpec(domain="ptv.com.pk", name="PTV World"),
    PakistaniChannelSpec(domain="radio.gov.pk", name="Radio Pakistan"),
)

_PAKISTANI_SITE_LEAD_BATCHES: tuple[tuple[str, ...], ...] = (
    (
        "geo.tv",
        "arynews.tv",
        "tribune.com.pk",
        "thenews.com.pk",
        "samaa.tv",
        "dunyanews.tv",
        "english.aaj.tv",
        "brecorder.com",
    ),
    (
        "24newshd.tv",
        "92newshd.tv",
        "bolnews.com",
        "nation.com.pk",
        "pakistantoday.com.pk",
        "app.com.pk",
        "dailytimes.com.pk",
        "humnews.pk",
        "propakistani.pk",
    ),
)

_PUBLISHERS = {
    "abcnews.go.com": "ABC News",
    "aljazeera.com": "Al Jazeera",
    "apnews.com": "Associated Press",
    "arabnews.com": "Arab News",
    "bbc.co.uk": "BBC News",
    "bbc.com": "BBC News",
    "breitbart.com": "Breitbart",
    "cbsnews.com": "CBS News",
    "cnn.com": "CNN",
    "dw.com": "DW",
    "euronews.com": "Euronews",
    "factcheck.org": "FactCheck.org",
    "foxnews.com": "Fox News",
    "france24.com": "France 24",
    "fullfact.org": "Full Fact",
    "middleeasteye.net": "Middle East Eye",
    "nasa.gov": "NASA",
    "nbcnews.com": "NBC News",
    "npr.org": "NPR",
    "pbs.org": "PBS",
    "politifact.com": "PolitiFact",
    "reuters.com": "Reuters",
    "snopes.com": "Snopes",
    "theguardian.com": "The Guardian",
    "time.com": "TIME",
    "who.int": "WHO",
    **{channel.domain: channel.name for channel in PAKISTANI_NEWS_CHANNELS},
}
_UNREADABLE_HOSTS = frozenset(
    {
        "news.google.com",
        "google.com",
        "youtube.com",
        "youtu.be",
        "twitter.com",
        "x.com",
        "facebook.com",
        "instagram.com",
        "tiktok.com",
        "reddit.com",
        "t.co",
    }
)
_PUBLISHER_LISTINGS: dict[str, tuple[str, ...]] = {
    "theguardian.com": ("https://www.theguardian.com/world/rss",),
    "aljazeera.com": ("https://www.aljazeera.com/xml/rss/all.xml",),
    "bbc.co.uk": ("https://feeds.bbci.co.uk/news/world/rss.xml",),
    "npr.org": ("https://feeds.npr.org/1001/rss.xml",),
    "dw.com": ("https://rss.dw.com/xml/rss-en-world",),
    "foxnews.com": ("https://moxie.foxnews.com/google-publisher/world.xml",),
    "time.com": ("https://time.com/feed/",),
    **{
        channel.domain: channel.listing_urls
        for channel in PAKISTANI_NEWS_CHANNELS
        if channel.listing_urls
    },
}
_FEED_DOMAIN_ALIASES: dict[str, set[str]] = {
    "bbc.co.uk": {"bbc.co.uk", "bbc.com"},
    "bbc.com": {"bbc.co.uk", "bbc.com"},
}
_MAX_DISCOVERED_ARTICLES = 10
_MAX_DIRECT_SCRAPE = 8
_MAX_ENRICHED_ARTICLES = 10
_FEED_MAX_BYTES = 1536 * 1024
_CONTENT_ENCODED_TAG = "{http://purl.org/rss/1.0/modules/content/}encoded"
_RSS_BOILERPLATE_CLASSES = frozenset(
    {
        "raw-html-embed-wrapper",
        "related-articles",
        "related-content",
        "newsletter-signup",
        "ad-container",
        "article-share",
    }
)
_RSS_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "iframe"})
_RSS_BLOCK_TAGS = frozenset({"p", "div", "li", "blockquote", "h1", "h2", "h3", "h4"})
_RSS_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_RSS_BOILERPLATE_LINE = re.compile(
    r"^(?:published in dawn,|read (?:more|also)\s*:|sign up for (?:our|the)\b|"
    r"subscribe to (?:our|the)\b|follow us on\b|advertisement$)",
    re.IGNORECASE,
)
_GOOGLE_SITE_RSS_ENDPOINT = "https://news.google.com/rss/search"
_TRACKING_PARAMS = {"fbclid", "gclid", "cmp", "ito"}
_USER_AGENT = "sentilliQ-URLAnalyzer/1.0"
_XML_DECLARATION = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _is_readable_article_url(url: str) -> str | None:
    """Return normalized host when a URL points to a direct public HTTPS webpage."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().removeprefix("www.")
        if (
            parts.scheme == "https"
            and parts.port in (None, 443)
            and parts.username is None
            and not parts.fragment
            and "." in host
            and host not in _UNREADABLE_HOSTS
        ):
            return host
    except ValueError:
        pass
    return None


def _publisher_domain(url: str) -> str | None:
    host = _is_readable_article_url(url)
    return host if host in _PUBLISHERS else None


def news_url_key(url: str) -> str:
    """Identify the same story across common tracking and permalink variants."""
    try:
        parts = urlsplit(url)
        query = sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith("utm_")
        )
        return parts._replace(
            scheme="",
            netloc=parts.netloc.lower().removeprefix("www."),
            path=parts.path.rstrip("/"),
            fragment="",
            query=urlencode(query),
        ).geturl()
    except ValueError:
        return url


def news_story_key(url: str) -> str:
    """Match Dawn short links and headline slugs to the same verification source."""
    key = news_url_key(url)
    try:
        parts = urlsplit(key)
    except ValueError:
        return key
    if parts.netloc in {"dawn.com", "dawn.com:443"} and (
        story := _DAWN_STORY_PATH.fullmatch(parts.path)
    ):
        return f"//dawn.com{story[1]}"
    return key


def _headline_key(article: NewsCoverageArticle) -> str | None:
    title = article.title.casefold()
    if article.source_name:
        title = title.removesuffix(f" - {article.source_name.casefold()}")
    words = re.findall(r"[^\W_]+", title)
    return " ".join(words) if len(words) >= 5 else None


def _rss_date(value: str) -> str | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
        return parsed.replace(tzinfo=parsed.tzinfo or UTC).astimezone(UTC).isoformat()
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def _parse_iso_or_rss_date(value: str) -> str | None:
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        parsed = datetime.fromisoformat(cleaned)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        else:
            parsed = parsed.astimezone(UTC)
        return parsed.isoformat()
    except ValueError:
        return _rss_date(cleaned)


@dataclass
class _DawnStoryCard:
    url: str = ""
    title: list[str] = field(default_factory=list)
    excerpt: list[str] = field(default_factory=list)
    published_at: str | None = None


class _DawnSectionParser(HTMLParser):
    """Read Dawn story cards in the main section, excluding navigation and paid cards."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._scopes: list[tuple[str, str]] = []
        self._card: _DawnStoryCard | None = None
        self.articles: list[NewsCoverageArticle] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _RSS_VOID_TAGS:
            return
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        scope = ""
        # The section's Branded Content panel uses the bg-beige-300 class.
        if tag in _RSS_SKIP_TAGS or tag in {"aside", "nav", "footer"} or "bg-beige-300" in classes:
            scope = "skip"
        elif tag == "main":
            scope = "main"
        elif not any(s == "skip" for _, s in self._scopes):
            if self._card is None:
                if (
                    tag == "article"
                    and "story" in classes
                    and ("main", "main") in self._scopes
                    and len(self.articles) < 80
                ):
                    self._card = _DawnStoryCard()
                    scope = "card"
            elif tag == "a" and "story__link" in classes and not self._card.url:
                href = attributes.get("href") or ""
                try:
                    parts = urlsplit(urljoin(_DAWN_SECTION_URL, href))
                    url = (
                        parts._replace(query="", fragment="").geturl()
                        if _DAWN_STORY_PATH.fullmatch(parts.path)
                        else ""
                    )
                except ValueError:
                    url = ""
                if len(url) <= 2048 and _publisher_domain(url) == "dawn.com":
                    self._card.url = url
                    scope = "title"
            elif "story__excerpt" in classes:
                scope = "excerpt"
            elif tag == "time" and not self._card.published_at:
                self._card.published_at = _parse_iso_or_rss_date(attributes.get("datetime") or "")
        self._scopes.append((tag, scope))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._scopes) - 1, -1, -1):
            if self._scopes[index][0] != tag:
                continue
            closed = self._scopes[index:]
            del self._scopes[index:]
            if any(scope == "card" for _, scope in closed) and self._card is not None:
                card, self._card = self._card, None
                title = " ".join("".join(card.title).replace("\u00ad", "").split())
                if title and card.url:
                    excerpt = " ".join("".join(card.excerpt).replace("\u00ad", "").split())
                    self.articles.append(
                        NewsCoverageArticle(
                            title=title[:500],
                            source_name="Dawn",
                            url=card.url,
                            description=excerpt[:1000] or None,
                            published_at=card.published_at,
                        )
                    )
            break

    def handle_data(self, data: str) -> None:
        if self._card is None:
            return
        for _, scope in reversed(self._scopes):
            if scope in {"skip", "card"}:
                return
            if scope == "title":
                self._card.title.append(data)
                return
            if scope == "excerpt":
                self._card.excerpt.append(data)
                return


class _RssHtmlTextExtractor(HTMLParser):
    """Extract clean article paragraphs from RSS HTML while skipping embedded widget scripts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._scopes: list[tuple[str, bool]] = []
        self._current_block: list[str] = []
        self._paragraphs: list[str] = []

    def _flush_block(self) -> None:
        if not self._current_block:
            return
        text = " ".join(unescape("".join(self._current_block)).replace("\u00ad", "").split())
        self._current_block = []
        if not text or _RSS_BOILERPLATE_LINE.match(text):
            return
        if not self._paragraphs or self._paragraphs[-1] != text:
            self._paragraphs.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower == "br":
            if self._skip_depth == 0:
                self._flush_block()
            return
        if lower in _RSS_VOID_TAGS:
            return
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
        classes = set(attr_map.get("class", "").lower().split())
        skipped = lower in _RSS_SKIP_TAGS or bool(classes & _RSS_BOILERPLATE_CLASSES)
        self._scopes.append((lower, skipped))
        if skipped:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and lower in _RSS_BLOCK_TAGS:
            self._flush_block()

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _RSS_VOID_TAGS:
            return
        if self._skip_depth == 0 and lower in _RSS_BLOCK_TAGS:
            self._flush_block()
        for index in range(len(self._scopes) - 1, -1, -1):
            if self._scopes[index][0] == lower:
                closed = self._scopes[index:]
                self._skip_depth -= sum(skipped for _, skipped in closed)
                del self._scopes[index:]
                break

    def handle_data(self, data: str) -> None:
        if data and self._skip_depth == 0:
            self._current_block.append(data)

    def close(self) -> None:
        self._flush_block()
        super().close()

    def text(self) -> str:
        return "\n\n".join(self._paragraphs)


def _extract_rss_html_text(raw_html: str) -> str:
    if not raw_html or not raw_html.strip():
        return ""
    extractor = _RssHtmlTextExtractor()
    extractor.feed(raw_html)
    extractor.close()
    return extractor.text()


def sitemap_slug_title(url: str) -> str | None:
    """Derive a readable headline from a news sitemap URL slug when <news:title> is absent."""
    try:
        path = urlsplit(url).path.strip("/")
    except ValueError:
        return None
    if not path:
        return None
    segment = path.rsplit("/", 1)[-1]
    lower_seg = segment.lower()
    if lower_seg in {"live", "pakistan", "world", "latest", "latest-news", "epaper"}:
        return None
    if lower_seg.startswith("epaper"):
        return None
    cleaned = re.sub(r"\.(?:html?|php|aspx?)$", "", segment, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\d{4,}-", "", cleaned)
    cleaned = re.sub(r"-\d{4,}$", "", cleaned)
    if "-" not in cleaned and "_" not in cleaned:
        return None
    words = [part for part in re.split(r"[-_]+", cleaned) if part]
    alpha_words = [word for word in words if any(ch.isalpha() for ch in word)]
    if len(words) < 4 or len(alpha_words) < 3:
        return None
    title = " ".join(words)
    return title[:1].upper() + title[1:]


def _parse_feed_entries(
    payload: bytes, domain: str
) -> list[tuple[NewsCoverageArticle, str | None]]:
    if b"\x00" in payload or _XML_DECLARATION.search(payload):
        return []
    allowed_domains = _FEED_DOMAIN_ALIASES.get(domain, {domain})
    root = parse_external_xml(payload)
    entries: list[tuple[NewsCoverageArticle, str | None]] = []

    if root.tag.rsplit("}", 1)[-1] == "urlset":
        for url_el in root:
            if url_el.tag.rsplit("}", 1)[-1] != "url":
                continue
            loc = ""
            lastmod = ""
            news_title = ""
            pub_date = ""
            news_lang = ""
            for child in url_el:
                local = child.tag.rsplit("}", 1)[-1]
                if local == "loc":
                    loc = (child.text or "").strip().partition("#")[0]
                elif local == "lastmod":
                    lastmod = (child.text or "").strip()
                elif local == "news":
                    for news_child in child:
                        news_local = news_child.tag.rsplit("}", 1)[-1]
                        if news_local == "title":
                            news_title = " ".join((news_child.text or "").split())
                        elif news_local == "publication_date":
                            pub_date = (news_child.text or "").strip()
                        elif news_local == "language":
                            news_lang = (news_child.text or "").strip().lower()
            if news_lang and not news_lang.startswith("en"):
                continue
            if len(loc) > 2048 or _publisher_domain(loc) not in allowed_domains:
                continue
            if not news_title:
                news_title = sitemap_slug_title(loc) or ""
            if not news_title:
                continue
            entries.append(
                (
                    NewsCoverageArticle(
                        title=news_title[:500],
                        source_name=_PUBLISHERS[domain],
                        url=loc,
                        description=None,
                        published_at=_parse_iso_or_rss_date(pub_date or lastmod),
                    ),
                    None,
                )
            )
            if len(entries) >= 100:
                break
        return entries

    for item in root.findall("./channel/item")[:40]:
        url = (item.findtext("link") or "").strip().partition("#")[0]
        title = " ".join((item.findtext("title") or "").split())
        if not title or len(url) > 2048 or _publisher_domain(url) not in allowed_domains:
            continue
        desc_text = _extract_rss_html_text(item.findtext("description") or "")
        enc_text = _extract_rss_html_text(item.findtext(_CONTENT_ENCODED_TAG) or "")
        cleaned_body = enc_text if len(enc_text) > len(desc_text) else desc_text
        raw_author = " ".join((item.findtext("author") or "").split())
        author = (
            raw_author[:255]
            if raw_author and not raw_author.lower().startswith("none@none.com")
            else None
        )
        description = " ".join(cleaned_body.split())[:1000] or None
        full_body = cleaned_body[:20000] if len(cleaned_body) >= 100 else None
        entries.append(
            (
                NewsCoverageArticle(
                    title=title[:500],
                    source_name=_PUBLISHERS[domain],
                    author=author,
                    url=url,
                    description=description,
                    published_at=_parse_iso_or_rss_date(item.findtext("pubDate") or ""),
                ),
                full_body,
            )
        )
    return entries


def _rss_articles(payload: bytes, domain: str) -> list[NewsCoverageArticle]:
    return [article for article, _ in _parse_feed_entries(payload, domain)]


def _google_site_rss_articles(
    payload: bytes,
    domain: str,
    *,
    allowed_domains: set[str] | None = None,
) -> list[NewsCoverageArticle]:
    """Parse site-scoped Google News RSS leads when direct publisher XML feeds fail."""
    if b"\x00" in payload or _XML_DECLARATION.search(payload):
        return []
    domain_pool = (
        set(allowed_domains)
        if allowed_domains is not None
        else set(_FEED_DOMAIN_ALIASES.get(domain, {domain}))
    )
    name_to_domain = {_PUBLISHERS[dom].casefold(): dom for dom in domain_pool if dom in _PUBLISHERS}
    default_publisher = _PUBLISHERS.get(domain, domain)
    root = parse_external_xml(payload)
    articles: list[NewsCoverageArticle] = []
    for item in root.findall("./channel/item")[:50]:
        url = (item.findtext("link") or "").strip().partition("#")[0]
        title = " ".join((item.findtext("title") or "").split())
        if not title or not url or len(url) > 2048:
            continue
        source_el = item.find("source")
        src_text = (source_el.text or "").strip() if source_el is not None else ""
        src_url = (source_el.attrib.get("url") or "").strip() if source_el is not None else ""
        src_host = (_is_readable_article_url(src_url) or "") if src_url else ""
        url_dom = _publisher_domain(url)

        matched_domain: str | None = None
        if url_dom in domain_pool:
            matched_domain = url_dom
        elif src_host in domain_pool:
            matched_domain = src_host
        else:
            src_low = src_text.casefold()
            for known_name, known_dom in name_to_domain.items():
                if known_name in src_low:
                    matched_domain = known_dom
                    break
        if matched_domain is None:
            continue

        publisher_name = _PUBLISHERS.get(matched_domain, default_publisher)
        for suffix in (f" - {src_text}", f" - {publisher_name}"):
            if suffix != " - " and title.endswith(suffix):
                title = title[: -len(suffix)].strip()
                break
        if not title:
            continue
        cleaned_desc = " ".join(_extract_rss_html_text(item.findtext("description") or "").split())
        articles.append(
            NewsCoverageArticle(
                title=title[:500],
                source_name=publisher_name,
                url=url,
                description=cleaned_desc[:1000] or None,
                published_at=_parse_iso_or_rss_date(item.findtext("pubDate") or ""),
            )
        )
    return articles


class PublisherNewsScraper:
    """Fetch a small number of public stories for each claim verification request."""

    def __init__(
        self,
        *,
        timeout_seconds: float,
        client_factory: Callable[[], httpx.Client] | None = None,
        article_fetcher: UrlFetcherService | None = None,
        sentence_embedder: object | None = None,
        urdu_translator: UrduTranslatorProtocol | None = None,
        low_memory_inference: bool = False,
    ) -> None:
        self._timeout = min(timeout_seconds, 2.8)
        self._client_factory = client_factory
        self._articles = article_fetcher or UrlFetcherService(
            timeout_seconds=min(self._timeout, 2.0),
            max_images_to_inspect=0,
        )
        self._sentence_embedder = sentence_embedder
        self._urdu_translator = urdu_translator
        self._low_memory = low_memory_inference
        self._lock = Lock()
        self._feed_cache: dict[str, tuple[float, list[NewsCoverageArticle]]] = {}
        self._feed_bodies: dict[str, tuple[float, str]] = {}
        self._site_lead_cache: dict[tuple[str, str], tuple[float, list[NewsCoverageArticle]]] = {}
        self._robots_cache: dict[str, tuple[float, RobotFileParser | None]] = {}
        self._refreshing_domains: set[str] = set()

    def _store_feed_body(self, url: str, body: str) -> None:
        key = news_story_key(url)
        now = time.monotonic()
        with self._lock:
            self._feed_bodies[key] = (now + 300.0, body)
            if len(self._feed_bodies) > 500:
                expired = [k for k, (exp, _) in self._feed_bodies.items() if exp <= now]
                for k in expired:
                    self._feed_bodies.pop(k, None)
                while len(self._feed_bodies) > 500:
                    oldest_key = next(iter(self._feed_bodies))
                    self._feed_bodies.pop(oldest_key, None)

    def _get_feed_body(self, url: str) -> str | None:
        key = news_story_key(url)
        now = time.monotonic()
        with self._lock:
            cached = self._feed_bodies.get(key)
            if not cached:
                return None
            if cached[0] <= now:
                self._feed_bodies.pop(key, None)
                return None
            return cached[1]

    def _get_bytes(self, url: str, max_bytes: int) -> tuple[int, bytes]:
        with (
            self._client_factory()
            if self._client_factory
            else httpx.Client(
                timeout=httpx.Timeout(self._timeout, connect=min(2.5, self._timeout)),
                trust_env=False,
                transport=PublicHTTPTransport(
                    timeout_seconds=self._timeout, max_body_bytes=max_bytes
                ),
            )
        ) as client:
            with client.stream(
                "GET", url, headers={"User-Agent": _USER_AGENT}, follow_redirects=False
            ) as response:
                if response.status_code != 200:
                    return response.status_code, b""
                payload = bytearray()
                for chunk in response.iter_bytes(chunk_size=8192):
                    if len(payload) + len(chunk) > max_bytes:
                        return 413, b""
                    payload.extend(chunk)
                return 200, bytes(payload)

    def _fetch_listing(
        self, feed_url: str, domain: str
    ) -> list[tuple[NewsCoverageArticle, str | None]]:
        try:
            if feed_url == _DAWN_SECTION_URL:
                robots = self._robots(feed_url)
                if robots is None or not robots.can_fetch(_USER_AGENT, feed_url):
                    return []
            status, payload = self._get_bytes(feed_url, max_bytes=_FEED_MAX_BYTES)
            if status != 200:
                return []
            if feed_url == _DAWN_SECTION_URL:
                parser = _DawnSectionParser()
                parser.feed(clean_external_text(payload.decode("utf-8-sig", errors="replace")))
                parser.close()
                return [(article, None) for article in parser.articles]
            return _parse_feed_entries(payload, domain)
        except (httpx.HTTPError, ET.ParseError, ValueError):
            return []

    def _translator_available(self) -> bool:
        translator = self._urdu_translator
        if translator is None:
            return False
        is_avail = getattr(translator, "is_available", None)
        return not callable(is_avail) or bool(is_avail())

    def _translate_texts(self, texts: Sequence[str]) -> list[str]:
        if not texts or not self._translator_available():
            return list(texts)
        assert self._urdu_translator is not None
        try:
            translated = self._urdu_translator.translate_texts(texts)
            if len(translated) == len(texts):
                return list(translated)
        except ModelChecksumError:
            raise
        except Exception as exc:
            logger.warning(
                "Urdu-to-English feed translation failed cleanly.",
                extra={"error_type": type(exc).__name__},
            )
        return list(texts)

    def _translate_urdu_articles(
        self, articles: list[NewsCoverageArticle]
    ) -> list[NewsCoverageArticle]:
        if not articles or not self._translator_available():
            return articles
        to_translate: list[str] = []
        title_slots: dict[int, int] = {}
        desc_slots: dict[int, int] = {}
        for idx, art in enumerate(articles):
            if contains_urdu_script(art.title):
                title_slots[idx] = len(to_translate)
                to_translate.append(art.title)
            if art.description and contains_urdu_script(art.description):
                desc_slots[idx] = len(to_translate)
                to_translate.append(art.description[:420])
        if not to_translate:
            return articles
        translated = self._translate_texts(to_translate)
        out: list[NewsCoverageArticle] = []
        for idx, art in enumerate(articles):
            updates: dict[str, object] = {}
            if idx in title_slots:
                updates["title"] = translated[title_slots[idx]][:500]
            if idx in desc_slots:
                updates["description"] = translated[desc_slots[idx]][:1000]
            out.append(art.model_copy(update=updates) if updates else art)
        return out

    def _fetch_domain_feeds(self, domain: str) -> list[NewsCoverageArticle]:
        listing_urls = _PUBLISHER_LISTINGS[domain]
        if self._low_memory and self._client_factory is None:
            rss_only = tuple(
                url for url in listing_urls if url != _DAWN_SECTION_URL and "sitemap" not in url
            )
            if rss_only:
                listing_urls = rss_only
        try:
            if len(listing_urls) == 1:
                feed_batches = [self._fetch_listing(listing_urls[0], domain)]
            else:
                pool = ThreadPoolExecutor(max_workers=len(listing_urls))
                try:
                    futures = [
                        pool.submit(self._fetch_listing, url, domain) for url in listing_urls
                    ]
                    wait_limit = self._timeout + 0.5 if self._client_factory is None else 10.0
                    done, _ = wait(futures, timeout=wait_limit)
                    feed_batches = []
                    for fut in futures:
                        if fut not in done:
                            continue
                        try:
                            feed_batches.append(fut.result())
                        except Exception:
                            continue
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)

            merged: dict[str, NewsCoverageArticle] = {}
            for batch in feed_batches:
                for article, full_body in batch:
                    key = news_story_key(article.url)
                    if key not in merged:
                        merged[key] = article
                    if full_body:
                        self._store_feed_body(article.url, full_body)
            articles = list(merged.values())

            if domain in {"aljazeera.com", "dawn.com"} and not articles:
                try:
                    fallback_url = (
                        f"{_GOOGLE_SITE_RSS_ENDPOINT}?q=site:{domain}&hl=en-US&gl=US&ceid=US:en"
                    )
                    fb_status, fb_payload = self._get_bytes(fallback_url, max_bytes=_FEED_MAX_BYTES)
                    if fb_status == 200:
                        articles = _google_site_rss_articles(fb_payload, domain)
                except (httpx.HTTPError, ET.ParseError, ValueError):
                    articles = []
            with self._lock:
                self._feed_cache[domain] = (time.monotonic() + (900 if articles else 300), articles)
            return articles
        finally:
            with self._lock:
                self._refreshing_domains.discard(domain)

    def _feed_articles(self, domain: str) -> list[NewsCoverageArticle]:
        now = time.monotonic()
        with self._lock:
            cached = self._feed_cache.get(domain)
            if cached and cached[0] > now:
                return cached[1]
            # Serve stale cached articles immediately and refresh in the background.
            if cached and cached[1] and self._client_factory is None:
                if domain not in self._refreshing_domains:
                    self._refreshing_domains.add(domain)
                    from threading import Thread

                    Thread(
                        target=self._fetch_domain_feeds,
                        args=(domain,),
                        name=f"rss-refresh-{domain}",
                        daemon=True,
                    ).start()
                return cached[1]
        return self._fetch_domain_feeds(domain)

    def warm_feeds(self) -> None:
        """Best-effort background warmup of public RSS listings so user queries hit cache."""
        if self._client_factory is not None:
            return
        pool = ThreadPoolExecutor(max_workers=min(10, len(_PUBLISHER_LISTINGS)))
        try:
            futures = [pool.submit(self._fetch_domain_feeds, dom) for dom in _PUBLISHER_LISTINGS]
            wait(futures, timeout=12.0)
        except Exception:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def discover_site_leads(
        self, domain: str, claims: Sequence[str], *, limit: int = 3
    ) -> list[NewsCoverageArticle]:
        """Discover claim-targeted publisher leads via site-scoped public RSS search."""
        if not claims:
            return []
        raw_terms = extract_surface_query_tokens(claims[0], max_terms=5)
        q_set = set(tokenize_terms(" ".join(raw_terms)))
        if len(q_set) < 2:
            raw_terms = list(dict.fromkeys(tokenize_terms(claims[0])))[:5]
            q_set = set(raw_terms)
        if len(q_set) < 2:
            return []
        query = " ".join(raw_terms)
        cache_key = (domain, query)
        with self._lock:
            cached = self._site_lead_cache.get(cache_key)
        if cached and cached[0] > time.monotonic():
            return list(cached[1])[:limit]

        leads: list[NewsCoverageArticle] = []
        try:
            search_url = (
                f"{_GOOGLE_SITE_RSS_ENDPOINT}"
                f"?q=site:{domain}+{quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
            )
            status, payload = self._get_bytes(search_url, max_bytes=1024 * 1024)
            if status == 200:
                parsed = _google_site_rss_articles(payload, domain)
                scored_leads: list[tuple[int, float, NewsCoverageArticle]] = []
                docs = [f"{art.title} {art.description or ''}" for art in parsed]
                bm25 = compute_bm25_scores(sorted(q_set), docs) if docs else []
                for idx, art in enumerate(parsed):
                    overlap = len(q_set & set(tokenize_terms(docs[idx])))
                    if overlap >= min(2, len(q_set)):
                        scored_leads.append((overlap, bm25[idx], art))
                scored_leads.sort(key=lambda row: (row[0], row[1]), reverse=True)
                leads = [row[2] for row in scored_leads[:limit]]
        except (httpx.HTTPError, ET.ParseError, ValueError):
            leads = []

        with self._lock:
            self._site_lead_cache[cache_key] = (
                time.monotonic() + (300 if leads else 60),
                leads,
            )
        return list(leads)

    def discover_aljazeera_leads(
        self, claims: Sequence[str], *, limit: int = 3
    ) -> list[NewsCoverageArticle]:
        """Discover claim-targeted Al Jazeera leads via site-scoped public RSS search."""
        return self.discover_site_leads("aljazeera.com", claims, limit=limit)

    def discover_dawn_leads(
        self, claims: Sequence[str], *, limit: int = 3
    ) -> list[NewsCoverageArticle]:
        """Discover claim-targeted Dawn leads via site-scoped public RSS search."""
        return self.discover_site_leads("dawn.com", claims, limit=limit)

    def discover_pakistani_leads(
        self, claims: Sequence[str], *, limit: int = 8
    ) -> list[NewsCoverageArticle]:
        """Discover claim-targeted Pakistani news leads across major channels."""
        if not claims:
            return []
        raw_terms = extract_surface_query_tokens(claims[0], max_terms=5)
        q_set = set(tokenize_terms(" ".join(raw_terms)))
        if len(q_set) < 2:
            raw_terms = list(dict.fromkeys(tokenize_terms(claims[0])))[:5]
            q_set = set(raw_terms)
        if len(q_set) < 2:
            return []
        query = " ".join(raw_terms)
        cache_key = ("__pk_channels__", query)
        with self._lock:
            cached = self._site_lead_cache.get(cache_key)
        if cached and cached[0] > time.monotonic():
            return list(cached[1])[:limit]

        def fetch_batch(domains: tuple[str, ...]) -> list[NewsCoverageArticle]:
            site_clause = "+OR+".join(f"site:{dom}" for dom in domains)
            search_url = (
                f"{_GOOGLE_SITE_RSS_ENDPOINT}"
                f"?q={quote_plus(query)}+({site_clause})&hl=en-PK&gl=PK&ceid=PK:en"
            )
            try:
                status, payload = self._get_bytes(search_url, max_bytes=1024 * 1024)
                if status != 200:
                    return []
                return _google_site_rss_articles(
                    payload,
                    domains[0],
                    allowed_domains=set(domains),
                )
            except (httpx.HTTPError, ET.ParseError, ValueError):
                return []

        pool = ThreadPoolExecutor(max_workers=len(_PAKISTANI_SITE_LEAD_BATCHES))
        batch_results: list[list[NewsCoverageArticle]] = []
        try:
            futures = [pool.submit(fetch_batch, batch) for batch in _PAKISTANI_SITE_LEAD_BATCHES]
            wait_limit = self._timeout + 0.5 if self._client_factory is None else 10.0
            done, _ = wait(futures, timeout=wait_limit)
            for fut in futures:
                if fut not in done:
                    continue
                try:
                    batch_results.append(fut.result())
                except Exception:
                    continue
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        parsed: list[NewsCoverageArticle] = [art for batch in batch_results for art in batch]
        scored_leads: list[tuple[int, float, NewsCoverageArticle]] = []
        docs = [f"{art.title} {art.description or ''}" for art in parsed]
        bm25 = compute_bm25_scores(sorted(q_set), docs) if docs else []
        for idx, art in enumerate(parsed):
            overlap = len(q_set & set(tokenize_terms(docs[idx])))
            if overlap >= min(2, len(q_set)):
                scored_leads.append((overlap, bm25[idx], art))
        scored_leads.sort(key=lambda row: (row[0], row[1]), reverse=True)

        # Prefer one top lead per Pakistani publisher first to maximize cluster diversity.
        selected: list[NewsCoverageArticle] = []
        seen_urls: set[str] = set()
        seen_heads: set[str] = set()
        seen_sources: set[str] = set()
        for _, _, art in scored_leads:
            ukey = news_story_key(art.url)
            hkey = _headline_key(art)
            source_key = (art.source_name or "").casefold()
            if ukey in seen_urls or (hkey and hkey in seen_heads) or source_key in seen_sources:
                continue
            selected.append(art)
            seen_urls.add(ukey)
            if hkey:
                seen_heads.add(hkey)
            if source_key:
                seen_sources.add(source_key)
            if len(selected) >= limit:
                break
        if len(selected) < limit:
            for _, _, art in scored_leads:
                ukey = news_story_key(art.url)
                hkey = _headline_key(art)
                if ukey in seen_urls or (hkey and hkey in seen_heads):
                    continue
                selected.append(art)
                seen_urls.add(ukey)
                if hkey:
                    seen_heads.add(hkey)
                if len(selected) >= limit:
                    break

        with self._lock:
            self._site_lead_cache[cache_key] = (
                time.monotonic() + (300 if selected else 60),
                selected,
            )
        return list(selected)

    def _translate_feed_matches(
        self, articles: list[NewsCoverageArticle], claims: Sequence[str], original: str
    ) -> list[NewsCoverageArticle]:
        """Translate a small shortlist per search, keeping cached feeds in their source language."""
        if not self._translator_available():
            return articles
        query = set(tokenize_terms(" ".join(claims)))
        native = set(re.findall(r"[\u0600-\u06ff]{3,}", original))
        matches: list[tuple[int, NewsCoverageArticle]] = []
        for article in articles:
            text = f"{article.title} {article.description or ''}"
            if not contains_urdu_script(text):
                continue
            slug = urlsplit(article.url).path.replace("-", " ")
            terms = set(tokenize_terms(f"{slug} {text}"))
            overlap = len(query & terms) + len(native.intersection(re.findall(r"\w+", text)))
            if overlap:
                matches.append((overlap, article))
        matches.sort(key=lambda row: row[0], reverse=True)
        shortlist = [article for _, article in matches[:6]]
        translated = {a.url: a for a in self._translate_urdu_articles(shortlist)}
        return [translated.get(a.url, a) for a in articles]

    def discover(
        self,
        claims: Sequence[str],
        *,
        original: str = "",
        deadline: float | None = None,
    ) -> list[NewsCoverageArticle]:
        """Select topical results from first-party listings and publisher leads."""
        now = time.monotonic()
        if deadline is not None:
            effective_deadline = (
                min(deadline, now + 3.2) if self._client_factory is None else deadline
            )
        elif self._client_factory is None:
            effective_deadline = now + min(self._timeout + 0.4, 3.2)
        else:
            effective_deadline = now + max(self._timeout, 10.0)

        # Keep claim-targeted site searches in their own pool so slow RSS feeds cannot starve them.
        lead_pool = ThreadPoolExecutor(max_workers=3)
        feed_pool = ThreadPoolExecutor(max_workers=min(12, len(_PUBLISHER_LISTINGS)))
        articles: list[NewsCoverageArticle] = []
        site_leads: list[NewsCoverageArticle] = []
        try:
            feed_futures: list[Future[list[NewsCoverageArticle]]] = [
                feed_pool.submit(self._feed_articles, domain) for domain in _PUBLISHER_LISTINGS
            ]
            lead_futures: list[Future[list[NewsCoverageArticle]]] = []
            if claims:
                lead_futures.append(
                    lead_pool.submit(self.discover_site_leads, "aljazeera.com", claims, limit=3)
                )
                lead_futures.append(
                    lead_pool.submit(self.discover_site_leads, "dawn.com", claims, limit=3)
                )
                lead_futures.append(
                    lead_pool.submit(self.discover_pakistani_leads, claims, limit=8)
                )
            all_pending: set[Future[list[NewsCoverageArticle]]] = {
                *feed_futures,
                *lead_futures,
            }
            done: set[Future[list[NewsCoverageArticle]]] = set()
            while all_pending:
                remaining = effective_deadline - time.monotonic()
                if remaining <= 0:
                    break
                step_done, all_pending = wait(
                    all_pending,
                    timeout=remaining,
                    return_when=FIRST_COMPLETED if self._client_factory is None else ALL_COMPLETED,
                )
                done.update(step_done)
                if not step_done:
                    break
                if self._client_factory is None and lead_futures:
                    leads_ready = all(fut in done for fut in lead_futures)
                    feeds_done = sum(1 for fut in feed_futures if fut in done)
                    if leads_ready and ((time.monotonic() - now) >= 1.5 and feeds_done >= 8):
                        break
            for fut in feed_futures:
                if fut in done:
                    try:
                        articles.extend(fut.result())
                    except Exception:
                        continue
            for fut in lead_futures:
                if fut in done:
                    try:
                        site_leads.extend(fut.result())
                    except Exception:
                        continue
        finally:
            lead_pool.shutdown(wait=False, cancel_futures=True)
            feed_pool.shutdown(wait=False, cancel_futures=True)
        if claims and site_leads:
            seen_urls = {news_story_key(art.url) for art in articles}
            seen_heads = {hk for art in articles if (hk := _headline_key(art))}
            for lead in site_leads:
                ukey = news_story_key(lead.url)
                hkey = _headline_key(lead)
                if ukey not in seen_urls and (hkey is None or hkey not in seen_heads):
                    articles.append(lead)
                    seen_urls.add(ukey)
                    if hkey:
                        seen_heads.add(hkey)
        articles = self._translate_feed_matches(articles, claims, original)
        short_docs = [f"{article.title} {article.description or ''}" for article in articles]
        full_docs = [
            f"{article.title} "
            f"{(self._get_feed_body(article.url) or article.description or '')[:6000]}"
            for article in articles
        ]
        scores = [0.0] * len(articles)
        for claim in claims:
            query = set(tokenize_terms(claim))
            if not query:
                continue
            sorted_query = sorted(query)
            short_bm25 = compute_bm25_scores(sorted_query, short_docs)
            full_bm25 = compute_bm25_scores(sorted_query, full_docs)
            min_overlap = 3 if len(query) >= 6 else min(2, len(query))
            for index in range(len(articles)):
                short_overlap = len(query.intersection(tokenize_terms(short_docs[index])))
                if short_overlap >= min_overlap and short_overlap / len(query) >= 0.30:
                    scores[index] = max(scores[index], short_bm25[index])
                full_overlap = len(query.intersection(tokenize_terms(full_docs[index])))
                if (full_overlap >= min_overlap and full_overlap / len(query) >= 0.30) or (
                    len(query) >= 10 and full_overlap >= 4 and full_overlap / len(query) >= 0.22
                ):
                    scores[index] = max(scores[index], full_bm25[index])
        ranked = [
            index
            for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            if scores[index] > 0
        ]
        if not ranked:
            return []

        # Pick the top match per distinct publisher first so multiple channels can cluster.
        selected_indices: list[int] = []
        seen_domains: set[str] = set()
        for index in ranked:
            art = articles[index]
            pub_key = _publisher_domain(art.url) or (art.source_name or art.url).casefold()
            if pub_key in seen_domains:
                continue
            selected_indices.append(index)
            seen_domains.add(pub_key)
            if len(selected_indices) >= _MAX_DISCOVERED_ARTICLES:
                break
        if len(selected_indices) < _MAX_DISCOVERED_ARTICLES:
            chosen = set(selected_indices)
            for index in ranked:
                if index not in chosen:
                    selected_indices.append(index)
                    if len(selected_indices) >= _MAX_DISCOVERED_ARTICLES:
                        break
        return [articles[index] for index in selected_indices]

    def _robots(self, url: str) -> RobotFileParser | None:
        origin = f"https://{urlsplit(url).hostname}"
        with self._lock:
            cached = self._robots_cache.get(origin)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        robots = None
        try:
            status, payload = self._get_bytes(f"{origin}/robots.txt", max_bytes=256 * 1024)
            if status in (200, 404, 410):
                robots = RobotFileParser()
                robots.parse(payload.decode("utf-8-sig", errors="replace").splitlines())
        except httpx.HTTPError:
            pass
        with self._lock:
            self._robots_cache[origin] = (time.monotonic() + (600 if robots else 60), robots)
        return robots

    def _rank_chunks(self, claims: Sequence[str], chunks: Sequence[str]) -> list[int]:
        """Rank extracted article chunks with BM25 blended with local BERT similarity."""
        ranked_bm25 = [
            compute_bm25_scores(sorted(set(tokenize_terms(claim))), chunks) for claim in claims
        ]
        per_claim_norm = [
            [score / (score + 2.0) if score > 0.0 else 0.0 for score in row] for row in ranked_bm25
        ]

        sim_matrix: np.ndarray | None = None
        embed_fn = getattr(self._sentence_embedder, "embed_texts", None)
        is_avail = getattr(self._sentence_embedder, "is_available", None)
        if callable(embed_fn) and (not callable(is_avail) or is_avail()):
            try:
                raw_vectors = np.asarray(embed_fn([*claims, *chunks]), dtype=np.float64)
                if raw_vectors.ndim == 2 and len(raw_vectors) == len(claims) + len(chunks):
                    if (
                        getattr(self._sentence_embedder, "embedding_centering", False)
                        and len(raw_vectors) >= 3
                    ):
                        raw_vectors = raw_vectors - raw_vectors.mean(axis=0, keepdims=True)
                    norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
                    raw_vectors = raw_vectors / np.maximum(norms, 1e-12)
                    claim_vecs = raw_vectors[: len(claims)]
                    chunk_vecs = raw_vectors[len(claims) :]
                    sim_matrix = np.clip(claim_vecs @ chunk_vecs.T, 0.0, 1.0)
            except ModelChecksumError:
                raise
            except Exception as exc:
                logger.warning(
                    "Article chunk BERT scoring failed cleanly; using BM25.",
                    extra={"error_type": type(exc).__name__},
                )

        indices = list(range(len(chunks)))
        claim_scores: list[list[float]] = []
        for c_idx, bm25_row in enumerate(per_claim_norm):
            if sim_matrix is not None:
                claim_scores.append(
                    [
                        (0.55 * bm25_row[idx]) + (0.45 * float(sim_matrix[c_idx, idx]))
                        for idx in indices
                    ]
                )
            else:
                claim_scores.append(bm25_row)

        top_per_claim = [max(indices, key=scores.__getitem__) for scores in claim_scores]
        by_relevance = sorted(
            indices, key=lambda idx: max(row[idx] for row in claim_scores), reverse=True
        )
        return list(dict.fromkeys([by_relevance[0], *top_per_claim, *by_relevance]))[:6]

    def _scrape(
        self, article: NewsCoverageArticle, claims: Sequence[str]
    ) -> tuple[NewsCoverageArticle, tuple[str, ...]]:
        domain = _is_readable_article_url(article.url)
        if domain is None:
            return article, ()

        def allowed(url: str) -> bool:
            if _is_readable_article_url(url) != domain:
                return False
            rules = self._robots(url)
            return rules is not None and rules.can_fetch(_USER_AGENT, url)

        page = None
        if allowed(article.url):
            try:
                page = self._articles.fetch(article.url, url_allowed=allowed)
            except (AppError, httpx.HTTPError, ValueError):
                page = None

        body_text = page.article_body if (page and page.article_body) else None
        using_feed_fallback = False
        if not body_text or len(body_text) < 100:
            feed_body = self._get_feed_body(article.url)
            if not feed_body or len(feed_body) < 100:
                return article, ()
            body_text = feed_body
            using_feed_fallback = True

        chunks = chunk_extract_passages(
            body_text, max_chars=520, max_chunks=6 if self._low_memory else 24, overlap_sentences=1
        )
        if not chunks:
            return article, ()
        if contains_urdu_script(body_text):
            if not self._translator_available():
                return article, ()
            chunks = self._translate_texts(chunks[:12])
        selected = self._rank_chunks(claims, chunks)
        passages = tuple(chunks[index][:1000] for index in selected)
        resolved_source = _PUBLISHERS.get(domain) or article.source_name or domain
        if using_feed_fallback or page is None:
            return article.model_copy(
                update={
                    "source_name": resolved_source[:255],
                    "description": passages[0],
                }
            ), passages
        resolved_title = page.page_title or article.title
        if page.page_title and contains_urdu_script(page.page_title):
            if self._translator_available():
                resolved_title = self._translate_texts([page.page_title])[0]
            elif not contains_urdu_script(article.title):
                resolved_title = article.title
        return article.model_copy(
            update={
                "url": page.final_url[:2048],
                "title": resolved_title,
                "source_name": resolved_source[:255],
                "author": (page.author or article.author or "")[:255] or None,
                "published_at": (page.published_at or article.published_at or "")[:64] or None,
                "description": passages[0],
            }
        ), passages

    def enrich(
        self,
        result: NewsVerificationSourceResult,
        discovered: Sequence[NewsCoverageArticle],
        claims: Sequence[str],
        source_url: str | None,
        *,
        deadline: float | None = None,
    ) -> tuple[NewsVerificationSourceResult, dict[str, str], dict[str, tuple[str, ...]]]:
        """Merge direct publisher discovery with search and enrich up to four stories."""
        if not claims:
            return result, {}, {}
        excluded = news_story_key(source_url) if source_url else None
        distinct: dict[str, NewsCoverageArticle] = {}
        discovered_keys = {news_story_key(article.url) for article in discovered}
        for article in (*discovered[:_MAX_DISCOVERED_ARTICLES], *result.articles):
            key = news_story_key(article.url)
            if key != excluded:
                distinct.setdefault(key, article)
        candidates = list(distinct.values())
        direct: list[NewsCoverageArticle] = []
        selected_keys: set[str] = set()
        domain_counts: dict[str, int] = {}
        direct_limit = 3 if self._low_memory else _MAX_DIRECT_SCRAPE
        # Prioritize curated publisher domains first, then general public HTTPS article URLs.
        prioritized = sorted(
            candidates,
            key=lambda art: 0 if _publisher_domain(art.url) else 1,
        )
        for article in prioritized:
            domain = _is_readable_article_url(article.url)
            if domain and domain_counts.get(domain, 0) == 0:
                direct.append(article)
                selected_keys.add(news_story_key(article.url))
                domain_counts[domain] = 1
            if len(direct) == direct_limit:
                break
        if len(direct) < direct_limit:
            for article in prioritized:
                key = news_story_key(article.url)
                domain = _is_readable_article_url(article.url)
                if domain and key not in selected_keys and domain_counts.get(domain, 0) < 2:
                    direct.append(article)
                    selected_keys.add(key)
                    domain_counts[domain] = domain_counts.get(domain, 0) + 1
                if len(direct) == direct_limit:
                    break
        pool_size = max(4, min(direct_limit, len(direct) or 1))
        scraped: dict[str, tuple[NewsCoverageArticle, tuple[str, ...]]] = {}
        if direct:
            now = time.monotonic()
            if deadline is not None:
                enrich_deadline = deadline
            elif self._client_factory is None:
                enrich_deadline = now + min(self._timeout, 2.5)
            else:
                enrich_deadline = now + max(self._timeout, 10.0)
            pool = ThreadPoolExecutor(max_workers=pool_size)
            try:
                fut_map = {
                    pool.submit(self._scrape, article, claims): article for article in direct
                }
                remaining = max(0.05, enrich_deadline - time.monotonic())
                done, _ = wait(fut_map.keys(), timeout=remaining)
                for fut, article in fut_map.items():
                    if fut in done:
                        try:
                            scraped[article.url] = fut.result()
                        except Exception:
                            scraped[article.url] = (article, ())
                    else:
                        scraped[article.url] = (article, ())
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        enriched: dict[str, tuple[NewsCoverageArticle, tuple[str, ...], str | None]] = {}
        direct_headlines = {
            headline
            for article in (*discovered[:_MAX_DISCOVERED_ARTICLES], *result.articles)
            if _is_readable_article_url(article.url)
            if (headline := _headline_key(article))
        }
        for article in candidates:
            updated, passages = scraped.get(article.url, (article, ()))
            if (
                urlsplit(article.url).hostname == "news.google.com"
                and _headline_key(article) in direct_headlines
            ):
                continue
            key = news_story_key(updated.url)
            if key != excluded and (key not in enriched or passages and not enriched[key][1]):
                label = "Publisher article" if passages else None
                if label is None and news_story_key(article.url) in discovered_keys:
                    if updated.source_name == "Al Jazeera":
                        label = "Al Jazeera lead"
                    elif updated.source_name == "Dawn":
                        label = "Dawn lead"
                    else:
                        label = "Publisher RSS"
                enriched[key] = (updated, passages, label)
        selected = sorted(enriched.values(), key=lambda row: not row[1])[:_MAX_ENRICHED_ARTICLES]
        if not selected:
            return result.model_copy(update={"articles": []}), {}, {}
        bodies = sum(bool(passages) for _, passages, _ in selected)
        updated_result = result.model_copy(
            update={
                "status": "available",
                "status_reason": (
                    f"Retrieved {len(selected)} news result(s), including "
                    f"{bodies} with extracted article text."
                ),
                "provider": result.provider if result.articles else "publisher_rss",
                "total_results": max(result.total_results, len(enriched)),
                "articles": [article for article, _, _ in selected],
            }
        )
        labels = {article.url: label for article, _, label in selected if label}
        page_passages = {article.url: passages for article, passages, _ in selected if passages}
        return updated_result, labels, page_passages
