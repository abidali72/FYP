"""SSRF-guarded URL fetching and clean HTML article text & image extraction."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from app.core.exceptions import (
    AppError,
    PayloadTooLargeError,
    TextLengthValidationError,
    UnsupportedMediaTypeError,
)
from app.services.media_staging import verify_and_inspect_image_bytes
from app.services.outbound_http import PublicHTTPTransport, clean_external_text, public_addresses
from app.utils.uploads import reject_null_bytes, sanitize_upload_filename
from shared.constants import ALLOWED_IMAGE_MIME_TYPES, MAX_TEXT_CHARS, MIN_TEXT_CHARS
from shared.contracts.enums import ErrorCode

_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_ALLOWED_HTML_MIME_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_MAX_URL_LENGTH = 2048
_MAX_REDIRECTS = 5
_SKIP_TEXT_TAGS = frozenset(
    {"script", "style", "noscript", "template", "svg", "iframe", "nav", "footer", "aside"}
)
_BLOCK_TEXT_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "blockquote", "li", "figcaption"})
_VOID_HTML_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_NON_RASTER_EXTENSIONS = (".svg", ".ico", ".gif", ".bmp", ".tiff")
_IGNORED_IMAGE_HINTS = (
    "favicon",
    "sprite",
    "pixel",
    "spacer",
    "badge",
    "tracking",
    "1x1",
    "avatar",
)
_USER_AGENT = "sentilliQ-URLAnalyzer/1.0 (+https://github.com/boy53/sentilliQ)"
_ARTICLE_CONTAINERS = {
    "24newshd.tv": {"entry-content", "tt-post-description"},
    "92newshd.tv": {"single-body-content", "entry-content"},
    "aaj.tv": {"story__content"},
    "aljazeera.com": {"wysiwyg", "article__body"},
    "arabnews.com": {"field-items", "article-body"},
    "arynews.tv": {"main-content"},
    "bolnews.com": {"bn-article-body"},
    "brecorder.com": {"story__content"},
    "breitbart.com": {"entry-content"},
    "dailytimes.com.pk": {"entry-content"},
    "dawn.com": {"story__content"},
    "dawnnews.tv": {"story__content"},
    "dunyanews.tv": {"article__data"},
    "english.aaj.tv": {"story__content"},
    "express.pk": {"storypage", "story-box-section"},
    "foxnews.com": {"article-body"},
    "geo.tv": {"story-area", "content-area"},
    "humnews.pk": {"story__content", "hum-story-body"},
    "jang.com.pk": {"detail-content", "printcontentarea"},
    "middleeasteye.net": {"article-body", "field--name-body"},
    "nation.com.pk": {"jeg_inner_content", "content-inner"},
    "pakistantoday.com.pk": {"article-prose"},
    "propakistani.pk": {"entry-content", "the-post-content"},
    "suchtv.pk": {"itemfulltext", "itembody"},
    "theguardian.com": {"article-body-commercial-selector", "content__article-body"},
    "thenews.com.pk": {"detail-content", "story-detail"},
    "time.com": {"article-body", "article-content"},
    "tribune.com.pk": {"storypage", "story-content"},
    "urdupoint.com": {"en-story__body"},
}
_BOILERPLATE_CLASSES = frozenset(
    {
        "raw-html-embed-wrapper",
        "related-articles",
        "related-content",
        "newsletter-signup",
        "ad-container",
        "article-share",
    }
)
_BOILERPLATE_LINE = re.compile(
    r"^(?:published in dawn,|read (?:more|also)\s*:|sign up for (?:our|the)\b|"
    r"subscribe to (?:our|the)\b|follow us on\b|advertisement$)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ExtractedArticleImage:
    """Validated raster image fetched from a target webpage."""

    source_url: str
    filename: str
    mime_type: str
    data: bytes
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class FetchedUrlContent:
    """Extracted article text, metadata, and optional hero image from a fetched HTML page."""

    submitted_url: str
    final_url: str
    page_title: str | None
    content_type: str
    content_length_bytes: int
    extracted_text: str
    extracted_text_chars: int
    images_found: int
    downloaded_images: list[ExtractedArticleImage]
    article_body: str | None = None
    published_at: str | None = None
    author: str | None = None


def validate_and_normalize_url(
    raw_url: str,
    *,
    allow_private_targets: bool = False,
    resolver: Callable[..., list[tuple[object, ...]]] | None = None,
) -> str:
    """Validate HTTP(S) URL syntax and block local/private SSRF targets."""
    reject_null_bytes(raw_url, field_name="url")
    cleaned = raw_url.strip()
    if not cleaned:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message="URL must not be empty.",
        )
    if len(cleaned) > _MAX_URL_LENGTH:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message=f"URL exceeds maximum length of {_MAX_URL_LENGTH} characters.",
        )
    if any(ch.isspace() or ord(ch) < 32 or ch == chr(92) for ch in cleaned):
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message="URL must not contain whitespace.",
        )

    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError as exc:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message="URL must include a valid hostname and port.",
        ) from exc
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_URL_SCHEMES:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message="Only http:// and https:// URLs are supported.",
        )
    if parsed.username is not None or parsed.password is not None:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message="Embedded URL credentials are not permitted.",
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message="URL must include a valid hostname.",
        )

    if not allow_private_targets:
        default_port = 443 if scheme == "https" else 80
        if port not in (None, default_port):
            raise AppError(
                error_code=ErrorCode.VALIDATION_ERROR,
                status_code=422,
                message="Only default HTTP and HTTPS destination ports are permitted.",
            )
        try:
            public_addresses(hostname, default_port, resolver)
        except ValueError as exc:
            raise AppError(
                error_code=ErrorCode.VALIDATION_ERROR,
                status_code=422,
                message="Private, loopback, or local network URLs are not permitted.",
            ) from exc
        except OSError as exc:
            raise AppError(
                error_code=ErrorCode.VALIDATION_ERROR,
                status_code=422,
                message="Could not resolve the target hostname.",
            ) from exc

    return parsed._replace(fragment="").geturl()


def _parse_positive_int_attr(raw: str | None) -> int | None:
    if not raw:
        return None
    digits = raw.strip().removesuffix("px")
    if not digits.isdigit():
        return None
    return int(digits)


class _ArticleHtmlParser(HTMLParser):
    """Lightweight streaming HTML parser extracting article text, title, and raster image URLs."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._skip_depth = 0
        self._in_title = False
        self._article_depth = 0
        self._capture_depth = 0
        host = (urlsplit(base_url).hostname or "").removeprefix("www.")
        self._publisher_classes = _ARTICLE_CONTAINERS.get(host, set())
        self._scopes: list[tuple[str, bool, bool, bool]] = []

        self.title_parts: list[str] = []
        self.og_title: str | None = None
        self.og_type: str | None = None
        self.published_at: str | None = None
        self.author: str | None = None
        self.meta_images: list[str] = []
        self.article_images: list[str] = []
        self.body_images: list[str] = []

        self._current_block: list[str] = []
        self.article_blocks: list[str] = []
        self.semantic_article_blocks: list[str] = []
        self.publisher_blocks: list[str] = []
        self.body_blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
        classes = set(attr_map.get("class", "").lower().split())

        if lower == "title" and self._skip_depth == 0:
            self._in_title = True
        elif lower == "meta":
            key = (
                attr_map.get("property") or attr_map.get("name") or attr_map.get("itemprop", "")
            ).lower()
            content = attr_map.get("content", "")
            if content:
                if key in {"og:title", "twitter:title"} and not self.og_title:
                    self.og_title = content
                elif key in {"og:image", "og:image:url", "og:image:secure_url", "twitter:image"}:
                    self.meta_images.append(urljoin(self._base_url, content))
                elif key == "og:type":
                    self.og_type = content.lower()
                elif key in {"article:published_time", "datepublished"} and not self.published_at:
                    self.published_at = content
                elif key == "author" and not self.author:
                    self.author = content
        elif lower == "img" and self._skip_depth == 0:
            src = (
                attr_map.get("src")
                or attr_map.get("data-src")
                or attr_map.get("data-lazy-src")
                or ""
            )
            width = _parse_positive_int_attr(attr_map.get("width"))
            height = _parse_positive_int_attr(attr_map.get("height"))
            too_small = (width is not None and width < 64) or (height is not None and height < 64)
            if src.lower().startswith("data:"):
                src = attr_map.get("data-src") or attr_map.get("data-lazy-src") or ""
            if src and not too_small:
                resolved = urljoin(self._base_url, src)
                if self._article_depth > 0:
                    self.article_images.append(resolved)
                else:
                    self.body_images.append(resolved)

        if lower in _VOID_HTML_TAGS:
            return

        publisher = bool(classes & self._publisher_classes) or (
            attr_map.get("itemprop", "").lower() == "articlebody"
        )
        skipped = lower in _SKIP_TEXT_TAGS or bool(classes & _BOILERPLATE_CLASSES)
        article_scope = lower in {"article", "main"} and not (skipped or self._skip_depth)
        self._scopes.append((lower, publisher, skipped, article_scope))
        if skipped:
            self._skip_depth += 1
            return

        if self._skip_depth > 0:
            return

        if article_scope:
            self._article_depth += 1
        if lower == "time" and self._article_depth and not self.published_at:
            if attr_map.get("itemprop", "").lower() == "datepublished":
                self.published_at = attr_map.get("datetime")
        if lower in _BLOCK_TEXT_TAGS:
            if self._capture_depth == 0:
                self._current_block = []
            self._capture_depth += 1

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower == "title":
            self._in_title = False
        if not self._skip_depth and lower in _BLOCK_TEXT_TAGS and self._capture_depth > 0:
            self._capture_depth -= 1
            if self._capture_depth == 0:
                text = _normalize_whitespace("".join(self._current_block))
                if len(text) >= 20 and not _BOILERPLATE_LINE.match(text):
                    if self._article_depth > 0:
                        self.article_blocks.append(text)
                    if any(tag == "article" and scope for tag, _, _, scope in self._scopes):
                        self.semantic_article_blocks.append(text)
                    if any(publisher for _, publisher, _, _ in self._scopes):
                        self.publisher_blocks.append(text)
                    self.body_blocks.append(text)
                self._current_block = []
        if lower not in _VOID_HTML_TAGS:
            for index in range(len(self._scopes) - 1, -1, -1):
                if self._scopes[index][0] == lower:
                    closed = self._scopes[index:]
                    self._skip_depth -= sum(skipped for _, _, skipped, _ in closed)
                    self._article_depth -= sum(scope for _, _, _, scope in closed)
                    del self._scopes[index:]
                    break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title and self._skip_depth == 0:
            self.title_parts.append(data)
        if self._skip_depth == 0 and self._capture_depth > 0:
            self._current_block.append(data)


def _join_article_blocks(blocks: list[str]) -> str:
    unique: dict[str, str] = {}
    for line in blocks:
        unique.setdefault(line.casefold(), line)
    return "\n\n".join(unique.values())


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", unescape(value).replace("\u00ad", "")).strip()


def _dedupe_candidate_images(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for item in urls:
        cleaned = item.strip()
        lower = cleaned.lower()
        if not cleaned or not (lower.startswith("http://") or lower.startswith("https://")):
            continue
        path_part = urlsplit(lower).path
        if path_part.endswith(_NON_RASTER_EXTENSIONS):
            continue
        if any(hint in lower for hint in _IGNORED_IMAGE_HINTS):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            kept.append(cleaned)
    return kept


def _infer_image_mime(header_ct: str | None, url_path: str, payload: bytes) -> str | None:
    ct = (header_ct or "").split(";", 1)[0].strip().lower()
    if ct == "image/jpg":
        ct = "image/jpeg"
    if ct in ALLOWED_IMAGE_MIME_TYPES:
        return ct
    if payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return "image/webp"
    lower_path = url_path.lower()
    if lower_path.endswith(".jpg") or lower_path.endswith(".jpeg"):
        return "image/jpeg"
    if lower_path.endswith(".png"):
        return "image/png"
    if lower_path.endswith(".webp"):
        return "image/webp"
    return None


def _stream_get_with_redirects(
    client: httpx.Client,
    url: str,
    *,
    max_bytes: int,
    allow_private_targets: bool,
    allowed_mimes: frozenset[str] | None = None,
    resolver: Callable[..., list[tuple[object, ...]]] | None = None,
    url_allowed: Callable[[str], bool] | None = None,
) -> tuple[str, str, bytes]:
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        if url_allowed is not None and not url_allowed(current_url):
            raise AppError(
                error_code=ErrorCode.VALIDATION_ERROR,
                status_code=422,
                message="Target URL is outside the configured publisher.",
            )
        with client.stream(
            "GET", current_url, headers={"User-Agent": _USER_AGENT}, follow_redirects=False
        ) as resp:
            if resp.is_redirect and "location" in resp.headers:
                next_raw = urljoin(current_url, resp.headers["location"])
                if current_url.lower().startswith("https://") and next_raw.lower().startswith(
                    "http://"
                ):
                    raise AppError(
                        error_code=ErrorCode.VALIDATION_ERROR,
                        status_code=422,
                        message="HTTPS targets cannot redirect to HTTP.",
                    )
                if url_allowed is not None and not url_allowed(next_raw):
                    raise AppError(
                        error_code=ErrorCode.VALIDATION_ERROR,
                        status_code=422,
                        message="Target URL redirected outside the configured publisher.",
                    )
                current_url = validate_and_normalize_url(
                    next_raw,
                    allow_private_targets=allow_private_targets,
                    resolver=resolver,
                )
                continue

            if resp.status_code >= 400:
                raise AppError(
                    error_code=ErrorCode.VALIDATION_ERROR,
                    status_code=422,
                    message=f"Target URL returned HTTP {resp.status_code}.",
                )

            raw_ct = resp.headers.get("content-type", "")
            media_type = raw_ct.split(";", 1)[0].strip().lower()
            if allowed_mimes is not None and media_type not in allowed_mimes:
                raise UnsupportedMediaTypeError(
                    message=(
                        f"URL returned non-HTML content type '{media_type or 'unknown'}'; "
                        "expected 'text/html'."
                    ),
                    details={"content_type": media_type or "unknown"},
                )

            declared_len = resp.headers.get("content-length")
            if declared_len and declared_len.isdigit() and int(declared_len) > max_bytes:
                raise PayloadTooLargeError(
                    max_bytes=max_bytes,
                    received_bytes=int(declared_len),
                    message=f"Target resource exceeds maximum allowed size of {max_bytes} bytes.",
                )

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise PayloadTooLargeError(
                        max_bytes=max_bytes,
                        received_bytes=total,
                        message=(
                            f"Target resource exceeds maximum allowed size of {max_bytes} bytes."
                        ),
                    )
                chunks.append(chunk)

            encoding = resp.encoding or "utf-8"
            return str(resp.url or current_url), f"{media_type};{encoding}", b"".join(chunks)

    raise AppError(
        error_code=ErrorCode.VALIDATION_ERROR,
        status_code=422,
        message="Target URL exceeded maximum redirect hops.",
    )


class UrlFetcherService:
    """Fetches HTTP(S) HTML articles safely and extracts clean prose and images."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_page_bytes: int = 2 * 1024 * 1024,
        max_image_bytes: int = 10 * 1024 * 1024,
        max_images_to_inspect: int = 1,
        allow_private_targets: bool = False,
        client_factory: Callable[[], httpx.Client] | None = None,
        resolver: Callable[..., list[tuple[object, ...]]] | None = None,
    ) -> None:
        self._timeout = timeout_seconds
        self._max_page_bytes = max_page_bytes
        self._max_image_bytes = max_image_bytes
        self._max_images_to_inspect = max_images_to_inspect
        self._allow_private_targets = allow_private_targets
        self._client_factory = client_factory
        self._resolver = resolver

    def _build_client(self) -> httpx.Client:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.Client(
            timeout=httpx.Timeout(self._timeout),
            follow_redirects=False,
            trust_env=False,
            transport=(
                None
                if self._allow_private_targets
                else PublicHTTPTransport(
                    timeout_seconds=self._timeout,
                    max_body_bytes=max(self._max_page_bytes, self._max_image_bytes),
                    resolver=self._resolver,
                )
            ),
        )

    def fetch(
        self, raw_url: str, *, url_allowed: Callable[[str], bool] | None = None
    ) -> FetchedUrlContent:
        """Fetch an HTML article URL, enforce size/MIME guards, and extract text & images."""
        normalized_url = validate_and_normalize_url(
            raw_url,
            allow_private_targets=self._allow_private_targets,
            resolver=self._resolver,
        )

        try:
            with self._build_client() as client:
                final_url, ct_meta, body_bytes = _stream_get_with_redirects(
                    client,
                    normalized_url,
                    max_bytes=self._max_page_bytes,
                    allow_private_targets=self._allow_private_targets,
                    allowed_mimes=_ALLOWED_HTML_MIME_TYPES,
                    resolver=self._resolver,
                    url_allowed=url_allowed,
                )
                content_type, _, encoding = ct_meta.partition(";")
                html_text = clean_external_text(
                    body_bytes.decode(encoding or "utf-8", errors="replace")
                )

                parser = _ArticleHtmlParser(base_url=final_url)
                parser.feed(html_text)
                parser.close()

                raw_title = _normalize_whitespace(parser.og_title or "".join(parser.title_parts))
                page_title = raw_title[:500] or None

                article_text = _join_article_blocks(parser.publisher_blocks)
                if len(article_text) < MIN_TEXT_CHARS:
                    article_text = _join_article_blocks(parser.semantic_article_blocks)
                article_body = article_text if len(article_text) >= MIN_TEXT_CHARS else None
                if article_body is None:
                    article_text = _join_article_blocks(parser.article_blocks)
                    if len(article_text) < MIN_TEXT_CHARS:
                        article_text = _join_article_blocks(parser.body_blocks)
                    if parser.og_type == "article" and len(article_text) >= MIN_TEXT_CHARS:
                        article_body = article_text
                if page_title and page_title.lower() not in article_text.lower():
                    combined_text = f"{page_title}\n\n{article_text}".strip()
                else:
                    combined_text = article_text

                extracted_chars = len(combined_text)
                if extracted_chars < MIN_TEXT_CHARS:
                    raise TextLengthValidationError(
                        error_code=ErrorCode.TEXT_TOO_SHORT,
                        message=(
                            f"Extracted only {extracted_chars} characters of article text from "
                            f"URL; minimum required is {MIN_TEXT_CHARS}."
                        ),
                    )

                candidate_urls = _dedupe_candidate_images(
                    parser.meta_images + parser.article_images + parser.body_images
                )
                downloaded: list[ExtractedArticleImage] = []
                if self._max_images_to_inspect > 0:
                    for img_url in candidate_urls[:6]:
                        if len(downloaded) >= self._max_images_to_inspect:
                            break
                        img = self._try_download_image(client, img_url)
                        if img is not None:
                            downloaded.append(img)

                return FetchedUrlContent(
                    submitted_url=normalized_url,
                    final_url=final_url,
                    page_title=page_title,
                    content_type=content_type or "text/html",
                    content_length_bytes=len(body_bytes),
                    extracted_text=combined_text[:MAX_TEXT_CHARS],
                    extracted_text_chars=extracted_chars,
                    images_found=len(candidate_urls),
                    downloaded_images=downloaded,
                    article_body=article_body[:MAX_TEXT_CHARS] if article_body else None,
                    published_at=parser.published_at,
                    author=parser.author,
                )
        except AppError:
            raise
        except httpx.TimeoutException as exc:
            raise AppError(
                error_code=ErrorCode.INFERENCE_TIMEOUT,
                status_code=504,
                message="Fetching the target URL timed out before completion.",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise AppError(
                error_code=ErrorCode.VALIDATION_ERROR,
                status_code=422,
                message=f"Could not fetch the target URL ({type(exc).__name__}).",
                retryable=True,
            ) from exc

    def _try_download_image(
        self, client: httpx.Client, img_url: str
    ) -> ExtractedArticleImage | None:
        try:
            validated_img_url = validate_and_normalize_url(
                img_url,
                allow_private_targets=self._allow_private_targets,
                resolver=self._resolver,
            )
            final_img_url, ct_meta, payload = _stream_get_with_redirects(
                client,
                validated_img_url,
                max_bytes=self._max_image_bytes,
                allow_private_targets=self._allow_private_targets,
                allowed_mimes=None,
                resolver=self._resolver,
            )
            declared_ct = ct_meta.split(";", 1)[0].strip()
            inferred_mime = _infer_image_mime(declared_ct, urlsplit(final_img_url).path, payload)
            if inferred_mime is None:
                return None
            width, height = verify_and_inspect_image_bytes(
                payload,
                declared_mime=inferred_mime,
                max_bytes=self._max_image_bytes,
            )
            if width < 64 or height < 64:
                return None
            raw_name = urlsplit(final_img_url).path.rsplit("/", 1)[-1] or "article-image"
            safe_name = sanitize_upload_filename(
                raw_name,
                default_stem="article-image",
                mime_type=inferred_mime,
            )
            return ExtractedArticleImage(
                source_url=final_img_url,
                filename=safe_name,
                mime_type=inferred_mime,
                data=payload,
                width=width,
                height=height,
            )
        except Exception:
            return None
