"""Incremental RSS and Atom ingestion with leased work and durable evidence revisions."""

from __future__ import annotations

import hashlib
import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit
from uuid import UUID, uuid4

import httpx
from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.intelligence_models import (
    EventTimelineEntry,
    InformationSource,
    IngestedReport,
    IngestionRun,
    IntelligenceAlert,
    IntelligenceEvent,
    WatchRule,
)
from app.db.models import Workspace
from app.db.session import session_scope
from app.services.event_clustering import (
    _extract_event_proper_entities,
    has_conflicting_event_details,
)
from app.services.news_scraper import PAKISTANI_NEWS_CHANNELS, news_url_key, sitemap_slug_title
from app.services.outbound_http import PublicHTTPTransport, clean_external_text, parse_external_xml
from app.services.rag_retrieval import tokenize_terms
from app.utils.datetime import utc_now

_MARKUP = re.compile(r"<[^>]+>")
_LEASE = timedelta(seconds=90)
_EVENT_WINDOW = timedelta(days=2)


@dataclass(frozen=True, slots=True)
class FeedItem:
    url: str
    title: str
    summary: str
    published_at: datetime | None


@dataclass(frozen=True, slots=True)
class FeedLease:
    run_id: UUID
    source_id: UUID
    url: str
    etag: str | None
    last_modified: str | None


def _feed_text(value: str, maximum: int) -> str:
    text = _MARKUP.sub(" ", html.unescape(clean_external_text(value)))
    return " ".join(text.split())[:maximum]


def _feed_date(value: str) -> datetime | None:
    for parse in (datetime.fromisoformat, parsedate_to_datetime):
        try:
            timestamp = parse(value)
            return (
                timestamp.replace(tzinfo=UTC)
                if timestamp.tzinfo is None
                else timestamp.astimezone(UTC)
            )
        except (ValueError, TypeError, OverflowError):
            continue
    return None


def _feed_url(url: str, base: str) -> str | None:
    try:
        joined = urljoin(base, url.strip())
        parsed = urlsplit(joined)
        default_port = {"http": 80, "https": 443}.get(parsed.scheme)
        if (
            not default_port
            or parsed.port not in (None, default_port)
            or not parsed.hostname
            or parsed.username is not None
            or len(joined) > 2048
            or any(char.isspace() or ord(char) < 32 or char == chr(92) for char in joined)
        ):
            return None
        return parsed._replace(fragment="").geturl()
    except ValueError:
        return None


def _xml_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def parse_feed(payload: bytes, url: str) -> list[FeedItem]:
    root = parse_external_xml(payload)
    root_name = _xml_name(root)
    if root_name not in {"rss", "feed", "RDF", "urlset"}:
        raise ET.ParseError("Expected an RSS, Atom, or news sitemap feed.")
    items: dict[str, FeedItem] = {}
    if root_name == "urlset":
        for url_el in root:
            if _xml_name(url_el) != "url":
                continue
            loc = ""
            lastmod = ""
            news_title = ""
            pub_date = ""
            news_lang = ""
            for child in url_el:
                name = _xml_name(child)
                if name == "loc":
                    loc = (child.text or "").strip()
                elif name == "lastmod":
                    lastmod = (child.text or "").strip()
                elif name == "news":
                    for news_child in child:
                        news_name = _xml_name(news_child)
                        if news_name == "title":
                            news_title = _feed_text("".join(news_child.itertext()), 500)
                        elif news_name == "publication_date":
                            pub_date = (news_child.text or "").strip()
                        elif news_name == "language":
                            news_lang = (news_child.text or "").strip().lower()
            if news_lang and not news_lang.startswith("en"):
                continue
            target = _feed_url(loc, url) if loc else None
            if not target:
                continue
            title = news_title or (sitemap_slug_title(target) or "")
            if not title:
                continue
            items.setdefault(
                news_url_key(target),
                FeedItem(target, title[:500], "", _feed_date(pub_date or lastmod)),
            )
            if len(items) >= 100:
                break
        return list(items.values())

    for entry in root.iter():
        if _xml_name(entry) not in {"item", "entry"}:
            continue
        fields = {}
        for child in entry:
            name = _xml_name(child)
            if name == "link" and child.get("rel", "alternate") != "alternate":
                continue
            fields.setdefault(name, child.get("href") or "".join(child.itertext()))
        target = _feed_url(fields.get("link", ""), url) if fields.get("link") else None
        title = _feed_text(fields.get("title", ""), 500)
        if not target or not title:
            continue
        items.setdefault(
            news_url_key(target),
            FeedItem(
                target,
                title,
                _feed_text(fields.get("description") or fields.get("summary") or "", 2048),
                _feed_date(
                    fields.get("pubDate") or fields.get("published") or fields.get("updated") or ""
                ),
            ),
        )
        if len(items) >= 100:
            break
    return list(items.values())


_FEED_SYNONYM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bstate\s+bank\s+of\s+pakistan\b|\bsbp\b", re.IGNORECASE), "sbp"),
    (re.compile(r"\binternational\s+monetary\s+fund\b|\bimf\b", re.IGNORECASE), "imf"),
    (re.compile(r"\beuropean\s+central\s+bank\b|\becb\b", re.IGNORECASE), "ecb"),
    (re.compile(r"\bworld\s+health\s+organization\b|\bwho\b", re.IGNORECASE), "who"),
    (re.compile(r"\bunited\s+nations\b|\bu\.?n\.?\b", re.IGNORECASE), "un"),
    (re.compile(r"\bkhyber\s+pakhtunkhwa\b|\bkpk\b", re.IGNORECASE), "kpk"),
    (
        re.compile(r"\b(?:reduces|reduced|lowers|lowered|slashes|slashed|cuts)\b", re.IGNORECASE),
        "cut",
    ),
    (
        re.compile(r"\b(?:hikes|hiked|raises|raised|increases|increased)\b", re.IGNORECASE),
        "increase",
    ),
    (re.compile(r"\b(?:holds|held|keeps|kept|maintains|maintained)\b", re.IGNORECASE), "hold"),
)


def _canonical_feed_tokens(title: str, summary: str = "") -> tuple[set[str], set[str]]:
    def _expand(text: str) -> set[str]:
        normalized = text
        for pattern, canon in _FEED_SYNONYM_PATTERNS:
            normalized = pattern.sub(f" {canon} ", normalized)
        tokens = set(tokenize_terms(normalized))
        for _pattern, canon in _FEED_SYNONYM_PATTERNS:
            if re.search(rf"\b{re.escape(canon)}\b", normalized, re.IGNORECASE):
                tokens.add(canon)
        return tokens

    title_tokens = _expand(title)
    lead_summary = summary.split(".")[0][:220] if summary else ""
    combined_tokens = _expand(f"{title} {lead_summary}".strip()) if lead_summary else title_tokens
    return title_tokens, combined_tokens


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = sum(float(a) * float(a) for a in vec_a) ** 0.5
    norm_b = sum(float(b) * float(b) for b in vec_b) ** 0.5
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


def claim_due_source(
    db: Session,
    now: datetime,
    *,
    workspace_id: UUID | None = None,
    force_due: bool = False,
    exclude_source_ids: set[UUID] | None = None,
) -> FeedLease | None:
    eligible = [
        InformationSource.enabled.is_(True),
        or_(
            InformationSource.lease_expires_at.is_(None), InformationSource.lease_expires_at <= now
        ),
    ]
    if workspace_id is not None:
        eligible.append(InformationSource.workspace_id == workspace_id)
    if not force_due:
        eligible.append(InformationSource.next_poll_at <= now)
    if exclude_source_ids:
        eligible.append(InformationSource.id.notin_(exclude_source_ids))
    selected = db.scalar(
        select(InformationSource)
        .where(*eligible)
        .order_by(InformationSource.next_poll_at, InformationSource.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if selected is None:
        return None
    run_id = uuid4()
    acquired = db.execute(
        update(InformationSource)
        .where(InformationSource.id == selected.id, *eligible)
        .values(lease_token=run_id, lease_expires_at=now + _LEASE)
        .execution_options(synchronize_session=False)
    )
    if acquired.rowcount != 1:
        return None
    db.execute(
        update(IngestionRun)
        .where(IngestionRun.source_id == selected.id, IngestionRun.state == "processing")
        .values(state="failed", completed_at=now, failure_reason="Lease expired before commit")
    )
    db.add(IngestionRun(id=run_id, source_id=selected.id, state="processing", started_at=now))
    return FeedLease(run_id, selected.id, selected.url, selected.etag, selected.last_modified)


def _pick_event(
    db: Session,
    source: InformationSource,
    item: FeedItem,
    url_hash: str,
    now: datetime,
    *,
    sentence_embedder: object | None = None,
) -> IntelligenceEvent:
    workspace_id = source.workspace_id
    canonical = db.scalar(
        select(IntelligenceEvent)
        .join(IngestedReport, IngestedReport.event_id == IntelligenceEvent.id)
        .where(
            IntelligenceEvent.workspace_id == workspace_id,
            IngestedReport.workspace_id == workspace_id,
            IngestedReport.url_sha256 == url_hash,
        )
        .order_by(IntelligenceEvent.created_at)
        .limit(1)
    )
    if canonical is not None:
        return canonical

    event_time = item.published_at or now
    # Distinct items in one feed can describe separate incidents with nearly identical titles.
    already_reported_here = (
        select(IngestedReport.id)
        .where(
            IngestedReport.source_id == source.id,
            IngestedReport.event_id == IntelligenceEvent.id,
        )
        .exists()
    )
    candidates = list(
        db.scalars(
            select(IntelligenceEvent)
            .where(
                IntelligenceEvent.workspace_id == workspace_id,
                IntelligenceEvent.event_time.between(
                    event_time - _EVENT_WINDOW, event_time + _EVENT_WINDOW
                ),
                IntelligenceEvent.state.in_(("open", "investigating")),
                ~already_reported_here,
            )
            .order_by(IntelligenceEvent.updated_at.desc())
            .limit(100)
        )
    )
    title_tokens, combined_tokens = _canonical_feed_tokens(item.title, item.summary)
    item_ents = _extract_event_proper_entities(item.title)

    compatible: list[IntelligenceEvent] = []
    for event in candidates:
        if not has_conflicting_event_details(item.title, event.title):
            compatible.append(event)

    sem_scores: dict[UUID, float] = {}
    if (
        compatible
        and sentence_embedder is not None
        and hasattr(sentence_embedder, "is_available")
        and sentence_embedder.is_available()
        and hasattr(sentence_embedder, "embed_texts")
    ):
        try:
            shortlist = compatible[:24]
            vecs = sentence_embedder.embed_texts(
                [item.title, *(event.title for event in shortlist)]
            )
            if len(vecs) == len(shortlist) + 1:
                for event, e_vec in zip(shortlist, vecs[1:], strict=True):
                    sem_scores[event.id] = _cosine_similarity(vecs[0], e_vec)
        except Exception:
            sem_scores = {}

    best = None
    best_score = 0.0
    for event in compatible:
        other_tokens, _ = _canonical_feed_tokens(event.title)
        if not title_tokens or not other_tokens:
            continue
        common = title_tokens & other_tokens
        lead_common = combined_tokens & other_tokens
        shared_ents = item_ents & _extract_event_proper_entities(event.title)
        sem = sem_scores.get(event.id)

        jaccard = len(common) / len(title_tokens | other_tokens)
        overlap = len(common) / min(len(title_tokens), len(other_tokens))
        lead_overlap = len(lead_common) / min(len(combined_tokens), len(other_tokens))

        matched = False
        score = 0.0
        if len(common) >= 3 and (
            jaccard >= 0.42
            or (len(common) >= 4 and overlap >= 0.65)
            or (shared_ents and (jaccard >= 0.34 or overlap >= 0.58))
        ):
            matched = True
            score = max(jaccard, 0.85 * overlap)
        elif shared_ents and len(lead_common) >= 4 and lead_overlap >= 0.62:
            matched = True
            score = 0.78 * lead_overlap
        elif sem is not None and sem >= 0.72 and (len(lead_common) >= 2 or bool(shared_ents)):
            matched = True
            score = max(jaccard, sem * 0.90)

        if matched:
            if sem is not None:
                score = (0.60 * score) + (0.40 * sem)
            if score > best_score:
                best, best_score = event, score
    if best is not None:
        return best
    event = IntelligenceEvent(
        workspace_id=workspace_id,
        title=item.title,
        event_time=event_time,
        created_at=now,
        updated_at=now,
    )
    db.add(event)
    db.flush()
    return event


def _persist_item(
    db: Session,
    source: InformationSource,
    item: FeedItem,
    now: datetime,
    watches: list[WatchRule],
    *,
    sentence_embedder: object | None = None,
) -> str | None:
    url_hash = hashlib.sha256(news_url_key(item.url).encode("utf-8")).hexdigest()
    report = db.scalar(
        select(IngestedReport).where(
            IngestedReport.source_id == source.id,
            IngestedReport.url_sha256 == url_hash,
        )
    )
    content = f"{item.title}\n{item.summary}\n{item.published_at or ''}"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if report is not None:
        report.last_seen_at = now
        if report.content_sha256 == digest:
            return None
        event = db.get(IntelligenceEvent, report.event_id)
        assert event is not None
        action = "updated"
    else:
        event = _pick_event(db, source, item, url_hash, now, sentence_embedder=sentence_embedder)
        report = IngestedReport(
            workspace_id=source.workspace_id,
            source_id=source.id,
            event_id=event.id,
            url=item.url,
            url_sha256=url_hash,
            first_seen_at=now,
            last_seen_at=now,
        )
        db.add(report)
        action = "reported"
    report.title = item.title
    report.summary = item.summary
    report.content_sha256 = digest
    report.published_at = item.published_at
    event.updated_at = now
    db.flush()
    db.add(
        EventTimelineEntry(
            event_id=event.id,
            report_id=report.id,
            action=action,
            title=item.title,
            summary=item.summary,
            published_at=item.published_at,
            recorded_at=now,
        )
    )
    if watches:
        track_watch_matches(db, report, watches, now)
    return action


def track_watch_matches(
    db: Session, report: IngestedReport, watches: list[WatchRule], now: datetime
) -> None:
    observed = set(re.findall(r"\w+", f"{report.title} {report.summary}".casefold()))
    for rule in watches:
        terms = set(re.findall(r"\w+", rule.keywords.casefold()))
        if not terms or not terms <= observed:
            continue
        alert = db.scalar(
            select(IntelligenceAlert).where(
                IntelligenceAlert.rule_id == rule.id,
                IntelligenceAlert.event_id == report.event_id,
                IntelligenceAlert.workspace_id == report.workspace_id,
            )
        )
        if alert is None:
            alert = IntelligenceAlert(
                workspace_id=report.workspace_id,
                rule_id=rule.id,
                event_id=report.event_id,
                first_matched_at=now,
            )
            db.add(alert)
        alert.report_id = report.id
        alert.matched_terms = ", ".join(sorted(terms))[:200]
        alert.priority = rule.priority
        alert.last_matched_at = now


def _read_feed(lease: FeedLease) -> tuple[list[FeedItem] | None, httpx.Headers]:
    headers = {"User-Agent": "SentinelIQ-ApprovedFeeds/1.0"}
    if lease.etag:
        headers["If-None-Match"] = lease.etag
    if lease.last_modified:
        headers["If-Modified-Since"] = lease.last_modified
    with httpx.Client(
        transport=PublicHTTPTransport(timeout_seconds=12, max_body_bytes=1024 * 1024),
        trust_env=False,
        follow_redirects=False,
    ) as client:
        response = client.get(lease.url, headers=headers)
    if response.status_code == 304:
        return None, response.headers
    response.raise_for_status()
    return parse_feed(response.content, lease.url), response.headers


def _safe_validator(value: str | None) -> str | None:
    if not value or len(value) > 255 or any(ord(char) < 32 or not char.isascii() for char in value):
        return None
    return value


def _execute_leased_poll(
    settings: Settings,
    lease: FeedLease,
    *,
    sentence_embedder: object | None = None,
) -> tuple[bool, int, int]:
    """Fetch, parse, and persist one leased feed; return (succeeded, added, updated)."""
    failure = None
    try:
        items, response_headers = _read_feed(lease)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        failure = (
            f"HTTP {exc.response.status_code}"
            if isinstance(exc, httpx.HTTPStatusError)
            else type(exc).__name__
        )
        items = []
        response_headers = (
            exc.response.headers if isinstance(exc, httpx.HTTPStatusError) else httpx.Headers()
        )

    now = utc_now()
    added = 0
    updated = 0
    succeeded = False
    with session_scope(settings) as db:
        source = db.scalar(
            select(InformationSource)
            .where(
                InformationSource.id == lease.source_id,
                InformationSource.lease_token == lease.run_id,
                InformationSource.lease_expires_at > now,
            )
            .with_for_update()
        )
        if source is None:
            return False, 0, 0
        run = db.get(IngestionRun, lease.run_id)
        assert run is not None
        if not source.enabled:
            failure = "Source paused before commit"
        if failure:
            source.failure_count += 1
            source.last_error = failure
            delay = min(86400, source.interval_seconds * 2 ** min(source.failure_count, 8))
            retry_after = response_headers.get("retry-after", "")
            if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) <= 8:
                delay = min(86400, max(delay, int(retry_after)))
            run.state, run.failure_reason = "failed", failure
        else:
            # Serialize event assignment for concurrent feed completions in the same workspace.
            db.scalar(
                select(Workspace.id).where(Workspace.id == source.workspace_id).with_for_update()
            )
            watches = list(
                db.scalars(
                    select(WatchRule).where(
                        WatchRule.workspace_id == source.workspace_id, WatchRule.enabled.is_(True)
                    )
                )
            )
            for item in items or ():
                action = _persist_item(
                    db, source, item, now, watches, sentence_embedder=sentence_embedder
                )
                if action == "reported":
                    run.reports_added += 1
                    added += 1
                elif action == "updated":
                    run.reports_changed += 1
                    updated += 1
            if items is not None:
                source.etag = _safe_validator(response_headers.get("etag"))
                source.last_modified = _safe_validator(response_headers.get("last-modified"))
            source.last_success_at = now
            source.failure_count, source.last_error = 0, None
            delay, run.state = source.interval_seconds, "completed"
            succeeded = True
        source.next_poll_at = now + timedelta(seconds=delay)
        source.lease_token = source.lease_expires_at = None
        run.completed_at = now
    return succeeded, added, updated


def ingest_next_source(settings: Settings) -> bool:
    """Run one bounded feed poll, committing results only for the active lease holder."""
    with session_scope(settings) as db:
        lease = claim_due_source(db, utc_now())
    if lease is None:
        return False
    _execute_leased_poll(settings, lease)
    return True


def ingest_workspace_sources(
    settings: Settings,
    workspace_id: UUID,
    *,
    max_sources: int = 8,
    force_due: bool = True,
    sentence_embedder: object | None = None,
) -> dict[str, int]:
    """Poll active feeds in one workspace on demand and return ingestion counters."""
    polled = 0
    succeeded = 0
    failed = 0
    added = 0
    updated = 0
    seen_sources: set[UUID] = set()
    for _ in range(max(1, max_sources)):
        with session_scope(settings) as db:
            lease = claim_due_source(
                db,
                utc_now(),
                workspace_id=workspace_id,
                force_due=force_due,
                exclude_source_ids=seen_sources or None,
            )
        if lease is None:
            break
        seen_sources.add(lease.source_id)
        polled += 1
        ok, new_reports, changed_reports = _execute_leased_poll(
            settings,
            lease,
            sentence_embedder=sentence_embedder,
        )
        if ok:
            succeeded += 1
        else:
            failed += 1
        added += new_reports
        updated += changed_reports
    return {
        "polled_sources": polled,
        "succeeded_sources": succeeded,
        "failed_sources": failed,
        "reports_added": added,
        "reports_updated": updated,
    }


def register_pakistani_sources(
    db: Session,
    workspace_id: UUID,
    *,
    interval_seconds: int = 900,
    include_urdu: bool = False,
) -> list[InformationSource]:
    """Idempotently register all curated Pakistani news channel feeds for a workspace."""
    db.scalar(select(Workspace.id).where(Workspace.id == workspace_id).with_for_update())
    existing_urls = set(
        db.scalars(
            select(InformationSource.url).where(InformationSource.workspace_id == workspace_id)
        )
    )
    now = utc_now()
    created: list[InformationSource] = []
    for channel in PAKISTANI_NEWS_CHANNELS:
        if not channel.listing_urls:
            continue
        if not include_urdu and channel.language != "en":
            continue
        feed_url = channel.listing_urls[0]
        if feed_url in existing_urls:
            continue
        source = InformationSource(
            workspace_id=workspace_id,
            name=channel.name,
            url=feed_url,
            permission_note=f"Curated Pakistani news channel feed ({channel.domain}).",
            interval_seconds=max(300, min(86400, interval_seconds)),
            next_poll_at=now,
        )
        db.add(source)
        created.append(source)
        existing_urls.add(feed_url)
    if created:
        db.flush()
    return created
