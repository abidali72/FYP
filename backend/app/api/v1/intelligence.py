"""Workspace source registration and persistent event investigation."""

import re
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppError
from app.db.audit import audit
from app.db.intelligence_models import (
    EventTimelineEntry,
    InformationSource,
    IngestedReport,
    IntelligenceAlert,
    IntelligenceEvent,
    WatchRule,
)
from app.db.models import Workspace, WorkspaceMembership
from app.db.session import session_scope
from app.dependencies.access import AccountIDDep
from app.dependencies.settings import SettingsDep
from app.services.accounts import access_denied, require_manager, workspace_not_found
from app.services.ingestion import ingest_workspace_sources, register_pakistani_sources
from app.services.news_scraper import PAKISTANI_NEWS_CHANNELS
from app.services.url_fetcher import validate_and_normalize_url
from app.utils.datetime import utc_now
from shared.contracts.enums import ErrorCode


def no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(
    prefix="/workspaces/{workspace_id}/intelligence", dependencies=[Depends(no_store)]
)
EventState = Literal["open", "investigating", "resolved", "dismissed"]
AlertPriority = Literal["low", "normal", "high"]
PageOffset = Annotated[int, Query(ge=0, le=10000)]
MAX_WATCH_RULES = 100


class SourceCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(min_length=2, max_length=120)
    url: str = Field(max_length=2048)
    permission_note: str = Field(min_length=10, max_length=500)
    interval_seconds: int = Field(default=900, ge=300, le=86400)

    @field_validator("name", "permission_note")
    @classmethod
    def reject_controls(cls, value: str) -> str:
        if any(ord(char) < 32 for char in value):
            raise ValueError("Source metadata cannot contain control characters.")
        return value


class FeedSource(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    url: str
    permission_note: str
    interval_seconds: int
    enabled: bool
    next_poll_at: datetime
    last_success_at: datetime | None
    failure_count: int
    last_error: str | None


class SourceStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class PakistaniSourcesSeedResult(BaseModel):
    added_count: int
    total_curated: int
    sources: list[FeedSource]


class FeedPollResult(BaseModel):
    polled_sources: int
    succeeded_sources: int
    failed_sources: int
    reports_added: int
    reports_updated: int


class EventStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: EventState


class EventSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    state: EventState
    event_time: datetime
    created_at: datetime
    updated_at: datetime


class ReportEvidence(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    url: str
    title: str
    summary: str
    published_at: datetime | None
    first_seen_at: datetime
    last_seen_at: datetime
    source_name: str


class TimelineRevision(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    report_id: UUID
    action: Literal["reported", "updated"]
    title: str
    summary: str
    published_at: datetime | None
    recorded_at: datetime


class EventInvestigation(BaseModel):
    event: EventSummary
    reports: list[ReportEvidence]
    timeline: list[TimelineRevision]
    report_count: int
    revision_count: int


class WatchCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(min_length=2, max_length=120)
    keywords: str = Field(min_length=2, max_length=200)
    priority: AlertPriority = "normal"

    @field_validator("name", "keywords")
    @classmethod
    def validate_watch_text(cls, value: str) -> str:
        if any(ord(char) < 32 for char in value) or not re.search(r"\w", value):
            raise ValueError("Enter text containing letters or numbers and no control characters.")
        return value


class WatchSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    keywords: str
    priority: AlertPriority
    enabled: bool


class AlertSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    rule_id: UUID
    event_id: UUID
    report_id: UUID
    matched_terms: str
    priority: AlertPriority
    first_matched_at: datetime
    last_matched_at: datetime
    acknowledged_at: datetime | None


@router.get("/watches", response_model=list[WatchSummary])
def list_watches(
    workspace_id: UUID, account_id: AccountIDDep, settings: SettingsDep
) -> list[WatchSummary]:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id)
        rows = db.scalars(
            select(WatchRule)
            .where(WatchRule.workspace_id == workspace_id)
            .order_by(WatchRule.name, WatchRule.id)
        )
        return [WatchSummary.model_validate(item) for item in rows]


@router.post("/watches", response_model=WatchSummary, status_code=201)
def create_watch(
    workspace_id: UUID, payload: WatchCreate, account_id: AccountIDDep, settings: SettingsDep
) -> WatchSummary:
    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)
        db.scalar(select(Workspace.id).where(Workspace.id == workspace_id).with_for_update())
        count = db.scalar(select(func.count()).where(WatchRule.workspace_id == workspace_id))
        if count is not None and count >= MAX_WATCH_RULES:
            raise AppError(
                error_code=ErrorCode.CONFLICT,
                status_code=409,
                message="This workspace has reached its watch rule limit.",
            )
        rule = WatchRule(workspace_id=workspace_id, **payload.model_dump())
        db.add(rule)
        try:
            db.flush()
        except IntegrityError as exc:
            raise AppError(
                error_code=ErrorCode.CONFLICT,
                status_code=409,
                message="A watch rule with this name already exists.",
            ) from exc
        audit(
            db, "watch.created", actor_id=account_id, workspace_id=workspace_id, target_id=rule.id
        )
        return WatchSummary.model_validate(rule)


@router.patch("/watches/{rule_id}", response_model=WatchSummary)
def set_watch_status(
    workspace_id: UUID,
    rule_id: UUID,
    payload: SourceStatus,
    account_id: AccountIDDep,
    settings: SettingsDep,
) -> WatchSummary:
    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)
        rule = db.scalar(
            select(WatchRule)
            .where(WatchRule.workspace_id == workspace_id, WatchRule.id == rule_id)
            .with_for_update()
        )
        if rule is None:
            raise AppError(
                error_code=ErrorCode.ANALYSIS_NOT_FOUND, status_code=404, message="Watch not found."
            )
        if payload.enabled != rule.enabled:
            rule.enabled = payload.enabled
            audit(
                db,
                "watch.resumed" if rule.enabled else "watch.paused",
                actor_id=account_id,
                workspace_id=workspace_id,
                target_id=rule.id,
            )
        return WatchSummary.model_validate(rule)


@router.get("/alerts", response_model=list[AlertSummary])
def list_alerts(
    workspace_id: UUID, account_id: AccountIDDep, settings: SettingsDep, offset: PageOffset = 0
) -> list[AlertSummary]:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id)
        rows = db.scalars(
            select(IntelligenceAlert)
            .where(IntelligenceAlert.workspace_id == workspace_id)
            .order_by(IntelligenceAlert.last_matched_at.desc(), IntelligenceAlert.id)
            .offset(offset)
            .limit(50)
        )
        return [AlertSummary.model_validate(item) for item in rows]


@router.post("/alerts/{alert_id}/acknowledge", response_model=AlertSummary)
def acknowledge_alert(
    workspace_id: UUID, alert_id: UUID, account_id: AccountIDDep, settings: SettingsDep
) -> AlertSummary:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id, writable=True)
        alert = db.scalar(
            select(IntelligenceAlert)
            .where(IntelligenceAlert.workspace_id == workspace_id, IntelligenceAlert.id == alert_id)
            .with_for_update()
        )
        if alert is None:
            raise AppError(
                error_code=ErrorCode.ANALYSIS_NOT_FOUND, status_code=404, message="Alert not found."
            )
        if alert.acknowledged_at is None:
            alert.acknowledged_at, alert.acknowledged_by = utc_now(), account_id
            audit(
                db,
                "alert.acknowledged",
                actor_id=account_id,
                workspace_id=workspace_id,
                target_id=alert.id,
            )
        return AlertSummary.model_validate(alert)


def require_workspace(
    db: Session, workspace_id: UUID, account_id: UUID, *, writable: bool = False
) -> WorkspaceMembership:
    membership = db.get(WorkspaceMembership, (workspace_id, account_id))
    if membership is None:
        raise workspace_not_found()
    if writable and membership.role == "viewer":
        raise access_denied()
    return membership


def _get_event(db: Session, workspace_id: UUID, event_id: UUID) -> IntelligenceEvent:
    event = db.scalar(
        select(IntelligenceEvent).where(
            IntelligenceEvent.workspace_id == workspace_id, IntelligenceEvent.id == event_id
        )
    )
    if event is None:
        raise AppError(
            error_code=ErrorCode.ANALYSIS_NOT_FOUND, status_code=404, message="Event not found."
        )
    return event


@router.get("/sources", response_model=list[FeedSource])
def list_sources(
    workspace_id: UUID, account_id: AccountIDDep, settings: SettingsDep, offset: PageOffset = 0
) -> list[FeedSource]:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id)
        rows = db.scalars(
            select(InformationSource)
            .where(InformationSource.workspace_id == workspace_id)
            .order_by(InformationSource.name, InformationSource.id)
            .offset(offset)
            .limit(50)
        )
        return [FeedSource.model_validate(item) for item in rows]


@router.post("/sources", response_model=FeedSource, status_code=201)
def register_source(
    workspace_id: UUID, payload: SourceCreate, account_id: AccountIDDep, settings: SettingsDep
) -> FeedSource:
    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)
    url = str(httpx.URL(validate_and_normalize_url(payload.url)))
    if len(url) > 2048:
        raise AppError(
            error_code=ErrorCode.VALIDATION_ERROR, status_code=422, message="Feed URL is too long."
        )
    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)
        source = InformationSource(
            workspace_id=workspace_id,
            name=payload.name,
            url=url,
            permission_note=payload.permission_note,
            interval_seconds=payload.interval_seconds,
            next_poll_at=utc_now(),
        )
        db.add(source)
        try:
            db.flush()
        except IntegrityError as exc:
            raise AppError(
                error_code=ErrorCode.CONFLICT,
                status_code=409,
                message="This feed is already configured in the workspace.",
            ) from exc
        audit(
            db,
            "source.registered",
            actor_id=account_id,
            workspace_id=workspace_id,
            target_id=source.id,
        )
        return FeedSource.model_validate(source)


@router.post("/sources/pakistan", response_model=PakistaniSourcesSeedResult)
def register_pakistani_feeds(
    workspace_id: UUID, account_id: AccountIDDep, settings: SettingsDep
) -> PakistaniSourcesSeedResult:
    """Idempotently register all curated Pakistani news channel feeds in this workspace."""
    curated_total = sum(
        1
        for channel in PAKISTANI_NEWS_CHANNELS
        if channel.listing_urls and channel.language == "en"
    )
    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)
        added = register_pakistani_sources(db, workspace_id)
        if added:
            audit(
                db,
                "source.pakistani_pack_registered",
                actor_id=account_id,
                workspace_id=workspace_id,
                target_id=workspace_id,
            )
        return PakistaniSourcesSeedResult(
            added_count=len(added),
            total_curated=curated_total,
            sources=[FeedSource.model_validate(source) for source in added],
        )


@router.post("/poll", response_model=FeedPollResult)
def poll_workspace_feeds(
    workspace_id: UUID, account_id: AccountIDDep, settings: SettingsDep
) -> FeedPollResult:
    """Poll active feeds in this workspace on demand so event desk stays current."""
    from app.dependencies import services as service_deps

    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)

    cached_emb = getattr(service_deps, "_cached_sentence_embedder", None)
    sentence_embedder = cached_emb[1] if isinstance(cached_emb, tuple) else None
    result = ingest_workspace_sources(
        settings,
        workspace_id,
        max_sources=10,
        force_due=True,
        sentence_embedder=sentence_embedder,
    )
    if result["polled_sources"] > 0:
        with session_scope(settings) as db:
            audit(
                db,
                "source.polled",
                actor_id=account_id,
                workspace_id=workspace_id,
                target_id=workspace_id,
            )
    return FeedPollResult(**result)


@router.patch("/sources/{source_id}", response_model=FeedSource)
def set_source_status(
    workspace_id: UUID,
    source_id: UUID,
    payload: SourceStatus,
    account_id: AccountIDDep,
    settings: SettingsDep,
) -> FeedSource:
    with session_scope(settings) as db:
        require_manager(db, workspace_id, account_id)
        source = db.scalar(
            select(InformationSource)
            .where(
                InformationSource.workspace_id == workspace_id, InformationSource.id == source_id
            )
            .with_for_update()
        )
        if source is None:
            raise AppError(
                error_code=ErrorCode.ANALYSIS_NOT_FOUND, status_code=404, message="Feed not found."
            )
        if source.enabled != payload.enabled:
            source.enabled = payload.enabled
            if source.enabled:
                source.next_poll_at = utc_now()
            audit(
                db,
                "source.resumed" if source.enabled else "source.paused",
                actor_id=account_id,
                workspace_id=workspace_id,
                target_id=source.id,
            )
        return FeedSource.model_validate(source)


@router.get("/events", response_model=list[EventSummary])
def list_events(
    workspace_id: UUID, account_id: AccountIDDep, settings: SettingsDep, offset: PageOffset = 0
) -> list[EventSummary]:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id)
        rows = db.scalars(
            select(IntelligenceEvent)
            .where(IntelligenceEvent.workspace_id == workspace_id)
            .order_by(IntelligenceEvent.updated_at.desc(), IntelligenceEvent.id)
            .offset(offset)
            .limit(50)
        )
        return [EventSummary.model_validate(item) for item in rows]


@router.get("/events/{event_id}", response_model=EventInvestigation)
def event_investigation(
    workspace_id: UUID,
    event_id: UUID,
    account_id: AccountIDDep,
    settings: SettingsDep,
    report_offset: PageOffset = 0,
    revision_offset: PageOffset = 0,
) -> EventInvestigation:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id)
        event = _get_event(db, workspace_id, event_id)
        reports = db.execute(
            select(IngestedReport, InformationSource.name)
            .join(InformationSource, InformationSource.id == IngestedReport.source_id)
            .where(
                IngestedReport.event_id == event.id,
                IngestedReport.workspace_id == workspace_id,
                InformationSource.workspace_id == workspace_id,
            )
            .order_by(IngestedReport.first_seen_at.desc(), IngestedReport.id)
            .offset(report_offset)
            .limit(50)
        )
        revisions = db.scalars(
            select(EventTimelineEntry)
            .where(EventTimelineEntry.event_id == event.id)
            .order_by(EventTimelineEntry.recorded_at.desc(), EventTimelineEntry.id)
            .offset(revision_offset)
            .limit(50)
        )
        return EventInvestigation(
            event=EventSummary.model_validate(event),
            reports=[
                ReportEvidence(
                    id=report.id,
                    url=report.url,
                    title=report.title,
                    summary=report.summary,
                    published_at=report.published_at,
                    first_seen_at=report.first_seen_at,
                    last_seen_at=report.last_seen_at,
                    source_name=source_name,
                )
                for report, source_name in reports
            ],
            timeline=[TimelineRevision.model_validate(revision) for revision in revisions],
            report_count=db.scalar(
                select(func.count(IngestedReport.id)).where(
                    IngestedReport.event_id == event.id, IngestedReport.workspace_id == workspace_id
                )
            )
            or 0,
            revision_count=db.scalar(
                select(func.count(EventTimelineEntry.id)).where(
                    EventTimelineEntry.event_id == event.id
                )
            )
            or 0,
        )


@router.patch("/events/{event_id}", response_model=EventSummary)
def update_investigation(
    workspace_id: UUID,
    event_id: UUID,
    payload: EventStatus,
    account_id: AccountIDDep,
    settings: SettingsDep,
) -> EventSummary:
    with session_scope(settings) as db:
        require_workspace(db, workspace_id, account_id, writable=True)
        event = _get_event(db, workspace_id, event_id)
        if event.state != payload.state:
            event.state, event.updated_at = payload.state, utc_now()
            audit(
                db,
                f"event.{payload.state}",
                actor_id=account_id,
                workspace_id=workspace_id,
                target_id=event.id,
            )
        return EventSummary.model_validate(event)
