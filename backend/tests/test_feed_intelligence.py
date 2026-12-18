"""Feed leases, report revisions and workspace event security."""

from datetime import timedelta
from pathlib import Path
from uuid import UUID

import httpx
from app.core.config import Settings
from app.db.intelligence_models import InformationSource, IngestionRun
from app.db.models import AccessAudit, Account, Base, WorkspaceMembership
from app.db.session import dispose_engine, get_engine, session_scope
from app.main import create_app
from app.services import ingestion
from app.services.news_scraper import PAKISTANI_NEWS_CHANNELS
from app.services.url_fetcher import validate_and_normalize_url
from app.utils.datetime import utc_now
from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from sqlalchemy import select


def _feed(summary: str, link: str) -> bytes:
    return (
        "<rss><channel><item>"
        "<title>Capital district flood response bulletin</title>"
        f"<description>{summary}</description>"
        f"<link>{link}</link>"
        "<pubDate>Mon, 07 Dec 2026 08:00:00 GMT</pubDate>"
        "</item></channel></rss>"
    ).encode()


def _new_account(client: TestClient, email: str) -> str:
    created = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "Large unique password for this fixture",
            "workspace": {"name": "Incident desk"},
        },
    )
    assert created.status_code == 201
    return created.json()["workspaces"][0]["id"]


def test_workspace_feed_polls_and_records_stable_event_revisions(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'feed.db'}",
        verify_model_checksums_on_startup=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(get_engine(settings))
    monkeypatch.setattr("app.api.v1.intelligence.validate_and_normalize_url", lambda value: value)
    first = "https://news.example/story"
    later = first + "?utm_campaign=example"
    responses = iter(
        [
            (_feed("Two road closures", first), httpx.Headers({"ETag": '"one"'})),
            (_feed("Two road closures", later), httpx.Headers()),
            (_feed("Two road closures and a repair site", later), httpx.Headers({"ETag": '"two"'})),
            (_feed("A separate closure", "https://news.example/another-story"), httpx.Headers()),
        ]
    )

    def read_feed(lease: ingestion.FeedLease):
        body, headers = next(responses)
        return ingestion.parse_feed(body, lease.url), headers

    monkeypatch.setattr(ingestion, "_read_feed", read_feed)
    try:
        with TestClient(app) as analyst, TestClient(app) as outsider:
            workspace = _new_account(analyst, "desk@example.org")
            _new_account(outsider, "outsider@example.org")
            base = f"/api/v1/workspaces/{workspace}/intelligence"
            assert outsider.get(f"{base}/events").status_code == 404
            assert outsider.get(f"{base}/sources").status_code == 404
            assert outsider.get(f"{base}/alerts").status_code == 404
            assert outsider.get(f"{base}/watches").status_code == 404
            watch = analyst.post(
                f"{base}/watches",
                json={"name": "Flood response", "keywords": "Flood response", "priority": "high"},
            )
            assert watch.status_code == 201, watch.text
            assert (
                analyst.post(
                    f"{base}/watches", json={"name": "Ineligible", "keywords": "!!"}
                ).status_code
                == 422
            )
            watch_id = watch.json()["id"]
            source = analyst.post(
                f"{base}/sources",
                json={
                    "name": "Bulletins",
                    "url": "https://news.example/feed",
                    "permission_note": "Approved fixture feed for this test.",
                    "interval_seconds": 300,
                },
            )
            assert source.status_code == 201, source.text
            source_id = UUID(source.json()["id"])
            assert ingestion.ingest_next_source(settings)
            assert not ingestion.ingest_next_source(settings)
            events = analyst.get(f"{base}/events").json()
            assert len(events) == 1
            event_url = f"{base}/events/{events[0]['id']}"
            assert outsider.get(event_url).status_code == 404
            created = analyst.get(event_url).json()
            assert created["report_count"] == created["revision_count"] == 1
            assert created["reports"][0]["url"] == first
            assert created["reports"][0]["source_name"] == "Bulletins"
            alerts = analyst.get(f"{base}/alerts").json()
            assert len(alerts) == 1
            assert alerts[0]["rule_id"] == watch_id
            assert alerts[0]["event_id"] == events[0]["id"]
            assert alerts[0]["report_id"] == created["reports"][0]["id"]
            assert alerts[0]["priority"] == "high"
            acknowledge = f"{base}/alerts/{alerts[0]['id']}/acknowledge"
            assert outsider.post(acknowledge).status_code == 404

            for _ in range(2):
                with session_scope(settings) as db:
                    record = db.get(InformationSource, source_id)
                    assert record is not None
                    record.next_poll_at = utc_now() - timedelta(seconds=1)
                assert ingestion.ingest_next_source(settings)
            updated = analyst.get(event_url).json()
            assert updated["report_count"] == 1
            assert updated["revision_count"] == 2
            assert {revision["summary"] for revision in updated["timeline"]} == {
                "Two road closures",
                "Two road closures and a repair site",
            }
            after = analyst.get(f"{base}/alerts").json()
            assert [item["id"] for item in after] == [alerts[0]["id"]]
            acknowledged = analyst.post(acknowledge).json()["acknowledged_at"]
            assert acknowledged
            assert analyst.post(acknowledge).json()["acknowledged_at"] == acknowledged
            paused = analyst.patch(f"{base}/watches/{watch_id}", json={"enabled": False})
            assert paused.status_code == 200
            assert paused.json()["enabled"] is False
            with session_scope(settings) as db:
                record = db.get(InformationSource, source_id)
                assert record is not None
                record.next_poll_at = utc_now() - timedelta(seconds=1)
            assert ingestion.ingest_next_source(settings)
            events = analyst.get(f"{base}/events").json()
            assert len(events) == 2
            assert len(analyst.get(f"{base}/alerts").json()) == 1
            assert (
                analyst.patch(event_url, json={"state": "investigating"}).json()["state"]
                == "investigating"
            )
            assert (
                analyst.patch(f"{base}/sources/{source_id}", json={"enabled": False}).json()[
                    "enabled"
                ]
                is False
            )
            assert not ingestion.ingest_next_source(settings)
            with session_scope(settings) as db:
                totals = {
                    (row.reports_added, row.reports_changed)
                    for row in db.scalars(select(IngestionRun))
                }
                assert totals == {(1, 0), (0, 0), (0, 1)}
                actions = list(db.scalars(select(AccessAudit.action)))
                assert actions.count("alert.acknowledged") == 1
                assert "watch.paused" in actions
    finally:
        dispose_engine()


def test_atom_retains_provenance_and_skips_non_article_links() -> None:
    payload = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <link rel="self" href="https://official.example/feed/17"/>
    <link href="/announcements/17"/>
    <title>Emergency closure update</title><summary>Water line repair</summary>
    <updated>2026-12-07T08:00:00Z</updated></entry></feed>"""
    result = ingestion.parse_feed(payload, "https://official.example/feed")
    assert len(result) == 1
    assert result[0].url == "https://official.example/announcements/17"
    assert result[0].published_at is not None


def test_parse_sitemap_and_cluster_cross_channel_pakistani_reports(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    sitemap_payload = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
            xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
      <url>
        <loc>https://www.24newshd.tv/12-Dec-2026/pakistan-approves-imf-disbursement-for-economy</loc>
        <lastmod>2026-12-12T10:00:00Z</lastmod>
      </url>
      <url>
        <loc>https://dunyanews.tv/ur/99</loc>
        <news:news>
          <news:language>ur</news:language>
          <news:title>Skipped Urdu Entry</news:title>
        </news:news>
      </url>
    </urlset>"""
    parsed = ingestion.parse_feed(sitemap_payload, "https://www.24newshd.tv/sitemap_news.xml")
    assert len(parsed) == 1
    assert parsed[0].title == "Pakistan approves imf disbursement for economy"

    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'pk_feed.db'}",
        verify_model_checksums_on_startup=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(get_engine(settings))
    monkeypatch.setattr("app.api.v1.intelligence.validate_and_normalize_url", lambda value: value)

    dawn_rss = (
        b"<rss><channel><item>"
        b"<title>Pakistan approves IMF economic review disbursement in Islamabad</title>"
        b"<description>Officials confirmed the agreement.</description>"
        b"<link>https://www.dawn.com/news/2050001/imf-review</link>"
        b"<pubDate>Sat, 12 Dec 2026 09:00:00 GMT</pubDate>"
        b"</item></channel></rss>"
    )
    geo_rss = (
        b"<rss><channel><item>"
        b"<title>IMF economic review disbursement approved by Pakistan officials</title>"
        b"<description>Islamabad ratified the disbursement package.</description>"
        b"<link>https://www.geo.tv/latest/701001-imf-review</link>"
        b"<pubDate>Sat, 12 Dec 2026 09:30:00 GMT</pubDate>"
        b"</item></channel></rss>"
    )
    feeds_by_url = {
        "https://www.dawn.com/feeds/pakistan": dawn_rss,
        "https://www.geo.tv/rss/1/1": geo_rss,
    }
    monkeypatch.setattr(
        ingestion,
        "_read_feed",
        lambda lease: (ingestion.parse_feed(feeds_by_url[lease.url], lease.url), httpx.Headers()),
    )

    try:
        with TestClient(app) as analyst:
            workspace_id = UUID(_new_account(analyst, "pk-desk@example.org"))
            base = f"/api/v1/workspaces/{workspace_id}/intelligence"
            analyst.post(
                f"{base}/sources",
                json={
                    "name": "Dawn",
                    "url": "https://www.dawn.com/feeds/pakistan",
                    "permission_note": "Approved Pakistani news feed for test.",
                    "interval_seconds": 300,
                },
            )
            analyst.post(
                f"{base}/sources",
                json={
                    "name": "Geo News",
                    "url": "https://www.geo.tv/rss/1/1",
                    "permission_note": "Approved Pakistani news feed for test.",
                    "interval_seconds": 300,
                },
            )
            assert ingestion.ingest_next_source(settings)
            assert ingestion.ingest_next_source(settings)

            events = analyst.get(f"{base}/events").json()
            assert len(events) == 1
            detail = analyst.get(f"{base}/events/{events[0]['id']}").json()
            assert detail["report_count"] == 2
            assert {r["source_name"] for r in detail["reports"]} == {"Dawn", "Geo News"}

            with session_scope(settings) as db:
                added = ingestion.register_pakistani_sources(db, workspace_id)
                assert len(added) >= 15
                assert ingestion.register_pakistani_sources(db, workspace_id) == []
    finally:
        dispose_engine()


def test_pakistani_channels_pack_endpoint_permissions_and_idempotency(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'pk_pack.db'}",
        verify_model_checksums_on_startup=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(get_engine(settings))
    expected_total = sum(
        1 for ch in PAKISTANI_NEWS_CHANNELS if ch.listing_urls and ch.language == "en"
    )

    try:
        with TestClient(app) as manager, TestClient(app) as outsider, TestClient(app) as viewer:
            workspace_id = UUID(_new_account(manager, "owner-pk@example.org"))
            _new_account(outsider, "outsider-pk@example.org")
            _new_account(viewer, "viewer-pk@example.org")
            with session_scope(settings) as db:
                viewer_id = db.scalar(
                    select(Account.id).where(Account.email == "viewer-pk@example.org")
                )
                assert viewer_id is not None
                db.add(
                    WorkspaceMembership(
                        workspace_id=workspace_id,
                        account_id=viewer_id,
                        role="viewer",
                    )
                )

            endpoint = f"/api/v1/workspaces/{workspace_id}/intelligence/sources/pakistan"
            assert outsider.post(endpoint).status_code == 404
            assert viewer.post(endpoint).status_code == 403

            first = manager.post(endpoint)
            assert first.status_code == 200, first.text
            body = first.json()
            assert body["added_count"] == expected_total
            assert body["total_curated"] == expected_total
            assert len(body["sources"]) == expected_total

            listed = manager.get(f"/api/v1/workspaces/{workspace_id}/intelligence/sources").json()
            assert len(listed) == expected_total

            second = manager.post(endpoint)
            assert second.status_code == 200
            assert second.json()["added_count"] == 0
            assert second.json()["sources"] == []

            with session_scope(settings) as db:
                actions = list(db.scalars(select(AccessAudit.action)))
                assert actions.count("source.pakistani_pack_registered") == 1
    finally:
        dispose_engine()


def test_workspace_poll_endpoint_ingests_due_feeds_and_groups_acronym_events(
    tmp_path: Path, monkeypatch
) -> None:
    """POST /workspaces/{id}/intelligence/poll ingests active feeds and groups SBP/full names."""
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'poll_pack.db'}",
        verify_model_checksums_on_startup=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(get_engine(settings))

    dawn_rss = (
        b"<rss><channel><item>"
        b"<title>SBP cuts policy rate by 100 basis points in Karachi review</title>"
        b"<description>The State Bank of Pakistan announced a 100 bps reduction.</description>"
        b"<link>https://www.dawn.com/news/9001/sbp-rate</link>"
        b"<pubDate>Sat, 12 Dec 2026 09:00:00 GMT</pubDate>"
        b"</item></channel></rss>"
    )
    geo_rss = (
        b"<rss><channel><item>"
        b"<title>State Bank of Pakistan reduces key policy rate in Karachi</title>"
        b"<description>Analysts welcomed the central bank easing cycle.</description>"
        b"<link>https://www.geo.tv/latest/9002-sbp-rate</link>"
        b"<pubDate>Sat, 12 Dec 2026 10:00:00 GMT</pubDate>"
        b"</item></channel></rss>"
    )
    feeds = {
        "https://www.dawn.com/feeds/business": dawn_rss,
        "https://www.geo.tv/rss/1/2": geo_rss,
    }

    # Run the real URL policy against a fixed public address without external DNS.
    def resolve_feed(host: str, port: int):
        assert host in {"www.dawn.com", "www.geo.tv"}
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(
        "app.api.v1.intelligence.validate_and_normalize_url",
        lambda url: validate_and_normalize_url(url, resolver=resolve_feed),
    )
    monkeypatch.setattr(
        ingestion,
        "_read_feed",
        lambda lease: (ingestion.parse_feed(feeds[lease.url], lease.url), httpx.Headers()),
    )

    try:
        with TestClient(app) as manager:
            workspace_id = UUID(_new_account(manager, "poll-owner@example.org"))
            base = f"/api/v1/workspaces/{workspace_id}/intelligence"
            manager.post(
                f"{base}/sources",
                json={
                    "name": "Dawn Business",
                    "url": "https://www.dawn.com/feeds/business",
                    "permission_note": "Approved business feed for poll test.",
                    "interval_seconds": 300,
                },
            )
            manager.post(
                f"{base}/sources",
                json={
                    "name": "Geo Business",
                    "url": "https://www.geo.tv/rss/1/2",
                    "permission_note": "Approved business feed for poll test.",
                    "interval_seconds": 300,
                },
            )

            poll_resp = manager.post(f"{base}/poll")
            assert poll_resp.status_code == 200, poll_resp.text
            poll_data = poll_resp.json()
            assert poll_data["polled_sources"] == 2
            assert poll_data["succeeded_sources"] == 2
            assert poll_data["reports_added"] == 2

            events = manager.get(f"{base}/events").json()
            assert len(events) == 1
            detail = manager.get(f"{base}/events/{events[0]['id']}").json()
            assert detail["report_count"] == 2
    finally:
        dispose_engine()
