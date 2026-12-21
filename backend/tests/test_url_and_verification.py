"""Tests for POST /api/v1/analyze/url, URL fetcher SSRF/HTML/size guards, and verification APIs."""

import io
import json
import socket
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from app.core.config import Settings
from app.core.exceptions import AppError, PayloadTooLargeError, UnsupportedMediaTypeError
from app.db.models import Analysis, Base, ModuleResult, UploadedFileMetadata
from app.db.session import dispose_engine, get_engine
from app.dependencies import (
    get_fusion_service,
    get_geolocation_service,
    get_nlp_service,
    get_ocr_service,
    get_url_fetcher_service,
    get_verification_service,
    get_vision_service,
)
from app.main import create_app
from app.services.url_fetcher import UrlFetcherService, validate_and_normalize_url
from app.services.verification_service import EvidenceVerificationService
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from shared.contracts.common import ModelMetadata
from shared.contracts.enums import (
    ErrorCode,
    GeocoderProvider,
    InputType,
    LocationEntityType,
    LocationProvenance,
    ModelRuntime,
    ModuleStatus,
    RiskTier,
)
from shared.contracts.geolocation import GeolocationResult, ResolvedLocation
from shared.contracts.nlp import CredibilityPrediction, NamedEntity, NLPResult
from shared.contracts.ocr import OCRResult
from shared.contracts.verification import EvidenceVerificationResult
from shared.contracts.vision import ELAArtifact, ManipulationPrediction, VisionResult


def _make_jpeg_bytes(size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (48, 112, 168)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _public_resolver(*_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]


class _StubNLP:
    def analyze(self, *, user_text: str | None = None, ocr_text: str | None = None) -> NLPResult:
        combined = (user_text or ocr_text or "").strip()
        tokens = combined.split()
        entities = [
            NamedEntity(
                text="Geneva",
                label="GPE",
                start_char=0,
                end_char=6,
                source="user_text",
                is_geographic=True,
                location_entity_type=LocationEntityType.GPE,
                confidence=0.92,
            )
        ]
        return NLPResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.84,
            model_meta=ModelMetadata(
                model_id="stub-tinybert",
                model_version="1.0.0",
                runtime=ModelRuntime.PYTORCH,
                calibrated=True,
            ),
            alphabetic_token_count=max(20, len(tokens)),
            verdict="potentially_fake",
            predicted_label="misleading",
            label_probabilities={"misleading": 0.72, "reliable": 0.28},
            credibility=CredibilityPrediction(
                risk_score=0.72,
                risk_tier=RiskTier.HIGH,
                confidence=0.84,
            ),
            entities=entities,
        )


class _StubVision:
    def analyze(
        self,
        media_path: str | Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: object | None = None,
        artifact_output_dir: Path | None = None,
        artifact_url_prefix: str | None = None,
    ) -> VisionResult:
        del media_path, input_type, declared_mime_type, shared_frames
        ela_url: str | None = None
        if artifact_output_dir is not None:
            ela_path = Path(artifact_output_dir) / "hero_ela.png"
            ela_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (210, 50, 50)).save(ela_path, format="PNG")
            ela_url = (
                f"{artifact_url_prefix}/hero_ela.png" if artifact_url_prefix else str(ela_path)
            )
        return VisionResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.81,
            model_meta=ModelMetadata(
                model_id="stub-dinov2",
                model_version="1.0.0",
                runtime=ModelRuntime.PYTORCH,
                is_baseline=True,
            ),
            sampled_frame_count=1,
            visual_risk_score=0.64,
            ela=ELAArtifact(
                status=ModuleStatus.SUCCESS,
                anomaly_score=0.42,
                artifact_url=ela_url,
            ),
            manipulation=ManipulationPrediction(
                status=ModuleStatus.SUCCESS,
                manipulation_score=0.64,
                risk_tier=RiskTier.MODERATE,
                confidence=0.81,
                is_synthetic_suspected=True,
            ),
        )


class _StubOCR:
    def extract(
        self,
        media_path: str | Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: object | None = None,
        languages: tuple[str, ...] | None = None,
    ) -> OCRResult:
        del media_path, input_type, declared_mime_type, shared_frames, languages
        return OCRResult(
            status=ModuleStatus.MISSING_RESULTS,
            status_reason="No text overlays present in hero photo.",
            frames_sampled=1,
        )


class _StubGeo:
    def analyze(
        self,
        *,
        entities: list[NamedEntity] | None = None,
        user_text: str | None = None,
        ocr_text: str | None = None,
        exif_gps: object | None = None,
    ) -> GeolocationResult:
        del entities, user_text, ocr_text, exif_gps
        return GeolocationResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.90,
            locations=[
                ResolvedLocation(
                    surface_form="Geneva",
                    resolved_name="Geneva, Switzerland",
                    entity_type=LocationEntityType.GPE,
                    provenance=LocationProvenance.USER_TEXT,
                    latitude=46.2044,
                    longitude=6.1432,
                    country_code="CH",
                    admin_level="city",
                    provider=GeocoderProvider.GEONAMESCACHE,
                    confidence=0.90,
                )
            ],
        )


def test_url_validator_blocks_bad_schemes_and_private_ssrf_targets() -> None:
    """Bad schemes, embedded credentials, loopback IPs, and private DNS targets raise 422."""
    for bad in [
        "",
        "   ",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "https://user:pass@example.com/article",
        "http://127.0.0.1/secret",
        "http://localhost:8000/internal",
        "https://169.254.169.254/latest/meta-data",
    ]:
        with pytest.raises(AppError) as exc_info:
            validate_and_normalize_url(bad)
        assert exc_info.value.status_code == 422

    def _private_dns(*_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.8", 443))]

    with pytest.raises(AppError) as dns_exc:
        validate_and_normalize_url("https://internal.corp.example/news", resolver=_private_dns)
    assert dns_exc.value.status_code == 422


def test_url_fetcher_extracts_html_text_and_hero_image_and_enforces_limits() -> None:
    """UrlFetcher rejects non-HTML and oversized payloads while extracting article prose/image."""
    jpeg_bytes = _make_jpeg_bytes()
    html_doc = (
        "<!doctype html><html><head>"
        "<title>Geneva Officials Deny Viral Bridge Rumor</title>"
        '<meta property="og:image" content="/images/hero.jpg">'
        "<script>window.__secret = 'ignored script code';</script>"
        "</head><body>"
        "<nav>Home | World | Login</nav>"
        "<article>"
        "<p>Transport authorities in Geneva issued a detailed public bulletin today rejecting "
        "viral social posts that falsely claimed central commuter bridges collapsed overnight.</p>"
        "<p>Inspectors confirmed regular morning rail service resumed on schedule across every "
        "route.</p>"
        '<img src="/images/icon.svg" alt="icon"/>'
        "</article>"
        "<footer>Copyright Example Media</footer>"
        "</body></html>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pdf":
            return httpx.Response(
                200,
                content=b"%PDF-1.4...",
                headers={"content-type": "application/pdf"},
            )
        if request.url.path == "/huge":
            return httpx.Response(
                200,
                content=b"<html><body>" + (b"x" * 5000) + b"</body></html>",
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.path == "/redirect-local":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/private"})
        if request.url.path == "/images/hero.jpg":
            return httpx.Response(200, content=jpeg_bytes, headers={"content-type": "image/jpeg"})
        return httpx.Response(
            200,
            text=html_doc,
            headers={"content-type": "text/html; charset=utf-8"},
        )

    transport = httpx.MockTransport(_handler)
    fetcher = UrlFetcherService(
        max_page_bytes=4096,
        max_images_to_inspect=1,
        resolver=_public_resolver,
        client_factory=lambda: httpx.Client(transport=transport, follow_redirects=False),
    )

    with pytest.raises(UnsupportedMediaTypeError):
        fetcher.fetch("https://news.example.com/pdf")

    with pytest.raises(PayloadTooLargeError):
        fetcher.fetch("https://news.example.com/huge")

    with pytest.raises(AppError) as redir_exc:
        fetcher.fetch("https://news.example.com/redirect-local")
    assert redir_exc.value.status_code == 422

    extracted = fetcher.fetch("https://news.example.com/article#section")
    assert extracted.page_title == "Geneva Officials Deny Viral Bridge Rumor"
    assert "Transport authorities in Geneva" in extracted.extracted_text
    assert "ignored script code" not in extracted.extracted_text
    assert "Copyright Example Media" not in extracted.extracted_text
    assert extracted.images_found == 1
    assert len(extracted.downloaded_images) == 1
    assert extracted.downloaded_images[0].mime_type == "image/jpeg"


def test_verification_service_graceful_missing_keys_toggles_and_mocked_apis() -> None:
    """Missing keys degrade to unavailable; disabled toggles report disabled; live mocks parse."""
    # 1. Missing keys -> no crash, all unavailable
    unconfigured = EvidenceVerificationService()
    unconf_res = unconfigured.verify(text="Geneva authorities confirmed bridges remain open.")
    assert unconf_res.status == "unavailable"
    assert unconf_res.fact_check.status == "unavailable"
    assert unconf_res.claimbuster.status == "unavailable"
    assert unconf_res.news_coverage.status == "unavailable"

    # 2. All three sources enabled + mocked external API responses
    captured_fact_queries: list[str] = []

    def _api_handler(request: httpx.Request) -> httpx.Response:
        if "idir.uta.edu" in request.url.host:
            assert request.headers.get("x-api-key") == "cb-secret"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"text": "Generic background sentence here.", "index": 0, "score": 0.21},
                        {
                            "text": "The Geneva bridge collapsed overnight after heavy rain.",
                            "index": 1,
                            "score": 0.87,
                        },
                    ]
                },
            )
        if "factchecktools.googleapis.com" in request.url.host:
            captured_fact_queries.append(request.url.params.get("query", ""))
            return httpx.Response(
                200,
                json={
                    "claims": [
                        {
                            "text": "Central Geneva bridge collapsed overnight.",
                            "claimant": "Social media posts",
                            "claimReview": [
                                {
                                    "publisher": {
                                        "name": "Swiss Fact Check",
                                        "site": "factcheck.example",
                                    },
                                    "url": "https://factcheck.example/geneva-bridge",
                                    "title": "No, the Geneva bridge did not collapse",
                                    "reviewDate": "2026-11-29T10:00:00Z",
                                    "textualRating": "False",
                                }
                            ],
                        }
                    ]
                },
            )
        if "newsapi.org" in request.url.host:
            assert request.headers.get("x-api-key") == "news-secret"
            return httpx.Response(
                200,
                json={
                    "totalResults": 2,
                    "articles": [
                        {
                            "title": "Fact Check: Geneva bridge collapse claim is false",
                            "source": {"name": "Geneva Daily"},
                            "author": "Reporter A",
                            "url": "https://news.example/fact-check-bridge",
                            "publishedAt": "2026-11-29T11:00:00Z",
                            "description": (
                                "Officials confirmed the viral photo is manipulated and false."
                            ),
                        },
                        {
                            "title": "Geneva bridge repairs underway after heavy rain collapse",
                            "source": {"name": "Alpine Wire"},
                            "url": "https://wire.example/geneva-bridge-service",
                            "publishedAt": "2026-11-29T09:00:00Z",
                            "description": (
                                "Heavy rain caused structural collapse along "
                                "the Geneva bridge span."
                            ),
                        },
                        {
                            "title": "Geneva bridge morning commuter service operates normally",
                            "source": {"name": "City Bulletin"},
                            "url": "https://bulletin.example/geneva-open",
                            "publishedAt": "2026-11-29T09:30:00Z",
                            "description": "Commuter rail bridge stays open across Geneva.",
                        },
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_api_handler)
    configured = EvidenceVerificationService(
        google_fact_check_api_key="fc-secret-token",
        claimbuster_api_key="cb-secret",
        newsapi_api_key="news-secret",
        client_factory=lambda: httpx.Client(transport=transport),
    )
    live_res = configured.verify(
        text=(
            "Generic background sentence here. The Geneva bridge collapsed overnight "
            "after heavy rain."
        ),
        title="Geneva bridge rumor spreads online",
    )
    assert live_res.status == "completed"
    assert live_res.claimbuster.status == "available"
    assert live_res.claimbuster.max_score == pytest.approx(0.87)
    assert live_res.claimbuster.top_claims[0].sentence.startswith("The Geneva bridge collapsed")
    assert any("Geneva bridge collapsed" in q for q in captured_fact_queries)
    assert live_res.fact_check.status == "available"
    assert live_res.fact_check.matches[0].textual_rating == "False"
    assert live_res.fact_check.matches[0].publisher_name == "Swiss Fact Check"
    assert live_res.news_coverage.status == "available"
    assert live_res.news_coverage.articles[0].stance_hint == "contradicting"
    assert live_res.news_coverage.articles[1].stance_hint == "corroborating"
    assert live_res.news_coverage.articles[2].stance_hint == "contradicting"
    assert live_res.overall_verdict == "contested"
    assert live_res.evidence_confidence is None
    assert live_res.evidence_passages
    assert live_res.evidence_passages[0].id == "E1"
    assert live_res.grounded_summary is not None
    assert live_res.claims and live_res.claims[0].status == "contested"

    # 3. Error isolation + toggle disabling without leaking secrets
    def _error_handler(request: httpx.Request) -> httpx.Response:
        if "factchecktools.googleapis.com" in request.url.host:
            return httpx.Response(503, text="Upstream error")
        return _api_handler(request)

    err_transport = httpx.MockTransport(_error_handler)
    partial_svc = EvidenceVerificationService(
        enable_claimbuster=False,
        claimbuster_api_key="cb-secret",
        google_fact_check_api_key="super-secret-fc-key",
        newsapi_api_key="news-secret",
        client_factory=lambda: httpx.Client(transport=err_transport),
    )
    partial_res = partial_svc.verify(
        text="The Geneva bridge collapsed overnight according to social media posts.",
        title="Geneva bridge rumor",
    )
    assert partial_res.status == "partial"
    assert partial_res.claimbuster.status == "disabled"
    assert partial_res.fact_check.status == "error"
    assert "super-secret-fc-key" not in (partial_res.fact_check.status_reason or "")
    assert partial_res.news_coverage.status == "available"


def test_analyze_url_endpoint_end_to_end_persistence_errors_and_cache(tmp_path: Path) -> None:
    """POST /api/v1/analyze/url fetches article+image, verifies sources, persists, and caches."""
    dispose_engine()
    db_path = tmp_path / "url_e2e.db"
    storage_dir = tmp_path / "media"
    reg_file = tmp_path / "empty_reg.yaml"
    reg_file.write_text("schema_version: '1.0'\nmodels: {}\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        media_storage_dir=str(storage_dir),
        model_registry_path=str(reg_file),
    )
    Base.metadata.create_all(get_engine(settings))

    jpeg_bytes = _make_jpeg_bytes()

    def _page_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/non-html":
            return httpx.Response(
                200,
                text=json.dumps({"ok": True}),
                headers={"content-type": "application/json"},
            )
        if request.url.path == "/too-big":
            return httpx.Response(
                200,
                content=b"<html><body>" + (b"z" * 10_000) + b"</body></html>",
                headers={"content-type": "text/html"},
            )
        if request.url.path == "/hero.jpg":
            return httpx.Response(200, content=jpeg_bytes, headers={"content-type": "image/jpeg"})
        return httpx.Response(
            200,
            text=(
                "<html><head><title>Geneva transit update</title>"
                '<meta property="og:image" content="https://article.example/hero.jpg"></head>'
                "<body><article><p>Public officials in Geneva released verified commuter rail "
                "inspection records confirming normal daytime operations across every downtown "
                "bridge following unfounded social media speculation overnight.</p>"
                "</article></body></html>"
            ),
            headers={"content-type": "text/html; charset=utf-8"},
        )

    def _verify_handler(request: httpx.Request) -> httpx.Response:
        if "idir.uta.edu" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "text": "Public officials in Geneva released verified records.",
                            "score": 0.78,
                        }
                    ]
                },
            )
        if "factchecktools.googleapis.com" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "claims": [
                        {
                            "text": "Geneva downtown bridge closed permanently",
                            "claimReview": [
                                {
                                    "publisher": {"name": "FactCheck Hub"},
                                    "url": "https://factcheck.example/story",
                                    "textualRating": "False",
                                }
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "totalResults": 1,
                "articles": [
                    {
                        "title": "Geneva commuter bridges open normally",
                        "source": {"name": "Swiss Tribune"},
                        "url": "https://tribune.example/geneva",
                        "publishedAt": "2026-11-30T08:00:00Z",
                    }
                ],
            },
        )

    from ai.fusion.inference.service import FusionService

    app = create_app(settings)
    app.dependency_overrides[get_nlp_service] = lambda: _StubNLP()
    app.dependency_overrides[get_vision_service] = lambda: _StubVision()
    app.dependency_overrides[get_ocr_service] = lambda: _StubOCR()
    app.dependency_overrides[get_geolocation_service] = lambda: _StubGeo()
    app.dependency_overrides[get_fusion_service] = lambda: FusionService()
    app.dependency_overrides[get_url_fetcher_service] = lambda: UrlFetcherService(
        max_page_bytes=4096,
        resolver=_public_resolver,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_page_handler)),
    )
    app.dependency_overrides[get_verification_service] = lambda: EvidenceVerificationService(
        google_fact_check_api_key="k1",
        claimbuster_api_key="k2",
        newsapi_api_key="k3",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_verify_handler)),
    )

    try:
        with TestClient(app) as client:
            # 1. Error matrix: non-HTML -> 415, huge -> 413, localhost -> 422
            bad_mime = client.post(
                "/api/v1/analyze/url",
                json={"url": "https://article.example/non-html"},
            )
            assert bad_mime.status_code == 415
            assert bad_mime.json()["error"]["code"] == ErrorCode.UNSUPPORTED_MEDIA_TYPE.value

            too_big = client.post(
                "/api/v1/analyze/url",
                json={"url": "https://article.example/too-big"},
            )
            assert too_big.status_code == 413
            assert too_big.json()["error"]["code"] == ErrorCode.PAYLOAD_TOO_LARGE.value

            ssrf = client.post("/api/v1/analyze/url", json={"url": "http://127.0.0.1/secret"})
            assert ssrf.status_code == 422
            assert ssrf.json()["error"]["code"] == ErrorCode.VALIDATION_ERROR.value

            # 2. Valid article URL analysis -> completed + persisted + ELA + verification evidence
            ok_resp = client.post(
                "/api/v1/analyze/url",
                json={"url": "https://article.example/news/geneva"},
            )
            assert ok_resp.status_code == 200, ok_resp.text
            body = ok_resp.json()
            aid = UUID(body["analysis_id"])
            assert body["input_type"] == "url"
            assert body["status"] == "completed"
            assert body["final_result"]["overall_risk_score"] is not None
            assert body["results"]["nlp"]["status"] == "success"
            assert body["results"]["vision"]["status"] == "success"
            locs = body["results"]["geolocation"]["locations"]
            assert locs[0]["resolved_name"] == "Geneva, Switzerland"
            assert body["results"]["url_extraction"]["page_title"] == "Geneva transit update"
            assert body["results"]["url_extraction"]["images_analyzed"] == 1
            ver = body["results"]["verification"]
            assert ver["status"] == "completed"
            assert ver["fact_check"]["matches"][0]["textual_rating"] == "False"
            assert ver["claimbuster"]["max_score"] == pytest.approx(0.78)
            assert ver["news_coverage"]["articles"][0]["source_name"] == "Swiss Tribune"

            ela_url = body["results"]["vision"]["ela"]["artifact_url"]
            assert ela_url == f"/media/ela/{aid}.png"
            assert client.get(ela_url).status_code == 200

            # 3. History filtering and DB rows verified
            hist = client.get("/api/v1/analyses?input_type=url")
            assert hist.status_code == 200
            assert any(item["analysis_id"] == str(aid) for item in hist.json()["items"])

            with Session(get_engine(settings)) as session:
                row = session.get(Analysis, aid)
                file_row = session.query(UploadedFileMetadata).filter_by(analysis_id=aid).one()
                mods = session.scalars(
                    select(ModuleResult).where(ModuleResult.analysis_id == aid)
                ).all()
                assert row is not None and row.input_type == InputType.URL
                assert file_row.ela_storage_key == f"ela/{aid}.png"
                assert len(mods) == 4

            # 4. Cache hit on repeat URL
            cached_resp = client.post(
                "/api/v1/analyze/url",
                json={"url": "https://article.example/news/geneva"},
            )
            assert cached_resp.status_code == 200
            assert cached_resp.json()["cached"] is True
            assert cached_resp.json()["analysis_id"] == str(aid)
    finally:
        dispose_engine()


def test_rag_keyless_wikipedia_gdelt_rss_fallback_bm25_and_ttl_cache() -> None:
    """Keyless Wikipedia + GDELT work out of the box, fallback to RSS on 429, and cache hits."""
    from app.services.verification_service import build_verification_key_findings

    calls: list[str] = []
    mode = {"rss_status": 200, "rss_malicious": False}

    def _rag_handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if "en.wikipedia.org" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": [
                            {
                                "index": 1,
                                "title": "Pont du Mont-Blanc",
                                "canonicalurl": "https://en.wikipedia.org/wiki/Pont_du_Mont-Blanc",
                                "extract": (
                                    "The Pont du Mont-Blanc spans Lake Geneva at the outlet "
                                    "of the Rhone river in central Geneva. "
                                    "It serves daily municipal bus, bicycle, and "
                                    "pedestrian transit."
                                ),
                            }
                        ]
                    }
                },
            )
        if "api.gdeltproject.org" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "url": "https://swissinfo.ch/geneva-transit-update",
                            "title": "Geneva bridge morning commuter service operates normally",
                            "seendate": "20261130T091500Z",
                            "domain": "swissinfo.ch",
                            "language": "English",
                        }
                    ]
                },
            )
        if "news.google.com" in request.url.host:
            if mode["rss_status"] != 200:
                return httpx.Response(mode["rss_status"], text="Rate limit")
            if mode["rss_malicious"]:
                return httpx.Response(
                    200,
                    text=(
                        '<?xml version="1.0"?>'
                        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                        "<rss><channel></channel></rss>"
                    ),
                )
            return httpx.Response(
                200,
                text=(
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    "<rss><channel>"
                    "<item>"
                    "<title>Geneva bridge morning commuter service operates normally</title>"
                    "<link>https://reuters.example/geneva-storm</link>"
                    '<source url="https://reuters.example">Reuters Example</source>'
                    "<pubDate>Mon, 30 Nov 2026 10:30:00 GMT</pubDate>"
                    "<description>&lt;p&gt;Inspectors confirmed Geneva bridge commuter service "
                    "operates normally.&lt;/p&gt;</description>"
                    "</item>"
                    "</channel></rss>"
                ),
            )
        return httpx.Response(404)

    svc = EvidenceVerificationService(
        enable_wikipedia_rag=True,
        enable_open_news_rag=True,
        cache_ttl_seconds=300,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_rag_handler)),
    )

    first = svc.verify(
        text=(
            "Welcome to our newsletter. The Mont-Blanc bridge in Geneva collapsed overnight "
            "after heavy rain on November 30."
        ),
        entities=[
            NamedEntity(
                text="Geneva",
                label="GPE",
                start_char=52,
                end_char=58,
                source="user_text",
                is_geographic=True,
                location_entity_type=LocationEntityType.GPE,
            )
        ],
    )
    assert first.status == "completed"
    assert first.cache_hit is False
    assert first.knowledge_base is not None
    assert first.knowledge_base.status == "available"
    assert first.knowledge_base.articles[0].title == "Pont du Mont-Blanc"
    assert first.news_coverage.status == "available"
    assert first.news_coverage.provider == "google_news_rss"
    assert first.news_coverage.articles[0].source_name == "Reuters Example"
    assert first.overall_verdict == "unverified"
    assert first.evidence_passages and first.evidence_passages[0].id == "E1"
    assert first.grounded_summary is not None and "[E1]" in first.grounded_summary
    assert any("Live RAG verification" in line for line in build_verification_key_findings(first))

    # Second identical call must serve from TTL cache without extra HTTP calls.
    calls_before_cache = len(calls)
    second = svc.verify(
        text=(
            "Welcome to our newsletter. The Mont-Blanc bridge in Geneva collapsed overnight "
            "after heavy rain on November 30."
        ),
        entities=[
            NamedEntity(
                text="Geneva",
                label="GPE",
                start_char=52,
                end_char=58,
                source="user_text",
                is_geographic=True,
                location_entity_type=LocationEntityType.GPE,
            )
        ],
    )
    assert second.cache_hit is True
    assert len(calls) == calls_before_cache

    # Rate-limited RSS triggers GDELT Doc 2.0 fallback cleanly.
    mode["rss_status"] = 429
    gdelt_res = svc.verify(
        text="Heavy rain triggered temporary lane closures near Lake Geneva today."
    )
    assert gdelt_res.status == "completed"
    assert gdelt_res.news_coverage.provider == "gdelt"
    assert gdelt_res.news_coverage.articles[0].published_at == "2026-11-30T09:15:00Z"

    # Malicious XML DTD / ENTITY declarations in RSS feed are rejected safely.
    mode["rss_status"] = 200
    mode["rss_malicious"] = True
    dtd_res = svc.verify(
        text="Geneva municipal crews inspected Lake Geneva bridge guardrails this week."
    )
    assert dtd_res.news_coverage.status == "error"
    assert "DTD/ENTITY" in (dtd_res.news_coverage.status_reason or "")
    assert dtd_res.status == "partial"


def test_rag_claim_extraction_bm25_and_mmr_dedup() -> None:
    """Claim prioritization favors factual assertions and MMR suppresses duplicate snippets."""
    from app.services.rag_retrieval import (
        RawCandidatePassage,
        classify_stance,
        extract_prioritized_claims,
        rerank_evidence_passages,
    )

    claims = extract_prioritized_claims(
        "Subscribe to our newsletter for daily updates! What do you think? "
        "The World Health Organization approved the new malaria vaccine in 2024.",
        limit=2,
    )
    assert claims[0][0].startswith("The World Health Organization approved")
    assert claims[0][1] > claims[1][1]

    # Negation guard: "not false" should not flip to "contradicting".
    assert (
        classify_stance(
            "Geneva ministry report announced vaccine rollout in 2024",
            "Fact-check review confirms Geneva ministry report is not false.",
        )
        == "corroborating"
    )
    # Unrelated match sharing only generic words ('leaked'/'scientists') must not corroborate.
    assert (
        classify_stance(
            "SHOCKING LEAKED CURE: Scientists confirm lemon peels cure cancer in 48 hours.",
            "3I/ATLAS new photo allegedly leaked from NASA makes scientists rethink comet.",
        )
        == "related"
    )
    # Multi-year baseline ('1991 to 2020') must not block corroboration of a 2025 WMO report.
    assert (
        classify_stance(
            "World Meteorological Organization confirmed global surface temperatures "
            "exceeded the 1991 to 2020 baseline.",
            "WMO 2025 climate report confirms record-high global surface temperatures.",
        )
        == "corroborating"
    )

    passages = rerank_evidence_passages(
        claims,
        [
            RawCandidatePassage(
                source_type="news",
                provider="Wire A",
                title="WHO approves malaria vaccine rollout across 14 countries in 2024",
                snippet="The World Health Organization approved a broad vaccine rollout in 2024.",
                url="https://wire-a.example/1",
                publisher="Wire A",
                published_at="2026-01-01T00:00:00Z",
            ),
            RawCandidatePassage(
                source_type="news",
                provider="Wire B",
                title="WHO approves malaria vaccine rollout across 14 countries in 2024",
                snippet="The World Health Organization approved a broad vaccine rollout in 2024.",
                url="https://wire-b.example/2",
                publisher="Wire B",
                published_at="2026-01-01T01:00:00Z",
            ),
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="Malaria vaccine history",
                snippet="RTS,S and R21 vaccines reduce severe malaria cases in children.",
                url="https://en.wikipedia.org/wiki/Malaria_vaccine",
                publisher="Wikipedia",
                published_at=None,
            ),
        ],
    )
    # Near-duplicate wire headlines are deduplicated by MMR while preserving diverse sources.
    assert len(passages) == 2
    assert passages[0].id == "E1"
    assert passages[0].relevance_score >= passages[1].relevance_score


def test_rag_nli_stance_refinement_fallback_and_registry_wiring(tmp_path: Path) -> None:
    """NLI cross-encoder refines stance on non-explicit passages and falls back cleanly."""
    from dataclasses import dataclass

    from app.dependencies.services import get_nli_stance_classifier
    from app.services.rag_retrieval import RawCandidatePassage, rerank_evidence_passages

    from ai.base.fetch import ModelChecksumError
    from ai.base.registry import RegistryEntry, register_model
    from ai.nlp.inference.nli_stance import TransformersNLIStanceClassifier

    @dataclass(frozen=True)
    class _FakeNLIScore:
        stance: str

    class _StubNLI:
        def __init__(self, *, available: bool = True, fail: Exception | None = None) -> None:
            self.available = available
            self.fail = fail
            self.calls: list[list[tuple[str, str]]] = []

        def is_available(self) -> bool:
            return self.available

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[_FakeNLIScore]:
            self.calls.append(list(pairs))
            if self.fail is not None:
                raise self.fail
            return [_FakeNLIScore(stance="contradicting") for _ in pairs]

    claims = [("The Mont-Blanc bridge in Geneva collapsed overnight.", 0.9)]
    candidates = [
        RawCandidatePassage(
            source_type="fact_check",
            provider="Google Fact Check",
            title="Fact check on Geneva bridge collapse",
            snippet="Rated False.",
            url="https://fc.example/1",
            publisher="Check",
            published_at=None,
            explicit_stance="contradicting",
        ),
        RawCandidatePassage(
            source_type="news",
            provider="Swiss Info",
            title="Mont-Blanc cable car maintenance update in Geneva",
            snippet="Mont-Blanc summer cable car inspection scheduled in Geneva.",
            url="https://news.example/2",
            publisher="Swiss Info",
            published_at=None,
        ),
    ]

    # 1. NLI refines semantic contradiction on non-explicit passages while skipping explicit ones.
    nli_stub = _StubNLI(available=True)
    refined = rerank_evidence_passages(claims, candidates, nli_classifier=nli_stub)
    assert len(nli_stub.calls) == 1
    assert len(nli_stub.calls[0]) == 1  # Only the news passage, not fact_check with explicit_stance
    news_passage = next(p for p in refined if p.source_type == "news")
    assert news_passage.stance == "contradicting"

    # 2. Unavailable NLI or non-checksum runtime error falls back cleanly to heuristic stance.
    unavailable_stub = _StubNLI(available=False)
    fallback_unavail = rerank_evidence_passages(claims, candidates, nli_classifier=unavailable_stub)
    assert unavailable_stub.calls == []
    assert next(p for p in fallback_unavail if p.source_type == "news").stance == "related"

    runtime_err_stub = _StubNLI(available=True, fail=RuntimeError("transient failure"))
    fallback_err = rerank_evidence_passages(claims, candidates, nli_classifier=runtime_err_stub)
    assert next(p for p in fallback_err if p.source_type == "news").stance == "related"

    # 3. ModelChecksumError must propagate rather than silently bypassing integrity checks.
    tampered_stub = _StubNLI(available=True, fail=ModelChecksumError("SHA-256 mismatch"))
    with pytest.raises(ModelChecksumError, match="SHA-256 mismatch"):
        rerank_evidence_passages(claims, candidates, nli_classifier=tampered_stub)

    # 4. Dependency provider resolves verification_nli from registry.yaml when registered.
    reg_path = tmp_path / "model_artifacts" / "registry.yaml"
    assert (
        get_nli_stance_classifier(Settings(_env_file=None, model_registry_path=str(reg_path)))
        is None
    )

    register_model(
        reg_path,
        "verification_nli",
        RegistryEntry(
            model_id="nli-deberta-v3-xsmall",
            version="1.0.0",
            task="nli_stance",
            runtime="pytorch",
            path="nlp/nli-stance-verifier",
            weights_sha256="a" * 64,
            base_model="cross-encoder/nli-deberta-v3-xsmall",
        ),
    )
    resolved = get_nli_stance_classifier(
        Settings(_env_file=None, model_registry_path=str(reg_path))
    )
    assert isinstance(resolved, TransformersNLIStanceClassifier)
    assert (
        get_nli_stance_classifier(
            Settings(
                _env_file=None,
                model_registry_path=str(reg_path),
                enable_nli_stance_verification=False,
            )
        )
        is None
    )


_TRANSIT_CLAIM = (
    "The Geneva transit authority approved funding for 32 electric buses in March 2025."
)


def _verify_news_fixture(
    articles: list[tuple[str, str]],
    probabilities: tuple[float, float, float] | None,
    *,
    claim: str = _TRANSIT_CLAIM,
) -> EvidenceVerificationResult:
    """Run the service with fixed news responses and the real NLI score mapping."""
    from ai.nlp.inference.nli_stance import NLIStanceScores, scores_to_stance

    class _FixedNLI:
        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: Sequence[tuple[str, str]]) -> list[NLIStanceScores]:
            assert probabilities is not None
            return [scores_to_stance(*probabilities) for _ in pairs]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "newsapi.org"
        items = [
            {
                "title": title,
                "description": snippet,
                "source": {"name": f"Outlet {i}"},
                "url": f"https://source{i}.example/report",
            }
            for i, (title, snippet) in enumerate(articles)
        ]
        return httpx.Response(200, json={"totalResults": len(items), "articles": items})

    service = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        newsapi_api_key="mock",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
        nli_classifier=_FixedNLI() if probabilities else None,
    )
    result = service.verify(text=claim, include_title_as_claim=False)
    assert result.news_coverage.status == "available"
    assert len(result.news_coverage.articles) == len(articles)
    return result


@pytest.mark.parametrize(
    ("predicate", "count", "year", "expected"),
    [
        ("approved", 32, 2025, "supported"),
        ("approved", 12, 2025, "unverified"),
        ("approved", 31, 2025, "unverified"),
        ("approved", 32, 2024, "unverified"),
        ("did not approve", 32, 2025, "unverified"),
    ],
)
def test_nli_corroboration_requires_consistent_evidence(
    predicate: str, count: int, year: int, expected: str
) -> None:
    """Even confident entailment cannot resolve conflicting numbers, dates or negation."""
    event = f"Geneva transit authority {predicate} funding for {count} electric buses"
    articles = [
        # The second sentence exercises the focused NLI retry after a conflict.
        (event, f"Officials confirmed the {event} in March {year}. Route details will follow."),
        ("Transit budget update", f"In March {year} the {event} to serve new downtown routes."),
    ]
    result = _verify_news_fixture(articles, (0.98, 0.01, 0.01))
    assert result.overall_verdict == expected
    assert len(result.evidence_passages) == 2
    stance = "corroborating" if expected == "supported" else "related"
    assert all(item.stance == stance for item in result.evidence_passages)
    assert all(item.stance_hint == stance for item in result.news_coverage.articles)


def test_nli_corroboration_preserves_approximate_quantity_matches() -> None:
    articles = [
        (
            "Geneva transit budget",
            "The Geneva transit authority approved funding for 31 electric buses in March 2025.",
        ),
        (
            "Electric buses approved in Geneva",
            "In March 2025 the Geneva transit authority "
            "approved funding for 31 electric buses to serve new downtown routes.",
        ),
    ]
    result = _verify_news_fixture(
        articles, (0.98, 0.01, 0.01), claim=_TRANSIT_CLAIM.replace("32", "about 32")
    )
    assert result.overall_verdict == "supported"


def test_nli_calendar_and_count_overlap_do_not_establish_relevance() -> None:
    articles = [
        ("Record wheat crop", "Farmers planted 32 new wheat varieties during March 2025."),
        ("Construction finished", "The airport issued permits for 32 hangars in March 2025."),
    ]
    result = _verify_news_fixture(
        articles, (0.98, 0.01, 0.01), claim=_TRANSIT_CLAIM.replace("Geneva", "regional")
    )
    assert result.overall_verdict == "unverified"
    assert not result.evidence_passages
    assert all(item.stance_hint == "related" for item in result.news_coverage.articles)


def test_neutral_nli_confidence_cannot_strengthen_heuristic_refutation() -> None:
    articles = [
        (
            "Geneva funding claim is false",
            "Officials found no evidence that the transit authority purchased the buses.",
        ),
        (
            "Agency rejects rumor",
            "Investigators found no evidence that Geneva funded the electric buses.",
        ),
    ]
    baseline = _verify_news_fixture(articles, None)
    neutral = _verify_news_fixture(articles, (0.01, 0.01, 0.98))
    refuting = _verify_news_fixture(articles, (0.02, 0.97, 0.01))
    assert baseline.overall_verdict == neutral.overall_verdict == "unverified"
    assert neutral.evidence_passages == baseline.evidence_passages
    assert refuting.overall_verdict == "refuted"


def test_rerank_preserves_corroborating_on_neutral_nli_and_includes_date() -> None:
    """Neutral NLI preserves strong heuristic corroboration with low contradiction and gets date."""
    from dataclasses import dataclass

    from app.services.rag_retrieval import RawCandidatePassage, rerank_evidence_passages

    @dataclass(frozen=True)
    class _NeutralNLIScore:
        stance: str = "related"
        entailment: float = 0.30
        contradiction: float = 0.05
        neutral: float = 0.65

    class _NeutralNLI:
        def __init__(self) -> None:
            self.pairs: list[tuple[str, str]] = []

        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[_NeutralNLIScore]:
            self.pairs.extend(pairs)
            return [_NeutralNLIScore() for _ in pairs]

    claims = [
        (
            "The World Health Organization declared the end of the COVID-19 global "
            "health emergency in May 2023.",
            0.92,
        )
    ]
    candidates = [
        RawCandidatePassage(
            source_type="news",
            provider="Google News",
            title="WHO chief declares end to COVID-19 as a global health emergency",
            snippet=(
                "The World Health Organization declared the end of the COVID-19 global "
                "health emergency."
            ),
            url="https://news.example/who-covid-end",
            publisher="Example News",
            published_at="2023-05-05T14:00:00Z",
        )
    ]

    nli = _NeutralNLI()
    passages = rerank_evidence_passages(claims, candidates, nli_classifier=nli)
    assert len(nli.pairs) == 1
    assert nli.pairs[0][0].startswith("Published 2023-05-05.")
    assert len(passages) == 1
    assert passages[0].stance == "corroborating"


def test_verify_fact_endpoint_returns_cited_proof_and_validates_short_input(tmp_path: Path) -> None:
    """POST /api/v1/verify verifies short 6-word claims with proof_markdown and rejects 1 word."""
    from app.dependencies import get_geolocation_service, get_verification_service

    class _VerifyStubGeo:
        def analyze(
            self,
            *,
            entities: list[NamedEntity] | None = None,
            user_text: str | None = None,
            ocr_text: str | None = None,
            exif_gps: object | None = None,
        ) -> GeolocationResult:
            del entities, ocr_text, exif_gps
            if user_text and "Paris" in user_text:
                return GeolocationResult(
                    status=ModuleStatus.SUCCESS,
                    confidence=0.95,
                    locations=[
                        ResolvedLocation(
                            surface_form="Paris",
                            resolved_name="Paris, France",
                            entity_type=LocationEntityType.GPE,
                            provenance=LocationProvenance.USER_TEXT,
                            latitude=48.8566,
                            longitude=2.3522,
                            country_code="FR",
                            admin_level="city",
                            provider=GeocoderProvider.GEONAMESCACHE,
                            confidence=0.95,
                        )
                    ],
                )
            return GeolocationResult(status=ModuleStatus.MISSING_RESULTS)

    reg_file = tmp_path / "empty_reg.yaml"
    reg_file.write_text("schema_version: '1.0'\nmodels: {}\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'verify.db').as_posix()}",
        model_registry_path=str(reg_file),
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "factchecktools.googleapis.com":
            return httpx.Response(
                200,
                json={
                    "claims": [
                        {
                            "text": "Penguins can fly.",
                            "claimReview": [{"textualRating": "False"}],
                        },
                    ],
                },
            )
        if "en.wikipedia.org" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": [
                            {
                                "index": 1,
                                "title": "Boiling point",
                                "canonicalurl": "https://en.wikipedia.org/wiki/Boiling_point",
                                "extract": (
                                    "The boiling point of water at standard sea-level atmospheric "
                                    "pressure is 100 degrees Celsius."
                                ),
                            }
                        ]
                    }
                },
            )
        if "news.google.com" in request.url.host:
            return httpx.Response(200, text='<?xml version="1.0"?><rss><channel></channel></rss>')
        return httpx.Response(404)

    app = create_app(settings)
    service = EvidenceVerificationService(
        enable_google_fact_check=True,
        google_fact_check_api_key="fake-key",
        enable_wikipedia_rag=True,
        enable_open_news_rag=True,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_mock_handler)),
    )
    app.dependency_overrides[get_verification_service] = lambda: service
    app.dependency_overrides[get_geolocation_service] = lambda: _VerifyStubGeo()

    with TestClient(app) as client:
        bad = client.post("/api/v1/verify", json={"claim": "water"})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == ErrorCode.TEXT_TOO_SHORT.value

        ok = client.post("/api/v1/verify", json={"claim": "Water boils at 100 degrees Celsius"})
        assert ok.status_code == 200, ok.text
        data = ok.json()
        assert data["claim"] == "Water boils at 100 degrees Celsius"
        assert data["geolocation"]["locations"] == []
        assert data["verification"]["overall_verdict"] == "unverified"
        assert data["verification"]["evidence_passages"][0]["id"] == "E1"
        assert "# Claim Investigation Report" in data["proof_markdown"]
        assert "[E1]" in data["proof_markdown"]
        assert "https://en.wikipedia.org/wiki/Boiling_point" in data["proof_markdown"]
        assert data["verification"]["fact_check"]["matches"]
        assert all(
            passage["source_type"] != "fact_check"
            for passage in data["verification"]["evidence_passages"]
        )

        tower_claim = "The Eiffel Tower opened in Paris in 1889."
        boiling_claim = "Water boils at 100 degrees Celsius."
        combined = client.post("/api/v1/verify", json={"claim": f"{tower_claim} {boiling_claim}"})
        assert combined.status_code == 200, combined.text
        combined_payload = combined.json()
        assert combined_payload["geolocation"]["locations"][0]["resolved_name"] == "Paris, France"
        combined_verification = combined_payload["verification"]
        combined_claims = combined_verification["claims"]
        assert combined_claims[0]["claim_text"] == tower_claim
        assert combined_claims[0]["status"] == "unverified"
        assert combined_claims[0]["evidence_ids"] == []
        assert combined_claims[1]["claim_text"] == boiling_claim
        assert combined_claims[1]["status"] == "unverified"
        assert combined_claims[1]["evidence_ids"]
        assert combined_verification["overall_verdict"] == "unverified"

        # The same text and title can appear in both analysis workflows.
        short_claim = "Cats are mammals."
        article = service.verify(text=short_claim, title=boiling_claim)
        assert article.overall_verdict == "unverified"
        assert article.evidence_passages
        with_title = client.post(
            "/api/v1/verify", json={"claim": short_claim, "title": boiling_claim}
        )
        assert with_title.status_code == 200, with_title.text
        verification = with_title.json()["verification"]
        assert len(verification["claims"]) == 1
        assert verification["claims"][0]["claim_text"] == short_claim
        assert verification["overall_verdict"] == "unverified"


def test_verify_fact_succeeds_when_geolocation_raises(tmp_path: Path) -> None:
    """POST /api/v1/verify returns HTTP 200 with geolocation=None if geolocation fails."""
    from app.dependencies import get_geolocation_service, get_verification_service

    class _FailingGeo:
        def analyze(self, **_kwargs: object) -> GeolocationResult:
            raise RuntimeError("Simulated geolocation failure")

    reg_file = tmp_path / "empty_reg.yaml"
    reg_file.write_text("schema_version: '1.0'\nmodels: {}\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'verify_geo_err.db').as_posix()}",
        model_registry_path=str(reg_file),
    )

    def _mock_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": {"pages": []}})

    app = create_app(settings)
    service = EvidenceVerificationService(
        enable_google_fact_check=False,
        enable_claimbuster=False,
        enable_newsapi=False,
        enable_wikipedia_rag=True,
        enable_open_news_rag=False,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_mock_handler)),
    )
    app.dependency_overrides[get_verification_service] = lambda: service
    app.dependency_overrides[get_geolocation_service] = lambda: _FailingGeo()

    with TestClient(app) as client:
        resp = client.post("/api/v1/verify", json={"claim": "Eiffel Tower stands in Paris."})
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["claim"] == "Eiffel Tower stands in Paris."
        assert payload["geolocation"] is None


def test_rag_targeted_negation_disambiguation_rumor_and_question_regressions() -> None:
    """Verify targeted negation, canonical Wikipedia ranking, rumor guard, and WH-question QA."""
    from app.services.rag_retrieval import (
        RawCandidatePassage,
        classify_stance,
        evaluate_claims_and_synthesize,
        rerank_evidence_passages,
    )

    # 1. Unrelated 'no' in Boiling water reactor must not contradict Water boils at 100 C.
    water_claim = "Water boils at 100 degrees Celsius at standard sea level pressure."
    assert (
        classify_stance(
            water_claim,
            (
                "As opposed to PWR, there is no separation between the reactor "
                "pressure vessel (RPV) and the steam generator."
            ),
            source_type="wikipedia",
        )
        == "related"
    )

    # 2. Canonical 'Eiffel Tower' outranks 'Eiffel Tower (Paris, Tennessee)'.
    tower_claim = "The Eiffel Tower is located in Paris, France."
    tower_passages = rerank_evidence_passages(
        [(tower_claim, 0.90)],
        [
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="Eiffel Tower (Paris, Tennessee)",
                snippet="The Eiffel Tower is a landmark in the city of Paris, Tennessee.",
                url="https://en.wikipedia.org/wiki/Eiffel_Tower_(Paris,_Tennessee)",
                publisher="Wikipedia",
                published_at=None,
            ),
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="Eiffel Tower",
                snippet="The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
                url="https://en.wikipedia.org/wiki/Eiffel_Tower",
                publisher="Wikipedia",
                published_at=None,
            ),
        ],
    )
    assert tower_passages[0].title == "Eiffel Tower"
    assert tower_passages[0].stance == "corroborating"

    # 3. The rumor question stays related, and one debunk remains a cited lead.
    nasa_claim = (
        "NASA officially confirmed in 2024 that the Earth is flat and gravity "
        "does not exist anywhere on the planet."
    )
    assert (
        classify_stance(
            nasa_claim,
            "Earth to lose gravity for 7 seconds in August? Wild claims blame two black holes.",
            source_type="news",
        )
        == "related"
    )
    nasa_passages = rerank_evidence_passages(
        [(nasa_claim, 0.92)],
        [
            RawCandidatePassage(
                source_type="news",
                provider="Google News",
                title="NASA Debunks Viral Conspiracy About Earth Losing Gravity",
                snippet=(
                    "NASA confirmed the viral Earth gravity conspiracy claim is false and a hoax."
                ),
                url="https://news.example/debunk",
                publisher="Science Desk",
                published_at="2026-01-01T00:00:00Z",
            ),
            RawCandidatePassage(
                source_type="news",
                provider="Google News",
                title="Earth to lose gravity for 7 seconds in August? Wild claims spread",
                snippet=(
                    "Earth to lose gravity for 7 seconds in August? "
                    "Wild claims blame two black holes."
                ),
                url="https://news.example/rumor",
                publisher="Tabloid",
                published_at="2026-01-02T00:00:00Z",
            ),
        ],
    )
    _, nasa_verdict, _, nasa_summary = evaluate_claims_and_synthesize(
        [(nasa_claim, 0.92)], nasa_passages
    )
    assert nasa_verdict == "unverified"
    assert {passage.stance for passage in nasa_passages} == {"contradicting", "related"}
    assert nasa_summary is not None and "Key evidence" in nasa_summary

    # 4. Open WH-question keeps passages 'related' and includes grounded evidence quote.
    wh_query = "Who is the current president of the United States?"
    wh_passages = rerank_evidence_passages(
        [(wh_query, 0.55)],
        [
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="President of the United States",
                snippet=(
                    "The president of the United States is the head of state and head of "
                    "government of the United States. The incumbent serves a four-year term."
                ),
                url="https://en.wikipedia.org/wiki/President_of_the_United_States",
                publisher="Wikipedia",
                published_at=None,
            ),
            RawCandidatePassage(
                source_type="news",
                provider="Google News",
                title="White House briefing on economic policy",
                snippet="The president is not scheduled to hold a press conference today.",
                url="https://news.example/wh",
                publisher="Daily Wire",
                published_at="2026-01-03T00:00:00Z",
            ),
        ],
    )
    assert all(p.stance == "related" for p in wh_passages)
    _, wh_verdict, _, wh_summary = evaluate_claims_and_synthesize([(wh_query, 0.55)], wh_passages)
    assert wh_verdict == "unverified"
    assert wh_summary is not None and "Key evidence [" in wh_summary


def test_verification_produces_semantic_scores_event_clusters_and_deep_wikipedia_chunks() -> None:
    """Verify BERT semantic_score, HDBSCAN event_clusters, and deeper Wikipedia chunking."""
    from app.services.verification_service import build_proof_markdown

    claim = "The World Health Organization ended the COVID-19 emergency in May 2023."

    class _MockBertEmbedder:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            vecs = []
            for text in texts:
                low = text.lower()
                if "who" in low or "world health" in low or "covid-19" in low:
                    vecs.append([0.96, 0.28])
                else:
                    vecs.append([0.0, 1.0])
            return vecs

    long_wiki_intro = (
        "The COVID-19 pandemic was a global public health crisis tracked worldwide. "
        + ("Regional hospitals coordinated vaccination drives across continents. " * 22)
        + "\n\n== End of Public Health Emergency ==\n\n"
        + "On 5 May 2023, the World Health Organization officially ended the COVID-19 "
        "global public health emergency after convening its Emergency Committee."
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if "en.wikipedia.org" in request.url.host:
            assert "exintro" not in request.url.params
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": [
                            {
                                "index": 1,
                                "title": "COVID-19 pandemic",
                                "canonicalurl": "https://en.wikipedia.org/wiki/COVID-19_pandemic",
                                "extract": long_wiki_intro,
                            }
                        ]
                    }
                },
            )
        if "news.google.com" in request.url.host:
            return httpx.Response(
                200,
                text=(
                    '<?xml version="1.0" encoding="UTF-8"?><rss><channel>'
                    "<item>"
                    "<title>WHO ends COVID-19 global health emergency in May 2023 - Reuters</title>"
                    "<link>https://news.google.com/rss/articles/reuters-1</link>"
                    "<source>Reuters</source>"
                    "<description>"
                    "World Health Organization ended the COVID-19 emergency phase in May 2023."
                    "</description>"
                    "</item>"
                    "</channel></rss>"
                ),
            )
        if "api.gdeltproject.org" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "url": "https://apnews.example/who-covid-end",
                            "title": "UN agency lifts COVID-19 emergency declaration in May 2023",
                            "seendate": "20230505T150000Z",
                            "domain": "apnews.example",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    svc = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        enable_newsapi=False,
        enable_wikipedia_rag=True,
        enable_open_news_rag=True,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
        sentence_embedder=_MockBertEmbedder(),
    )
    res = svc.verify(text=claim, include_title_as_claim=False)
    proof_md = build_proof_markdown(claim, res)

    assert res.overall_verdict == "supported"
    assert res.evidence_passages
    assert all(p.semantic_score is not None for p in res.evidence_passages)
    assert any("5 May 2023" in p.snippet for p in res.evidence_passages)
    assert res.event_clusters
    assert res.event_clusters[0].cluster_id == 1
    assert res.event_clusters[0].event_date in {"2023-05", "2023-05-05"}
    assert "## Detected Event Clusters" in proof_md
    assert "Event #1" in proof_md


def test_rag_score_bounds_and_precision_guards() -> None:
    """Verify heuristic score bounds, off-topic BERT damping, and later-year NLI guard."""
    from types import SimpleNamespace

    from app.services.rag_retrieval import (
        RawCandidatePassage,
        build_search_queries,
        evaluate_claims_and_synthesize,
        rerank_evidence_passages,
    )

    from shared.contracts.verification import EventClusterSummary, EvidencePassage

    claim = "European Central Bank cut interest rates in 2024 as inflation cooled."

    # 1. Two independent supporting citations can clear the gate.
    high_passages = [
        EvidencePassage(
            id="E1",
            source_type="wikipedia",
            provider="Wikipedia",
            title="Monetary policy of the European Central Bank",
            snippet="The European Central Bank cut interest rates in June 2024.",
            url="https://en.wikipedia.org/wiki/ECB",
            publisher="Wikipedia",
            relevance_score=0.92,
            semantic_score=0.84,
            stance="corroborating",
            matched_claim_index=0,
            event_cluster=1,
        ),
        EvidencePassage(
            id="E2",
            source_type="news",
            provider="Publisher article",
            title="ECB lowers key interest rates in 2024",
            snippet="The ECB lowered key deposit rates in 2024 after inflation eased.",
            url="https://reuters.example/ecb-2024",
            publisher="Reuters",
            relevance_score=0.88,
            semantic_score=0.81,
            stance="corroborating",
            matched_claim_index=0,
            event_cluster=1,
        ),
    ]
    _, ver_sup, conf_sup, _ = evaluate_claims_and_synthesize(
        [(claim, 0.9)],
        high_passages,
        event_clusters=[
            EventClusterSummary(
                cluster_id=1,
                label="ECB 2024 rate cut",
                event_date="2024-06",
                stance="corroborating",
                passage_ids=["E1", "E2"],
                source_count=2,
                publishers=["Wikipedia", "Reuters"],
                coherence_score=0.83,
            )
        ],
    )
    assert ver_sup == "supported"
    assert conf_sup is None

    second_claim_passages = [p.model_copy(update={"matched_claim_index": 1}) for p in high_passages]
    weak_first_claim = high_passages[0].model_copy(update={"id": "E3", "relevance_score": 0.99})
    _, partial_verdict, _, partial_summary = evaluate_claims_and_synthesize(
        [("An unrelated allegation about a power outage.", 0.9), (claim, 0.8)],
        [weak_first_claim, *second_claim_passages],
    )
    assert partial_verdict == "partially_supported"
    assert partial_summary is not None
    assert "support 1 of 2 claims" in partial_summary
    assert "Key evidence [E1] for claim 2" in partial_summary

    # 2. Related coverage and contradictory evidence preserve their distinct statuses.
    related_only = [
        p.model_copy(update={"stance": "related", "event_cluster": None}) for p in high_passages
    ]
    _, ver_unv, conf_unv, _ = evaluate_claims_and_synthesize([(claim, 0.9)], related_only)
    assert ver_unv == "unverified"
    assert conf_unv is None

    contested = [
        high_passages[0],
        high_passages[1].model_copy(update={"stance": "contradicting"}),
    ]
    _, ver_con, conf_con, _ = evaluate_claims_and_synthesize([(claim, 0.9)], contested)
    assert ver_con == "contested"
    assert conf_con is None

    syndicated_copy = high_passages[1].model_copy(update={"id": "E3"})
    weak_contradiction = high_passages[1].model_copy(
        update={
            "id": "E4",
            "url": "https://example.com/ecb-correction",
            "stance": "contradicting",
            "relevance_score": 0.40,
        }
    )
    claim_items, verdict, _, _ = evaluate_claims_and_synthesize(
        [(claim, 0.9)], [*high_passages, syndicated_copy, weak_contradiction]
    )
    assert verdict == "contested"
    assert claim_items[0].contradicting_count == 1
    assert claim_items[0].evidence_ids[:2] == ["E1", "E4"]
    assert "2 supporting and 1 contradicting document(s)" in claim_items[0].rationale

    # 3. Low-BERT off-topic news (< 0.26) is damped below relevant Wikipedia, and 2026
    #    news without '2024' or refutation cues does not trigger a false contradiction.
    class _GuardEmbedder:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            vecs = []
            for item in texts:
                if "hockey" in item.lower():
                    vecs.append([0.10, 0.99])
                elif "hold" in item.lower():
                    vecs.append([0.60, 0.80])
                else:
                    vecs.append([0.99, 0.14])
            return vecs

    class _ContradictingNewsNLI:
        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[object]:
            return [SimpleNamespace(stance="contradicting") for _ in pairs]

    guarded = rerank_evidence_passages(
        [(claim, 0.9)],
        [
            RawCandidatePassage(
                source_type="news",
                provider="Google News",
                title="European Central Bank hockey cup charity match",
                snippet=(
                    "European Central Bank staff organized a hockey tournament while inflation "
                    "briefings paused for sports outreach."
                ),
                url="https://news.example/hockey",
                publisher="Wire",
                published_at="2024-07-01T10:00:00Z",
            ),
            RawCandidatePassage(
                source_type="news",
                provider="Google News",
                title="European Central Bank to hold interest rates as inflation cools",
                snippet=(
                    "European Central Bank policymakers expect to hold interest rates steady at "
                    "the 2026 meeting as eurozone inflation moderates."
                ),
                url="https://news.example/2026-hold",
                publisher="Wire",
                published_at="2026-12-01T10:00:00Z",
            ),
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="Monetary policy of the European Central Bank",
                snippet="The European Central Bank cut interest rates in June 2024.",
                url="https://en.wikipedia.org/wiki/ECB",
                publisher="Wikipedia",
                published_at=None,
            ),
        ],
        sentence_embedder=_GuardEmbedder(),
        nli_classifier=_ContradictingNewsNLI(),
    )
    assert guarded[0].source_type == "wikipedia"
    later_news = next((p for p in guarded if p.url == "https://news.example/2026-hold"), None)
    assert later_news is not None and later_news.stance == "related"
    offtopic = next((p for p in guarded if p.url == "https://news.example/hockey"), None)
    assert offtopic is None or offtopic.relevance_score < guarded[0].relevance_score

    # 4. Numeric Wikipedia title '100' is penalized below 'Boiling point', and fallback
    #    Wikipedia queries drop bare standalone numbers like '100'.
    sci_claim = (
        "Water boils at 100 degrees Celsius at standard sea level atmospheric pressure "
        "according to established physics textbooks."
    )
    _, sci_wiki = build_search_queries(sci_claim)
    assert sci_wiki and "100" not in sci_wiki[0].split()
    sci_passages = rerank_evidence_passages(
        [(sci_claim, 0.9)],
        [
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="100",
                snippet="100 (one hundred) is the natural number following 99 and preceding 101.",
                url="https://en.wikipedia.org/wiki/100",
                publisher="Wikipedia",
                published_at=None,
            ),
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="Boiling point",
                snippet="The boiling point of water is 100 degrees Celsius at sea level pressure.",
                url="https://en.wikipedia.org/wiki/Boiling_point",
                publisher="Wikipedia",
                published_at=None,
            ),
        ],
    )
    assert sci_passages[0].title == "Boiling point"

    # 5. NLI can identify a contradiction while one citation still requires review.
    class _StrongRefuteNLI:
        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[object]:
            return [SimpleNamespace(stance="contradicting", confidence=0.96) for _ in pairs]

    hoax_claim = "NASA confirmed Earth is flat and gravity does not exist."
    hoax_passages = rerank_evidence_passages(
        [(hoax_claim, 0.9)],
        [
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="Empirical evidence for the spherical shape of Earth",
                snippet=(
                    "Observations and spacecraft measurements confirm Earth is spherical "
                    "rather than flat and exerts measurable gravity everywhere."
                ),
                url="https://en.wikipedia.org/wiki/Spherical_Earth",
                publisher="Wikipedia",
                published_at=None,
            )
        ],
        nli_classifier=_StrongRefuteNLI(),
    )
    assert hoax_passages[0].relevance_score >= 0.85
    _, hoax_ver, hoax_conf, _ = evaluate_claims_and_synthesize([(hoax_claim, 0.9)], hoax_passages)
    assert hoax_passages[0].stance == "contradicting"
    assert hoax_ver == "unverified"
    assert hoax_conf is None

    # 6. Low-BERT (< 0.36) Wikipedia page with a different title year is skipped by NLI.
    class _LowBertAndWrongYearNLI:
        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[object]:
            return [SimpleNamespace(stance="contradicting", confidence=0.95) for _ in pairs]

    class _LowBertEmbedder:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            vecs = []
            for item in texts:
                if "paraguayan" in item.lower():
                    vecs.append([0.20, 0.98])
                else:
                    vecs.append([0.99, 0.14])
            return vecs

    ecb_claim = "European Central Bank cut interest rates in 2024 as inflation cooled."
    ecb_check = rerank_evidence_passages(
        [(ecb_claim, 0.9)],
        [
            RawCandidatePassage(
                source_type="wikipedia",
                provider="Wikipedia",
                title="2026 Paraguayan banking crisis",
                snippet=("The 2026 banking oversight reform changed central bank interest rates."),
                url="https://en.wikipedia.org/wiki/2026_Paraguayan_banking_crisis",
                publisher="Wikipedia",
                published_at=None,
            )
        ],
        sentence_embedder=_LowBertEmbedder(),
        nli_classifier=_LowBertAndWrongYearNLI(),
    )
    assert ecb_check[0].stance == "related"


def test_orchestrator_keeps_evidence_findings_without_rewriting_fusion() -> None:
    """A retrieval score leaves the forensic assessment and confidence intact."""
    from app.services.analysis_orchestrator import _merge_verification_findings

    from ai.fusion.inference.service import FusionService
    from shared.contracts.common import ModelMetadata
    from shared.contracts.enums import ModelRuntime, ModuleStatus, RiskTier
    from shared.contracts.nlp import CredibilityPrediction, NLPResult
    from shared.contracts.verification import (
        ClaimBusterSourceResult,
        EvidencePassage,
        EvidenceVerificationResult,
        FactCheckSourceResult,
        NewsVerificationSourceResult,
    )

    low_conf_nlp = NLPResult(
        status=ModuleStatus.LOW_CONFIDENCE,
        confidence=0.13,
        alphabetic_token_count=26,
        verdict="uncertain",
        predicted_label="reliable",
        label_probabilities={"reliable": 0.565, "fake": 0.435},
        credibility=CredibilityPrediction(
            risk_score=0.435, risk_tier=RiskTier.MODERATE, confidence=0.13
        ),
        model_meta=ModelMetadata(
            model_id="tinybert-4l-credibility-v2-2",
            model_version="2.2.0",
            runtime=ModelRuntime.PYTORCH,
            calibrated=True,
        ),
    )
    base_fusion = FusionService().fuse(nlp=low_conf_nlp)
    assert base_fusion.confidence == pytest.approx(0.13)

    def _make_ver(verdict: str, conf: float, stance: str) -> EvidenceVerificationResult:
        return EvidenceVerificationResult(
            status="completed",
            overall_verdict=verdict,  # type: ignore[arg-type]
            evidence_confidence=conf,
            grounded_summary=f"External RAG verdict: {verdict}.",
            fact_check=FactCheckSourceResult(status="unavailable"),
            claimbuster=ClaimBusterSourceResult(status="unavailable"),
            news_coverage=NewsVerificationSourceResult(status="available", total_results=1),
            evidence_passages=[
                EvidencePassage(
                    id="E1",
                    source_type="wikipedia",
                    provider="Wikipedia",
                    title="Reference",
                    snippet="Verified reference passage.",
                    url="https://en.wikipedia.org/wiki/Reference",
                    publisher="Wikipedia",
                    relevance_score=0.9,
                    stance=stance,  # type: ignore[arg-type]
                    matched_claim_index=0,
                )
            ],
        )

    for verdict, stance in (
        ("supported", "corroborating"),
        ("refuted", "contradicting"),
        ("partially_supported", "corroborating"),
    ):
        verification = _make_ver(verdict, 0.95, stance)
        result = _merge_verification_findings(base_fusion, verification)
        assert result.key_findings != base_fusion.key_findings
        assert result.model_dump(exclude={"key_findings"}) == base_fusion.model_dump(
            exclude={"key_findings"}
        )


def test_html_snippet_retains_sentence_boundaries() -> None:
    from app.services.verification_service import _clean_html_snippet

    cleaned = _clean_html_snippet("<ol><li>Headline one</li><li>Is this a question?</li></ol>")
    assert cleaned == "Headline one. Is this a question?"


def test_topical_overlap_morphological_roots_and_named_gnews_citations() -> None:
    """Morphological root overlap and named Google News publishers support accurate verdicts."""
    from app.services.rag_retrieval import (
        RawCandidatePassage,
        _has_topical_overlap,
        has_decisive_citations,
        rerank_evidence_passages,
    )

    from shared.contracts.verification import EvidencePassage

    assert _has_topical_overlap(
        "The Earth does not exert gravitational pull and is a flat disc.",
        "Spacecraft geodesy demonstrates Earth is an oblate spheroid with surface gravity.",
    )

    claim = "Viral post claims river bridge collapsed on Tuesday."
    p1 = EvidencePassage(
        id="E1",
        source_type="news",
        provider="Google News",
        title="Fact Check: River bridge remains open",
        snippet="Officials confirmed the river bridge did not collapse on Tuesday.",
        url="https://news.google.com/rss/articles/item-1",
        publisher="Alt News",
        relevance_score=0.72,
        stance="contradicting",
        matched_claim_index=0,
    )
    p2_same_pub = p1.model_copy(
        update={
            "id": "E2",
            "url": "https://news.google.com/rss/articles/item-2",
            "snippet": "Municipal engineers inspected the river bridge span after rumors.",
        }
    )
    p2_unnamed = p2_same_pub.model_copy(update={"publisher": "Google News"})
    p2_other_pub = p2_same_pub.model_copy(update={"publisher": "India Today"})

    assert not has_decisive_citations(claim, [p1, p2_same_pub])
    assert not has_decisive_citations(claim, [p1, p2_unnamed])
    assert has_decisive_citations(claim, [p1, p2_other_pub])

    class _LowScoreCE:
        def is_available(self) -> bool:
            return True

        def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [-3.0 for _ in pairs]

    cands = [
        RawCandidatePassage(
            source_type="news",
            provider="Google News",
            title="River bridge remains open after inspection",
            snippet="Officials confirmed the river bridge remained open on Tuesday.",
            url="https://altnews.example/bridge",
            publisher="Alt News",
            published_at=None,
        ),
        RawCandidatePassage(
            source_type="news",
            provider="Google News",
            title="Bridge maintenance bulletin",
            snippet="Routine bridge checks took place earlier this month.",
            url="https://other.example/bridge",
            publisher="Other Wire",
            published_at=None,
        ),
    ]
    baseline = rerank_evidence_passages([(claim, 0.9)], cands)
    ranked = rerank_evidence_passages(
        [(claim, 0.9)],
        cands,
        cross_encoder_reranker=_LowScoreCE(),
    )
    assert ranked[0].relevance_score >= round(0.80 * baseline[0].relevance_score, 4)


def test_sentence_level_nli_fallback_recovers_diluted_multisource_stance() -> None:
    """Multi-sentence passages neutral on full text resolve stance via top-sentence NLI retry."""
    from dataclasses import dataclass

    from app.services.rag_retrieval import RawCandidatePassage, rerank_evidence_passages

    @dataclass(frozen=True)
    class _NLIScore:
        stance: str
        entailment: float
        contradiction: float
        neutral: float
        confidence: float

    class _SentenceAwareNLI:
        def __init__(self) -> None:
            self.calls: list[list[tuple[str, str]]] = []

        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[_NLIScore]:
            self.calls.append(list(pairs))
            out: list[_NLIScore] = []
            for premise, _hyp in pairs:
                # Full multi-sentence snippet returns neutral; focused single sentence refutes.
                if "Background history from 1990" in premise:
                    out.append(_NLIScore("related", 0.05, 0.10, 0.85, 0.85))
                elif "did not ban Haldiram" in premise:
                    out.append(_NLIScore("contradicting", 0.02, 0.91, 0.07, 0.91))
                else:
                    out.append(_NLIScore("related", 0.05, 0.05, 0.90, 0.90))
            return out

    claim = "FDA banned all Haldiram food products nationwide in 2024."
    cand = RawCandidatePassage(
        source_type="news",
        provider="Example Press",
        title="Haldiram import review update",
        snippet=(
            "Background history from 1990 explains routine spice inspections. "
            "Regional warehouses expanded distribution networks last decade. "
            "Federal regulators did not ban Haldiram food products nationwide in 2024."
        ),
        url="https://example.org/haldiram-update",
        publisher="Example Press",
        published_at="2024-06-10T10:00:00Z",
    )
    nli = _SentenceAwareNLI()
    passages = rerank_evidence_passages([(claim, 0.95)], [cand], nli_classifier=nli)
    assert len(nli.calls) == 2
    assert len(passages) == 1
    assert passages[0].stance == "contradicting"


def test_pakistani_ministry_and_capital_do_not_trigger_homonym_conflict() -> None:
    """National claim mentioning Pakistan stays compatible with Islamabad / Finance Division."""
    from dataclasses import dataclass

    from app.services.rag_retrieval import RawCandidatePassage, rerank_evidence_passages

    @dataclass(frozen=True)
    class _RefuteNLI:
        stance: str = "contradicting"
        entailment: float = 0.01
        contradiction: float = 0.98
        neutral: float = 0.01
        confidence: float = 0.98

    class _NLI:
        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[_RefuteNLI]:
            return [_RefuteNLI() for _ in pairs]

    claim = "OGRA increased the petrol price by Rs 45 per litre across Pakistan in December 2026."
    cand = RawCandidatePassage(
        source_type="news",
        provider="Publisher article",
        title="Govt cuts diesel price by Rs4 per litre, keeps petrol price unchanged",
        snippet=(
            "ISLAMABAD: OGRA and the Finance Division did not increase petrol prices in "
            "December 2026, keeping the petrol rate unchanged while cutting diesel by Rs 4."
        ),
        url="https://www.dawn.com/news/2049896/petrol-unchanged",
        publisher="Dawn",
        published_at="2026-12-08T17:30:00Z",
    )
    passages = rerank_evidence_passages([(claim, 0.9)], [cand], nli_classifier=_NLI())
    assert len(passages) == 1
    assert passages[0].stance == "contradicting"


def test_orchestrator_translates_urdu_text_for_nlp_and_adds_warning(tmp_path: Path) -> None:
    """Urdu text submitted to AnalysisOrchestrator is translated to English before NLP/Geo."""
    from contextlib import contextmanager

    from app.core.config import Settings
    from app.db.models import Base
    from app.db.session import dispose_engine, get_engine, session_scope
    from app.schemas.analysis import TextAnalysisCreateRequest
    from app.services.analysis_orchestrator import AnalysisOrchestrator

    from ai.fusion.inference.service import FusionService
    from shared.contracts.common import ModelMetadata
    from shared.contracts.enums import ModelRuntime, ModuleStatus, RiskTier
    from shared.contracts.geolocation import GeolocationResult
    from shared.contracts.nlp import CredibilityPrediction, NLPResult
    from shared.contracts.ocr import OCRResult
    from shared.contracts.verification import (
        ClaimBusterSourceResult,
        EvidenceVerificationResult,
        FactCheckSourceResult,
        NewsVerificationSourceResult,
    )
    from shared.contracts.vision import VisionResult

    class _StubUrduTranslator:
        def is_available(self) -> bool:
            return True

        def translate_texts(self, texts: list[str]) -> list[str]:
            return [
                (
                    "The Khyber Pakhtunkhwa government officially announced winter vacations "
                    "for all public and private schools in December 2026."
                )
                for _ in texts
            ]

    class _RecordingNLP:
        def __init__(self) -> None:
            self.seen_texts: list[str | None] = []

        def analyze(self, *, user_text: str | None, ocr_text: str | None = None) -> NLPResult:
            del ocr_text
            self.seen_texts.append(user_text)
            return NLPResult(
                status=ModuleStatus.SUCCESS,
                confidence=0.72,
                alphabetic_token_count=18,
                verdict="potentially_reliable",
                predicted_label="reliable",
                label_probabilities={"reliable": 0.86, "fake": 0.14},
                credibility=CredibilityPrediction(
                    risk_score=0.14, risk_tier=RiskTier.LOW, confidence=0.72
                ),
                model_meta=ModelMetadata(
                    model_id="stub-nlp",
                    model_version="1.0.0",
                    runtime=ModelRuntime.PYTORCH,
                    calibrated=True,
                ),
            )

    class _StubGeo:
        def __init__(self) -> None:
            self.seen_texts: list[str | None] = []

        def analyze(
            self,
            *,
            entities: object = None,
            user_text: str | None = None,
            ocr_text: str | None = None,
            exif_gps: object = None,
        ) -> GeolocationResult:
            del entities, ocr_text, exif_gps
            self.seen_texts.append(user_text)
            return GeolocationResult(status=ModuleStatus.MISSING_RESULTS)

    class _StubVision:
        def analyze(self, *args: object, **kwargs: object) -> VisionResult:
            raise AssertionError("Vision should not run for text input")

    class _StubOCR:
        def extract(self, *args: object, **kwargs: object) -> OCRResult:
            raise AssertionError("OCR should not run for text input")

    class _StubSampler:
        def sample(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("Sampler should not run for text input")

    class _StubVerification:
        def verify(self, **kwargs: object) -> EvidenceVerificationResult:
            del kwargs
            return EvidenceVerificationResult(
                status="skipped",
                overall_verdict="insufficient_evidence",
                grounded_summary="Skipped in unit test.",
                fact_check=FactCheckSourceResult(status="unavailable"),
                claimbuster=ClaimBusterSourceResult(status="unavailable"),
                news_coverage=NewsVerificationSourceResult(status="unavailable"),
            )

    dispose_engine()
    db_path = tmp_path / "urdu_orch.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        geocoder_allow_live=False,
        verification_allow_live=False,
    )
    engine = get_engine(settings)
    Base.metadata.create_all(engine)

    @contextmanager
    def _provider():
        with session_scope(settings) as s:
            yield s

    nlp_stub = _RecordingNLP()
    geo_stub = _StubGeo()
    orchestrator = AnalysisOrchestrator(
        settings=settings,
        nlp_service=nlp_stub,
        vision_service=_StubVision(),
        ocr_service=_StubOCR(),
        geolocation_service=geo_stub,
        fusion_service=FusionService(),
        video_sampler=_StubSampler(),
        verification_service=_StubVerification(),  # type: ignore[arg-type]
        session_provider=_provider,
        urdu_translator=_StubUrduTranslator(),
    )
    urdu_claim = (
        "خیبر پختونخوا حکومت نے دسمبر دو ہزار چھبیس میں تمام سرکاری اور نجی "
        "اسکولوں کی سردیوں کی تعطیلات کا باضابطہ اعلان کر دیا ہے"
    )
    try:
        response = orchestrator._execute_text_sync(
            TextAnalysisCreateRequest(text=urdu_claim),
            tracked_id=[],
        )
        assert nlp_stub.seen_texts == [
            "The Khyber Pakhtunkhwa government officially announced winter vacations "
            "for all public and private schools in December 2026."
        ]
        assert geo_stub.seen_texts == nlp_stub.seen_texts
        assert response.results.nlp is not None
        assert "translated_urdu_input_for_nlp" in response.results.nlp.warnings
    finally:
        dispose_engine()


def test_orchestrator_translates_urdu_ocr_text_for_image_nlp_and_geo(tmp_path: Path) -> None:
    """Urdu OCR text extracted from an image is translated to English before NLP and Geo."""
    import io
    from contextlib import contextmanager

    from app.core.config import Settings
    from app.db.models import Base
    from app.db.session import dispose_engine, get_engine, session_scope
    from app.services.analysis_orchestrator import AnalysisOrchestrator
    from PIL import Image

    from ai.fusion.inference.service import FusionService
    from shared.contracts.common import ModelMetadata
    from shared.contracts.enums import InputType, ModelRuntime, ModuleStatus, RiskTier
    from shared.contracts.geolocation import GeolocationResult
    from shared.contracts.nlp import CredibilityPrediction, NLPResult
    from shared.contracts.ocr import OCRResult
    from shared.contracts.verification import (
        ClaimBusterSourceResult,
        EvidenceVerificationResult,
        FactCheckSourceResult,
        NewsVerificationSourceResult,
    )
    from shared.contracts.vision import VisionResult

    urdu_ocr = "لاہور میں آج شدید بارش کا امکان ہے اور تمام سرکاری اسکول کھلے رہیں گے"
    translated_en = (
        "Heavy rainfall is expected in Lahore today and all public schools will remain open."
    )

    class _StubTranslator:
        def is_available(self) -> bool:
            return True

        def translate_texts(self, texts: list[str]) -> list[str]:
            return [translated_en for _ in texts]

    class _StubUrduOCR:
        def extract(self, *args: object, **kwargs: object) -> OCRResult:
            del args, kwargs
            return OCRResult(
                status=ModuleStatus.SUCCESS,
                confidence=0.91,
                cleaned_text=urdu_ocr,
                raw_text=urdu_ocr,
                alphabetic_token_count=14,
                frames_sampled=1,
            )

    class _RecordingNLP:
        def __init__(self) -> None:
            self.seen_ocr: list[str | None] = []

        def analyze(self, *, user_text: str | None, ocr_text: str | None = None) -> NLPResult:
            del user_text
            self.seen_ocr.append(ocr_text)
            return NLPResult(
                status=ModuleStatus.SUCCESS,
                confidence=0.72,
                alphabetic_token_count=14,
                verdict="potentially_reliable",
                predicted_label="reliable",
                label_probabilities={"reliable": 0.86, "fake": 0.14},
                credibility=CredibilityPrediction(
                    risk_score=0.14, risk_tier=RiskTier.LOW, confidence=0.72
                ),
                model_meta=ModelMetadata(
                    model_id="stub-nlp",
                    model_version="1.0.0",
                    runtime=ModelRuntime.PYTORCH,
                    calibrated=True,
                ),
            )

    class _RecordingGeo:
        def __init__(self) -> None:
            self.seen_ocr: list[str | None] = []

        def analyze(self, **kwargs: object) -> GeolocationResult:
            self.seen_ocr.append(kwargs.get("ocr_text"))  # type: ignore[arg-type]
            return GeolocationResult(status=ModuleStatus.MISSING_RESULTS)

    class _StubVision:
        def analyze(self, *args: object, **kwargs: object) -> VisionResult:
            del args, kwargs
            return VisionResult(status=ModuleStatus.MISSING_RESULTS, sampled_frame_count=1)

    class _StubSampler:
        def sample(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("not used")

    class _StubVerification:
        def verify(self, **kwargs: object) -> EvidenceVerificationResult:
            del kwargs
            return EvidenceVerificationResult(
                status="unavailable",
                fact_check=FactCheckSourceResult(status="unavailable"),
                claimbuster=ClaimBusterSourceResult(status="unavailable"),
                news_coverage=NewsVerificationSourceResult(status="unavailable"),
            )

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (245, 245, 245)).save(buf, format="PNG")
    dispose_engine()
    db_path = tmp_path / "urdu_ocr_orch.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        media_storage_dir=str(tmp_path / "media"),
        geocoder_allow_live=False,
        verification_allow_live=False,
    )
    Base.metadata.create_all(get_engine(settings))

    @contextmanager
    def _provider():
        with session_scope(settings) as s:
            yield s

    nlp_stub = _RecordingNLP()
    geo_stub = _RecordingGeo()
    orch = AnalysisOrchestrator(
        settings=settings,
        nlp_service=nlp_stub,
        vision_service=_StubVision(),
        ocr_service=_StubUrduOCR(),
        geolocation_service=geo_stub,
        fusion_service=FusionService(),
        video_sampler=_StubSampler(),
        verification_service=_StubVerification(),  # type: ignore[arg-type]
        session_provider=_provider,
        urdu_translator=_StubTranslator(),
    )
    try:
        resp = orch._execute_image_sync(
            file_bytes=buf.getvalue(),
            original_filename="urdu_meme.png",
            declared_mime="image/png",
            input_type=InputType.MEME,
            text=None,
            source_context=None,
            skip_cache=True,
            tracked_id=[],
        )
        assert nlp_stub.seen_ocr == [translated_en]
        assert geo_stub.seen_ocr == [translated_en]
        assert resp.results.nlp is not None
        assert "translated_urdu_input_for_nlp" in resp.results.nlp.warnings
    finally:
        dispose_engine()


def test_question_answering_polar_and_wh_plus_low_bert_floor() -> None:
    """Verify WH direct answers, Yes/No question NLI hypothesis alignment, and low-BERT guard."""
    from dataclasses import dataclass

    from app.services.rag_retrieval import (
        RawCandidatePassage,
        evaluate_claims_and_synthesize,
        is_any_question,
        is_polar_question,
        polar_question_to_hypothesis,
        rerank_evidence_passages,
    )

    wh_q = "Can you tell me what is the capital of Pakistan?"
    polar_q = "Is Islamabad the capital of Pakistan?"
    assert is_any_question(wh_q)
    assert is_polar_question(polar_q)
    assert polar_question_to_hypothesis(polar_q) == "Islamabad is the capital of Pakistan."

    wiki_cand = RawCandidatePassage(
        source_type="wikipedia",
        provider="Wikipedia",
        title="Islamabad",
        snippet=(
            "Islamabad is the capital city of Pakistan. "
            "It is the country's ninth-most populous city."
        ),
        url="https://en.wikipedia.org/wiki/Islamabad",
        publisher="Wikipedia",
        published_at=None,
    )
    wh_passages = rerank_evidence_passages([(wh_q, 0.6)], [wiki_cand])
    assert all(p.stance == "related" for p in wh_passages)
    wh_items, wh_verdict, _, wh_summary = evaluate_claims_and_synthesize([(wh_q, 0.6)], wh_passages)
    assert wh_verdict == "unverified"
    assert wh_summary is not None
    assert "Direct answer from retrieved sources" in wh_summary
    assert "Islamabad is the capital city of Pakistan." in wh_summary
    assert "Key evidence [" in wh_summary
    assert "Answered from retrieved reference coverage" in wh_items[0].rationale

    @dataclass(frozen=True)
    class _NLIScore:
        stance: str
        entailment: float
        contradiction: float
        neutral: float
        confidence: float

    class _PolarAwareNLI:
        def __init__(self) -> None:
            self.seen_hypotheses: list[str] = []

        def is_available(self) -> bool:
            return True

        def predict_stance_batch(self, pairs: list[tuple[str, str]]) -> list[_NLIScore]:
            self.seen_hypotheses.extend(hyp for _p, hyp in pairs)
            return [_NLIScore("corroborating", 0.94, 0.02, 0.04, 0.94) for _ in pairs]

    class _LowBertEmbedder:
        embedding_centering = False
        semantic_floor = 0.36

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            out = []
            for t in texts:
                if "global climate" in t.lower():
                    out.append([1.0, 0.0])
                else:
                    out.append([0.1, 0.99])  # Low cosine similarity ~0.10 < 0.36 floor
            return out

    nli = _PolarAwareNLI()
    news_cand = RawCandidatePassage(
        source_type="news",
        provider="Dawn",
        title="Islamabad marked capital milestone",
        snippet="Islamabad is the capital of Pakistan and hosts all federal ministries.",
        url="https://www.dawn.com/news/101",
        publisher="Dawn",
        published_at="2026-01-05T00:00:00Z",
    )
    polar_passages = rerank_evidence_passages(
        [(polar_q, 0.7)],
        [wiki_cand, news_cand],
        nli_classifier=nli,
    )
    assert any(h == "Islamabad is the capital of Pakistan." for h in nli.seen_hypotheses)
    _, polar_verdict, _, polar_summary = evaluate_claims_and_synthesize(
        [(polar_q, 0.7)], polar_passages
    )
    assert polar_verdict == "supported"
    assert polar_summary is not None and polar_summary.startswith("Answer: Yes — ")

    # Low-BERT off-topic passage must never remain 'corroborating' even with shared lexical terms.
    off_topic_claim = "This article covers global climate policy negotiations in Paris."
    off_topic_cand = RawCandidatePassage(
        source_type="news",
        provider="News",
        title="Global test drivers race in Paris cafe exhibition",
        snippet="Visitors sampled cafe menus during an exhibition race in Paris.",
        url="https://news.example/cafe",
        publisher="Daily Cafe",
        published_at="2026-01-05T00:00:00Z",
    )
    filtered = rerank_evidence_passages(
        [(off_topic_claim, 0.8)],
        [off_topic_cand],
        nli_classifier=nli,
        sentence_embedder=_LowBertEmbedder(),
    )
    assert all(p.stance == "related" for p in filtered)


def test_nlp_service_guards_untranslated_urdu_and_verify_persists_report(tmp_path: Path) -> None:
    """Raw Urdu script is not scored by English RoBERTa; /verify persists into /analyses."""
    from app.dependencies import (
        get_geolocation_service,
        get_verification_service,
    )
    from app.dependencies.services import get_urdu_translator

    from ai.nlp.config import NLPConfig
    from ai.nlp.inference.service import NLPService

    reg_file = tmp_path / "empty_reg.yaml"
    reg_file.write_text("schema_version: '1.0'\nmodels: {}\n", encoding="utf-8")

    class _NeverCallEnglishClassifier:
        def predict(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("English RoBERTa classifier must not score raw Urdu script")

    nlp_svc = NLPService(
        NLPConfig(registry_path=reg_file),
        credibility_classifier=_NeverCallEnglishClassifier(),  # type: ignore[arg-type]
    )
    urdu_res = nlp_svc.analyze(
        user_text=(
            "پاکستان میں پیٹرول کی قیمتوں میں کمی کا اعلان کیا گیا ہے "
            "اور تمام شہروں میں نئی قیمتیں نافذ ہیں"
        )
    )
    assert urdu_res.status == ModuleStatus.INSUFFICIENT_INPUT
    assert "untranslated_urdu_input" in urdu_res.warnings

    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'verify_persist.db').as_posix()}",
        model_registry_path=str(reg_file),
        geocoder_allow_live=False,
        verification_allow_live=True,
    )

    def _wiki_only(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "title": "Islamabad",
                            "fullurl": "https://en.wikipedia.org/wiki/Islamabad",
                            "extract": "Islamabad is the capital city of Pakistan.",
                        }
                    ]
                }
            },
        )

    class _UrduAwareGeo:
        def __init__(self) -> None:
            self.seen: list[str | None] = []

        def analyze(self, *, user_text: str | None = None, **_kwargs: object) -> GeolocationResult:
            self.seen.append(user_text)
            return GeolocationResult(status=ModuleStatus.MISSING_RESULTS)

    class _TranslatorStub:
        def is_available(self) -> bool:
            return True

        def translate_texts(self, texts: list[str]) -> list[str]:
            return ["Petrol prices were reduced in Pakistan." for _ in texts]

    app = create_app(settings)
    Base.metadata.create_all(get_engine(settings))
    svc = EvidenceVerificationService(
        enable_google_fact_check=False,
        enable_claimbuster=False,
        enable_newsapi=False,
        enable_open_news_rag=False,
        enable_wikipedia_rag=True,
        urdu_translator=_TranslatorStub(),
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_wiki_only)),
    )
    geo_spy = _UrduAwareGeo()
    app.dependency_overrides[get_verification_service] = lambda: svc
    app.dependency_overrides[get_geolocation_service] = lambda: geo_spy
    app.dependency_overrides[get_urdu_translator] = lambda: _TranslatorStub()

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/verify",
                json={"claim": "Is Islamabad the capital of Pakistan?"},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["analysis"] is not None
            aid = body["analysis"]["analysis_id"]
            history = client.get("/api/v1/analyses")
            assert history.status_code == 200
            assert any(item["analysis_id"] == aid for item in history.json()["items"])

            urdu_resp = client.post(
                "/api/v1/verify",
                json={"claim": "پاکستان میں پیٹرول کی قیمتوں میں کمی کا اعلان کیا گیا ہے"},
            )
            assert urdu_resp.status_code == 200
            assert any("Pakistan" in (item or "") for item in geo_spy.seen)
    finally:
        dispose_engine()


def test_stance_guards_handle_continuity_negation_metrics_allegations_and_fact_verdicts() -> None:
    """Verify continuity refutations, numeric conflicts, allegations, and verdicts."""
    from app.services.rag_retrieval import apply_factual_stance_guards, classify_stance

    # Continuity negation ("ceased since YYYY" refuted by later continued year)
    cont_claim = "The factory has ceased coal burning completely since 2021."
    cont_passage = (
        "Industrial audits found the facility continued burning coal throughout 2022 and 2023."
    )
    heur_cont = classify_stance(cont_claim, cont_passage)
    assert heur_cont == "contradicting"
    assert (
        apply_factual_stance_guards(
            cont_claim,
            cont_passage,
            title=cont_passage,
            stance=heur_cont,
        )
        == "contradicting"
    )

    # Preventive avoidance ("avoided a strike" corroborated by "did not call a strike")
    assert (
        classify_stance(
            "The railway union avoided a strike after reaching a midnight agreement.",
            "Union leaders did not call a strike after signing an eleventh-hour wage "
            "settlement at midnight.",
        )
        == "corroborating"
    )

    # Incompatible single metric on tightly overlapping subject vs unrelated numbers
    assert (
        classify_stance(
            "The bridge span stretches 12 kilometers across the strait.",
            "Civil engineering blueprints list the bridge span's exact length as 3.2 kilometers.",
        )
        == "contradicting"
    )
    assert (
        classify_stance(
            "Government oil revenue in Nigeria dropped by 60 percent this quarter.",
            "According to telecom surveys, only 12 percent of rural households had "
            "broadband access in 2022.",
        )
        == "related"
    )

    # Defense counsel statements & compound omission remain uncorroborated ("related")
    counsel_claim = "The suspect denied ever visiting Karachi before 2025."
    counsel_passage = "The suspect never set foot in Karachi prior to 2025, defense counsel stated."
    assert (
        apply_factual_stance_guards(
            counsel_claim,
            counsel_passage,
            title=counsel_passage,
            stance=classify_stance(counsel_claim, counsel_passage),
        )
        == "related"
    )
    assert (
        classify_stance(
            "Dawn reported that Karachi port handled record cargo and waived all customs "
            "duties in May.",
            "Dawn reported that Karachi port terminal volume increased during May.",
        )
        == "related"
    )

    # True fact-check verdict anchored on primary capitalized subject
    fc_claim = "Kamala Harris failed the California bar exam on her first attempt."
    fc_title = (
        "Fact check: Claim about Kamala Harris and Amy Coney Barrett legal "
        "backgrounds is TRUE - USA TODAY"
    )
    assert (
        apply_factual_stance_guards(
            fc_claim,
            fc_title,
            title=fc_title,
            stance="related",
        )
        == "corroborating"
    )
