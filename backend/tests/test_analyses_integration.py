"""End-to-end integration tests for FastAPI multimodal orchestration and history APIs."""

import asyncio
import io
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

import httpx
import numpy as np
import pytest
from app.core.config import Settings
from app.db.models import Analysis, Base, ExtractedLocation, ModuleResult, UploadedFileMetadata
from app.db.session import dispose_engine, get_engine
from app.dependencies import (
    get_fusion_service,
    get_geolocation_service,
    get_nlp_service,
    get_ocr_service,
    get_video_frame_sampler,
    get_vision_service,
)
from app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from shared.contracts.common import ModelMetadata
from shared.contracts.enums import (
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
from shared.contracts.ocr import BoundingBox, OCRResult, OCRTextRegion
from shared.contracts.vision import (
    DeepfakePrediction,
    ELAArtifact,
    EXIFForensics,
    GPSCoordinates,
    ManipulationPrediction,
    VisionResult,
)
from shared.interfaces.vision_service import SampledFrame


def _make_jpeg_bytes(*, with_exif_gps: bool = True) -> bytes:
    img = Image.new("RGB", (96, 96), (90, 140, 190))
    buf = io.BytesIO()
    if with_exif_gps:
        exif = img.getexif()
        exif[0x010F] = "Canon"
        exif[0x0110] = "EOS R5"
        exif[0x0131] = "Adobe Photoshop 25.0"
        exif.get_ifd(0x8769)[0x9003] = "2026:11:27 10:15:30"
        exif.get_ifd(0x8825).update(
            {
                1: "N",
                2: (46.0, 12.0, 15.84),
                3: "E",
                4: (6.0, 8.0, 35.52),
                5: b"\x00",
                6: 375.0,
            }
        )
        img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_mp4_bytes(*, num_frames: int = 12, fps: float = 4.0) -> bytes:
    import cv2

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td) / "clip.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (96, 72))
        try:
            for idx in range(num_frames):
                frame = np.full((72, 96, 3), (idx * 19) % 255, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return tmp_path.read_bytes()


def _setup_test_app(tmp_path: Path, **setting_overrides: object) -> tuple[object, Path]:
    dispose_engine()
    db_file = tmp_path / "integration.db"
    storage_dir = tmp_path / "storage"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_file.as_posix()}",
        media_storage_dir=str(storage_dir),
        geocoder_allow_live=False,
        verification_allow_live=False,
        **setting_overrides,
    )
    engine = get_engine(settings)
    Base.metadata.create_all(engine)
    app = create_app(settings)
    return app, storage_dir


class _StubNLP:
    def __init__(self, *, delay_seconds: float = 0.0, risk_score: float = 0.78) -> None:
        self.delay_seconds = delay_seconds
        self.risk_score = risk_score
        self.calls: list[tuple[str | None, str | None]] = []

    def analyze(self, *, user_text: str | None, ocr_text: str | None = None) -> NLPResult:
        if self.delay_seconds > 0.0:
            time.sleep(self.delay_seconds)
        self.calls.append((user_text, ocr_text))
        combined = " ".join(p for p in (user_text, ocr_text) if p and p.strip())
        tokens = combined.split()
        if len(tokens) < 15:
            return NLPResult(
                status=ModuleStatus.INSUFFICIENT_INPUT,
                alphabetic_token_count=len(tokens),
                verdict="insufficient_information",
            )
        tier = RiskTier.HIGH if self.risk_score >= 0.70 else RiskTier.LOW
        source = "ocr_text" if (ocr_text and not user_text) else "user_text"
        entities: list[NamedEntity] = []
        if "Geneva" in combined:
            idx = combined.index("Geneva")
            entities.append(
                NamedEntity(
                    text="Geneva",
                    label="GPE",
                    start_char=idx,
                    end_char=idx + 6,
                    source=source,
                    is_geographic=True,
                    location_entity_type=LocationEntityType.GPE,
                )
            )
        return NLPResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.88,
            model_meta=ModelMetadata(
                model_id="stub-deberta-v3",
                model_version="1.0.0",
                runtime=ModelRuntime.PYTORCH,
                calibrated=True,
                latency_ms=8,
            ),
            alphabetic_token_count=len(tokens),
            verdict="potentially_fake" if self.risk_score >= 0.50 else "potentially_reliable",
            credibility=CredibilityPrediction(
                risk_score=self.risk_score,
                risk_tier=tier,
                confidence=0.88,
            ),
            entities=entities,
        )


class _StubVision:
    def __init__(self, *, crash: bool = False, risk_score: float = 0.68) -> None:
        self.crash = crash
        self.risk_score = risk_score
        self.seen_frame_counts: list[int] = []

    def analyze(
        self,
        media_path: Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: Sequence[SampledFrame] | None = None,
        artifact_output_dir: Path | None = None,
        artifact_url_prefix: str | None = None,
    ) -> VisionResult:
        del media_path, declared_mime_type, artifact_url_prefix
        if self.crash:
            raise RuntimeError("Simulated CV runtime error")

        frames = len(shared_frames) if shared_frames is not None else 1
        self.seen_frame_counts.append(frames)
        ela_url: str | None = None
        if input_type != InputType.VIDEO and artifact_output_dir is not None:
            artifact_output_dir.mkdir(parents=True, exist_ok=True)
            ela_path = artifact_output_dir / "temp_ela.png"
            Image.new("RGB", (32, 32), (200, 30, 30)).save(ela_path, format="PNG")
            ela_url = str(ela_path)

        return VisionResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.84,
            model_meta=ModelMetadata(
                model_id="stub-convnext-tamper",
                model_version="1.0.0",
                runtime=ModelRuntime.PYTORCH,
                latency_ms=10,
            ),
            sampled_frame_count=frames,
            visual_risk_score=self.risk_score,
            ela=(
                ELAArtifact(status=ModuleStatus.MISSING_RESULTS)
                if input_type == InputType.VIDEO
                else ELAArtifact(
                    status=ModuleStatus.SUCCESS,
                    artifact_url=ela_url,
                    anomaly_score=0.4,
                )
            ),
            exif=(
                EXIFForensics(status=ModuleStatus.MISSING_RESULTS, exif_present=False)
                if input_type == InputType.VIDEO
                else EXIFForensics(
                    status=ModuleStatus.SUCCESS,
                    exif_present=True,
                    gps=GPSCoordinates(latitude=46.2044, longitude=6.1432),
                )
            ),
            manipulation=ManipulationPrediction(
                status=ModuleStatus.SUCCESS,
                manipulation_score=self.risk_score,
                risk_tier=RiskTier.MODERATE,
                confidence=0.84,
                is_synthetic_suspected=True,
            ),
            deepfake=DeepfakePrediction(
                status=ModuleStatus.MISSING_RESULTS,
                faces_detected=0,
                frames_evaluated=frames,
            ),
        )


class _StubOCR:
    def __init__(self, text: str) -> None:
        self.text = text
        self.seen_frame_counts: list[int] = []

    def extract(
        self,
        media_path: Path,
        *,
        input_type: InputType = InputType.IMAGE,
        declared_mime_type: str | None = None,
        shared_frames: Sequence[SampledFrame] | None = None,
        languages: Sequence[str] | None = None,
    ) -> OCRResult:
        del media_path, declared_mime_type, languages
        frames = len(shared_frames) if (input_type == InputType.VIDEO and shared_frames) else 1
        self.seen_frame_counts.append(frames)
        return OCRResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.91,
            model_meta=ModelMetadata(
                model_id="stub-easyocr-en",
                model_version="1.7.2",
                runtime=ModelRuntime.EASYOCR,
                is_baseline=True,
                latency_ms=6,
            ),
            raw_text=self.text,
            cleaned_text=self.text,
            alphabetic_token_count=len(self.text.split()),
            regions=[
                OCRTextRegion(
                    text=self.text[:200],
                    confidence=0.91,
                    bbox=BoundingBox(x_min=5.0, y_min=5.0, x_max=80.0, y_max=40.0),
                )
            ],
            frames_sampled=frames,
        )


class _StubGeo:
    def analyze(
        self,
        *,
        entities: Sequence[NamedEntity] | None = None,
        user_text: str | None = None,
        ocr_text: str | None = None,
        exif_gps: GPSCoordinates | None = None,
    ) -> GeolocationResult:
        del entities
        combined = " ".join(p for p in (user_text, ocr_text) if p)
        locs: list[ResolvedLocation] = []
        if "Geneva" in combined:
            locs.append(
                ResolvedLocation(
                    surface_form="Geneva",
                    resolved_name="Geneva, Switzerland",
                    entity_type=LocationEntityType.GPE,
                    provenance=(
                        LocationProvenance.OCR_TEXT
                        if ocr_text and "Geneva" in ocr_text
                        else LocationProvenance.USER_TEXT
                    ),
                    latitude=46.2044,
                    longitude=6.1432,
                    country_code="CH",
                    provider=GeocoderProvider.NOMINATIM,
                    confidence=0.92,
                )
            )
        if exif_gps is not None:
            locs.append(
                ResolvedLocation(
                    surface_form="EXIF GPS",
                    resolved_name="EXIF GPS",
                    entity_type=LocationEntityType.EXIF_GPS,
                    provenance=LocationProvenance.EXIF_GPS,
                    latitude=exif_gps.latitude,
                    longitude=exif_gps.longitude,
                    provider=GeocoderProvider.EXIF_METADATA,
                    confidence=0.95,
                )
            )
        if not locs:
            return GeolocationResult(status=ModuleStatus.MISSING_RESULTS)
        return GeolocationResult(
            status=ModuleStatus.SUCCESS,
            confidence=0.92,
            locations=locs,
            exif_gps_present=(exif_gps is not None),
        )


def test_real_modules_end_to_end_text_image_and_video_without_fake_scores(tmp_path: Path) -> None:
    """Real NLP/Vision/OCR/Geo/Fusion execute across text, image, and video endpoints."""
    empty_registry = tmp_path / "empty_registry.yaml"
    empty_registry.write_text("schema_version: '1.0'\nmodels: {}\n", encoding="utf-8")
    app, storage_dir = _setup_test_app(tmp_path, model_registry_path=str(empty_registry))
    try:
        with TestClient(app) as client:
            health = client.get("/api/v1/health")
            assert health.status_code == 200 and health.json()["status"] == "ok"

            # 1. Text workflow (real NLPService + GeolocationService + FusionService).
            txt_resp = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": (
                        "Officials in Geneva confirmed scheduled water pipeline maintenance across "
                        "three neighborhoods starting early Tuesday morning without disruption."
                    ),
                    "source_context": "wire-test",
                },
            )
            assert txt_resp.status_code == 200
            txt_body = txt_resp.json()
            assert txt_body["input_type"] == "text"
            assert txt_body["status"] == "partial"
            assert txt_body["results"]["nlp"]["status"] == "unavailable_model"
            assert txt_body["final_result"]["assessment_label"] == "insufficient_evidence"
            assert txt_body["final_result"]["overall_risk_score"] is None

            # 2. Image workflow (real Vision ELA+EXIF + OCR + NLP + Geo + Fusion).
            before_staging = {p.name for p in Path(tempfile.gettempdir()).glob("misinfo_stage_*")}
            jpeg_bytes = _make_jpeg_bytes(with_exif_gps=True)
            img_resp = client.post(
                "/api/v1/analyze/image",
                files={"file": ("evidence.jpg", jpeg_bytes, "image/jpeg")},
                data={"input_type": "meme", "text": "Photo shared online today."},
            )
            assert img_resp.status_code == 200
            img_body = img_resp.json()
            assert img_body["input_type"] == "meme"
            assert img_body["results"]["vision"]["ela"]["status"] == "success"
            assert img_body["results"]["vision"]["exif"]["camera_make"] == "Canon"
            assert img_body["results"]["geolocation"]["exif_gps_present"] is True
            assert len(img_body["results"]["geolocation"]["locations"]) >= 1
            img_id = img_body["analysis_id"]
            assert (storage_dir / "ela" / f"{img_id}.png").is_file()
            after_staging = {p.name for p in Path(tempfile.gettempdir()).glob("misinfo_stage_*")}
            assert after_staging == before_staging

            # 3. Video workflow (real OpenCVVideoFrameSampler -> Vision + OCR + NLP + Geo + Fusion).
            mp4_bytes = _make_mp4_bytes(num_frames=12, fps=4.0)
            vid_resp = client.post(
                "/api/v1/analyze/video",
                files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
                data={"text": "Short clip submitted for automated review."},
            )
            assert vid_resp.status_code == 200
            vid_body = vid_resp.json()
            assert vid_body["input_type"] == "video"
            assert vid_body["results"]["vision"]["sampled_frame_count"] >= 3
            assert (
                vid_body["results"]["ocr"]["frames_sampled"]
                == (vid_body["results"]["vision"]["sampled_frame_count"])
            )
    finally:
        dispose_engine()


def test_predictive_multimodal_workflows_caching_and_history_crud(tmp_path: Path) -> None:
    """Test predictive fusion, OCR->NLP handoff, SHA cache, pagination, GET, and DELETE."""
    app, storage_dir = _setup_test_app(tmp_path)
    ocr_claim = (
        "Officials in Geneva confirmed emergency power substation inspections across "
        "every central district starting at midnight."
    )
    stub_nlp = _StubNLP(risk_score=0.78)
    stub_vis = _StubVision(risk_score=0.68)
    stub_ocr = _StubOCR(ocr_claim)
    stub_geo = _StubGeo()

    from ai.fusion.inference.service import FusionService
    from ai.vision.video.sampler_service import OpenCVVideoFrameSampler

    app.dependency_overrides[get_nlp_service] = lambda: stub_nlp
    app.dependency_overrides[get_vision_service] = lambda: stub_vis
    app.dependency_overrides[get_ocr_service] = lambda: stub_ocr
    app.dependency_overrides[get_geolocation_service] = lambda: stub_geo
    app.dependency_overrides[get_fusion_service] = lambda: FusionService()
    app.dependency_overrides[get_video_frame_sampler] = lambda: OpenCVVideoFrameSampler()

    try:
        with TestClient(app) as client:
            # 1. Completed predictive image run (OCR feeds NLP -> no double-counting in Fusion).
            jpeg_bytes = _make_jpeg_bytes(with_exif_gps=True)
            img1 = client.post(
                "/api/v1/analyze/image",
                files={"file": ("meme.jpg", jpeg_bytes, "image/jpeg")},
                data={"input_type": "meme"},
            )
            assert img1.status_code == 200
            b1 = img1.json()
            assert b1["status"] == "completed"
            assert b1["cached"] is False
            assert stub_nlp.calls[-1][1] == ocr_claim
            assert "ocr_double_counting_prevented" in b1["final_result"]["warnings"]
            assert b1["final_result"]["assessment_label"] == "suspicious_indicators"
            analysis_uuid = UUID(b1["analysis_id"])

            # 2. Duplicate image submission hits SHA-256 cache without re-running OCR/Vision.
            prev_ocr_calls = len(stub_ocr.seen_frame_counts)
            img_cached = client.post(
                "/api/v1/analyze/image",
                files={"file": ("meme_dup.jpg", jpeg_bytes, "image/jpeg")},
                data={"input_type": "meme"},
            )
            assert img_cached.status_code == 200
            assert img_cached.json()["cached"] is True
            assert img_cached.json()["analysis_id"] == b1["analysis_id"]
            assert len(stub_ocr.seen_frame_counts) == prev_ocr_calls

            # 3. Video workflow shares sampled OpenCV keyframes identically between Vision & OCR.
            mp4_bytes = _make_mp4_bytes(num_frames=12, fps=4.0)
            vid_resp = client.post(
                "/api/v1/analyze/video",
                files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
            )
            assert vid_resp.status_code == 200
            vb = vid_resp.json()
            assert vb["status"] == "completed"
            assert stub_vis.seen_frame_counts[-1] == stub_ocr.seen_frame_counts[-1] >= 3

            # 4. List history, filter, get by ID, delete, and verify cascade + ELA cleanup.
            listed = client.get("/api/v1/analyses?input_type=meme")
            assert listed.status_code == 200
            assert listed.json()["total"] == 1
            assert listed.json()["items"][0]["analysis_id"] == b1["analysis_id"]

            fetched = client.get(f"/api/v1/analyses/{b1['analysis_id']}")
            assert fetched.status_code == 200
            assert (
                fetched.json()["final_result"]["overall_risk_score"]
                == (b1["final_result"]["overall_risk_score"])
            )

            ela_path = storage_dir / "ela" / f"{b1['analysis_id']}.png"
            assert ela_path.is_file()
            deleted = client.delete(f"/api/v1/analyses/{b1['analysis_id']}")
            assert deleted.status_code == 204
            assert not ela_path.is_file()

            missing = client.get(f"/api/v1/analyses/{b1['analysis_id']}")
            assert missing.status_code == 404
            assert missing.json()["error"]["code"] == "ANALYSIS_NOT_FOUND"

        with Session(get_engine(app.state.settings)) as session:
            assert session.get(Analysis, analysis_uuid) is None
            assert (
                session.scalar(
                    select(ModuleResult).where(ModuleResult.analysis_id == analysis_uuid)
                )
                is None
            )
            assert (
                session.scalar(
                    select(ExtractedLocation).where(ExtractedLocation.analysis_id == analysis_uuid)
                )
                is None
            )
            assert (
                session.scalar(
                    select(UploadedFileMetadata).where(
                        UploadedFileMetadata.analysis_id == analysis_uuid
                    )
                )
                is None
            )
    finally:
        app.dependency_overrides.clear()
        dispose_engine()


def test_validation_partial_failure_timeout_and_non_blocking_event_loop(tmp_path: Path) -> None:
    """Validate error mapping, partial fault tolerance, timeout handling, and async concurrency."""
    app, _ = _setup_test_app(
        tmp_path,
        max_image_upload_bytes=100_000,
        max_video_duration_seconds=2,
        text_analysis_timeout_seconds=10.0,
    )
    stub_nlp = _StubNLP(risk_score=0.20)
    crashing_vision = _StubVision(crash=True)
    stub_ocr = _StubOCR(
        "Public transit officials in Geneva opened two new commuter platforms yesterday morning."
    )
    stub_geo = _StubGeo()

    from ai.fusion.inference.service import FusionService
    from ai.vision.video.sampler_service import OpenCVVideoFrameSampler

    app.dependency_overrides[get_nlp_service] = lambda: stub_nlp
    app.dependency_overrides[get_vision_service] = lambda: crashing_vision
    app.dependency_overrides[get_ocr_service] = lambda: stub_ocr
    app.dependency_overrides[get_geolocation_service] = lambda: stub_geo
    app.dependency_overrides[get_fusion_service] = lambda: FusionService()
    app.dependency_overrides[get_video_frame_sampler] = lambda: OpenCVVideoFrameSampler()

    try:
        with TestClient(app) as client:
            # Validation errors.
            assert (
                client.post("/api/v1/analyze/text", json={"text": "too short"}).json()["error"][
                    "code"
                ]
                == "TEXT_TOO_SHORT"
            )
            assert (
                client.post(
                    "/api/v1/analyze/text",
                    json={"input_type": "image", "text": "x" * 60},
                ).json()["error"]["code"]
                == "INVALID_INPUT_TYPE"
            )

            spoofed = client.post(
                "/api/v1/analyze/image",
                files={"file": ("spoof.png", _make_jpeg_bytes(with_exif_gps=False), "image/png")},
            )
            assert spoofed.status_code == 422
            assert spoofed.json()["error"]["code"] == "MEDIA_SIGNATURE_MISMATCH"

            oversized = client.post(
                "/api/v1/analyze/image",
                files={"file": ("big.jpg", b"\xff\xd8\xff\xe0" + b"0" * 100_001, "image/jpeg")},
            )
            assert oversized.status_code == 413
            assert oversized.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

            unsupported = client.post(
                "/api/v1/analyze/image",
                files={"file": ("bad.txt", b"hello", "text/plain")},
            )
            assert unsupported.status_code == 415
            assert unsupported.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

            long_mp4 = _make_mp4_bytes(num_frames=16, fps=4.0)  # 4.0s > 2s configured max.
            over_dur = client.post(
                "/api/v1/analyze/video",
                files={"file": ("long.mp4", long_mp4, "video/mp4")},
            )
            assert over_dur.status_code == 422
            assert over_dur.json()["error"]["code"] == "VIDEO_DURATION_EXCEEDED"

            # Partial resilience: Vision crash leaves OCR + NLP + Fusion intact.
            partial_resp = client.post(
                "/api/v1/analyze/image",
                files={"file": ("ok.jpg", _make_jpeg_bytes(with_exif_gps=False), "image/jpeg")},
            )
            assert partial_resp.status_code == 200
            pb = partial_resp.json()
            assert pb["status"] == "partial"
            assert pb["results"]["vision"]["status"] == "failure"
            assert pb["final_result"]["overall_risk_score"] == pytest.approx(0.20)
            assert pb["final_result"]["assessment_label"] == "higher_credibility_indicators"
            retry = client.post(
                "/api/v1/analyze/image",
                files={"file": ("ok.jpg", _make_jpeg_bytes(with_exif_gps=False), "image/jpeg")},
            )
            assert retry.status_code == 200
            assert retry.json()["cached"] is False
            assert retry.json()["analysis_id"] != pb["analysis_id"]

            # Timeout verification on slow NLP worker.
            app.state.settings.text_analysis_timeout_seconds = 0.05  # type: ignore[misc]
            stub_nlp.delay_seconds = 0.35
            timed_out = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": (
                        "Timeout check article from Geneva discussing municipal budget allocations "
                        "across five regional agencies this autumn."
                    ),
                    "skip_cache": True,
                },
            )
            assert timed_out.status_code == 504
            assert timed_out.json()["error"]["code"] == "INFERENCE_TIMEOUT"

            # Cancelled worker thread must not overwrite timed-out FAILED record.
            time.sleep(0.45)
            after_timeout_list = client.get(
                "/api/v1/analyses",
                params={"search": "Timeout check article"},
            )
            assert after_timeout_list.status_code == 200
            timed_items = after_timeout_list.json()["items"]
            assert len(timed_items) == 1
            assert timed_items[0]["status"] == "failed"
            timed_detail = client.get(f"/api/v1/analyses/{timed_items[0]['analysis_id']}")
            assert timed_detail.status_code == 200
            assert timed_detail.json()["status"] == "failed"
            assert timed_detail.json()["error"]["code"] == "INFERENCE_TIMEOUT"

        # Non-blocking event loop verification via concurrent httpx AsyncClient requests.
        app.state.settings.text_analysis_timeout_seconds = 10.0  # type: ignore[misc]
        stub_nlp.delay_seconds = 0.30

        async def _concurrent_probe() -> tuple[int, float, int]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                slow_task = asyncio.create_task(
                    ac.post(
                        "/api/v1/analyze/text",
                        json={
                            "text": (
                                "Concurrent request test in Geneva confirming non-blocking event "
                                "loop execution while heavy NLP inference runs in a thread."
                            ),
                            "skip_cache": True,
                        },
                    )
                )
                await asyncio.sleep(0.05)
                t0 = time.perf_counter()
                health_resp = await ac.get("/api/v1/health")
                health_elapsed = time.perf_counter() - t0
                analyze_resp = await slow_task
                return analyze_resp.status_code, health_elapsed, health_resp.status_code

        analyze_code, health_elapsed, health_code = asyncio.run(_concurrent_probe())
        assert analyze_code == 200
        assert health_code == 200
        assert health_elapsed < 0.20
    finally:
        app.dependency_overrides.clear()
        dispose_engine()


def test_total_inference_failure_returns_error_instead_of_200(tmp_path: Path) -> None:
    """When inference fails across all scoring modules, endpoints return 500 and persist FAILED."""

    class _CrashingNLP:
        def analyze(self, *, user_text: str | None, ocr_text: str | None = None) -> NLPResult:
            del user_text, ocr_text
            raise RuntimeError("Simulated NLP model crash")

    class _CrashingOCR:
        def extract(
            self,
            media_path: Path,
            *,
            input_type: InputType = InputType.IMAGE,
            declared_mime_type: str | None = None,
            shared_frames: Sequence[SampledFrame] | None = None,
            languages: Sequence[str] | None = None,
        ) -> OCRResult:
            del media_path, input_type, declared_mime_type, shared_frames, languages
            raise RuntimeError("Simulated OCR engine crash")

    from ai.fusion.inference.service import FusionService
    from ai.vision.video.sampler_service import OpenCVVideoFrameSampler

    app, _ = _setup_test_app(tmp_path)
    app.dependency_overrides[get_nlp_service] = lambda: _CrashingNLP()
    app.dependency_overrides[get_vision_service] = lambda: _StubVision(crash=True)
    app.dependency_overrides[get_ocr_service] = lambda: _CrashingOCR()
    app.dependency_overrides[get_geolocation_service] = lambda: _StubGeo()
    app.dependency_overrides[get_fusion_service] = lambda: FusionService()
    app.dependency_overrides[get_video_frame_sampler] = lambda: OpenCVVideoFrameSampler()

    try:
        with TestClient(app) as client:
            text_err = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": (
                        "Total failure check statement submitted from Geneva to verify non-200 "
                        "error handling on complete NLP failure."
                    )
                },
            )
            assert text_err.status_code == 500
            t_body = text_err.json()
            assert t_body["error"]["code"] == "INFERENCE_FAILURE"
            assert "NLP" in t_body["error"]["message"]
            t_aid = t_body["analysis_id"]
            assert t_aid is not None
            persisted_text = client.get(f"/api/v1/analyses/{t_aid}")
            assert persisted_text.status_code == 200
            assert persisted_text.json()["status"] == "failed"
            assert persisted_text.json()["error"]["code"] == "INFERENCE_FAILURE"

            img_err = client.post(
                "/api/v1/analyze/image",
                files={"file": ("crash.jpg", _make_jpeg_bytes(with_exif_gps=False), "image/jpeg")},
            )
            assert img_err.status_code == 500
            i_body = img_err.json()
            assert i_body["error"]["code"] == "INFERENCE_FAILURE"
            assert "Vision" in i_body["error"]["message"]
            assert "NLP" in i_body["error"]["message"]
    finally:
        app.dependency_overrides.clear()
        dispose_engine()


def test_step5_input_validation_guards(tmp_path: Path) -> None:
    """Reject empty, link-only, <15-word text, corrupt images, and oversized videos cleanly."""
    app, _ = _setup_test_app(
        tmp_path,
        max_image_upload_bytes=100_000,
        max_video_upload_bytes=150_000,
        max_request_body_bytes=250_000,
        max_video_duration_seconds=2,
    )
    app.dependency_overrides[get_nlp_service] = lambda: _StubNLP(risk_score=0.2)
    app.dependency_overrides[get_vision_service] = lambda: _StubVision()
    app.dependency_overrides[get_ocr_service] = lambda: _StubOCR("sample ocr")
    app.dependency_overrides[get_geolocation_service] = lambda: _StubGeo()
    from ai.fusion.inference.service import FusionService
    from ai.vision.video.sampler_service import OpenCVVideoFrameSampler

    app.dependency_overrides[get_fusion_service] = lambda: FusionService()
    app.dependency_overrides[get_video_frame_sampler] = lambda: OpenCVVideoFrameSampler()

    try:
        with TestClient(app) as client:
            empty_resp = client.post("/api/v1/analyze/text", json={"text": "    \n\t  "})
            assert empty_resp.status_code == 422
            assert empty_resp.json()["error"]["code"] == "TEXT_TOO_SHORT"

            link_only = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": "https://news.example.com/long-article-slug-exceeding-fifty-characters"
                },
            )
            assert link_only.status_code == 422
            assert link_only.json()["error"]["code"] == "TEXT_TOO_SHORT"
            assert "Link-only" in link_only.json()["error"]["message"]

            few_words = client.post(
                "/api/v1/analyze/text",
                json={"text": ("12345 67890 " * 5) + "only four short words"},
            )
            assert few_words.status_code == 422
            assert few_words.json()["error"]["code"] == "TEXT_TOO_SHORT"
            assert "15" in few_words.json()["error"]["message"]

            corrupt_img = client.post(
                "/api/v1/analyze/image",
                files={"file": ("corrupt.jpg", b"\xff\xd8\xff\xe0corrupt-jpeg", "image/jpeg")},
            )
            assert corrupt_img.status_code == 422
            assert corrupt_img.json()["error"]["message"]

            oversized_video = client.post(
                "/api/v1/analyze/video",
                files={
                    "file": (
                        "oversized.mp4",
                        b"\x00\x00\x00\x18ftypisom" + (b"0" * 160_000),
                        "video/mp4",
                    )
                },
            )
            assert oversized_video.status_code == 413
            assert oversized_video.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    finally:
        app.dependency_overrides.clear()
        dispose_engine()


def test_step6_analysis_logs_exclude_user_text_and_media_contents(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Logs record request_id, verdict, confidence, and latency without raw user text or media."""
    import json

    app, _ = _setup_test_app(tmp_path)
    app.dependency_overrides[get_nlp_service] = lambda: _StubNLP(risk_score=0.25)
    app.dependency_overrides[get_vision_service] = lambda: _StubVision()
    app.dependency_overrides[get_ocr_service] = lambda: _StubOCR("OCR_SECRET_TOKEN_XYZ")
    app.dependency_overrides[get_geolocation_service] = lambda: _StubGeo()
    from ai.fusion.inference.service import FusionService

    app.dependency_overrides[get_fusion_service] = lambda: FusionService()

    secret_phrase = "CONFIDENTIAL_USER_CLAIM_DO_NOT_LOG_987654"
    submitted_text = (
        f"{secret_phrase} municipal officials in Geneva confirmed routine pipeline inspection "
        "across three public districts yesterday afternoon without any service disruption."
    )
    capsys.readouterr()
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/analyze/text",
                json={"text": submitted_text, "source_context": "SECRET_SOURCE_TAG"},
            )
            assert resp.status_code == 200
            img_resp = client.post(
                "/api/v1/analyze/image",
                files={
                    "file": (
                        "SECRET_FILENAME_TOKEN.jpg",
                        _make_jpeg_bytes(with_exif_gps=False),
                        "image/jpeg",
                    )
                },
            )
            assert img_resp.status_code == 200
    finally:
        app.dependency_overrides.clear()
        dispose_engine()

    captured = capsys.readouterr()
    stdout_text = captured.out
    json_records = []
    for line in stdout_text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            json_records.append(json.loads(line))

    summary_records = [r for r in json_records if r.get("message") == "Analysis completed"]
    assert len(summary_records) == 2
    for rec in summary_records:
        assert rec.get("request_id") not in (None, "-")
        assert rec.get("verdict") is not None
        assert rec.get("confidence") is not None
        assert rec.get("latency_ms") is not None

    combined_logs = f"{stdout_text}\n{captured.err}"
    assert secret_phrase not in combined_logs
    assert "SECRET_SOURCE_TAG" not in combined_logs
    assert "OCR_SECRET_TOKEN_XYZ" not in combined_logs
    assert "SECRET_FILENAME_TOKEN" not in combined_logs


def test_step7_api_analyze_text_happy_and_insufficient_input_paths(tmp_path: Path) -> None:
    """Verify /analyze/text happy path (200), <15-token 422 guard, and insufficient_input result."""
    app, _ = _setup_test_app(tmp_path)

    class _InsufficientNLP:
        def analyze(self, *, user_text: str | None, ocr_text: str | None = None) -> NLPResult:
            return NLPResult(
                status=ModuleStatus.INSUFFICIENT_INPUT,
                status_reason="Fewer than 15 alphabetic tokens remained after preprocessing.",
                processing_ms=1,
                alphabetic_token_count=3,
                warnings=[],
            )

    from ai.fusion.inference.service import FusionService

    app.dependency_overrides[get_vision_service] = lambda: _StubVision()
    app.dependency_overrides[get_ocr_service] = lambda: _StubOCR("unused")
    app.dependency_overrides[get_geolocation_service] = lambda: _StubGeo()
    app.dependency_overrides[get_fusion_service] = lambda: FusionService()

    try:
        with TestClient(app) as client:
            app.dependency_overrides[get_nlp_service] = lambda: _StubNLP(risk_score=0.18)
            happy = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": (
                        "Regional transit engineers in Geneva published detailed monthly safety "
                        "inspection results covering all twelve central commuter stations today."
                    ),
                    "source_context": "official-bulletin",
                },
            )
            assert happy.status_code == 200
            happy_body = happy.json()
            assert happy_body["status"] == "completed"
            assert happy_body["results"]["nlp"]["status"] == "success"
            assert happy_body["final_result"]["overall_risk_score"] is not None

            short = client.post(
                "/api/v1/analyze/text",
                json={"text": "Only ten words in this sentence are definitely too short"},
            )
            assert short.status_code == 422
            assert short.json()["error"]["code"] == "TEXT_TOO_SHORT"

            app.dependency_overrides[get_nlp_service] = lambda: _InsufficientNLP()
            insufficient = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": (
                        "One two three four five six seven eight nine ten eleven twelve "
                        "thirteen fourteen fifteen sixteen seventeen."
                    ),
                    "skip_cache": True,
                },
            )
            assert insufficient.status_code == 200
            ins_body = insufficient.json()
            assert ins_body["results"]["nlp"]["status"] == "insufficient_input"
            assert ins_body["final_result"]["status"] == "insufficient_input"
            assert ins_body["final_result"]["overall_risk_score"] is None
    finally:
        app.dependency_overrides.clear()
        dispose_engine()
