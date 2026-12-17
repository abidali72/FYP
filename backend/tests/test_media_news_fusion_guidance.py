"""Regression tests for fake-media/news fusion priority and confined video frame serving."""

from pathlib import Path
from uuid import uuid4

from app.core.analysis_access import AnalysisAccess, analysis_access
from app.core.config import Settings
from app.db.models import Base
from app.db.session import dispose_engine, get_engine, session_scope
from app.main import create_app
from app.repositories import AnalysisRepository
from app.services.analysis_orchestrator import (
    _enrich_media_and_news_guidance,
    _select_fusion_service,
)
from fastapi.testclient import TestClient

from ai.fusion.inference.service import FusionService
from ai.vision.tests.conftest import make_synthetic_image
from shared.contracts.enums import InputType, ModuleStatus, RiskTier
from shared.contracts.nlp import CredibilityPrediction, NLPResult
from shared.contracts.verification import (
    ClaimBusterSourceResult,
    EvidenceVerificationResult,
    FactCheckSourceResult,
    NewsVerificationSourceResult,
)
from shared.contracts.vision import DeepfakePrediction, ManipulationPrediction, VisionResult


def _make_predictive_nlp(risk_score: float) -> NLPResult:
    tier = (
        RiskTier.HIGH
        if risk_score >= 0.70
        else (RiskTier.MODERATE if risk_score >= 0.40 else RiskTier.LOW)
    )
    return NLPResult(
        status=ModuleStatus.SUCCESS,
        confidence=0.82,
        alphabetic_token_count=25,
        verdict="potentially_reliable" if risk_score < 0.40 else "potentially_fake",
        predicted_label="reliable" if risk_score < 0.40 else "fake",
        label_probabilities={"reliable": 1.0 - risk_score, "fake": risk_score},
        credibility=CredibilityPrediction(
            risk_score=risk_score,
            risk_tier=tier,
            confidence=0.82,
        ),
    )


def test_fake_media_paired_with_formal_news_stays_high_risk_with_guidance() -> None:
    """Formal low-risk news wording must not bury an 88% deepfake/AI visual detection."""
    nlp_formal = _make_predictive_nlp(0.15)
    vision_fake = VisionResult(
        status=ModuleStatus.SUCCESS,
        confidence=0.86,
        sampled_frame_count=1,
        visual_risk_score=0.88,
        manipulation=ManipulationPrediction(
            status=ModuleStatus.SUCCESS,
            manipulation_score=0.88,
            risk_tier=RiskTier.HIGH,
            confidence=0.86,
            is_synthetic_suspected=True,
        ),
        deepfake=DeepfakePrediction(
            status=ModuleStatus.MISSING_RESULTS,
            faces_detected=0,
            frames_evaluated=1,
        ),
    )

    base_fusion = FusionService()
    prioritized = _select_fusion_service(base_fusion, vision=vision_fake)
    fusion_res = prioritized.fuse(nlp=nlp_formal, vision=vision_fake)
    assert fusion_res.overall_risk_score is not None
    assert fusion_res.overall_risk_score >= 0.70
    assert fusion_res.risk_tier == RiskTier.HIGH
    assert fusion_res.assessment_label == "suspicious_indicators"

    verification = EvidenceVerificationResult(
        status="completed",
        overall_verdict="supported",
        fact_check=FactCheckSourceResult(status="available"),
        claimbuster=ClaimBusterSourceResult(status="available"),
        news_coverage=NewsVerificationSourceResult(status="available"),
    )
    enriched = _enrich_media_and_news_guidance(
        fusion_res,
        input_type=InputType.IMAGE,
        vision=vision_fake,
        nlp=nlp_formal,
        verification=verification,
    )
    assert any("Media authenticity check" in item for item in enriched.key_findings)
    assert any("Media + news guidance" in item for item in enriched.key_findings)
    assert "corroborate" in (enriched.summary or "").lower()


def test_flagged_frame_route_serves_valid_png_and_rejects_traversal(tmp_path: Path) -> None:
    """GET /media/frames/{id}/{file} enforces UUID, filename regex, confinement, and PNG magic."""
    media_dir = tmp_path / "media"
    db_path = tmp_path / "test.sqlite3"
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        media_storage_dir=str(media_dir),
        warmup_on_startup=False,
    )
    analysis_id = uuid4()
    Base.metadata.create_all(bind=get_engine(settings))

    try:
        with TestClient(create_app(settings)) as client:
            tok = analysis_access.set(AnalysisAccess(scope="empty"))
            try:
                with session_scope(settings) as db:
                    AnalysisRepository(db).create(
                        analysis_id=analysis_id,
                        input_type=InputType.VIDEO,
                        input_text="Clip headline",
                        source_context=None,
                        title_or_snippet="Clip headline",
                        content_sha256="a" * 64,
                    )
            finally:
                analysis_access.reset(tok)

            frame_file = media_dir / "frames" / str(analysis_id) / "clip_frame_2.png"
            make_synthetic_image(frame_file, fmt="PNG", size=(64, 64))

            ok = client.get(f"/media/frames/{analysis_id}/clip_frame_2.png")
            assert ok.status_code == 200
            assert ok.headers["content-type"].startswith("image/png")
            assert ok.headers.get("x-content-type-options") == "nosniff"
            assert ok.headers.get("cache-control") == "private, no-store"

            bad_magic = media_dir / "frames" / str(analysis_id) / "fake_frame_3.png"
            bad_magic.write_bytes(b"not-a-png-header")
            assert client.get(f"/media/frames/{analysis_id}/fake_frame_3.png").status_code == 404
            assert client.get(f"/media/frames/{analysis_id}/../../secret.png").status_code == 404
            assert client.get("/media/frames/not-a-uuid/clip_frame_2.png").status_code == 404
            assert client.get(f"/media/frames/{uuid4()}/clip_frame_2.png").status_code == 404
    finally:
        dispose_engine()
