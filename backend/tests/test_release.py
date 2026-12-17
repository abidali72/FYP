"""Guard the release paths without downloads, customer material, or production credentials."""

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.core.config import Settings
from app.dependencies import get_health_repository, services
from app.main import create_app
from app.repositories.base import ModelRegistryProbeResult
from fastapi.testclient import TestClient

from ai.base import fetch
from ai.base.registry import (
    REQUIRED_RELEASE_ROLES,
    RegistryEntry,
    RegistryError,
    register_model,
    sha256_file,
)


def _entry(root: Path, role: str, *, approved: bool = True) -> Path:
    target = root / role / "model.safetensors"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(b"synthetic test fixture")
    register_model(
        root / "registry.yaml",
        role,
        RegistryEntry(
            model_id="local-test-model",
            version="1",
            task="classification",
            runtime="pytorch",
            path=role,
            weights_sha256=sha256_file(target),
            license="fixture",
            commercial_use_approved=approved,
        ),
    )
    return target


def test_vision_delivery_never_substitutes_baseline(tmp_path, monkeypatch):
    path = _entry(tmp_path, "vision_manipulation")
    path.unlink()
    registry = tmp_path / "registry.yaml"
    var = "VISION_MANIPULATION_WEIGHTS_URL"
    monkeypatch.delenv(var, raising=False)
    assert fetch.ensure_registered_models(registry)[0].status == "missing"
    with pytest.raises(fetch.ModelDeliveryError, match=var):
        fetch.ensure_registered_models(registry, strict=True)
    monkeypatch.setenv(var, "https://models.example.org/model.safetensors")
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: io.BytesIO(b"incorrect"))
    with pytest.raises(fetch.ModelChecksumError):
        fetch.ensure_registered_models(registry, strict=True)
    assert not path.exists()
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: io.BytesIO(b"synthetic test fixture"))
    assert fetch.ensure_registered_models(registry, strict=True)[0].status == "downloaded"
    assert path.read_bytes() == b"synthetic test fixture"


def test_registry_blocks_unreviewed_required_and_skips_optional(tmp_path):
    path = tmp_path / "registry.yaml"
    for role in REQUIRED_RELEASE_ROLES:
        _entry(tmp_path, role, approved=role != "nlp_credibility")
    with pytest.raises(RegistryError, match="nlp_credibility"):
        fetch.ensure_registered_models(path, release=True)
    _entry(tmp_path, "nlp_credibility")
    _entry(tmp_path, "nlp_media_bias", approved=False)
    assert {r.role for r in fetch.ensure_registered_models(path, release=True)} == set(
        REQUIRED_RELEASE_ROLES
    )


@pytest.mark.parametrize("failure", ["missing", "approval", "inference", None])
def test_release_readiness_checks_inference_and_detects_removed_files(
    tmp_path, monkeypatch, failure
):
    files = {
        role: _entry(tmp_path, role, approved=failure != "approval")
        for role in REQUIRED_RELEASE_ROLES
    }
    if failure == "missing":
        files["vision_deepfake"].unlink()
    settings = Settings(
        _env_file=None,
        app_env="production",
        model_registry_path=str(tmp_path / "registry.yaml"),
    )
    nlp = SimpleNamespace(
        analyze=lambda **kwargs: SimpleNamespace(
            credibility=None if failure == "inference" else 0.5, verdict="uncertain"
        )
    )
    monkeypatch.setattr(services, "get_nlp_service", lambda s: nlp)
    monkeypatch.setattr(
        services, "get_vision_service", lambda s: SimpleNamespace(check_inference=lambda: None)
    )
    app = create_app(settings)
    app.dependency_overrides[get_health_repository] = lambda: SimpleNamespace(
        check_database=lambda: True,
        check_model_registry=lambda: ModelRegistryProbeResult(status="loaded", models_registered=4),
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/health/live").status_code == 200
        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == (503 if failure else 200)
        assert ready.json()["checks"]["inference"] == ("unavailable" if failure else "ready")
        if not failure:
            files["nlp_credibility"].unlink()
            assert client.get("/api/v1/health/ready").status_code == 503


def test_offline_mode_disables_external_queries_even_with_provider_keys(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        app_env="staging",
        model_registry_path=str(tmp_path / "empty.yaml"),
        google_fact_check_api_key="fixture",
        claimbuster_api_key="fixture",
        newsapi_api_key="fixture",
    )
    assert not settings.geocoder_allow_live
    assert not settings.verification_allow_live
    assert not settings.enable_open_news_rag
    assert not settings.enable_wikipedia_rag
    assert not settings.enable_google_fact_check
    assert not settings.enable_newsapi
    assert not settings.enable_claimbuster
    verifier = services.get_verification_service(settings)
    calls = []
    monkeypatch.setattr(verifier, "_create_client", lambda: calls.append("external"))
    verifier.verify(text="The city council opened a new public park during the weekend.")
    assert not calls


def test_ai_services_never_disclose_filesystem_paths_on_missing_or_load_errors(
    tmp_path: Path,
) -> None:
    """NLP, Vision, and OCR never leak absolute server/registry paths in user payloads."""
    from PIL import Image

    from ai.nlp.config import NLPConfig
    from ai.nlp.inference.service import NLPService
    from ai.ocr.config import OCRConfig
    from ai.ocr.inference.service import OCRService
    from ai.vision.config import VisionConfig
    from ai.vision.inference.service import VisionService

    secret_dir = tmp_path / "srv_secret_root_xyz"
    secret_dir.mkdir(parents=True)
    bad_registry = secret_dir / "registry.yaml"
    register_model(
        bad_registry,
        "vision_manipulation",
        RegistryEntry(
            model_id="missing-manip",
            version="1",
            task="manipulation",
            runtime="pytorch",
            path=str(secret_dir / "missing_manip_dir"),
            weights_sha256="0" * 64,
            commercial_use_approved=True,
        ),
    )
    register_model(
        bad_registry,
        "nlp_credibility",
        RegistryEntry(
            model_id="missing-cred",
            version="1",
            task="credibility",
            runtime="pytorch",
            path=str(secret_dir / "missing_nlp_dir"),
            weights_sha256="0" * 64,
            commercial_use_approved=True,
        ),
    )

    sample_img = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (80, 90, 100)).save(sample_img, format="PNG")

    vis_res = VisionService(VisionConfig(registry_path=bad_registry)).analyze(sample_img)
    nlp_res = NLPService(NLPConfig(registry_path=bad_registry, ner_model_fallback=None)).analyze(
        user_text=(
            "Officials confirmed on Monday that the municipal transit review "
            "finished ahead of schedule across the northern corridor."
        )
    )

    class _BoomEngine:
        languages = ("en",)

        @property
        def metadata(self):
            return None

        def detect_and_recognize(self, _rgb):
            raise RuntimeError(f"internal path failure at {secret_dir}/easyocr.bin")

    ocr_res = OCRService(OCRConfig(registry_path=bad_registry), engine=_BoomEngine()).extract(
        sample_img
    )

    for res in (vis_res, nlp_res, ocr_res):
        serialized = res.model_dump_json()
        assert "srv_secret_root_xyz" not in serialized
