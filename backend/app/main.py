"""FastAPI application factory and ASGI entry point."""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api.v1.media import router as media_router  # noqa: E402
from app.api.v1.router import api_router  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.exceptions import register_exception_handlers  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.db.session import dispose_engine  # noqa: E402
from app.dependencies import get_settings  # noqa: E402
from app.middleware import (  # noqa: E402
    AnalyzeRateLimitMiddleware,
    RequestIDMiddleware,
    UploadSizeLimitMiddleware,
    build_rate_limit_backend,
)

OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "analyses",
        "description": "Multimodal text, image, and short-video verification & history APIs.",
    },
    {
        "name": "health",
        "description": "Service health, process liveness, and dependency readiness probes.",
    },
    {
        "name": "root",
        "description": "Service discovery metadata and OpenAPI documentation links.",
    },
]

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Configure structured logging on startup without requiring AI models or DB."""
    active_settings: Settings = getattr(application.state, "settings", get_settings())
    # Prepare relationships once, outside the first user's analysis deadline.
    from app.db.models import Base

    Base.registry.configure()
    configure_logging(
        level=active_settings.log_level,
        log_format=active_settings.log_format,
        service=active_settings.app_name,
        environment=active_settings.app_env,
    )
    logger.info(
        "Backend application starting",
        extra={
            "app_version": active_settings.app_version,
            "api_v1_prefix": active_settings.api_v1_prefix,
            "openapi_enabled": active_settings.openapi_enabled,
            "warmup_on_startup": active_settings.warmup_on_startup,
        },
    )
    reg_path = active_settings.resolve_repo_path(active_settings.model_registry_path)
    # Hashing/downloading model weights is slow blocking I/O: always run it off
    # the event loop. Downloads never happen implicitly in tests; checksum
    # verification still runs when enabled (sha256_file caches digests per
    # process, so repeated lifespans do not re-hash unchanged weights).
    skip_startup_download = "pytest" in sys.modules or active_settings.app_env == "test"
    if active_settings.auto_download_models and not skip_startup_download:
        from ai.base.fetch import ensure_registered_models

        await asyncio.to_thread(
            ensure_registered_models,
            reg_path,
            hf_repo_id=active_settings.nlp_model_hf_repo,
            hf_token=(
                active_settings.hf_token.get_secret_value()
                if active_settings.hf_token is not None
                else None
            ),
            weights_url=(
                active_settings.nlp_model_weights_url.get_secret_value()
                if active_settings.nlp_model_weights_url is not None
                else None
            ),
            strict=active_settings.release_mode,
            release=active_settings.release_mode,
        )
    elif active_settings.verify_model_checksums_on_startup:
        from ai.base.fetch import verify_present_models
        from ai.base.registry import ModelRegistry

        await asyncio.to_thread(verify_present_models, ModelRegistry.load(reg_path))

    application.state.inference_snapshot = None
    if active_settings.release_mode:
        from app.services.health_service import check_release_inference

        try:
            application.state.inference_snapshot = await asyncio.to_thread(
                check_release_inference, active_settings
            )
        except Exception as exc:
            logger.error(
                "Required inference check failed. Readiness will remain degraded.",
                extra={"error_type": type(exc).__name__},
            )

    if active_settings.warmup_on_startup and "pytest" not in sys.modules:
        from threading import Thread

        from app.dependencies.services import warm_up_services

        Thread(
            target=warm_up_services,
            args=(active_settings,),
            name="ml-warmup",
            daemon=True,
        ).start()
    yield
    dispose_engine()
    logger.info("Backend application shutting down")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application."""
    active_settings = settings if settings is not None else get_settings()

    application = FastAPI(
        title=active_settings.app_name,
        description=active_settings.app_description,
        version=active_settings.app_version,
        debug=active_settings.debug,
        openapi_tags=OPENAPI_TAGS,
        openapi_url=active_settings.openapi_url if active_settings.openapi_enabled else None,
        docs_url=active_settings.docs_url if active_settings.openapi_enabled else None,
        redoc_url=active_settings.redoc_url if active_settings.openapi_enabled else None,
        lifespan=lifespan,
    )

    application.state.settings = active_settings
    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings

    register_exception_handlers(application, active_settings)

    # Register inner-to-outer so RequestIDMiddleware wraps CORS, rate limits, and upload limits.
    application.add_middleware(
        UploadSizeLimitMiddleware,
        max_body_bytes=active_settings.max_request_body_bytes,
        request_id_header=active_settings.request_id_header,
    )
    application.add_middleware(
        AnalyzeRateLimitMiddleware,
        max_requests=active_settings.analyze_rate_limit_requests,
        window_seconds=active_settings.analyze_rate_limit_window_seconds,
        protected_prefix=f"{active_settings.api_v1_prefix}/analyze",
        protected_paths=(
            f"{active_settings.api_v1_prefix}/verify",
            f"{active_settings.api_v1_prefix}/auth/login",
            f"{active_settings.api_v1_prefix}/auth/register",
        ),
        request_id_header=active_settings.request_id_header,
        backend=build_rate_limit_backend(
            backend=active_settings.rate_limit_backend,
            max_requests=active_settings.analyze_rate_limit_requests,
            window_seconds=active_settings.analyze_rate_limit_window_seconds,
            redis_url=active_settings.redis_url,
            logger=logger,
        ),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=active_settings.cors_allow_credentials,
        allow_methods=active_settings.cors_allow_methods,
        allow_headers=active_settings.cors_allow_headers,
        expose_headers=active_settings.cors_expose_headers,
    )
    application.add_middleware(
        RequestIDMiddleware,
        header_name=active_settings.request_id_header,
    )

    application.include_router(api_router, prefix=active_settings.api_v1_prefix)
    application.include_router(media_router, prefix="/media", include_in_schema=False)

    @application.get("/", tags=["root"])
    def root() -> dict[str, str | None]:
        return {
            "service": active_settings.app_name,
            "version": active_settings.app_version,
            "docs_url": active_settings.docs_url if active_settings.openapi_enabled else None,
            "health_url": f"{active_settings.api_v1_prefix}/health",
            "live_url": f"{active_settings.api_v1_prefix}/health/live",
            "ready_url": f"{active_settings.api_v1_prefix}/health/ready",
        }

    return application


app = create_app()
