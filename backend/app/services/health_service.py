"""Health, liveness, readiness, and database connectivity service."""

from pathlib import Path

from ai.base.fetch import verify_entry_weights
from ai.base.registry import REQUIRED_RELEASE_ROLES, ModelRegistry
from app.core.config import Settings
from app.db.session import DatabaseHealthStatus
from app.repositories.base import HealthRepositoryProtocol
from app.schemas.health import (
    DatabaseHealthResponse,
    HealthResponse,
    LivenessResponse,
    ReadinessChecks,
    ReadinessResponse,
)
from app.utils.datetime import utc_now

ModelSnapshot = dict[Path, tuple[int, int]]


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def check_release_inference(settings: Settings) -> ModelSnapshot:
    """Verify required assets and run local inference once per deployment."""
    from app.dependencies.services import get_nlp_service, get_vision_service

    path = settings.resolve_repo_path(settings.model_registry_path)
    snapshot = {path: _stamp(path)}
    registry = ModelRegistry.load(path)
    registry.require_release_models()
    for role in REQUIRED_RELEASE_ROLES:
        weights = verify_entry_weights(registry, role)
        snapshot[weights] = _stamp(weights)
    result = get_nlp_service(settings).analyze(
        user_text=(
            "The local council published an annual report after officials completed "
            "the scheduled review of the community park project earlier this week."
        ),
        ocr_text=None,
    )
    if result.credibility is None or result.verdict is None:
        raise RuntimeError("Credibility prediction unavailable")
    get_vision_service(settings).check_inference()
    return snapshot


class HealthService:
    """Application service assembling health, liveness, readiness, and DB probes."""

    def __init__(
        self,
        settings: Settings,
        health_repository: HealthRepositoryProtocol,
        snapshot: ModelSnapshot | None = None,
    ) -> None:
        self.settings = settings
        self.health_repository = health_repository
        self.snapshot = snapshot

    def _probe_db_health(self) -> DatabaseHealthStatus:
        probe_fn = getattr(self.health_repository, "check_database_health", None)
        if callable(probe_fn):
            result = probe_fn()
            if isinstance(result, DatabaseHealthStatus):
                return result
        connected = self.health_repository.check_database()
        return DatabaseHealthStatus(
            connected=connected,
            latency_ms=None,
            error=None if connected else "Database connection unavailable.",
        )

    def get_health(self) -> HealthResponse:
        """Return service health metadata without touching external dependencies."""
        return HealthResponse(
            status="ok",
            service=self.settings.app_name,
            version=self.settings.app_version,
            environment=self.settings.app_env,
            timestamp=utc_now(),
        )

    def get_liveness(self) -> LivenessResponse:
        """Return immediate process liveness without external I/O."""
        return LivenessResponse(
            status="alive",
            service=self.settings.app_name,
            version=self.settings.app_version,
            timestamp=utc_now(),
        )

    def get_database_health(self) -> DatabaseHealthResponse:
        """Probe PostgreSQL connectivity and report status and latency."""
        db_status = self._probe_db_health()
        return DatabaseHealthResponse(
            status="connected" if db_status.connected else "unavailable",
            latency_ms=db_status.latency_ms,
            detail=db_status.error,
            timestamp=utc_now(),
        )

    def get_readiness(self) -> ReadinessResponse:
        """Probe PostgreSQL and model registry status to report readiness."""
        db_status = self._probe_db_health()
        registry = self.health_repository.check_model_registry()
        inference = "unchecked"
        if self.settings.release_mode:
            inference = "unavailable"
            try:
                if self.snapshot and all(
                    _stamp(path) == stamp for path, stamp in self.snapshot.items()
                ):
                    inference = "ready"
            except OSError:
                pass
        ready = db_status.connected and registry.status == "loaded" and inference != "unavailable"
        return ReadinessResponse(
            status="ready" if ready else "degraded",
            checks=ReadinessChecks(
                database="connected" if db_status.connected else "unavailable",
                database_latency_ms=db_status.latency_ms,
                model_registry=registry.status,
                inference=inference,
            ),
            models_registered=registry.models_registered,
            registered_roles=list(registry.registered_roles),
            timestamp=utc_now(),
        )
