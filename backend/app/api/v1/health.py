"""Thin HTTP endpoints for health, liveness, readiness, and database probes."""

from fastapi import APIRouter, Response

from app.dependencies import HealthServiceDep
from app.schemas.health import (
    DatabaseHealthResponse,
    HealthResponse,
    LivenessResponse,
    ReadinessResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="Service health summary")
def health_check(health_service: HealthServiceDep) -> HealthResponse:
    """Return service health metadata without touching external dependencies."""
    return health_service.get_health()


@router.get("/health/live", response_model=LivenessResponse, summary="Process liveness probe")
def liveness_check(health_service: HealthServiceDep) -> LivenessResponse:
    """Return immediate process liveness without external I/O."""
    return health_service.get_liveness()


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse, "description": "Required dependency unavailable"}},
    summary="Dependency readiness probe",
)
def readiness_check(health_service: HealthServiceDep, response: Response) -> ReadinessResponse:
    """Report database and registry status plus required release inference checks."""
    result = health_service.get_readiness()
    if result.status != "ready":
        response.status_code = 503
    return result


@router.get("/health/db", response_model=DatabaseHealthResponse, summary="Database health probe")
def database_health_check(health_service: HealthServiceDep) -> DatabaseHealthResponse:
    """Report PostgreSQL connectivity status and ping latency without raising on outage."""
    return health_service.get_database_health()
