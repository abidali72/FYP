"""Health, liveness, readiness, and database connectivity response schemas."""

from typing import Literal

from pydantic import AwareDatetime, Field

from shared.contracts import ContractBaseModel


class HealthResponse(ContractBaseModel):
    """Basic service health summary."""

    status: Literal["ok"]
    service: str
    version: str
    environment: str
    timestamp: AwareDatetime


class LivenessResponse(ContractBaseModel):
    """Lightweight process liveness response."""

    status: Literal["alive"]
    service: str
    version: str
    timestamp: AwareDatetime


class ReadinessChecks(ContractBaseModel):
    """Truthful status of backing dependencies."""

    database: Literal["connected", "unavailable"]
    database_latency_ms: float | None = Field(default=None, ge=0.0)
    model_registry: Literal["loaded", "missing"]
    inference: Literal["ready", "unavailable", "unchecked"] = "unchecked"


class ReadinessResponse(ContractBaseModel):
    """Readiness probe summarizing database and model registry status."""

    status: Literal["ready", "degraded"]
    checks: ReadinessChecks
    models_registered: int = Field(default=0, ge=0)
    registered_roles: list[str] = Field(default_factory=list)
    timestamp: AwareDatetime


class DatabaseHealthResponse(ContractBaseModel):
    """Dedicated PostgreSQL database connectivity and latency probe response."""

    status: Literal["connected", "unavailable"]
    latency_ms: float | None = Field(default=None, ge=0.0)
    detail: str | None = None
    timestamp: AwareDatetime
