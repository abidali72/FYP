"""Shared model registry loader, writer, and checksum utilities."""

from hashlib import sha256
from pathlib import Path

import yaml
from pydantic import ConfigDict, Field, ValidationError

from shared.contracts.base import ContractBaseModel, Sha256Str
from shared.contracts.enums import ModelRuntime
from shared.exceptions import DomainError


class RegistryError(DomainError):
    """Raised when a model registry manifest cannot be parsed or fails validation."""


class RegistryEntry(ContractBaseModel):
    """Single role entry inside model_artifacts/registry.yaml."""

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        validate_assignment=True,
    )

    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    task: str = Field(min_length=1, max_length=64)
    runtime: ModelRuntime
    path: str = Field(min_length=1, max_length=512)
    weights_sha256: Sha256Str | None = None
    base_model: str | None = Field(default=None, max_length=256)
    is_baseline: bool = False
    calibrated: bool = False
    license: str | None = Field(default=None, max_length=256)
    commercial_use_approved: bool = False

    @property
    def approved_for_release(self) -> bool:
        return bool(
            self.commercial_use_approved and (self.license or "").strip() and self.weights_sha256
        )


REQUIRED_RELEASE_ROLES = (
    "nlp_credibility",
    "vision_face_detector",
    "vision_deepfake",
    "vision_manipulation",
)


class ModelRegistry(ContractBaseModel):
    """Manifest of active model artifacts keyed by logical role."""

    schema_version: str = Field(default="1.0", min_length=1, max_length=32)
    models: dict[str, RegistryEntry] = Field(default_factory=dict)
    artifacts_root: Path = Field(default_factory=lambda: Path("model_artifacts"), exclude=True)

    @classmethod
    def load(cls, path: Path) -> "ModelRegistry":
        """Load a YAML registry manifest; return empty registry if missing or empty."""
        resolved = Path(path).resolve()
        root = resolved.parent
        if not resolved.exists():
            return cls(schema_version="1.0", models={}, artifacts_root=root)

        try:
            raw_text = resolved.read_text(encoding="utf-8")
            parsed = yaml.safe_load(raw_text)
        except Exception as exc:
            raise RegistryError(f"Failed to parse model registry '{resolved}': {exc}") from exc

        if parsed is None:
            return cls(schema_version="1.0", models={}, artifacts_root=root)
        if not isinstance(parsed, dict):
            raise RegistryError(f"Model registry '{resolved}' must be a YAML mapping.")

        try:
            instance = cls.model_validate(parsed)
        except ValidationError as exc:
            raise RegistryError(f"Invalid model registry '{resolved}': {exc}") from exc

        object.__setattr__(instance, "artifacts_root", root)
        return instance

    def get(self, role: str) -> RegistryEntry | None:
        """Return the RegistryEntry registered for a given role, or None."""
        return self.models.get(role)

    def approved_only(self) -> "ModelRegistry":
        return self.model_copy(
            update={"models": {k: v for k, v in self.models.items() if v.approved_for_release}}
        )

    def require_release_models(self) -> None:
        blocked = [
            role
            for role in REQUIRED_RELEASE_ROLES
            if role not in self.models or not self.models[role].approved_for_release
        ]
        if blocked:
            raise RegistryError(
                "Missing required models or commercial review, license or hash for "
                + ", ".join(blocked)
            )

    def resolve_path(self, entry: RegistryEntry) -> Path:
        """Resolve an entry path relative to the registry directory (unless absolute)."""
        candidate = Path(entry.path)
        if candidate.is_absolute():
            return candidate
        return (self.artifacts_root / candidate).resolve()


def register_model(registry_path: Path, role: str, entry: RegistryEntry) -> ModelRegistry:
    """Insert or replace a single role entry in registry.yaml while preserving others."""
    resolved = Path(registry_path).resolve()
    registry = ModelRegistry.load(resolved)
    updated_models = dict(registry.models)
    updated_models[role] = entry
    updated = ModelRegistry(
        schema_version=registry.schema_version,
        models=updated_models,
        artifacts_root=resolved.parent,
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        "schema_version": updated.schema_version,
        "models": {key: value.model_dump(mode="json") for key, value in updated.models.items()},
    }
    resolved.write_text(yaml.safe_dump(serializable, sort_keys=False), encoding="utf-8")
    return updated


# Process-local digest cache keyed by (path, size, mtime_ns). Model weights are
# immutable once deployed, so re-hashing multi-hundred-MB files at every startup,
# lifespan restart, and model load is pure waste (minutes on network drives).
# A replaced file changes size and/or mtime and therefore misses the cache.
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file in bounded chunks.

    Results are cached per process keyed by resolved path, size, and mtime_ns.
    """
    resolved = Path(path)
    try:
        stat = resolved.stat()
        cache_key = (str(resolved.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        cache_key = None
    if cache_key is not None and cache_key in _SHA256_CACHE:
        return _SHA256_CACHE[cache_key]
    digest = sha256()
    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    result = digest.hexdigest()
    if cache_key is not None:
        _SHA256_CACHE[cache_key] = result
    return result
