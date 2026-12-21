"""Application settings loaded from environment variables and .env files."""

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import URL

from shared.constants import (
    MAX_IMAGE_SIZE_BYTES,
    MAX_VIDEO_DURATION_SECONDS,
    MAX_VIDEO_SIZE_BYTES,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _parse_str_list(value: Any) -> list[str]:
    """Parse list values provided as Python lists, JSON arrays, or CSV strings."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, tuple | set):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                raise ValueError("JSON list setting must decode to an array.")
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in raw.split(",") if item.strip()]
    raise ValueError("Expected a list, JSON array string, or comma-separated string.")


class Settings(BaseSettings):
    """Runtime settings for the FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "sentilliQ"
    app_description: str = "Backend API for sentilliQ multimodal misinformation detection."
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    backend_host: str = "127.0.0.1"
    backend_port: int = Field(default=8000, ge=1, le=65535)
    api_v1_prefix: str = "/api/v1"

    openapi_enabled: bool = True
    openapi_url: str = "/openapi.json"
    docs_url: str = "/docs"
    redoc_url: str = "/redoc"
    request_id_header: str = "X-Request-ID"

    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    cors_allow_credentials: bool = True
    cors_allow_methods: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    )
    cors_allow_headers: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])
    cors_expose_headers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["X-Request-ID"]
    )

    max_image_upload_bytes: int = Field(default=MAX_IMAGE_SIZE_BYTES, gt=0)
    max_video_upload_bytes: int = Field(default=MAX_VIDEO_SIZE_BYTES, gt=0)
    max_request_body_bytes: int = Field(default=MAX_VIDEO_SIZE_BYTES + (2 * 1024 * 1024), gt=0)
    max_video_duration_seconds: int = Field(default=MAX_VIDEO_DURATION_SECONDS, gt=0)
    upload_chunk_size_bytes: int = Field(default=1024 * 1024, ge=4096)
    analyze_rate_limit_requests: int = Field(default=30, ge=1, le=10_000)
    analyze_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    # "memory" is correct for a single worker; use "redis" when running multiple
    # replicas/workers so the per-IP limit is shared instead of multiplied.
    rate_limit_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"

    database_url: SecretStr | None = None
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str | None = None
    database_connect_timeout_seconds: int = Field(default=2, ge=1, le=60)
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout_seconds: int = Field(default=10, ge=1, le=120)
    db_pool_recycle_seconds: int = Field(default=1800, ge=60)
    db_echo: bool = False
    media_storage_dir: str = "./storage/media"
    model_registry_path: str = "./model_artifacts/registry.yaml"
    nlp_model_hf_repo: str | None = None
    hf_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
    )
    nlp_model_weights_url: SecretStr | None = None
    auto_download_models: bool = False
    verify_model_checksums_on_startup: bool = True

    audio_transcription_enabled: bool = True
    audio_transcription_model: str = "base"
    audio_transcription_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    audio_transcription_download_root: str = "./model_artifacts/audio/whisper"

    geocoder_user_agent: str = "multimodal-misinfo-fyp/0.1.0"
    geocoder_rate_limit_seconds: float = Field(default=1.1, ge=0.0)
    geocoder_allow_live: bool = True
    geocoder_cache_path: Path | None = None

    text_analysis_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    image_analysis_timeout_seconds: float = Field(default=120.0, gt=0.0, le=300.0)
    video_analysis_timeout_seconds: float = Field(default=180.0, gt=0.0, le=600.0)
    url_analysis_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    module_timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    warmup_on_startup: bool = Field(default=False)
    low_memory_inference: bool = False

    # URL Fetching & Article Extraction
    url_fetch_timeout_seconds: float = Field(default=15.0, gt=0.5, le=60.0)
    max_url_page_bytes: int = Field(default=2 * 1024 * 1024, ge=4096, le=20 * 1024 * 1024)
    max_url_images_to_inspect: int = Field(default=1, ge=0, le=5)
    allow_private_url_targets: bool = Field(default=False)
    require_auth: bool | None = None
    auth_registration_enabled: bool | None = None
    allow_public_verification: bool | None = None
    auth_session_hours: int = Field(default=8, ge=1, le=24)

    # External Verification & RAG Sources (open sources run keyless; keys optional)
    verification_timeout_seconds: float = Field(default=45.0, gt=0.5, le=120.0)
    verification_allow_live: bool = True
    enable_decisive_verification: bool | None = None
    enable_wikipedia_rag: bool = True
    enable_open_news_rag: bool = True
    enable_nli_stance_verification: bool = True
    enable_cross_encoder_reranking: bool = True
    enable_bert_sentence_embeddings: bool = True
    sentence_embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    enable_urdu_translation: bool = True
    enable_urdu_ocr: bool = True
    urdu_translation_model_id: str = "Helsinki-NLP/opus-mt-ur-en"
    verification_cache_ttl_seconds: int = Field(default=600, ge=0, le=86400)
    verification_cache_max_entries: int = Field(default=256, ge=0, le=4096)
    enable_google_fact_check: bool = True
    google_fact_check_api_key: SecretStr | None = None
    enable_claimbuster: bool = True
    claimbuster_api_key: SecretStr | None = None
    enable_newsapi: bool = True
    newsapi_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("NEWSAPI_API_KEY", "NEWS_API_KEY"),
    )

    @field_validator(
        "database_url",
        "postgres_user",
        "postgres_password",
        "postgres_db",
        "google_fact_check_api_key",
        "claimbuster_api_key",
        "newsapi_api_key",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("app_env", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("log_format", mode="before")
    @classmethod
    def _normalize_log_format(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("api_v1_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'.")
        if len(cleaned) > 1:
            cleaned = cleaned.rstrip("/")
        if cleaned == "/":
            raise ValueError("api_v1_prefix must not be '/'.")
        return cleaned

    @field_validator(
        "cors_origins",
        "cors_allow_methods",
        "cors_allow_headers",
        "cors_expose_headers",
        mode="before",
    )
    @classmethod
    def _validate_string_lists(cls, value: Any) -> list[str]:
        return _parse_str_list(value)

    @model_validator(mode="after")
    def _validate_upload_hierarchy(self) -> "Settings":
        if self.max_video_upload_bytes < self.max_image_upload_bytes:
            raise ValueError("max_video_upload_bytes must be >= max_image_upload_bytes.")
        if self.max_request_body_bytes < self.max_video_upload_bytes:
            raise ValueError("max_request_body_bytes must be >= max_video_upload_bytes.")
        return self

    @model_validator(mode="after")
    def _validate_security_settings(self) -> "Settings":
        if self.release_mode:
            # Customer text and place names stay local unless explicitly enabled.
            if "verification_allow_live" not in self.model_fields_set:
                self.verification_allow_live = False
            if "geocoder_allow_live" not in self.model_fields_set:
                self.geocoder_allow_live = False
        if not self.verification_allow_live:
            self.enable_google_fact_check = False
            self.enable_newsapi = False
            self.enable_claimbuster = False
            self.enable_open_news_rag = False
            self.enable_wikipedia_rag = False
        if self.cors_allow_credentials and "*" in self.cors_origins:
            raise ValueError(
                "Wildcard '*' in cors_origins is not permitted when cors_allow_credentials is True."
            )
        if self.app_env == "production":
            # Interactive API docs must not be publicly exposed by default in
            # production. An explicit OPENAPI_ENABLED=true still wins (operator
            # intent); the unset default is forced off here.
            if "openapi_enabled" not in self.model_fields_set:
                self.openapi_enabled = False
            if self.allow_private_url_targets:
                raise ValueError("Private outbound URL targets are not permitted in production.")
            if "*" in self.cors_origins:
                raise ValueError(
                    "Wildcard '*' in cors_origins is not permitted when app_env is 'production'."
                )
            if self.debug:
                raise ValueError("debug must be False when app_env is 'production'.")
            db_url = self.get_database_url()
            if db_url is not None and db_url.startswith("sqlite"):
                raise ValueError(
                    "SQLite database URLs are not permitted when app_env is 'production'."
                )
            if (
                self.postgres_password is not None
                and self.postgres_password.get_secret_value().strip() == "CHANGE_ME_STRONG_PASSWORD"
            ):
                raise ValueError("Placeholder POSTGRES_PASSWORD is not permitted in production.")
            if (
                self.database_url is not None
                and "CHANGE_ME_STRONG_PASSWORD" in self.database_url.get_secret_value()
            ):
                raise ValueError(
                    "Placeholder password in DATABASE_URL is not permitted in production."
                )
        return self

    @property
    def release_mode(self) -> bool:
        return self.app_env in {"production", "staging"}

    @property
    def analysis_login_required(self) -> bool:
        return (
            self.require_auth
            if self.require_auth is not None
            else self.app_env in {"production", "staging"}
        )

    @property
    def self_registration_allowed(self) -> bool:
        return (
            self.auth_registration_enabled
            if self.auth_registration_enabled is not None
            else self.app_env in {"development", "test"}
        )

    @property
    def public_verification_allowed(self) -> bool:
        return (
            self.allow_public_verification
            if self.allow_public_verification is not None
            else not self.analysis_login_required
        )

    @property
    def decisive_verification_allowed(self) -> bool:
        return (
            self.enable_decisive_verification
            if self.enable_decisive_verification is not None
            else self.app_env in {"development", "test"}
        )

    def get_database_url(self) -> str | None:
        """Resolve SQLAlchemy database URL from DATABASE_URL or POSTGRES_* env vars."""
        if self.database_url is not None:
            raw_url = self.database_url.get_secret_value().strip()
            if raw_url:
                if raw_url.startswith("postgres://"):
                    raw_url = "postgresql+psycopg://" + raw_url[len("postgres://") :]
                elif raw_url.startswith("postgresql://"):
                    raw_url = "postgresql+psycopg://" + raw_url[len("postgresql://") :]
                elif raw_url.startswith("postgresql+psycopg2://"):
                    raw_url = "postgresql+psycopg://" + raw_url[len("postgresql+psycopg2://") :]
                return raw_url
        if (
            self.postgres_user is not None
            and self.postgres_password is not None
            and self.postgres_db is not None
        ):
            return URL.create(
                drivername="postgresql+psycopg",
                username=self.postgres_user,
                password=self.postgres_password.get_secret_value(),
                host=self.postgres_host,
                port=self.postgres_port,
                database=self.postgres_db,
            ).render_as_string(hide_password=False)

        return None

    def require_database_url(self) -> str:
        """Return configured database URL or raise DatabaseError when credentials are missing."""
        url = self.get_database_url()
        if url is None:
            from app.core.exceptions import DatabaseError

            raise DatabaseError(
                message=(
                    "Database credentials are not configured. Set DATABASE_URL or "
                    "POSTGRES_USER, POSTGRES_PASSWORD, and POSTGRES_DB."
                )
            )
        return url

    def resolve_repo_path(self, configured_path: str) -> Path:
        """Resolve relative paths against the repository root regardless of CWD."""
        path = Path(configured_path)
        if path.is_absolute():
            return path
        return (REPO_ROOT / path).resolve()
