"""Centralized typed application configuration using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EnvironmentType = Literal["local", "development", "test", "production"]
LogLevelType = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
DevicePreferenceType = Literal["auto", "cpu", "cuda", "mps"]
ThumbnailFormatType = Literal["WEBP", "JPEG"]
InferencePrecisionType = Literal["auto", "fp32", "fp16"]


class Settings(BaseSettings):
    """Typed local-first configuration for visual-search-ai."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = Field(
        default="visual-search-ai",
        validation_alias=AliasChoices("APP_NAME", "app_name"),
    )
    app_version: str = Field(
        default="0.1.0",
        validation_alias=AliasChoices("APP_VERSION", "app_version"),
    )
    environment: EnvironmentType = Field(
        default="development",
        validation_alias=AliasChoices("APP_ENV", "ENVIRONMENT", "environment"),
    )

    # Local server binding
    host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("BACKEND_HOST", "HOST", "host"),
    )
    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        validation_alias=AliasChoices("BACKEND_PORT", "PORT", "port"),
    )
    frontend_origin: str = Field(
        default="http://localhost:3000",
        validation_alias=AliasChoices("FRONTEND_ORIGIN", "frontend_origin"),
    )

    # Local storage and dataset paths
    datasets_dir: Path = Field(
        default=Path("datasets"),
        validation_alias=AliasChoices("DATASETS_DIR", "datasets_dir"),
    )
    storage_dir: Path = Field(
        default=Path("storage"),
        validation_alias=AliasChoices("STORAGE_DIR", "storage_dir"),
    )
    media_storage_dir: Path = Field(
        default=Path("storage"),
        validation_alias=AliasChoices("MEDIA_STORAGE_DIR", "media_storage_dir"),
    )
    database_path: Path = Field(
        default=Path("storage/database/visual_search.db"),
        validation_alias=AliasChoices("DATABASE_PATH", "database_path"),
    )
    images_dir: Path = Field(
        default=Path("storage/images"),
        validation_alias=AliasChoices("IMAGES_DIR", "images_dir"),
    )
    videos_dir: Path = Field(
        default=Path("storage/videos"),
        validation_alias=AliasChoices("VIDEOS_DIR", "videos_dir"),
    )
    thumbnails_dir: Path = Field(
        default=Path("storage/thumbnails"),
        validation_alias=AliasChoices("THUMBNAILS_DIR", "thumbnails_dir"),
    )
    models_dir: Path = Field(
        default=Path("storage/models"),
        validation_alias=AliasChoices("MODELS_DIR", "models_dir"),
    )
    embeddings_dir: Path = Field(
        default=Path("storage/embeddings"),
        validation_alias=AliasChoices("EMBEDDINGS_DIR", "embeddings_dir"),
    )
    indexes_dir: Path = Field(
        default=Path("storage/indexes"),
        validation_alias=AliasChoices("INDEXES_DIR", "indexes_dir"),
    )
    experiments_dir: Path = Field(
        default=Path("storage/experiments"),
        validation_alias=AliasChoices("EXPERIMENTS_DIR", "experiments_dir"),
    )
    logs_dir: Path = Field(
        default=Path("storage/logs"),
        validation_alias=AliasChoices("LOGS_DIR", "logs_dir"),
    )

    # Runtime & reproducibility
    log_level: LogLevelType = Field(
        default="INFO",
        validation_alias=AliasChoices("LOG_LEVEL", "log_level"),
    )
    device_preference: DevicePreferenceType = Field(
        default="auto",
        validation_alias=AliasChoices("DEVICE_PREFERENCE", "device_preference"),
    )
    random_seed: int = Field(
        default=42,
        ge=0,
        validation_alias=AliasChoices("RANDOM_SEED", "random_seed"),
    )
    offline_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("OFFLINE_MODE", "offline_mode"),
    )

    # Media validation, preprocessing & thumbnail configuration (Phase 02)
    max_upload_size_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1024,
        validation_alias=AliasChoices("MAX_UPLOAD_SIZE_BYTES", "max_upload_size_bytes"),
    )
    max_image_pixels: int = Field(
        default=50_000_000,
        ge=1024,
        validation_alias=AliasChoices("MAX_IMAGE_PIXELS", "max_image_pixels"),
    )
    max_image_dimension: int = Field(
        default=16384,
        ge=64,
        validation_alias=AliasChoices("MAX_IMAGE_DIMENSION", "max_image_dimension"),
    )
    upload_stream_chunk_bytes: int = Field(
        default=1024 * 1024,
        ge=8192,
        validation_alias=AliasChoices("UPLOAD_STREAM_CHUNK_BYTES", "upload_stream_chunk_bytes"),
    )
    thumbnail_max_width: int = Field(
        default=384,
        ge=32,
        le=2048,
        validation_alias=AliasChoices("THUMBNAIL_MAX_WIDTH", "thumbnail_max_width"),
    )
    thumbnail_max_height: int = Field(
        default=384,
        ge=32,
        le=2048,
        validation_alias=AliasChoices("THUMBNAIL_MAX_HEIGHT", "thumbnail_max_height"),
    )
    thumbnail_quality: int = Field(
        default=85,
        ge=1,
        le=100,
        validation_alias=AliasChoices("THUMBNAIL_QUALITY", "thumbnail_quality"),
    )
    thumbnail_format: ThumbnailFormatType = Field(
        default="WEBP",
        validation_alias=AliasChoices("THUMBNAIL_FORMAT", "thumbnail_format"),
    )
    rgba_background_color: tuple[int, int, int] = Field(
        default=(255, 255, 255),
        validation_alias=AliasChoices("RGBA_BACKGROUND_COLOR", "rgba_background_color"),
    )

    # Multimodal AI engine & inference configuration (Phase 03)
    default_model_id: str = Field(
        default="openai/clip-vit-base-patch32",
        validation_alias=AliasChoices("DEFAULT_MODEL_ID", "default_model_id"),
    )
    default_model_revision: str = Field(
        default="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        validation_alias=AliasChoices("DEFAULT_MODEL_REVISION", "default_model_revision"),
    )
    inference_precision: InferencePrecisionType = Field(
        default="auto",
        validation_alias=AliasChoices("INFERENCE_PRECISION", "inference_precision"),
    )
    inference_batch_size: int = Field(
        default=8,
        ge=1,
        le=256,
        validation_alias=AliasChoices("INFERENCE_BATCH_SIZE", "inference_batch_size"),
    )
    max_text_inputs_per_request: int = Field(
        default=32,
        ge=1,
        le=256,
        validation_alias=AliasChoices(
            "MAX_TEXT_INPUTS_PER_REQUEST",
            "max_text_inputs_per_request",
        ),
    )
    max_text_characters: int = Field(
        default=2000,
        ge=1,
        le=10000,
        validation_alias=AliasChoices("MAX_TEXT_CHARACTERS", "max_text_characters"),
    )
    allow_trust_remote_code: bool = Field(
        default=False,
        validation_alias=AliasChoices("ALLOW_TRUST_REMOTE_CODE", "allow_trust_remote_code"),
    )

    @field_validator(
        "app_name", "app_version", "host", "default_model_id", "default_model_revision"
    )
    @classmethod
    def _validate_non_empty_str(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration string value must not be empty.")
        return cleaned

    @field_validator("environment", "device_preference", "inference_precision", mode="before")
    @classmethod
    def _normalize_lower(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", "thumbnail_format", mode="before")
    @classmethod
    def _normalize_upper(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("rgba_background_color", mode="before")
    @classmethod
    def _parse_rgb_tuple(cls, value: object) -> object:
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",")]
            if len(parts) != 3:
                raise ValueError("rgba_background_color must contain 3 comma-separated integers.")
            return tuple(int(part) for part in parts)
        return value

    @field_validator("rgba_background_color")
    @classmethod
    def _validate_rgb_bounds(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(channel < 0 or channel > 255 for channel in value):
            raise ValueError("RGB channels in rgba_background_color must be between 0 and 255.")
        return value

    @field_validator("frontend_origin")
    @classmethod
    def _validate_frontend_origin(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("frontend_origin must be a valid HTTP/HTTPS origin.")
        return cleaned

    @model_validator(mode="after")
    def _derive_nested_storage_paths(self) -> Settings:
        """Rebase unset nested storage paths when storage_dir or media_storage_dir is customized."""
        fields_set = self.model_fields_set
        storage_root = self.storage_dir
        media_root = self.media_storage_dir if "media_storage_dir" in fields_set else storage_root
        if "media_storage_dir" not in fields_set and "storage_dir" in fields_set:
            self.media_storage_dir = storage_root

        storage_defaults: dict[str, Path] = {
            "database_path": storage_root / "database" / "visual_search.db",
            "models_dir": storage_root / "models",
            "embeddings_dir": storage_root / "embeddings",
            "indexes_dir": storage_root / "indexes",
            "experiments_dir": storage_root / "experiments",
            "logs_dir": storage_root / "logs",
        }
        media_defaults: dict[str, Path] = {
            "images_dir": media_root / "images",
            "videos_dir": media_root / "videos",
            "thumbnails_dir": media_root / "thumbnails",
        }

        if "storage_dir" in fields_set:
            for field_name, derived_path in storage_defaults.items():
                if field_name not in fields_set:
                    setattr(self, field_name, derived_path)

        if "storage_dir" in fields_set or "media_storage_dir" in fields_set:
            for field_name, derived_path in media_defaults.items():
                if field_name not in fields_set:
                    setattr(self, field_name, derived_path)

        return self

    @property
    def is_local_bind(self) -> bool:
        """Return True when the backend host binds strictly to a loopback interface."""
        return self.host in {"127.0.0.1", "localhost", "::1"}

    @property
    def cors_origins(self) -> list[str]:
        """Return deduplicated local CORS origins derived from frontend_origin."""
        origins = [self.frontend_origin]
        parsed = urlparse(self.frontend_origin)
        if parsed.hostname == "localhost":
            loopback = f"{parsed.scheme}://127.0.0.1"
            if parsed.port:
                loopback = f"{loopback}:{parsed.port}"
            if loopback not in origins:
                origins.append(loopback)
        elif parsed.hostname == "127.0.0.1":
            localhost = f"{parsed.scheme}://localhost"
            if parsed.port:
                localhost = f"{localhost}:{parsed.port}"
            if localhost not in origins:
                origins.append(localhost)
        return origins


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from environment and .env."""
    return Settings()
