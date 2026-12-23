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
VectorBackendPreferenceType = Literal["auto", "faiss", "numpy"]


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
    checkpoints_dir: Path = Field(
        default=Path("storage/checkpoints"),
        validation_alias=AliasChoices("CHECKPOINTS_DIR", "checkpoints_dir"),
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

    # Vector indexing & semantic search configuration (Phase 04)
    default_vector_backend: VectorBackendPreferenceType = Field(
        default="auto",
        validation_alias=AliasChoices("DEFAULT_VECTOR_BACKEND", "default_vector_backend"),
    )
    default_index_name: str = Field(
        default="global_clip_vit_b32",
        validation_alias=AliasChoices("DEFAULT_INDEX_NAME", "default_index_name"),
    )
    default_top_k: int = Field(
        default=10,
        ge=1,
        le=1000,
        validation_alias=AliasChoices("DEFAULT_TOP_K", "default_top_k"),
    )
    max_top_k: int = Field(
        default=100,
        ge=1,
        le=1000,
        validation_alias=AliasChoices("MAX_TOP_K", "max_top_k"),
    )
    max_loaded_indexes: int = Field(
        default=4,
        ge=1,
        le=32,
        validation_alias=AliasChoices("MAX_LOADED_INDEXES", "max_loaded_indexes"),
    )
    retained_index_generations: int = Field(
        default=2,
        ge=1,
        le=10,
        validation_alias=AliasChoices(
            "RETAINED_INDEX_GENERATIONS",
            "retained_index_generations",
        ),
    )
    index_build_batch_size: int = Field(
        default=128,
        ge=1,
        le=4096,
        validation_alias=AliasChoices("INDEX_BUILD_BATCH_SIZE", "index_build_batch_size"),
    )

    # Object detection & region semantic search configuration (Phase 05)
    default_detector_id: str = Field(
        default="PekingU/rtdetr_r18vd",
        validation_alias=AliasChoices("DEFAULT_DETECTOR_ID", "default_detector_id"),
    )
    default_detector_revision: str = Field(
        default="ac77a11ff0170a41b771c03264987f8ce2b0d753",
        validation_alias=AliasChoices("DEFAULT_DETECTOR_REVISION", "default_detector_revision"),
    )
    detection_confidence_threshold: float = Field(
        default=0.45,
        gt=0.0,
        lt=1.0,
        validation_alias=AliasChoices(
            "DETECTION_CONFIDENCE_THRESHOLD",
            "detection_confidence_threshold",
        ),
    )
    detection_iou_threshold: float = Field(
        default=0.50,
        gt=0.0,
        le=1.0,
        validation_alias=AliasChoices("DETECTION_IOU_THRESHOLD", "detection_iou_threshold"),
    )
    max_detections_per_image: int = Field(
        default=25,
        ge=1,
        le=200,
        validation_alias=AliasChoices("MAX_DETECTIONS_PER_IMAGE", "max_detections_per_image"),
    )
    min_region_width: int = Field(
        default=12,
        ge=1,
        le=512,
        validation_alias=AliasChoices("MIN_REGION_WIDTH", "min_region_width"),
    )
    min_region_height: int = Field(
        default=12,
        ge=1,
        le=512,
        validation_alias=AliasChoices("MIN_REGION_HEIGHT", "min_region_height"),
    )
    min_region_area: int = Field(
        default=144,
        ge=1,
        le=262144,
        validation_alias=AliasChoices("MIN_REGION_AREA", "min_region_area"),
    )
    region_context_padding_ratio: float = Field(
        default=0.05,
        ge=0.0,
        le=0.5,
        validation_alias=AliasChoices(
            "REGION_CONTEXT_PADDING_RATIO",
            "region_context_padding_ratio",
        ),
    )
    detection_batch_size: int = Field(
        default=4,
        ge=1,
        le=64,
        validation_alias=AliasChoices("DETECTION_BATCH_SIZE", "detection_batch_size"),
    )
    default_region_index_name: str = Field(
        default="global_region_clip_vit_b32",
        validation_alias=AliasChoices("DEFAULT_REGION_INDEX_NAME", "default_region_index_name"),
    )

    # Compositional multimodal search & spatial reasoning configuration (Phase 06)
    default_image_fusion_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices("DEFAULT_IMAGE_FUSION_WEIGHT", "default_image_fusion_weight"),
    )
    default_text_fusion_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices("DEFAULT_TEXT_FUSION_WEIGHT", "default_text_fusion_weight"),
    )
    default_text_diff_lambda: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices("DEFAULT_TEXT_DIFF_LAMBDA", "default_text_diff_lambda"),
    )
    default_negative_concept_weight: float = Field(
        default=0.35,
        ge=0.0,
        le=5.0,
        validation_alias=AliasChoices(
            "DEFAULT_NEGATIVE_CONCEPT_WEIGHT", "default_negative_concept_weight"
        ),
    )
    default_global_context_weight: float = Field(
        default=0.4,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices(
            "DEFAULT_GLOBAL_CONTEXT_WEIGHT", "default_global_context_weight"
        ),
    )
    default_region_context_weight: float = Field(
        default=0.6,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices(
            "DEFAULT_REGION_CONTEXT_WEIGHT", "default_region_context_weight"
        ),
    )
    default_spatial_bonus_weight: float = Field(
        default=0.2,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices(
            "DEFAULT_SPATIAL_BONUS_WEIGHT", "default_spatial_bonus_weight"
        ),
    )
    compositional_max_concepts: int = Field(
        default=8,
        ge=1,
        le=32,
        validation_alias=AliasChoices("COMPOSITIONAL_MAX_CONCEPTS", "compositional_max_concepts"),
    )
    compositional_max_spatial_constraints: int = Field(
        default=4,
        ge=1,
        le=16,
        validation_alias=AliasChoices(
            "COMPOSITIONAL_MAX_SPATIAL_CONSTRAINTS", "compositional_max_spatial_constraints"
        ),
    )
    compositional_candidate_pool_size: int = Field(
        default=200,
        ge=10,
        le=2000,
        validation_alias=AliasChoices(
            "COMPOSITIONAL_CANDIDATE_POOL_SIZE", "compositional_candidate_pool_size"
        ),
    )
    spatial_near_max_edge_distance: float = Field(
        default=0.25,
        gt=0.0,
        le=1.5,
        validation_alias=AliasChoices(
            "SPATIAL_NEAR_MAX_EDGE_DISTANCE", "spatial_near_max_edge_distance"
        ),
    )
    spatial_near_max_center_distance: float = Field(
        default=0.75,
        gt=0.0,
        le=1.5,
        validation_alias=AliasChoices(
            "SPATIAL_NEAR_MAX_CENTER_DISTANCE", "spatial_near_max_center_distance"
        ),
    )
    spatial_overlap_min_iou: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        validation_alias=AliasChoices("SPATIAL_OVERLAP_MIN_IOU", "spatial_overlap_min_iou"),
    )
    spatial_inside_min_containment: float = Field(
        default=0.70,
        gt=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "SPATIAL_INSIDE_MIN_CONTAINMENT", "spatial_inside_min_containment"
        ),
    )

    # Video ingestion, sampling, temporal pooling, and video search settings (Phase 07)
    max_video_upload_size_bytes: int = Field(
        default=104_857_600,
        ge=1024,
        le=2_147_483_648,
        validation_alias=AliasChoices("MAX_VIDEO_UPLOAD_SIZE_BYTES", "max_video_upload_size_bytes"),
    )
    max_video_duration_ms: int = Field(
        default=1_800_000,
        ge=1000,
        le=14_400_000,
        validation_alias=AliasChoices("MAX_VIDEO_DURATION_MS", "max_video_duration_ms"),
    )
    max_video_width: int = Field(
        default=3840,
        ge=64,
        le=7680,
        validation_alias=AliasChoices("MAX_VIDEO_WIDTH", "max_video_width"),
    )
    max_video_height: int = Field(
        default=2160,
        ge=64,
        le=4320,
        validation_alias=AliasChoices("MAX_VIDEO_HEIGHT", "max_video_height"),
    )
    video_extract_max_width: int = Field(
        default=1280,
        ge=64,
        le=3840,
        validation_alias=AliasChoices("VIDEO_EXTRACT_MAX_WIDTH", "video_extract_max_width"),
    )
    video_extract_max_height: int = Field(
        default=720,
        ge=64,
        le=2160,
        validation_alias=AliasChoices("VIDEO_EXTRACT_MAX_HEIGHT", "video_extract_max_height"),
    )
    default_video_sampling_strategy: Literal["uniform", "scene_change"] = Field(
        default="uniform",
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_SAMPLING_STRATEGY", "default_video_sampling_strategy"
        ),
    )
    default_video_sampling_interval_ms: int = Field(
        default=2000,
        ge=100,
        le=300_000,
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_SAMPLING_INTERVAL_MS", "default_video_sampling_interval_ms"
        ),
    )
    default_video_max_frames: int = Field(
        default=60,
        ge=1,
        le=300,
        validation_alias=AliasChoices("DEFAULT_VIDEO_MAX_FRAMES", "default_video_max_frames"),
    )
    hard_max_video_frames: int = Field(
        default=300,
        ge=1,
        le=1000,
        validation_alias=AliasChoices("HARD_MAX_VIDEO_FRAMES", "hard_max_video_frames"),
    )
    default_video_scene_threshold: float = Field(
        default=0.30,
        ge=0.01,
        le=0.99,
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_SCENE_THRESHOLD", "default_video_scene_threshold"
        ),
    )
    default_video_segment_window_ms: int = Field(
        default=10000,
        ge=500,
        le=300_000,
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_SEGMENT_WINDOW_MS", "default_video_segment_window_ms"
        ),
    )
    default_video_segment_stride_ms: int = Field(
        default=5000,
        ge=250,
        le=300_000,
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_SEGMENT_STRIDE_MS", "default_video_segment_stride_ms"
        ),
    )
    video_frame_batch_size: int = Field(
        default=4,
        ge=1,
        le=32,
        validation_alias=AliasChoices("VIDEO_FRAME_BATCH_SIZE", "video_frame_batch_size"),
    )
    ffmpeg_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=600,
        validation_alias=AliasChoices("FFMPEG_TIMEOUT_SECONDS", "ffmpeg_timeout_seconds"),
    )
    ffprobe_timeout_seconds: int = Field(
        default=20,
        ge=2,
        le=120,
        validation_alias=AliasChoices("FFPROBE_TIMEOUT_SECONDS", "ffprobe_timeout_seconds"),
    )
    ffmpeg_executable_override: str | None = Field(
        default=None,
        validation_alias=AliasChoices("FFMPEG_EXECUTABLE_OVERRIDE", "ffmpeg_executable_override"),
    )
    ffprobe_executable_override: str | None = Field(
        default=None,
        validation_alias=AliasChoices("FFPROBE_EXECUTABLE_OVERRIDE", "ffprobe_executable_override"),
    )
    default_video_frame_index_name: str = Field(
        default="global_video_frame_clip_vit_b32",
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_FRAME_INDEX_NAME", "default_video_frame_index_name"
        ),
    )
    default_video_segment_index_name: str = Field(
        default="global_video_segment_clip_vit_b32",
        validation_alias=AliasChoices(
            "DEFAULT_VIDEO_SEGMENT_INDEX_NAME", "default_video_segment_index_name"
        ),
    )
    video_temporal_max_gap_ms: int = Field(
        default=3000,
        ge=0,
        le=120_000,
        validation_alias=AliasChoices("VIDEO_TEMPORAL_MAX_GAP_MS", "video_temporal_max_gap_ms"),
    )
    video_temporal_min_frames: int = Field(
        default=1,
        ge=1,
        le=50,
        validation_alias=AliasChoices("VIDEO_TEMPORAL_MIN_FRAMES", "video_temporal_min_frames"),
    )
    video_temporal_nms_iou_threshold: float = Field(
        default=0.50,
        gt=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "VIDEO_TEMPORAL_NMS_IOU_THRESHOLD", "video_temporal_nms_iou_threshold"
        ),
    )
    video_top_k_frame_agg: int = Field(
        default=3,
        ge=1,
        le=20,
        validation_alias=AliasChoices("VIDEO_TOP_K_FRAME_AGG", "video_top_k_frame_agg"),
    )
    video_default_score_aggregation: Literal[
        "max_frame", "top_k_mean", "mean_frame", "segment", "combined"
    ] = Field(
        default="max_frame",
        validation_alias=AliasChoices(
            "VIDEO_DEFAULT_SCORE_AGGREGATION", "video_default_score_aggregation"
        ),
    )

    # Hybrid retrieval, sparse FTS5 lexical search, re-ranking, and MMR (Phase 08)
    default_rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000,
        validation_alias=AliasChoices("DEFAULT_RRF_K", "default_rrf_k"),
    )
    default_hybrid_fusion_method: Literal["rrf", "weighted_rrf", "weighted_score"] = Field(
        default="weighted_rrf",
        validation_alias=AliasChoices(
            "DEFAULT_HYBRID_FUSION_METHOD", "default_hybrid_fusion_method"
        ),
    )
    default_score_normalization: Literal["minmax", "rank", "zscore"] = Field(
        default="minmax",
        validation_alias=AliasChoices("DEFAULT_SCORE_NORMALIZATION", "default_score_normalization"),
    )
    hybrid_dense_candidate_limit: int = Field(
        default=80,
        ge=10,
        le=2000,
        validation_alias=AliasChoices(
            "HYBRID_DENSE_CANDIDATE_LIMIT", "hybrid_dense_candidate_limit"
        ),
    )
    hybrid_sparse_candidate_limit: int = Field(
        default=80,
        ge=10,
        le=2000,
        validation_alias=AliasChoices(
            "HYBRID_SPARSE_CANDIDATE_LIMIT", "hybrid_sparse_candidate_limit"
        ),
    )
    hybrid_fused_pool_limit: int = Field(
        default=120,
        ge=10,
        le=2000,
        validation_alias=AliasChoices("HYBRID_FUSED_POOL_LIMIT", "hybrid_fused_pool_limit"),
    )
    hybrid_rerank_candidate_limit: int = Field(
        default=60,
        ge=5,
        le=1000,
        validation_alias=AliasChoices(
            "HYBRID_RERANK_CANDIDATE_LIMIT", "hybrid_rerank_candidate_limit"
        ),
    )
    hybrid_enable_reranking: bool = Field(
        default=True,
        validation_alias=AliasChoices("HYBRID_ENABLE_RERANKING", "hybrid_enable_reranking"),
    )
    hybrid_enable_near_duplicate_suppression: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "HYBRID_ENABLE_NEAR_DUPLICATE_SUPPRESSION",
            "hybrid_enable_near_duplicate_suppression",
        ),
    )
    hybrid_near_duplicate_threshold: float = Field(
        default=0.97,
        ge=0.5,
        le=1.0,
        validation_alias=AliasChoices(
            "HYBRID_NEAR_DUPLICATE_THRESHOLD", "hybrid_near_duplicate_threshold"
        ),
    )
    hybrid_enable_diversity: bool = Field(
        default=False,
        validation_alias=AliasChoices("HYBRID_ENABLE_DIVERSITY", "hybrid_enable_diversity"),
    )
    hybrid_default_mmr_lambda: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("HYBRID_DEFAULT_MMR_LAMBDA", "hybrid_default_mmr_lambda"),
    )
    lexical_force_python_fallback: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "LEXICAL_FORCE_PYTHON_FALLBACK", "lexical_force_python_fallback"
        ),
    )
    lexical_field_weights_json: str = Field(
        default=(
            '{"original_filename":2.5,"captions_text":2.0,"detector_labels_text":1.8,'
            '"dataset_names_text":1.2,"video_metadata_text":1.0,"user_descriptions_text":1.0}'
        ),
        validation_alias=AliasChoices("LEXICAL_FIELD_WEIGHTS_JSON", "lexical_field_weights_json"),
    )
    hybrid_no_match_min_dense_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        validation_alias=AliasChoices(
            "HYBRID_NO_MATCH_MIN_DENSE_SCORE", "hybrid_no_match_min_dense_score"
        ),
    )

    # Local backend completion, security, batch upload, & worker concurrency (Phase 11)
    allowed_hosts: tuple[str, ...] = Field(
        default=("127.0.0.1", "localhost", "::1", "testserver"),
        validation_alias=AliasChoices("ALLOWED_HOSTS", "allowed_hosts"),
    )
    max_json_request_bytes: int = Field(
        default=2_097_152,
        ge=1024,
        le=33_554_432,
        validation_alias=AliasChoices("MAX_JSON_REQUEST_BYTES", "max_json_request_bytes"),
    )
    max_upload_batch_files: int = Field(
        default=10,
        ge=1,
        le=50,
        validation_alias=AliasChoices("MAX_UPLOAD_BATCH_FILES", "max_upload_batch_files"),
    )
    job_max_workers: int = Field(
        default=1,
        ge=1,
        le=4,
        validation_alias=AliasChoices("JOB_MAX_WORKERS", "job_max_workers"),
    )
    job_max_queue_size: int = Field(
        default=32,
        ge=1,
        le=256,
        validation_alias=AliasChoices("JOB_MAX_QUEUE_SIZE", "job_max_queue_size"),
    )

    @field_validator(
        "app_name",
        "app_version",
        "host",
        "default_model_id",
        "default_model_revision",
        "default_index_name",
        "default_detector_id",
        "default_detector_revision",
        "default_region_index_name",
        "default_video_frame_index_name",
        "default_video_segment_index_name",
    )
    @classmethod
    def _validate_non_empty_str(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration string value must not be empty.")
        return cleaned

    @field_validator(
        "environment",
        "device_preference",
        "inference_precision",
        "default_vector_backend",
        "default_video_sampling_strategy",
        "video_default_score_aggregation",
        "default_hybrid_fusion_method",
        "default_score_normalization",
        mode="before",
    )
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
            "checkpoints_dir": storage_root / "checkpoints",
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

    @model_validator(mode="after")
    def _validate_search_bounds(self) -> Settings:
        """Ensure search Top-K defaults and video sampling bounds remain consistent."""
        if self.default_top_k > self.max_top_k:
            raise ValueError("default_top_k must not exceed max_top_k.")
        if self.default_video_max_frames > self.hard_max_video_frames:
            raise ValueError("default_video_max_frames must not exceed hard_max_video_frames.")
        if self.default_video_segment_stride_ms > self.default_video_segment_window_ms:
            raise ValueError(
                "default_video_segment_stride_ms must not exceed default_video_segment_window_ms."
            )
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
