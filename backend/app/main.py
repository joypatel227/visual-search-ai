"""FastAPI application factory, lifespan lifecycle, and local entrypoint."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.hardware import detect_hardware
from backend.app.core.logging import configure_logging, shutdown_logging
from backend.app.core.middleware import RequestIDMiddleware, RequestSizeLimitMiddleware
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from backend.app.modules.datasets_router import router as datasets_router
from backend.app.modules.detection.router import (
    detectors_router,
    media_detection_router,
    regions_router,
)
from backend.app.modules.embeddings.router import embeddings_router, models_router
from backend.app.modules.health import router as health_router
from backend.app.modules.insights_router import (
    dashboard_router,
    evaluation_router,
    training_router,
)
from backend.app.modules.jobs import LocalJobManager, v1_jobs_router
from backend.app.modules.jobs_router import router as jobs_router
from backend.app.modules.media.router import router as media_router
from backend.app.modules.search.compositional_router import compositional_router
from backend.app.modules.search.hybrid_router import hybrid_router, lexical_router
from backend.app.modules.search.router import indexes_router, search_router
from backend.app.modules.search.unified_router import unified_search_router
from backend.app.modules.system import router as system_router
from backend.app.modules.video.router import (
    video_frames_router,
    video_media_router,
    video_search_router,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the local FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        storage_paths = initialize_storage(resolved_settings)
        configure_logging(
            log_level=resolved_settings.log_level,
            logs_dir=storage_paths.logs_dir,
            app_name=resolved_settings.app_name,
        )
        hardware = detect_hardware(resolved_settings.device_preference)
        db_manager = DatabaseManager(storage_paths.database_file)
        db_status = db_manager.verify_connectivity()

        encoder_registry = EncoderRegistry(
            resolved_settings,
            storage_paths.models_dir,
            storage_paths.storage_dir,
        )
        detector_registry = DetectorRegistry(
            resolved_settings,
            storage_paths.models_dir,
            storage_paths.storage_dir,
        )
        index_registry = LoadedIndexRegistry(
            max_loaded=resolved_settings.max_loaded_indexes,
        )
        ml_inference_lock = threading.RLock()
        job_manager = LocalJobManager(
            db=db_manager,
            settings=resolved_settings,
            storage_paths=storage_paths,
            encoder_registry=encoder_registry,
            index_registry=index_registry,
            detector_registry=detector_registry,
            ml_inference_lock=ml_inference_lock,
        )
        try:
            job_manager.recover_interrupted_jobs()
        except Exception:
            logger.debug(
                "Skipped startup interrupted-job recovery (database schema not yet migrated)."
            )

        application.state.settings = resolved_settings
        application.state.storage_paths = storage_paths
        application.state.hardware = hardware
        application.state.db = db_manager
        application.state.encoder_registry = encoder_registry
        application.state.detector_registry = detector_registry
        application.state.index_registry = index_registry
        application.state.ml_inference_lock = ml_inference_lock
        application.state.job_manager = job_manager

        logger.info(
            "Startup complete (env=%s, device=%s, db_connected=%s, fk_enabled=%s)",
            resolved_settings.environment,
            hardware.selected_device,
            db_status.connected,
            db_status.foreign_keys_enabled,
        )
        try:
            yield
        finally:
            job_manager.shutdown()
            index_registry.clear()
            detector_registry.unload_all()
            encoder_registry.unload_all()
            db_manager.dispose()
            logger.info("Shutdown complete.")
            shutdown_logging()

    application = FastAPI(
        title="Visual Search AI",
        version=resolved_settings.app_version,
        description=("Local-first Multimodal Visual Intelligence and Semantic Search Engine API."),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.state.settings = resolved_settings

    application.add_middleware(
        RequestSizeLimitMiddleware,
        max_body_bytes=resolved_settings.max_json_request_bytes,
    )
    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(resolved_settings.allowed_hosts),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    application.add_middleware(RequestIDMiddleware)

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(system_router)
    application.include_router(dashboard_router)
    application.include_router(video_media_router)
    application.include_router(media_detection_router)
    application.include_router(media_router)
    application.include_router(datasets_router)
    application.include_router(v1_jobs_router)
    application.include_router(jobs_router)
    application.include_router(detectors_router)
    application.include_router(regions_router)
    application.include_router(video_frames_router)
    application.include_router(models_router)
    application.include_router(embeddings_router)
    application.include_router(indexes_router)
    application.include_router(training_router)
    application.include_router(evaluation_router)
    application.include_router(video_search_router)
    application.include_router(compositional_router)
    application.include_router(hybrid_router)
    application.include_router(lexical_router)
    application.include_router(unified_search_router)
    application.include_router(search_router)

    return application


app = create_app()


def main() -> None:
    """Run the FastAPI server strictly on the configured local interface."""
    settings = get_settings()
    uvicorn.run(
        "backend.app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
