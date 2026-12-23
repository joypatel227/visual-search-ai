"""Versioned system inspection endpoints exposing safe execution metadata."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.core.config import Settings
from backend.app.core.exceptions import DatabaseError
from backend.app.core.hardware import HardwareProfile, detect_hardware
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.session import DatabaseManager
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.system import (
    ApplicationInfoSchema,
    ExecutionInfoSchema,
    GPUInfoSchema,
    HardwareInfoSchema,
    ServerInfoSchema,
    StorageStatusSchema,
    SystemInfoData,
    WorkerStatusSchema,
)

router = APIRouter(prefix="/v1/system", tags=["System"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


@router.get(
    "/info",
    response_model=SuccessResponse[SystemInfoData],
    summary="Safe local application and execution metadata",
)
def get_system_info(request: Request) -> SuccessResponse[SystemInfoData]:
    """Return safe application, hardware, and storage status without host paths."""
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths | None = getattr(request.app.state, "storage_paths", None)
    db: DatabaseManager | None = getattr(request.app.state, "db", None)
    hardware: HardwareProfile | None = getattr(request.app.state, "hardware", None)
    if hardware is None:
        hardware = detect_hardware(settings.device_preference)

    storage_initialized = bool(storage_paths is not None and storage_paths.all_directories_exist())
    db_connected = False
    fk_enabled = False
    if db is not None:
        try:
            db_status = db.verify_connectivity()
            db_connected = db_status.connected
            fk_enabled = db_status.foreign_keys_enabled
        except DatabaseError:
            db_connected = False

    payload = SystemInfoData(
        application=ApplicationInfoSchema(
            name=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            offline_mode=settings.offline_mode,
        ),
        server=ServerInfoSchema(
            host=settings.host,
            port=settings.port,
            local_bind_only=settings.is_local_bind,
        ),
        execution=ExecutionInfoSchema(
            device_preference=hardware.device_preference,
            selected_device=hardware.selected_device,
            random_seed=settings.random_seed,
            pytorch_installed=hardware.pytorch_installed,
            pytorch_version=hardware.pytorch_version,
            cuda_toolkit_available=hardware.cuda_toolkit_available,
            execution_notes=hardware.execution_notes,
        ),
        hardware=HardwareInfoSchema(
            os_name=hardware.os_name,
            os_release=hardware.os_release,
            architecture=hardware.architecture,
            cpu_model=hardware.cpu_model,
            cpu_physical_cores=hardware.cpu_physical_cores,
            cpu_logical_cores=hardware.cpu_logical_cores,
            memory_total_gb=hardware.memory_total_gb,
            memory_available_gb=hardware.memory_available_gb,
            memory_used_percent=hardware.memory_used_percent,
            gpu_available=hardware.gpu_available,
            gpus=[
                GPUInfoSchema(
                    index=gpu.index,
                    name=gpu.name,
                    memory_total_mb=gpu.memory_total_mb,
                    memory_free_mb=gpu.memory_free_mb,
                    driver_version=gpu.driver_version,
                )
                for gpu in hardware.gpus
            ],
            mps_available=hardware.mps_available,
        ),
        storage=StorageStatusSchema(
            initialized=storage_initialized,
            database_connected=db_connected,
            foreign_keys_enabled=fk_enabled,
        ),
        worker=WorkerStatusSchema(
            max_workers=settings.job_max_workers,
            max_queue_size=settings.job_max_queue_size,
            shutting_down=bool(
                getattr(getattr(request.app.state, "job_manager", None), "_shutting_down", False)
            ),
        ),
    )

    return SuccessResponse(
        request_id=_request_id(request),
        data=payload,
    )
