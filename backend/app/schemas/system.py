"""Pydantic schemas for health probes and safe system information responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class LivenessData(BaseModel):
    """Payload returned by the liveness probe."""

    status: Literal["alive"]
    app_name: str
    app_version: str
    environment: str


class ReadinessChecks(BaseModel):
    """Component-level readiness check results."""

    storage: Literal["ok", "error"]
    database: Literal["ok", "error"]
    foreign_keys_enabled: bool


class ReadinessData(BaseModel):
    """Payload returned by the readiness probe."""

    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks


class GPUInfoSchema(BaseModel):
    """Safe GPU hardware metadata."""

    index: int
    name: str
    memory_total_mb: int | None = None
    memory_free_mb: int | None = None
    driver_version: str | None = None


class ApplicationInfoSchema(BaseModel):
    """Safe application metadata."""

    name: str
    version: str
    environment: str
    offline_mode: bool


class ServerInfoSchema(BaseModel):
    """Safe local server binding metadata."""

    host: str
    port: int
    local_bind_only: bool


class ExecutionInfoSchema(BaseModel):
    """Execution device selection and ML runtime readiness metadata."""

    device_preference: str
    selected_device: str
    random_seed: int
    pytorch_installed: bool
    pytorch_version: str | None = None
    cuda_toolkit_available: bool
    execution_notes: list[str]


class HardwareInfoSchema(BaseModel):
    """Safe system CPU, memory, and GPU summary."""

    os_name: str
    os_release: str
    architecture: str
    cpu_model: str
    cpu_physical_cores: int | None = None
    cpu_logical_cores: int
    memory_total_gb: float
    memory_available_gb: float
    memory_used_percent: float
    gpu_available: bool
    gpus: list[GPUInfoSchema]
    mps_available: bool


class StorageStatusSchema(BaseModel):
    """Boolean storage and database readiness flags without exposing host paths."""

    initialized: bool
    database_connected: bool
    foreign_keys_enabled: bool


class WorkerStatusSchema(BaseModel):
    """Local background worker and inference serialization status."""

    max_workers: int
    max_queue_size: int
    shutting_down: bool


class SystemInfoData(BaseModel):
    """Safe application, hardware, and execution status returned by /v1/system/info."""

    application: ApplicationInfoSchema
    server: ServerInfoSchema
    execution: ExecutionInfoSchema
    hardware: HardwareInfoSchema
    storage: StorageStatusSchema
    worker: WorkerStatusSchema | None = None
