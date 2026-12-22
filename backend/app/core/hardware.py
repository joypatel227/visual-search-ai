"""Lightweight hardware capability detection and execution device resolution."""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Detected NVIDIA GPU hardware metadata."""

    index: int
    name: str
    memory_total_mb: int | None
    memory_free_mb: int | None
    driver_version: str | None


@dataclass(frozen=True)
class HardwareProfile:
    """Normalized local CPU, RAM, GPU, and device-selection snapshot."""

    os_name: str
    os_release: str
    architecture: str
    cpu_model: str
    cpu_physical_cores: int | None
    cpu_logical_cores: int
    memory_total_gb: float
    memory_available_gb: float
    memory_used_percent: float
    gpu_available: bool
    gpus: list[GPUDeviceInfo] = field(default_factory=list)
    mps_available: bool = False
    pytorch_installed: bool = False
    pytorch_version: str | None = None
    cuda_toolkit_available: bool = False
    device_preference: str = "auto"
    selected_device: str = "cpu"
    execution_notes: list[str] = field(default_factory=list)


def _detect_cpu_model() -> str:
    """Inspect processor marketing name across Windows, Linux, and macOS."""
    system = platform.system()
    if system == "Windows":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except OSError:
            pass
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        _, _, value = line.partition(":")
                        if value.strip():
                            return value.strip()
        except OSError:
            pass

    return platform.processor() or platform.machine() or "unknown"


def _parse_int_or_none(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"[n/a]", "n/a", "unknown"}:
        return None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


@lru_cache(maxsize=4)
def _query_nvidia_gpus(nvidia_smi: str) -> tuple[GPUDeviceInfo, ...]:
    """Query nvidia-smi once per executable path to avoid repeated GPU wake overhead."""
    cmd = [
        nvidia_smi,
        "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ()

    if completed.returncode != 0 or not completed.stdout.strip():
        return ()

    gpus: list[GPUDeviceInfo] = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        index = _parse_int_or_none(parts[0])
        if index is None:
            continue
        gpus.append(
            GPUDeviceInfo(
                index=index,
                name=parts[1] or "NVIDIA GPU",
                memory_total_mb=_parse_int_or_none(parts[2]),
                memory_free_mb=_parse_int_or_none(parts[3]),
                driver_version=parts[4] or None,
            )
        )
    return tuple(gpus)


def _detect_nvidia_gpus() -> list[GPUDeviceInfo]:
    """Detect NVIDIA GPUs via nvidia-smi without requiring PyTorch."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    return list(_query_nvidia_gpus(nvidia_smi))


def _read_torch_version_file(version_file: Path) -> tuple[str | None, bool | None]:
    """Parse ``torch/version.py`` with AST to obtain version and CUDA build status."""
    try:
        tree = ast.parse(version_file.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None, None

    version_str: str | None = None
    cuda_supported: bool | None = None
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.expr | None = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name = node.targets[0].id
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value

        if target_name not in {"__version__", "cuda"} or value_node is None:
            continue
        try:
            literal = ast.literal_eval(value_node)
        except (ValueError, SyntaxError):
            continue

        if target_name == "__version__" and isinstance(literal, str):
            version_str = literal
        elif target_name == "cuda":
            cuda_supported = isinstance(literal, str) and bool(literal.strip())

    return version_str, cuda_supported


def _inspect_pytorch_metadata() -> tuple[bool, str | None, bool | None]:
    """Check whether PyTorch is installed without importing the heavy package."""
    spec = importlib.util.find_spec("torch")
    if spec is None:
        return False, None, None

    version_str: str | None = None
    cuda_supported: bool | None = None
    if spec.origin:
        version_str, cuda_supported = _read_torch_version_file(
            Path(spec.origin).parent / "version.py"
        )

    if version_str is None:
        try:
            version_str = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            version_str = None

    return True, version_str, cuda_supported


def select_execution_device(
    preference: str,
    *,
    gpu_available: bool,
    mps_available: bool = False,
    pytorch_installed: bool = False,
    pytorch_version: str | None = None,
    torch_cuda_supported: bool | None = None,
) -> tuple[str, list[str]]:
    """Resolve the active execution device from preference and detected hardware."""
    pref = preference.strip().lower()
    notes: list[str] = []
    torch_is_cpu_only = (torch_cuda_supported is False) or bool(
        pytorch_version and "+cpu" in pytorch_version.lower()
    )

    if pref == "cpu":
        notes.append("Execution device explicitly set to CPU.")
        return "cpu", notes

    if pref == "cuda":
        if not gpu_available:
            notes.append("CUDA requested, but no NVIDIA GPU was detected; using CPU.")
            return "cpu", notes
        if pytorch_installed and torch_is_cpu_only:
            notes.append(
                "NVIDIA GPU detected, but the installed PyTorch wheel is CPU-only; using CPU."
            )
            return "cpu", notes
        if not pytorch_installed:
            notes.append(
                "NVIDIA GPU detected; PyTorch is not required in Phase 01 "
                "and will verify CUDA when installed."
            )
        return "cuda", notes

    if pref == "mps":
        if mps_available:
            return "mps", notes
        notes.append("MPS requested, but Apple Silicon MPS is unavailable; using CPU.")
        return "cpu", notes

    # pref == "auto"
    if gpu_available:
        if pytorch_installed and torch_is_cpu_only:
            notes.append(
                "NVIDIA GPU detected, but the installed PyTorch wheel is CPU-only; "
                "defaulting to CPU."
            )
            return "cpu", notes
        if not pytorch_installed:
            notes.append(
                "NVIDIA GPU detected; PyTorch CUDA runtime will be verified "
                "during Phase 03 model loading."
            )
        return "cuda", notes

    if mps_available:
        return "mps", notes

    notes.append("No hardware accelerator detected; using CPU.")
    return "cpu", notes


def detect_hardware(device_preference: str = "auto") -> HardwareProfile:
    """Inspect local CPU, memory, and GPU resources without requiring PyTorch."""
    virtual_mem = psutil.virtual_memory()
    logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical_cores = psutil.cpu_count(logical=False)

    gpus = _detect_nvidia_gpus()
    gpu_available = len(gpus) > 0
    mps_available = platform.system() == "Darwin" and platform.machine().lower() == "arm64"
    pytorch_installed, pytorch_version, torch_cuda_supported = _inspect_pytorch_metadata()
    cuda_toolkit_available = shutil.which("nvcc") is not None

    selected_device, notes = select_execution_device(
        device_preference,
        gpu_available=gpu_available,
        mps_available=mps_available,
        pytorch_installed=pytorch_installed,
        pytorch_version=pytorch_version,
        torch_cuda_supported=torch_cuda_supported,
    )

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        cpu_model=_detect_cpu_model(),
        cpu_physical_cores=physical_cores,
        cpu_logical_cores=logical_cores,
        memory_total_gb=round(virtual_mem.total / (1024**3), 2),
        memory_available_gb=round(virtual_mem.available / (1024**3), 2),
        memory_used_percent=round(float(virtual_mem.percent), 1),
        gpu_available=gpu_available,
        gpus=gpus,
        mps_available=mps_available,
        pytorch_installed=pytorch_installed,
        pytorch_version=pytorch_version,
        cuda_toolkit_available=cuda_toolkit_available,
        device_preference=device_preference.strip().lower(),
        selected_device=selected_device,
        execution_notes=notes,
    )


def resolve_torch_device(device_preference: str = "auto") -> Any:
    """Resolve a live ``torch.device`` for Phase 03+ AI/ML execution.

    Lazily imports ``torch`` so foundation startup never depends on PyTorch.
    """
    torch = importlib.import_module("torch")
    pref = device_preference.strip().lower()

    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class InferenceDeviceSelection:
    """Resolved PyTorch inference device, dtype precision, and recorded decisions."""

    requested_device: str
    selected_device: str
    requested_precision: str
    selected_precision: str
    physical_gpu_detected: bool
    torch_cuda_supported: bool
    torch_cuda_available: bool
    gpu_memory_total_mb: int | None = None
    gpu_memory_free_mb: int | None = None
    decision_notes: list[str] = field(default_factory=list)


def resolve_inference_execution(
    device_preference: str = "auto",
    precision_preference: str = "auto",
    *,
    strict_device: bool = False,
    strict_precision: bool = True,
) -> InferenceDeviceSelection:
    """Resolve PyTorch runtime device and precision with explicit decision tracking.

    Distinguishes physical GPU presence from ``torch.cuda.is_available()``, uses FP32
    as the CPU baseline, and permits FP16 only on CUDA when explicitly supported.
    """
    torch = importlib.import_module("torch")
    req_dev = device_preference.strip().lower()
    req_prec = precision_preference.strip().lower()
    if req_dev not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device preference: {device_preference}")
    if req_prec not in {"auto", "fp32", "fp16"}:
        raise ValueError(f"Unsupported inference precision: {precision_preference}")

    gpus = _detect_nvidia_gpus()
    physical_gpu = len(gpus) > 0
    torch_cuda_built = bool(getattr(torch.version, "cuda", None))
    cuda_avail = bool(torch.cuda.is_available())
    mps_backend = getattr(torch.backends, "mps", None)
    mps_avail = bool(mps_backend is not None and mps_backend.is_available())

    notes: list[str] = []
    gpu_total_mb = gpus[0].memory_total_mb if gpus else None
    gpu_free_mb = gpus[0].memory_free_mb if gpus else None

    if cuda_avail:
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            gpu_free_mb = int(free_bytes // (1024 * 1024))
            gpu_total_mb = int(total_bytes // (1024 * 1024))
        except Exception:
            pass

    if req_dev == "cpu":
        selected_dev = "cpu"
        notes.append("Inference device explicitly set to CPU.")
    elif req_dev == "cuda":
        if cuda_avail:
            selected_dev = "cuda"
        else:
            msg = (
                "CUDA requested, but torch.cuda.is_available() is False "
                f"(physical_gpu={physical_gpu}, torch_cuda_built={torch_cuda_built})."
            )
            if strict_device:
                raise ValueError(msg)
            selected_dev = "cpu"
            notes.append(f"{msg} Falling back to CPU.")
    elif req_dev == "mps":
        if mps_avail:
            selected_dev = "mps"
        else:
            msg = "MPS requested, but Apple Silicon MPS is unavailable."
            if strict_device:
                raise ValueError(msg)
            selected_dev = "cpu"
            notes.append(f"{msg} Falling back to CPU.")
    else:  # auto
        if cuda_avail:
            selected_dev = "cuda"
            notes.append("CUDA runtime available; selecting GPU.")
        elif mps_avail:
            selected_dev = "mps"
            notes.append("Apple Silicon MPS available; selecting MPS.")
        else:
            selected_dev = "cpu"
            if physical_gpu and not torch_cuda_built:
                notes.append(
                    "Physical NVIDIA GPU detected, but installed PyTorch is CPU-only; "
                    "selecting CPU."
                )
            else:
                notes.append("No supported PyTorch accelerator available; selecting CPU.")

    if req_prec == "auto":
        selected_prec = "fp32"
        if selected_dev == "cpu":
            notes.append("Using FP32 baseline precision on CPU.")
        else:
            notes.append("Auto precision selected FP32 baseline on accelerator.")
    elif req_prec == "fp32":
        selected_prec = "fp32"
    else:  # fp16
        if selected_dev == "cuda" and cuda_avail:
            selected_prec = "fp16"
            notes.append("FP16 enabled on CUDA device.")
        else:
            msg = f"FP16 precision is unsupported on selected device '{selected_dev}'."
            if strict_precision:
                raise ValueError(msg)
            selected_prec = "fp32"
            notes.append(f"{msg} Falling back to FP32.")

    return InferenceDeviceSelection(
        requested_device=req_dev,
        selected_device=selected_dev,
        requested_precision=req_prec,
        selected_precision=selected_prec,
        physical_gpu_detected=physical_gpu,
        torch_cuda_supported=torch_cuda_built,
        torch_cuda_available=cuda_avail,
        gpu_memory_total_mb=gpu_total_mb,
        gpu_memory_free_mb=gpu_free_mb,
        decision_notes=notes,
    )
