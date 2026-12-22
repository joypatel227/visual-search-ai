"""Tests for lightweight hardware inspection and device selection."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

from backend.app.core.hardware import (
    _read_torch_version_file,
    detect_hardware,
    select_execution_device,
)


def test_detect_hardware_succeeds_without_pytorch_or_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Foundation hardware inspection works when PyTorch and GPU tools are absent."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    profile = detect_hardware("auto")
    assert profile.cpu_logical_cores >= 1
    assert profile.memory_total_gb > 0
    assert profile.gpu_available is False
    assert profile.gpus == []
    assert profile.pytorch_installed is False
    assert profile.pytorch_version is None
    assert profile.selected_device == "cpu"


@pytest.mark.parametrize(
    (
        "preference",
        "gpu_available",
        "mps_available",
        "pytorch_installed",
        "pytorch_ver",
        "expected",
    ),
    [
        ("cpu", True, False, True, "2.5.0+cu124", "cpu"),
        ("cuda", False, False, False, None, "cpu"),
        ("cuda", True, False, True, "2.13.0+cpu", "cpu"),
        ("cuda", True, False, False, None, "cuda"),
        ("cuda", True, False, True, "2.6.0+cu124", "cuda"),
        ("auto", True, False, True, "2.13.0+cpu", "cpu"),
        ("auto", True, False, False, None, "cuda"),
        ("auto", False, True, False, None, "mps"),
        ("mps", False, False, False, None, "cpu"),
        ("mps", False, True, False, None, "mps"),
    ],
)
def test_select_execution_device_matrix(
    preference: str,
    gpu_available: bool,
    mps_available: bool,
    pytorch_installed: bool,
    pytorch_ver: str | None,
    expected: str,
) -> None:
    """Device selection gracefully honors preferences and hardware/runtime limits."""
    selected, _notes = select_execution_device(
        preference,
        gpu_available=gpu_available,
        mps_available=mps_available,
        pytorch_installed=pytorch_installed,
        pytorch_version=pytorch_ver,
    )
    assert selected == expected


def test_read_torch_version_file_parses_cpu_and_cuda_builds(tmp_path: Path) -> None:
    """AST version parser extracts __version__ and CUDA build status without importing torch."""
    cpu_file = tmp_path / "cpu_version.py"
    cpu_file.write_text(
        "__version__ = '2.13.0+cpu'\ncuda: str | None = None\n",
        encoding="utf-8",
    )
    assert _read_torch_version_file(cpu_file) == ("2.13.0+cpu", False)

    cuda_file = tmp_path / "cuda_version.py"
    cuda_file.write_text(
        "__version__ = '2.6.0+cu124'\ncuda = '12.4'\n",
        encoding="utf-8",
    )
    assert _read_torch_version_file(cuda_file) == ("2.6.0+cu124", True)


def test_select_execution_device_honors_torch_cuda_supported_flag() -> None:
    """CPU-only flag overrides stripped distribution version strings."""
    selected, notes = select_execution_device(
        "auto",
        gpu_available=True,
        pytorch_installed=True,
        pytorch_version="2.13.0",
        torch_cuda_supported=False,
    )
    assert selected == "cpu"
    assert notes
