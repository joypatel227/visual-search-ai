# Environment Setup Guide

## 1. Observed Host Environment (Phase 01 Inspection)

| Component | Observed Value |
| --------- | -------------- |
| Operating System | Windows 11 (`10.0.26300`, AMD64) |
| CPU | 13th Gen Intel Core i5-13420H (8 physical / 12 logical cores) |
| RAM | 15.70 GB total (~1.04 GB available during baseline inspection) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB VRAM, Driver 610.91, CUDA UMD 13.3) |
| CUDA Toolkit (`nvcc`) | Not installed on PATH |
| Python (Global) | Python 3.13.7 (`C:\Python313\python.exe`) |
| PyTorch (Global) | `2.13.0+cpu` (`torch.cuda.is_available() == False`) |
| Node.js / npm | `v22.14.0` / `11.5.2` |
| Git | `2.54.0.windows.1` |
| FFmpeg / ffprobe | `9.0.1-full_build-www.gyan.dev` |
| Disk Free Space | `C:\` ~1.02 GB free / `D:\` ~9.58 GB free |

## 2. Python Environment Policy

Per explicit project direction, **no virtual environment is created**; dependencies are managed directly in the global Python installation (`C:\Python313\python.exe`).

> **Note on Python Version:** While the architecture plan originally targeted Python 3.11, this workstation runs **Python 3.13.7**. `pyproject.toml` sets `requires-python = ">=3.11"` so the codebase stays compatible with both 3.11 and 3.13+.

## 3. Phase 01 Dependency Installation

Foundation runtime and dev dependencies verified globally:
- Runtime: `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `sqlalchemy`, `python-dotenv`, `psutil`
- Quality/Test: `pytest`, `pytest-asyncio`, `httpx`, `ruff`

To install `ruff` without filling the `C:\` pip cache:
```powershell
python -m pip install --no-cache-dir ruff
```

To register the local package cleanly in editable mode without re-downloading dependencies:
```powershell
python -m pip install --no-deps --no-build-isolation -e .
```

## 4. Configuration

Copy `.env.example` to `.env` if custom local overrides are needed:
```powershell
Copy-Item .env.example .env
```

All relative paths (`datasets/`, `storage/`, `storage/database/visual_search.db`) resolve relative to the repository root using `pathlib.Path`.

## 5. Local Verification Commands

```powershell
# Lint and formatting checks
ruff check .
ruff format --check .

# Run all unit and API tests
pytest

# Start the local backend server (127.0.0.1:8000)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

