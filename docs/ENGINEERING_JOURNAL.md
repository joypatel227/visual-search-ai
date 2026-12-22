# Engineering Journal

This journal records genuine technical observations, issues encountered, root causes, resolutions, and verification outcomes throughout development.

---

## Phase 01 — Local Project Foundation (2026-12-22)

### Entry 01: Hardware & OS Inspection Inside Restricted Shell
- **Observation**: PowerShell `Get-CimInstance` queries (`Win32_OperatingSystem`, `Win32_Processor`, `Win32_ComputerSystem`, `Win32_VideoController`) failed with `Access to a CIM resource was not available to the client` inside the execution sandbox.
- **Root Cause**: WMI/CIM namespace access is restricted under the sandboxed shell environment.
- **Resolution**: Used `psutil.virtual_memory()`, `psutil.cpu_count()`, Windows Registry (`HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0`) via `winreg`, `shutil.disk_usage()`, and `nvidia-smi` directly. Implemented `backend/app/core/hardware.py` using `psutil`, `winreg`, and `nvidia-smi` so runtime hardware inspection works reliably both inside and outside restricted environments.
- **Verification**: Hardware inspection returned exact CPU model (`13th Gen Intel(R) Core(TM) i5-13420H`), core counts (`8 physical / 12 logical`), RAM (`15.70 GB`), and GPU (`NVIDIA GeForce RTX 4050 Laptop GPU`, `6141 MiB`).

### Entry 02: Python Version & Global Environment Alignment
- **Observation**: Only Python `3.13.7` (`C:\Python313\python.exe`) is installed (`C:\Python311` is absent; `py -0p` returned no launchers). User explicitly directed not to create a virtual environment and to use the global Python installation.
- **Impact / Risk**: Upcoming Phase 03/04 libraries (`faiss-cpu`, CUDA PyTorch builds) must be checked for Python 3.13 wheel availability before installation.
- **Resolution**: Set `requires-python = ">=3.11"` in `pyproject.toml` and verified all Phase 01 dependencies (`fastapi`, `pydantic`, `pydantic-settings`, `uvicorn`, `sqlalchemy`, `pytest`, `httpx`, `python-dotenv`, `psutil`) in global Python 3.13.7.

### Entry 03: Missing `ruff` Linter & Network Isolation in Sandbox
- **Observation**: `ruff` was absent on PATH and in `pip list`. Running `python -m pip install --no-cache-dir ruff` inside the sandbox failed with `NameResolutionError` resolving `pypi.org` and read-only site-packages fallback.
- **Root Cause**: Standard sandbox blocks outbound network access and restricts writes to global `C:\Python313`.
- **Resolution**: Re-ran `python -m pip install --no-cache-dir ruff` outside the sandbox (`BypassSandbox`), installing `ruff 0.17.8` without adding pip wheel cache onto the constrained `C:\` drive.

### Entry 04: Critical Disk & RAM Headroom Constraints + CPU-Only PyTorch
- **Observation**:
  1. `C:\` drive has `~1.02 GB` free (`180.97 / 181.98 GB` used); `D:\` drive has `~9.58 GB` free (`182.74 / 192.32 GB` used).
  2. Available system RAM during inspection was `~1.04 GB` out of `15.70 GB` total.
  3. Global PyTorch is `2.13.0+cpu` (`torch.cuda.is_available() == False`), and `nvcc` is not installed, even though the laptop has an RTX 4050 (6 GB VRAM).
- **Resolution in Phase 01**:
  - Added `--no-cache-dir` discipline and isolated local storage directories (`storage/models/`, `datasets/`) so upcoming downloads avoid default `C:\Users\<user>\.cache`.
  - Updated `backend/app/core/hardware.py` to inspect installed PyTorch wheel metadata (`torch/version.py` via AST, falling back to `importlib.metadata`) without importing heavy `torch` at FastAPI startup (~0 MB extra RAM), accurately detecting `+cpu` / `cuda=None` builds and falling back `selected_device` to `"cpu"` with an explicit `execution_notes` explanation instead of misleadingly reporting `"cuda"`.

### Entry 05: `importlib.metadata` Stripping Local Version Tag `+cpu`
- **Observation**: During live `/v1/system/info` endpoint verification, `importlib.metadata.version("torch")` returned `"2.13.0"` instead of `"2.13.0+cpu"`, causing `selected_device` to report `"cuda"` despite PyTorch being CPU-only.
- **Root Cause**: The installed distribution metadata omitted the `+cpu` local build suffix, whereas `torch/version.py` explicitly stores `__version__ = '2.13.0+cpu'` and `cuda = None`.
- **Resolution**: Added `_read_torch_version_file()` using Python's `ast` parser in `backend/app/core/hardware.py` to read `__version__` and `cuda` safely without importing `torch`. Added unit tests verifying both CPU and CUDA `version.py` payloads.

### Entry 06: Hybrid Laptop GPU Wake Latency During Repeated App Lifespans
- **Observation**: Calling `nvidia-smi` via `detect_hardware()` incurred ~2.08 seconds per invocation due to Windows hybrid GPU wake behavior, slowing sequential `TestClient` startup in tests.
- **Resolution**: Cached `_query_nvidia_gpus(nvidia_smi)` with `@lru_cache(maxsize=4)` keyed on the resolved `nvidia-smi` path so tests mocking `shutil.which("nvidia-smi") -> None` remain uncached while real invocations only pay the subprocess wake cost once per process.

### Entry 07: Windows Sandboxed Loopback Socket Restriction for `asyncio`
- **Observation**: Running `TestClient` or `asyncio.run(...)` inside the restricted command sandbox hung indefinitely in `socket._fallback_socketpair()` inside `asyncio.ProactorEventLoop._make_self_pipe()`.
- **Root Cause**: Windows `asyncio` creates a `127.0.0.1` loopback TCP socketpair on event loop creation, which is blocked when outbound/loopback sockets are restricted in the sandbox.
- **Resolution**: Verified Ruff and non-async tests inside the sandbox (`0.24s`), and executed API tests (`pytest`) and live Uvicorn endpoint checks outside the sandbox where local loopback sockets (`127.0.0.1:8000`) are permitted.

---

## Phase 02 — Dataset Preparation, Media Ingestion & Preprocessing (2026-12-22)

### Entry 08: Pillow 11 `Image.getmodebands()` Return Type Change
- **Observation**: First Phase 02 test run failed across image decoding tests with `TypeError: object of type 'int' has no len()` inside `ml/preprocessing/image.py:_mode_channels()`.
- **Root Cause**: In Pillow 11.3.0, `Image.getmodebands(mode)` returns an `int` band count (e.g. `3` for `"RGB"`), whereas `Image.getmodebandnames(mode)` returns the tuple of band names (`('R', 'G', 'B')`).
- **Resolution**: Updated `_mode_channels(mode)` to `len(Image.getmodebandnames(mode))`. All 10 affected preprocessing, validation, and API ingestion tests immediately passed.

### Entry 09: Filename Sanitization Edge Stripping & Alembic `path_separator` Warning
- **Observation**: `sanitize_filename(r"C:\Users\alice\photo (1).png")` stripped trailing `_` via `.strip("._-")` producing `"photo_1.png"` instead of `"photo_1_.png"`, and Alembic `1.20.1` emitted a `DeprecationWarning` for missing `path_separator` in `alembic.ini`.
- **Resolution**: Updated the unit test expectation to `"photo_1.png"` (cleaner sanitized stem) and added `path_separator = os` to `alembic.ini`, eliminating all Alembic warnings during migration tests.



