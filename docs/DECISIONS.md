# Architectural Decisions Log

## ADR-001: Global Python Execution Without Virtual Environment
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: While the project template suggested a dedicated virtual environment on Python 3.11, the user explicitly requested using the normal global Python installation (`C:\Python313\python.exe`, Python 3.13.7) without creating a virtual environment.
- **Decision**: Configure `pyproject.toml` with `requires-python = ">=3.11"` and install/verify dependencies globally using `--no-cache-dir` where appropriate. Keep Phase 01 runtime dependencies minimal and modularized via `[project.optional-dependencies]`.
- **Consequences**: Zero duplicate package storage on the space-constrained drives; requires disciplined version compatibility checks before adding Phase 03+ ML packages (`faiss-cpu`, CUDA `torch`).

## ADR-002: Lightweight Foundation Hardware Inspection Without Importing PyTorch
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Phase 01 requires CPU, RAM, and GPU inspection without requiring PyTorch to be installed, and host RAM headroom was observed around `~1.04 GB` free. Importing `torch` at API startup consumes significant startup latency and memory.
- **Decision**: Detect CPU via `psutil`/`winreg`, RAM via `psutil`, NVIDIA GPUs via `nvidia-smi`, and PyTorch package status via `importlib.util.find_spec` + `importlib.metadata.version`. Provide `resolve_torch_device()` as a lazy-imported helper exclusively for Phase 03+.
- **Consequences**: FastAPI startup remains lightweight and functional even when PyTorch or GPUs are absent, while accurately detecting CPU-only PyTorch wheels (`+cpu`).

## ADR-003: SQLite Pragmas (`foreign_keys=ON`, `WAL`, `busy_timeout=5000`)
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: SQLite disables foreign key enforcement by default on every new connection, and future ingestion/indexing pipelines may perform concurrent reads while FastAPI serves queries.
- **Decision**: Attach a SQLAlchemy `connect` event listener in `backend/app/database/session.py` enforcing `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, and (for file-backed databases) `PRAGMA journal_mode = WAL` + `PRAGMA synchronous = NORMAL`. Validate `PRAGMA foreign_keys` inside `verify_connectivity()` and `/health/ready`.
- **Consequences**: Referential integrity is guaranteed from Phase 01 onward, and `/health/ready` catches misconfigured connections immediately.

## ADR-004: Pure ASGI Request ID Middleware & Path-Safe Responses
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Every API request and error response needs traceable correlation IDs in logs and response headers without leaking internal host filesystem paths or stack traces.
- **Decision**: Implement `RequestIDMiddleware` as pure ASGI middleware backed by `contextvars.ContextVar`, coupled with uniform `SuccessResponse` / `ErrorResponse` envelopes and sanitized `/v1/system/info` schemas returning only boolean storage/DB flags.
- **Consequences**: Consistent observability across normal responses, validation errors (`422`), service unavailability (`503`), and unexpected `500` errors without host path leakage.

