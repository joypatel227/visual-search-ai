# System Architecture

## 1. Design Principles

`visual-search-ai` is architected as a strictly local-first, modular monolithic system:
- **Zero External Runtime Dependencies**: All model execution, media storage, metadata persistence, vector search, and experiment tracking occur on the local machine.
- **Progressive Complexity**: Foundation components avoid premature ML abstractions, unused ORM tables, or cloud-oriented infrastructure (no Docker, Redis, Kubernetes, or hosted vector servers).
- **Safe Local Defaults**: Server binds to `127.0.0.1`, CORS allows only the configured local frontend origin, API responses omit host filesystem paths, and error handlers sanitize unexpected failures.

## 2. High-Level Component Map

```text
+-------------------------------------------------------------------+
| Local Browser (http://localhost:3000) — Next.js + TS (Phase 12)   |
+---------------------------------+---------------------------------+
                                  | HTTP / JSON (CORS restricted)
                                  v
+-------------------------------------------------------------------+
| FastAPI Application (http://127.0.0.1:8000)                       |
|  - RequestIDMiddleware (correlation header + ContextVar logging)  |
|  - Exception Handlers (structured ErrorResponse JSON)             |
|  - Routers: /health/live, /health/ready, /v1/system/info          |
+----------------+--------------------------------+-----------------+
                 |                                |
                 v                                v
+--------------------------------+   +------------------------------+
| Core Infrastructure            |   | SQLite via SQLAlchemy 2.0    |
|  - Pydantic Settings (.env)    |   |  - PRAGMA foreign_keys = ON  |
|  - pathlib StoragePaths        |   |  - WAL mode & busy timeout   |
|  - Lightweight Hardware Probe  |   |  - Scoped sessions & health  |
|  - JSON Console + File Logging |   +------------------------------+
+----------------+---------------+
                 |
                 v
+-------------------------------------------------------------------+
| Local Filesystem Storage (storage/ & datasets/)                   |
|  database/ | images/ | videos/ | thumbnails/ | models/            |
|  embeddings/ | indexes/ | experiments/ | logs/                    |
+-------------------------------------------------------------------+
```

## 3. Phase 01 Module Boundaries

### `backend/app/core/`
- `config.py`: `Settings` (`pydantic-settings`) managing application metadata, loopback binding, local paths, logging level, device preference, random seed, and offline execution flag. Automatically rebases unset subpaths when `storage_dir` or `media_storage_dir` is overridden.
- `storage.py`: Dynamic repository root discovery (`get_project_root`), cross-platform path resolution (`resolve_path`), traversal protection (`ensure_within_directory`), and idempotent directory initialization (`initialize_storage`).
- `hardware.py`: Lightweight inspection of CPU (model, physical/logical cores), RAM (`psutil`), NVIDIA GPUs (`nvidia-smi`), Apple Silicon MPS availability, and installed PyTorch wheel metadata (`importlib.metadata`) without importing heavy ML frameworks during startup. Includes `resolve_torch_device` for Phase 03+.
- `logging.py`: Single-line JSON formatter with `ContextVar`-backed `request_id` correlation, writing to stdout and rotating `storage/logs/backend.log`, with clean handler shutdown for test isolation.
- `middleware.py`: Pure ASGI `RequestIDMiddleware` validating or generating `X-Request-ID` headers, recording request latency, and ensuring response headers always carry `X-Request-ID`.
- `exceptions.py`: Hierarchical `AppError` classes (`ConfigurationError`, `StorageError`, `DatabaseError`, `ServiceUnavailableError`) and uniform handlers for `AppError`, `StarletteHTTPException`, `RequestValidationError`, and uncaught exceptions.

### `backend/app/database/`
- `base.py`: `DeclarativeBase` with deterministic constraint naming conventions (`ix`, `uq`, `ck`, `fk`, `pk`) ready for Phase 02+ schema migrations.
- `session.py`: `DatabaseManager` configuring SQLite connections with `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, `PRAGMA journal_mode = WAL`, transactional `session_scope()`, `verify_connectivity()`, and FastAPI `get_db_session()` dependency.

### `backend/app/modules/` & `backend/app/schemas/`
- `schemas/common.py`: Uniform `SuccessResponse[T]` and `ErrorResponse` envelopes with UTC timestamps and `request_id`.
- `schemas/system.py`, `schemas/media.py`, `schemas/datasets.py`: Typed payloads for health/system info, media assets, datasets, statistics, and processing jobs.
- `modules/health.py`: `/health/live` and `/health/ready` probes.
- `modules/system.py`: `/v1/system/info` returning safe application, hardware, and storage status.
- `modules/media/`: Validation (`validation.py`), streaming SHA-256 hashing (`hashing.py`), atomic local staging/cleanup (`storage_service.py`), repository & computed statistics (`repository.py`), ingestion/deduplication/deletion lifecycle (`service.py`), and `/v1/media/*` router (`router.py`).
- `modules/datasets_router.py` & `modules/jobs_router.py`: `/v1/datasets/*` and `/v1/processing/jobs/{job_id}` endpoints.

### `ml/` & `pipelines/`
- `ml/preprocessing/`: Model-agnostic image verification, EXIF correction, RGB/RGBA handling, resizing, cropping, NumPy conversion, and thumbnail generation (Phase 02).
- `pipelines/ingestion/`: Caption manifest validation (`manifests.py`), shared folder/manifest/integrity ingestion service (`dataset_service.py`), and local CLI (`cli.py`).
- Remaining `ml/` and `pipelines/` subpackages remain architectural boundaries for Phases 03–10.

