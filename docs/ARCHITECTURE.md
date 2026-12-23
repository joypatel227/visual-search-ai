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
|  embeddings/ | indexes/ | checkpoints/ | experiments/ | logs/      |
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
- `base.py`: `DeclarativeBase` with deterministic constraint naming conventions (`ix`, `uq`, `ck`, `fk`, `pk`) backing migrations `0002`–`0007`.
- `session.py`: `DatabaseManager` configuring SQLite connections with `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, `PRAGMA journal_mode = WAL`, transactional `session_scope()`, `verify_connectivity()`, and FastAPI `get_db_session()` dependency.

### `backend/app/modules/` & `backend/app/schemas/`
- `schemas/common.py`: Uniform `SuccessResponse[T]` and `ErrorResponse` envelopes with UTC timestamps and `request_id`.
- `schemas/system.py`, `schemas/media.py`, `schemas/datasets.py`, `schemas/embeddings.py`, `schemas/search.py`, `schemas/detection.py`, `schemas/compositional.py`, `schemas/video.py`: Typed payloads for health/system info, media assets, datasets, statistics, models, embeddings, similarity, vector indexes, semantic/object/compositional/spatial/video search, and processing jobs.
- `modules/health.py` & `modules/system.py`: `/health/live`, `/health/ready`, and `/v1/system/info`.
- `modules/media/`: Validation (`validation.py`), streaming SHA-256 hashing (`hashing.py`), atomic local staging/cleanup (`storage_service.py`), repository & computed statistics (`repository.py`), image/video ingestion/deduplication/deletion lifecycle (`service.py`), and HTTP byte-range aware `/v1/media/*` router (`router.py`).
- `modules/embeddings/`: Model and embedding repository (`repository.py`), offline encoding/versioning/invalidation/similarity service (`service.py`), and `/v1/models*` + `/v1/embeddings/*` routers (`router.py`).
- `modules/detection/`: Object detection & region repository (`repository.py`), lazy detection/cropping/CLIP-region encoding service (`service.py`), and `/v1/detectors`, `/v1/media/{id}/detect`, `/v1/media/detect/batch`, `/v1/media/{id}/regions`, `/v1/regions/*` routers (`router.py`) (Phase 05).
- `modules/search/`: Vector index & search repository (`repository.py`), generation lifecycle/sync/verification service (`index_service.py` across `image`, `region`, `video_frame`, `video_segment`), semantic/object/compositional/hybrid search services (`search_service.py`, `compositional_service.py`, `hybrid_service.py`), SQLite FTS5 & fallback BM25 service (`lexical_service.py`), and `/v1/search/*` + `/v1/indexes/*` routers (`router.py`, `compositional_router.py`, `hybrid_router.py`) (Phases 04–08).
- `modules/video/`: Video repository (`repository.py`), FFmpeg sampling/thumbnail/segment/CLIP batch service (`service.py`), multimodal video + temporal localization search service (`search_service.py`), and `/v1/media/video/*`, `/v1/media/{id}/video/*`, `/v1/video/frames/*`, `/v1/search/video/*` routers (`router.py`) (Phase 07).
- `modules/datasets_router.py` & `modules/jobs_router.py`: `/v1/datasets/*` and `/v1/processing/jobs/{job_id}` endpoints.

### `ml/` & `pipelines/`
- `ml/preprocessing/`: Model-agnostic image verification, EXIF correction, RGB/RGBA handling, resizing, cropping, NumPy conversion, and thumbnail generation (Phase 02).
- `ml/detection/`: Abstract `ObjectDetector` & canonical `BoundingBox`/`DetectedObject` contracts (`base.py`), XYXY/XYWH/EXIF/IoU/NMS geometry (`boxes.py`), on-demand EXIF-RGB cropping & region fingerprinting (`regions.py`), local Safetensors registry (`model_manager.py`), pure-PIL `HFObjectDetector` for RT-DETR & YOLOS (`hf_detector.py`), and lazy `DetectorRegistry` (`registry.py`) (Phase 05).
- `ml/embeddings/`: Validated Float32 embedding math (`math.py`) and atomic `.npy` checksum storage (`storage.py`, including isolated `storage/embeddings/regions/`) (Phases 03, 05).
- `ml/encoders/`: Local model management (`model_manager.py`), abstract `MultimodalEncoder` contract (`base.py`), `CLIPMultimodalEncoder` (`clip_encoder.py`), and lazy `EncoderRegistry` (`registry.py`) (Phase 03).
- `ml/retrieval/`: Shared `VectorIndexBackend` contract (`base.py`), unit-norm/ID validation (`validation.py`), `NumpyExactIndex` (`numpy_backend.py`), `FaissFlatIPIndex` (`faiss_backend.py`), LRU-bounded domain-isolated `LoadedIndexRegistry` (`factory.py`), weighted/delta fusion & concept scoring (`composition.py`), 2D bounding-box spatial reasoning & NL pattern parser (`spatial.py`), deterministic rule-based query analysis (`query_analysis/`), RRF/WeightedRRF/score normalization & 8 profiles (`hybrid/`), and heuristic feature-based re-ranking, SHA-256/cosine dedup, MMR & confidence checks (`reranking/`) (Phases 04–08). `ml/reranking/` re-exports `ml/retrieval/reranking/` symbols for layout compatibility.
- `ml/video/`: Safe local-only FFmpeg/FFprobe discovery & extraction (`ffmpeg.py`), deterministic uniform/scene-change/segment planning (`sampling.py`), frame fingerprinting & thumbnail saving (`frames.py`), and segment mean-pooling, smoothing, tIoU, and interval grouping (`temporal.py`) (Phase 07).
- `pipelines/ingestion/`: Caption manifest validation, shared folder/manifest/integrity ingestion service, and `vsa-ingest` CLI (Phase 02).
- `pipelines/indexing/`: Bounded `BatchEmbeddingPipeline` (`embedding_pipeline.py`), `VectorIndexPipeline` (`index_pipeline.py`), semantic/object/compositional checks, evaluation & benchmarks (`evaluation_tools.py`, `retrieval_eval.py`, `retrieval_benchmark.py`, `object_eval.py`, `object_benchmark.py`, `compositional_eval.py`, `compositional_benchmark.py`), `vsa-embed` (`cli.py`), `vsa-search` (`search_cli.py`), `vsa-objects` (`object_cli.py`), and `vsa-compose` (`compositional_cli.py`) (Phases 03–06).
- `pipelines/video/`: Video retrieval + localization evaluation (`video_eval.py`), offline FFmpeg + CLIP benchmark (`video_benchmark.py`), and `vsa-video` CLI (`cli.py`) (Phase 07).
- `pipelines/hybrid/`: Phase 08 7-strategy evaluation + 9-configuration ablation (`hybrid_eval.py`), stage-latency/FTS5/RSS benchmark (`hybrid_benchmark.py`), and `vsa-hybrid` CLI (`cli.py`) (Phase 08).
- `ml/evaluation/`: Reproducible ML evaluation package across `metrics/` (multi-cutoff retrieval, extended `AP@0.75`/ignore detection, start/end MAE temporal spans), `datasets/` (versioned JSON/JSONL manifests, leakage-audited Union-Find `dev/val/test` splits), `statistics/` (quantiles & `paired_cluster_bootstrap`), `calibration/` (threshold sweep & sample-gated Platt/Isotonic calibration), `error_analysis/` (per-stage forensic traces, alignment diagnostics & 2D PCA, query/image robustness), and `experiments/` (local JSON/CSV/Matplotlib tracking & resource-gated model matrix) (Phase 09).
- `pipelines/evaluation/` & `configs/evaluation/`: Workspace media inventory, regression forensics, validation parameter sweeps, real/synthetic benchmarks (`phase09_baseline.json`), and `vsa-eval` CLI (`cli.py`) (Phase 09).
- `ml/training/` & `pipelines/training/` & `configs/training/`: Resource safety & 13-point Training Readiness Gate (`readiness.py`), versioned training manifests & Union-Find unseen-media leakage splits (`datasets/`), train-only offline hard-negative candidate mining (`mining/`), stabilized symmetric/multi-positive InfoNCE & margin objectives (`losses/`), frozen-encoder projection heads (`AdaptedMultimodalEncoder`) & native PyTorch `LoRALinear` (`adapters/`), atomic dual-checksum Safetensors checkpoints (`checkpoints/`), deterministic micro-batch training engine with interrupt & resume (`optimization/`), isolated `MLModel`/`AdaptedModelVersion` registry lifecycle, promotion gate & rollback (`validation/`), offline CLIP smoke verification (`runner.py`), and `vsa-train` CLI (`cli.py`) (Phase 10).

