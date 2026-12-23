# System Architecture

## 1. Design Principles

`visual-search-ai` is architected as a strictly local-first, modular monolithic system:
- **Zero External Runtime Dependencies**: All model execution, media storage, metadata persistence, vector search, and experiment tracking occur on the local machine.
- **Progressive Complexity**: Foundation components avoid premature ML abstractions, unused ORM tables, or cloud-oriented infrastructure (no Docker, Redis, Kubernetes, or hosted vector servers).
- **Safe Local Defaults**: Server binds to `127.0.0.1`, CORS allows only the configured local frontend origin, API responses omit host filesystem paths, and error handlers sanitize unexpected failures.

## 2. High-Level Component Map

```text
+-------------------------------------------------------------------+
| Local Browser (http://127.0.0.1:3000) — Next.js 16 + TS (Phase 12)|
|  - 12 App Router routes, Radix + Tailwind, TanStack Query + Zustand |
|  - Bundled @fontsource fonts, SVG bbox overlay, HTML5 <video> seek  |
+---------------------------------+---------------------------------+
                                  | HTTP / JSON (CORS restricted)
                                  v
+-------------------------------------------------------------------+
| FastAPI Application (http://127.0.0.1:8000)                       |
|  - RequestIDMiddleware + CORSMiddleware + TrustedHostMiddleware     |
|  - RequestSizeLimitMiddleware (413 on oversized non-multipart JSON) |
|  - Exception Handlers (structured ErrorResponse JSON)             |
|  - Shared ml_inference_lock + SQLite-backed LocalJobManager         |
|  - 91 OpenAPI Paths / 98 HTTP Operations (docs/openapi.json)        |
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

### `frontend/` & `frontend/tests/` (Phase 12)
- `frontend/src/app/`: 12 Next.js App Router pages covering unified search (`/`), media library & detail inspection (`/library`, `/library/[id]`), datasets (`/datasets`, `/datasets/[id]`), durable SQLite job queue monitoring (`/processing`), domain vector & FTS5 index maintenance (`/indexes`), model/adaptation visibility (`/models`), persisted Recharts evaluation analytics (`/evaluation`), read-only training readiness gates (`/training`), local system telemetry (`/system`), and persistent local preferences (`/settings`).
- `frontend/src/lib/` & `frontend/src/features/`: Loopback-guarded fetch/XHR client (`apiFetch`, `uploadFormDataWithProgress`, `isLocalApiBaseUrl`), OpenAPI-derived TypeScript contracts (`src/types/api.ts`), recovery-hinted error parsing (`formatApiErrorMessage`), `(mode, target, reference)` compatibility rules, and technical formatters (`formatScore`, `formatFrameRate`).
- `frontend/tests/`: Vitest + React Testing Library suite covering client guards, error envelopes, search composer compatibility, canonical SVG bbox clamping, HTML5 video seek readiness, non-probabilistic score labels, adaptive job polling, and rational frame rate parsing.

### `scripts/` (Phases 11 & 13)
- `scripts/benchmark_phase11_backend.py`: Automated Phase 11 startup, latency, concurrency, and RSS profiler generating `datasets/benchmarks/phase11_backend_benchmark.json`.
- `scripts/verify_integrity.py`: Read-only non-destructive SQLite schema, FK, orphaned lexical/vector entry, storage file parity, and model SHA-256 auditor.
- `scripts/prepare_demo_corpus.py`: Offline generator creating copyright-free synthetic image & MP4 fixtures plus ingestion manifest under git-ignored `datasets/processed/demo_corpus/`.
- `scripts/start_backend.ps1`, `scripts/start_frontend.ps1`, `scripts/verify_system.ps1`: Local Windows PowerShell startup and health verification helpers enforcing loopback-only bindings without mutating packages or terminating external processes.
- `config.py`: `Settings` (`pydantic-settings`) managing application metadata, loopback binding, local paths, logging level, device preference, random seed, and offline execution flag. Automatically rebases unset subpaths when `storage_dir` or `media_storage_dir` is overridden.
- `storage.py`: Dynamic repository root discovery (`get_project_root`), cross-platform path resolution (`resolve_path`), traversal protection (`ensure_within_directory`), and idempotent directory initialization (`initialize_storage`).
- `hardware.py`: Lightweight inspection of CPU (model, physical/logical cores), RAM (`psutil`), NVIDIA GPUs (`nvidia-smi`), Apple Silicon MPS availability, and installed PyTorch wheel metadata (`importlib.metadata`) without importing heavy ML frameworks during startup. Includes `resolve_torch_device` for Phase 03+.
- `logging.py`: Single-line JSON formatter with `ContextVar`-backed `request_id` correlation, writing to stdout and rotating `storage/logs/backend.log`, with clean handler shutdown for test isolation.
- `middleware.py`: Pure ASGI `RequestIDMiddleware` validating or generating `X-Request-ID` headers, recording request latency, and ensuring response headers always carry `X-Request-ID`.
- `exceptions.py`: Hierarchical `AppError` classes (`ConfigurationError`, `StorageError`, `DatabaseError`, `ServiceUnavailableError`) and uniform handlers for `AppError`, `StarletteHTTPException`, `RequestValidationError`, and uncaught exceptions.

### `backend/app/database/`
- `base.py`: `DeclarativeBase` with deterministic constraint naming conventions (`ix`, `uq`, `ck`, `fk`, `pk`) backing migrations `0002`–`0008`.
- `session.py`: `DatabaseManager` configuring SQLite connections with `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, `PRAGMA journal_mode = WAL`, transactional `session_scope()`, `verify_connectivity()`, and FastAPI `get_db_session()` dependency.

### `backend/app/modules/` & `backend/app/schemas/`
- `schemas/common.py`: Uniform `SuccessResponse[T]` and `ErrorResponse` envelopes with UTC timestamps and `request_id`.
- `schemas/`: Typed Pydantic v2 contracts across `system`, `media`, `datasets`, `embeddings`, `search`, `detection`, `compositional`, `video`, `hybrid`, and discriminated `unified_search.py` (`image|region|video|video_frame|video_segment`).
- `modules/health.py`, `modules/system.py`, `modules/insights_router.py`: `/health/live`, `/health/ready`, `/v1/system/info` (including worker concurrency), and zero-model-load read-only `/v1/dashboard/summary`, `/v1/training/*`, `/v1/evaluation/*`.
- `modules/jobs/`: Shared `serialize_job`, idempotent `MediaProcessingOrchestrator` (`orchestrator.py`), SQLite-backed `LocalJobManager` with startup recovery & cooperative cancellation (`manager.py`), and `/v1/jobs/*` (`router.py`) (Phase 11).
- `modules/media/`: Validation (`validation.py`), streaming SHA-256 hashing (`hashing.py`), atomic local staging/cleanup (`storage_service.py`), repository with sort/search/status (`repository.py`), image/video ingestion/deduplication/deletion lifecycle (`service.py`), and `/v1/media/*` including `upload/batch`, `status`, `captions`, `process`, & HTTP `Range` `/content` (`router.py`).
- `modules/embeddings/`: Model and embedding repository (`repository.py`), offline encoding/versioning/invalidation/similarity service (`service.py`), and `/v1/models/{status,default,adaptations}` + `/v1/embeddings/*` routers (`router.py`).
- `modules/detection/`: Object detection & region repository (`repository.py`), lazy detection/cropping/CLIP-region encoding service (`service.py`), and `/v1/detectors`, `/v1/media/{id}/detect`, `/v1/media/detect/batch`, `/v1/media/{id}/regions`, `/v1/regions/*` routers (`router.py`) (Phase 05).
- `modules/search/`: Vector index & search repository (`repository.py`), generation lifecycle/sync/verification service (`index_service.py` across `image`, `region`, `video_frame`, `video_segment`), semantic/object/compositional/hybrid search services (`search_service.py`, `compositional_service.py`, `hybrid_service.py`), `UnifiedSearchService` orchestration (`unified_service.py`), SQLite FTS5 & fallback BM25 service (`lexical_service.py`), and `/v1/search*` + `/v1/indexes/*` routers (`unified_router.py`, `router.py`, `compositional_router.py`, `hybrid_router.py`) (Phases 04–11).
- `modules/video/`: Video repository (`repository.py`), FFmpeg sampling/thumbnail/segment/CLIP batch service (`service.py`), multimodal video + temporal localization search service (`search_service.py`), and `/v1/media/video/*`, `/v1/media/{id}/video/*`, `/v1/video/frames/*`, `/v1/search/video/*` routers (`router.py`) (Phase 07).
- `modules/datasets_router.py` & `modules/jobs_router.py`: `/v1/datasets/*` (`PATCH`, `DELETE`, `/media/{id}`, `/process`) and `/v1/processing/jobs/{job_id}` endpoints.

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
- `pipelines/training/` & `configs/training/`: Runtime checks, training manifests, offline smoke runner (`vsa-train`), and reproducible baseline configs (`phase10_baseline.json`).

## 4. End-to-End Architecture & Pipeline Diagrams

### 4.1 Overall System Architecture
```mermaid
flowchart LR
    UI["Next.js 16 UI (127.0.0.1:3000)"] -->|"HTTP JSON / XHR / Range 206"| API["FastAPI Backend (127.0.0.1:8000)"]
    API -->|"RequestID / TrustedHost / SizeLimit"| ORCH["UnifiedSearchService & Routers"]
    ORCH -->|"RLock ml_inference_lock"| AI["Offline CLIP ViT-B/32 & RT-DETR R18vd"]
    ORCH -->|"Exact Inner Product"| VEC["NumpyExactIndex (4 Domains)"]
    ORCH -->|"Parameterized SQL + BM25"| DB["SQLite WAL (0008_phase11) + FTS5"]
    API -->|"Single Worker Queue"| JOBS["LocalJobManager (SQLite Jobs)"]
    JOBS -->|"FFmpeg shell=False"| VID["Video Frame & Segment Extractor"]
    API -->|"Local Paths Checked"| FS["Local Storage (storage/images, videos, embeddings, indexes, models)"]
```

### 4.2 Media Processing Pipeline
```mermaid
flowchart LR
    IN["Raw Image / Video Upload"] --> VAL["Decode Validation (Pillow / FFprobe) + SHA-256 Dedupe"]
    VAL -->|"Safe UUID Path"| STORE["Atomic Storage + WebP Thumbnail"]
    STORE -->|"Image Asset"| CLIP_IMG["CLIP ViT-B/32 Global Vector (512d Float32)"]
    STORE -->|"Optional RT-DETR"| DET["RT-DETR R18vd (80 COCO Boxes XYXY)"]
    DET -->|"EXIF Crop + 5% Pad"| CLIP_REG["CLIP Region Vectors (512d)"]
    STORE -->|"Video Asset"| FF["FFmpeg Uniform Sampler (2s / max 300 frames)"]
    FF --> CLIP_VID["CLIP Frame + Mean-Pooled Segment Vectors"]
    CLIP_IMG & CLIP_REG & CLIP_VID --> SYNC["Sync Domain Vector Indexes + SQLite FTS5 Docs"]
```

### 4.3 Multimodal Embedding & Domain Isolation Pipeline
```mermaid
flowchart TD
    MREG["Local Model Manager (offline local_files_only=True)"] -->|"512d L2-Normalized Float32"| EMB_MATH["ml/embeddings/math.py"]
    EMB_MATH -->|"Atomic .npy + SHA-256"| IMG_E["media_embeddings"]
    EMB_MATH -->|"Atomic .npy + SHA-256"| REG_E["region_embeddings"]
    EMB_MATH -->|"Atomic .npy + SHA-256"| FRM_E["video_frame_embeddings"]
    EMB_MATH -->|"Normalized Mean Pool"| SEG_E["video_segment_embeddings"]
    IMG_E & REG_E & FRM_E & SEG_E -->|"4-Way XOR CheckConstraint"| IDX["vector_index_entries (int64 AUTOINCREMENT)"]
```

### 4.4 Hybrid Retrieval & Re-Ranking Pipeline
```mermaid
flowchart LR
    Q["Query (Text / Ref Media / Concepts / 2D Spatial)"] --> ANA["Rule-Based Query Analyzer"]
    ANA -->|"Pre-Rank Gate"| FILT["SQLite Metadata, Exclude-Label & Stale Filters"]
    FILT --> CH1["Dense Image / Region / Frame (NumpyExactIndex)"]
    FILT --> CH2["Sparse Lexical (SQLite FTS5 BM25 / Python Fallback)"]
    CH1 & CH2 -->|"Per-Channel MinMax / ZScore"| FUSE["Weighted RRF (k=60) / Weighted Score"]
    FUSE --> RERANK["Feature-Based Heuristic Re-Ranker + Optional MMR"]
    RERANK --> OUT["Discriminated Unified Hits + Score Semantics Disclaimer"]
```

### 4.5 Video Semantic Search & Playback
```mermaid
flowchart LR
    VQ["Text / Image / Compositional Video Query"] -->|"CLIP Text or Visual Vector"| VIDX["Video Frame & Segment Numpy Indexes"]
    VIDX --> AGG["Score Aggregation (max_frame / top_k_mean / segment)"]
    AGG --> GRP["Temporal Grouping (max_gap_ms=3000 + Temporal NMS)"]
    GRP --> RESP["Matched Interval + Best Keyframe Thumbnail + playback_url"]
    RESP -->|"HTTP 206 Byte Range"| PLAY["HTML5 Video Player Auto-Seek on loadedmetadata"]
```

### 4.6 Background Job Lifecycle (`0008_phase11_job_orchestration`)
```mermaid
stateDiagram-v2
    [*] --> queued: Submit Job (SHA-256 dedupe check)
    queued --> cancelled: Cancel Requested Before Start
    queued --> interrupted: Backend Unclean Restart
    queued --> running: Single Worker Thread Acquires Job
    running --> cancel_requested: Cooperative Cancel Triggered
    cancel_requested --> cancelled: Safe Stage Boundary Abort
    running --> interrupted: Unclean Process Termination
    running --> completed: All Stages Succeeded (100%)
    running --> completed_with_errors: Partial Dataset Item Failures
    running --> failed: Unhandled Stage Exception
    cancelled --> queued: Linked Retry (parent_job_id)
    interrupted --> queued: Linked Retry (parent_job_id)
    failed --> queued: Linked Retry (parent_job_id)
```

### 4.7 Core Database Relationships (`alembic head`)
```mermaid
erDiagram
    media_assets ||--o{ dataset_assets : member_of
    datasets ||--o{ dataset_assets : contains
    media_assets ||--o{ media_captions : described_by
    media_assets ||--o{ media_embeddings : encodes
    ml_models ||--o{ media_embeddings : produces
    media_assets ||--o{ media_regions : detects
    media_regions ||--o{ region_embeddings : encodes
    media_assets ||--o{ video_frames : samples
    video_frames ||--o{ video_frame_embeddings : encodes
    media_assets ||--o{ video_segments : windows
    video_segments ||--o{ video_segment_embeddings : pools
    vector_indexes ||--o{ vector_index_entries : maps
    ml_models ||--o{ vector_indexes : isolates
    media_assets ||--o{ lexical_documents : indexes_fts5
    ml_models ||--o{ adapted_model_versions : adapts_from
    training_runs ||--o{ adapted_model_versions : produces
```

