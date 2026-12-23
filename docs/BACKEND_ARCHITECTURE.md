# Backend Architecture (Phase 11)

## 1. Local Modular Monolith

`visual-search-ai` binds strictly to `127.0.0.1:8000` (`reload=False`) inside a single local Python process backed by SQLite (WAL mode, `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`), local filesystem directories on `storage/`, offline Hugging Face / Safetensors weights under `storage/models/`, and a bounded in-process `ThreadPoolExecutor` (`job_max_workers=1`) backed by SQLite persistence (`processing_jobs`).

No Docker, Redis, Celery, external message brokers, authentication layers, or remote AI APIs are used.

## 2. ASGI Middleware Stack & Application Lifespan

In `backend/app/main.py`, Starlette wraps `create_app()` from outer to inner execution order:

1. `RequestIDMiddleware` (`backend/app/core/middleware.py`): Validates or assigns `X-Request-ID`, logs single-line JSON HTTP access events via `ContextVar`, and attaches `X-Request-ID` to every response.
2. `CORSMiddleware`: Allows configured `cors_origins` (default local frontend `http://localhost:3000` and `http://127.0.0.1:3000`), `allow_credentials=False`, methods `GET, POST, PUT, PATCH, DELETE, OPTIONS`, exposing `X-Request-ID`.
3. `TrustedHostMiddleware`: Enforces `allowed_hosts` (`("127.0.0.1", "localhost", "::1", "testserver")`), rejecting unknown `Host` headers with HTTP `400`.
4. `RequestSizeLimitMiddleware`: Enforces `max_json_request_bytes` (`2,097,152` bytes) on non-multipart requests (returning HTTP `413` `payload_too_large`), while bypassing `multipart/form-data` routes so streaming image/video upload handlers enforce their own dedicated limits (`26,214,400` bytes for images, `104,857,600` bytes for videos).

Shared singletons initialized once in `lifespan` on `app.state`:

| Attribute | Responsibility | Lifecycle Behavior |
|---|---|---|
| `settings`, `storage_paths`, `hardware` | Config, validated `pathlib` roots, CPU/RAM/GPU telemetry | Lightweight probe; zero heavy ML imports at boot |
| `db` (`DatabaseManager`) | SQLite engine, scoped sessions, startup connectivity check | Disposed on shutdown |
| `encoder_registry` (`EncoderRegistry`) | Lazy offline CLIP encoder cache | Unloaded on shutdown |
| `detector_registry` (`DetectorRegistry`) | Lazy offline RT-DETR detector cache | Unloaded on shutdown |
| `index_registry` (`LoadedIndexRegistry`) | Bounded LRU cache of active vector indexes (`max_loaded_indexes=4`) | Cleared on shutdown |
| `ml_inference_lock` (`threading.RLock`) | Serializes concurrent ML model inference across routes and worker threads | Shared across unified search & background jobs |
| `job_manager` (`LocalJobManager`) | Startup recovery of stale jobs + bounded SQLite job execution | `shutdown()` drains active worker safely |

## 3. Router Registration Order & Static-Before-Dynamic Precedence

FastAPI evaluates routes in registration order. Critical ordering guarantees in `backend/app/main.py` and routers:

- `/v1/media/upload/batch` and `/v1/media/detect/batch` are registered before dynamic `/v1/media/{media_id}*`.
- `/v1/models/status`, `/v1/models/default`, and `/v1/models/adaptations` precede `/v1/models/{model_id:path}` so static endpoints never collide with Hugging Face `owner/repo` model identifiers.
- `unified_search_router` (`POST /v1/search`, `POST /v1/search/upload`, `GET /v1/search/capabilities`, `GET /v1/search/profiles`) is included alongside legacy specialized search routers (`video_search_router`, `compositional_router`, `hybrid_router`, `lexical_router`, `search_router`) with zero overlapping path collisions.

## 4. Database & Domain Isolation (`0008_phase11_job_orchestration`)

- All schemas adhere to Alembic head revision `0008_phase11_job_orchestration` across `media_assets`, `datasets`, `dataset_assets`, `media_captions`, `processing_jobs`, `ml_models`, `media_embeddings`, `detector_models`, `detection_runs`, `media_regions`, `region_embeddings`, `vector_indexes`, `vector_index_entries`, `video_metadata`, `video_processing_runs`, `video_frames`, `video_frame_embeddings`, `video_segments`, `video_segment_embeddings`, `lexical_documents`, `lexical_index_state`, `media_lexical_fts`, `training_runs`, and `adapted_model_versions`.
- Domain isolation is enforced both physically in `storage/` subdirectories and relationally via the 4-way XOR check constraint on `vector_index_entries`.
- Vector search backend defaults to exact normalized Float32 inner product via `NumpyExactIndex`; `faiss_available` remains `false` unless `faiss-cpu` is explicitly installed in a safe runtime.

