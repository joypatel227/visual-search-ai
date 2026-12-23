# Persistent Local Background Job Management

## 1. Architecture Overview

`LocalJobManager` (`backend/app/modules/jobs/manager.py`) replaces transient in-memory background tasks with SQLite-backed durable orchestration (`processing_jobs` table introduced in Phase 02 and extended in Alembic `0008_phase11_job_orchestration`).

- **Worker Concurrency**: Bounded `ThreadPoolExecutor(max_workers=settings.job_max_workers)` with default `job_max_workers=1` and `job_max_queue_size=32`.
- **ML Serialization**: Every ML worker opens an isolated SQLAlchemy session (`db.session_scope()`) and acquires shared `ml_inference_lock` (`threading.RLock`) so inference never races with synchronous API search requests or triggers simultaneous multi-model memory bloat.
- **No External Brokers**: No Redis, Celery, RabbitMQ, or background daemon subprocesses.

## 2. Database Schema Extensions (`0008_phase11_job_orchestration`)

Added columns on `processing_jobs`:
- Linkage: `media_asset_id` (`FK media_assets.id ON DELETE SET NULL`), `dataset_id` (`FK datasets.id ON DELETE SET NULL`), `parent_job_id` (self-referencing retry link)
- Progress & Stage: `current_stage`, `progress_percent` (`CHECK progress_percent >= 0.0 AND progress_percent <= 100.0`)
- Deduplication & Replay: `request_fingerprint` (`SHA-256` over `(job_type, media_asset_id, dataset_id, options)`), `payload_json`, `result_summary_json`
- Lifecycle Timestamps: `cancel_requested_at`, `interrupted_at`, `updated_at`

Allowed `status` values enforced by SQLite `CHECK` constraint `ck_processing_jobs_valid_job_status`:
`pending`, `queued`, `running`, `cancel_requested`, `cancelled`, `completed`, `completed_with_errors`, `failed`, `interrupted`.

## 3. Lifecycle & State Transitions

1. **Submission (`submit_job`)**:
   - Acquires `_submit_lock`.
   - Rejects duplicate active job with same `request_fingerprint` in `{queued, running, cancel_requested}` with HTTP `409 Conflict` (`duplicate_job_conflict`, including `existing_job_id`).
   - Rejects queue overflow (`>= job_max_queue_size`) with HTTP `503 Service Unavailable` (`resource_exhausted`).
   - Persists `queued` row to SQLite and submits `_run_worker_job(job_id)` to the thread pool.
2. **Execution**: Transitions cleanly `queued -> running`, updating `current_stage` and `progress_percent` across safe DB commits, finishing as `completed` (`100%`) or `completed_with_errors` (partial dataset item failures).
3. **Cooperative Cancellation (`POST /v1/jobs/{job_id}/cancel`)**:
   - If `queued`: transitions immediately to `cancelled` (`cancelled_before_start`).
   - If `running`: sets `cancel_requested` and `cancel_requested_at`; worker halts at next safe stage boundary (`JobCancelledError`) -> `cancelled`.
   - If already terminal: returns HTTP `409` (`job_already_terminal`).
4. **Startup Interrupted-Job Recovery (`recover_interrupted_jobs`)**:
   - On FastAPI startup lifespan, any row left in `{queued, running, cancel_requested}` from an unclean shutdown/restart is automatically transitioned to `interrupted` with `interrupted_at` and an actionable audit note appended to `error_summary`.
5. **Retry (`POST /v1/jobs/{job_id}/retry`)**:
   - Valid for `{failed, cancelled, interrupted, completed_with_errors}` jobs (others return `409 job_not_retryable`).
   - Reads stored `payload_json` and queues a new child job linked via `parent_job_id`.

