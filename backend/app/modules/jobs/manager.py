"""SQLite-backed bounded local background job worker with restart recovery & cancellation."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ResourceExhaustedError,
    ValidationAppError,
)
from backend.app.core.storage import StoragePaths
from backend.app.database.models import ProcessingJob
from backend.app.database.session import DatabaseManager
from backend.app.modules.jobs.orchestrator import JobCancelledError, MediaProcessingOrchestrator
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

logger = logging.getLogger(__name__)

TERMINAL_JOB_STATUSES: frozenset[str] = frozenset(
    {"completed", "completed_with_errors", "failed", "cancelled", "interrupted"}
)
ACTIVE_JOB_STATUSES: frozenset[str] = frozenset({"queued", "running", "cancel_requested"})
RETRYABLE_JOB_STATUSES: frozenset[str] = frozenset(
    {"failed", "cancelled", "interrupted", "completed_with_errors"}
)


class LocalJobManager:
    """Durable SQLite job coordinator executing bounded local ML pipelines safely."""

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
        index_registry: LoadedIndexRegistry,
        detector_registry: DetectorRegistry,
        ml_inference_lock: threading.RLock,
    ) -> None:
        self.db = db
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.index_registry = index_registry
        self.detector_registry = detector_registry
        self.ml_inference_lock = ml_inference_lock
        self._executor = ThreadPoolExecutor(
            max_workers=settings.job_max_workers,
            thread_name_prefix="vsa-job",
        )
        self._submit_lock = threading.Lock()
        self._shutting_down = False

    def recover_interrupted_jobs(self) -> int:
        """Mark leftover active jobs from prior runs cleanly as 'interrupted' on startup."""
        now = datetime.now(UTC)
        with self.db.session_scope() as session:
            stale = list(
                session.execute(
                    select(ProcessingJob).where(ProcessingJob.status.in_(list(ACTIVE_JOB_STATUSES)))
                )
                .scalars()
                .all()
            )
            for job in stale:
                job.status = "interrupted"
                job.current_stage = "interrupted_on_restart"
                job.interrupted_at = now
                job.completed_at = now
                note = (
                    "Server restarted before job completed; use retry endpoint to resume cleanly."
                )
                existing_errs: list[str] = []
                if job.error_summary:
                    try:
                        parsed = json.loads(job.error_summary)
                        if isinstance(parsed, list):
                            existing_errs = [str(x) for x in parsed]
                    except json.JSONDecodeError:
                        existing_errs = [job.error_summary]
                existing_errs.append(note)
                job.error_summary = json.dumps(existing_errs[:50], ensure_ascii=True)
            if stale:
                logger.warning("Recovered %d interrupted processing jobs on startup.", len(stale))
            return len(stale)

    def shutdown(self) -> None:
        """Stop queuing new jobs cleanly on FastAPI shutdown."""
        self._shutting_down = True
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _compute_fingerprint(
        self,
        *,
        job_type: str,
        media_asset_id: str | None,
        dataset_id: str | None,
        options: dict[str, Any],
    ) -> str:
        payload = json.dumps(
            {
                "job_type": job_type,
                "media_asset_id": media_asset_id,
                "dataset_id": dataset_id,
                "options": options,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def submit_job(
        self,
        *,
        job_type: str,
        options: dict[str, Any],
        media_asset_id: str | None = None,
        dataset_id: str | None = None,
        total_items: int = 1,
        parent_job_id: str | None = None,
    ) -> ProcessingJob:
        """Create a persisted SQLite queued job and dispatch onto the bounded worker pool."""
        if self._shutting_down:
            raise ResourceExhaustedError("Local job worker is shutting down.")

        fp = self._compute_fingerprint(
            job_type=job_type,
            media_asset_id=media_asset_id,
            dataset_id=dataset_id,
            options=options,
        )
        with self._submit_lock:
            with self.db.session_scope() as session:
                active_dup = session.execute(
                    select(ProcessingJob).where(
                        ProcessingJob.request_fingerprint == fp,
                        ProcessingJob.status.in_(list(ACTIVE_JOB_STATUSES)),
                    )
                ).scalar_one_or_none()
                if active_dup is not None:
                    raise ConflictError(
                        f"An equivalent '{job_type}' job ({active_dup.id}) is already active.",
                        error_code="duplicate_job_conflict",
                        details={"existing_job_id": active_dup.id, "status": active_dup.status},
                    )

                active_total = int(
                    session.execute(
                        select(func.count(ProcessingJob.id)).where(
                            ProcessingJob.status.in_(list(ACTIVE_JOB_STATUSES))
                        )
                    ).scalar_one()
                )
                if active_total >= self.settings.job_max_queue_size:
                    raise ResourceExhaustedError(
                        "Background job queue reached maximum limit "
                        f"({self.settings.job_max_queue_size})."
                    )

                job = ProcessingJob(
                    id=str(uuid.uuid4()),
                    job_type=job_type,
                    status="queued",
                    media_asset_id=media_asset_id,
                    dataset_id=dataset_id,
                    parent_job_id=parent_job_id,
                    current_stage="queued",
                    progress_percent=0.0,
                    request_fingerprint=fp,
                    payload_json=json.dumps(options, ensure_ascii=True),
                    result_summary_json="{}",
                    total_items=total_items,
                )
                session.add(job)
                session.flush()
                job_id = job.id
                session.expunge(job)

            self._executor.submit(self._run_worker_job, job_id)
            return self.get_job(job_id)

    def get_job(self, job_id: str) -> ProcessingJob:
        with self.db.session_scope() as session:
            job = session.get(ProcessingJob, job_id)
            if job is None:
                raise NotFoundError("Processing job not found.")
            session.expunge(job)
            return job

    def cancel_job(self, job_id: str) -> ProcessingJob:
        """Cancel a queued job immediately or flag a running job for cooperative stop."""
        now = datetime.now(UTC)
        with self.db.session_scope() as session:
            job = session.get(ProcessingJob, job_id)
            if job is None:
                raise NotFoundError("Processing job not found.")
            if job.status in TERMINAL_JOB_STATUSES:
                raise ConflictError(
                    f"Job '{job_id}' is already in terminal state '{job.status}'.",
                    error_code="job_already_terminal",
                )
            if job.status == "queued" or job.status == "pending":
                job.status = "cancelled"
                job.current_stage = "cancelled_before_start"
                job.cancel_requested_at = now
                job.completed_at = now
            elif job.status == "running":
                job.status = "cancel_requested"
                job.cancel_requested_at = now
            session.flush()
            session.expunge(job)
            return job

    def retry_job(self, job_id: str) -> ProcessingJob:
        """Queue a fresh linked retry for a failed, cancelled, interrupted, or partial job."""
        prev = self.get_job(job_id)
        if prev.status not in RETRYABLE_JOB_STATUSES:
            raise ConflictError(
                f"Job '{job_id}' in state '{prev.status}' cannot be retried.",
                error_code="job_not_retryable",
            )
        try:
            options = json.loads(prev.payload_json or "{}")
        except json.JSONDecodeError as exc:
            raise ValidationAppError(
                "Stored job payload is corrupted and cannot be retried."
            ) from exc

        return self.submit_job(
            job_type=prev.job_type,
            options=options,
            media_asset_id=prev.media_asset_id,
            dataset_id=prev.dataset_id,
            total_items=prev.total_items,
            parent_job_id=prev.id,
        )

    def _is_cancel_requested(self, job_id: str) -> bool:
        with self.db.session_scope() as session:
            st = session.execute(
                select(ProcessingJob.status).where(ProcessingJob.id == job_id)
            ).scalar_one_or_none()
            return st in {"cancel_requested", "cancelled"}

    def _update_stage(self, job_id: str, stage: str, progress_percent: float) -> None:
        with self.db.session_scope() as session:
            job = session.get(ProcessingJob, job_id)
            if job is not None and job.status not in TERMINAL_JOB_STATUSES:
                job.current_stage = stage
                job.progress_percent = max(0.0, min(100.0, float(progress_percent)))

    def _run_worker_job(self, job_id: str) -> None:
        """Worker thread entry opening isolated SQLite session and acquiring ML inference lock."""
        try:
            with self.db.session_scope() as session:
                job = session.get(ProcessingJob, job_id)
                if job is None or job.status in {"cancelled", "interrupted"}:
                    return
                if job.status == "cancel_requested":
                    job.status = "cancelled"
                    job.current_stage = "cancelled_before_start"
                    job.completed_at = datetime.now(UTC)
                    return
                job.status = "running"
                job.started_at = datetime.now(UTC)
                job.current_stage = "initializing"
                job_type = job.job_type
                media_asset_id = job.media_asset_id
                dataset_id = job.dataset_id
                payload = json.loads(job.payload_json or "{}")

            with self.ml_inference_lock, self.db.session_scope() as exec_session:
                orch = MediaProcessingOrchestrator(
                    exec_session,
                    self.settings,
                    self.storage_paths,
                    self.encoder_registry,
                    self.index_registry,
                    detector_registry=self.detector_registry,
                )
                if job_type == "media_processing":
                    assert media_asset_id is not None
                    res = orch.process_media_asset(
                        media_asset_id,
                        generate_embedding=bool(payload.get("generate_embedding", True)),
                        detect_objects=bool(payload.get("detect_objects", False)),
                        generate_region_embeddings=bool(
                            payload.get("generate_region_embeddings", False)
                        ),
                        sample_video_frames=bool(payload.get("sample_video_frames", True)),
                        generate_video_embeddings=bool(
                            payload.get("generate_video_embeddings", True)
                        ),
                        sync_indexes=bool(payload.get("sync_indexes", True)),
                        create_missing_indexes=bool(payload.get("create_missing_indexes", False)),
                        force=bool(payload.get("force", False)),
                        model_id=payload.get("model_id"),
                        on_stage=lambda st, pct: self._update_stage(job_id, st, pct),
                        should_cancel=lambda: self._is_cancel_requested(job_id),
                    )
                    outcome_stats = (1, 1, 0, 0, [], res)
                elif job_type == "dataset_processing":
                    assert dataset_id is not None

                    def _on_ds_prog(
                        st: str, pct: float, proc: int, succ: int, fail: int, skip: int
                    ) -> None:
                        with self.db.session_scope() as p_sess:
                            j_row = p_sess.get(ProcessingJob, job_id)
                            if j_row is not None and j_row.status not in TERMINAL_JOB_STATUSES:
                                j_row.current_stage = st
                                j_row.progress_percent = pct
                                j_row.processed_items = proc
                                j_row.successful_items = succ
                                j_row.failed_items = fail
                                j_row.skipped_items = skip

                    res = orch.process_dataset(
                        dataset_id,
                        generate_embeddings=bool(payload.get("generate_embeddings", True)),
                        detect_objects=bool(payload.get("detect_objects", False)),
                        generate_region_embeddings=bool(
                            payload.get("generate_region_embeddings", False)
                        ),
                        process_videos=bool(payload.get("process_videos", True)),
                        sync_indexes=bool(payload.get("sync_indexes", True)),
                        force=bool(payload.get("force", False)),
                        max_assets=payload.get("max_assets"),
                        on_progress=_on_ds_prog,
                        should_cancel=lambda: self._is_cancel_requested(job_id),
                    )
                    outcome_stats = (
                        int(res["processed"]),
                        int(res["successful"]),
                        int(res["failed"]),
                        int(res["skipped"]),
                        list(res["errors"]),
                        res,
                    )
                else:
                    raise ValidationAppError(f"Unsupported background job_type '{job_type}'.")

            # Mark completed / completed_with_errors
            now = datetime.now(UTC)
            proc, succ, fail, skip, errs, summary = outcome_stats
            with self.db.session_scope() as fin_sess:
                fin_job = fin_sess.get(ProcessingJob, job_id)
                if fin_job is not None:
                    fin_job.processed_items = proc
                    fin_job.successful_items = succ
                    fin_job.failed_items = fail
                    fin_job.skipped_items = skip
                    fin_job.progress_percent = 100.0
                    fin_job.current_stage = "completed"
                    fin_job.completed_at = now
                    fin_job.result_summary_json = json.dumps(summary, ensure_ascii=True)
                    if errs:
                        fin_job.error_summary = json.dumps(errs[:50], ensure_ascii=True)
                    fin_job.status = "completed_with_errors" if errs else "completed"
        except JobCancelledError:
            with self.db.session_scope() as c_sess:
                c_job = c_sess.get(ProcessingJob, job_id)
                if c_job is not None:
                    c_job.status = "cancelled"
                    c_job.current_stage = "cancelled"
                    c_job.completed_at = datetime.now(UTC)
        except Exception as exc:
            logger.exception("Background job '%s' failed cleanly: %s", job_id, type(exc).__name__)
            with self.db.session_scope() as f_sess:
                f_job = f_sess.get(ProcessingJob, job_id)
                if f_job is not None:
                    f_job.status = "failed"
                    f_job.current_stage = "failed"
                    f_job.completed_at = datetime.now(UTC)
                    f_job.error_summary = json.dumps([str(exc)[:1000]], ensure_ascii=True)
