"""Read-only Phase 11 endpoints for training readiness, experiments, benchmarks, & dashboard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, ValidationAppError
from backend.app.core.hardware import detect_hardware
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths, ensure_within_directory
from backend.app.database.models import (
    AdaptedModelVersion,
    Dataset,
    DetectorModel,
    LexicalDocument,
    MediaAsset,
    MediaEmbedding,
    MediaRegion,
    MLModel,
    ProcessingJob,
    RegionEmbedding,
    VectorIndex,
    VideoFrame,
    VideoFrameEmbedding,
    VideoSegment,
    VideoSegmentEmbedding,
)
from backend.app.database.session import get_db_session
from backend.app.modules.search.lexical_service import LexicalIndexService
from ml.detection.model_manager import inspect_local_detector_artifacts
from ml.encoders.model_manager import APPROVED_MODELS, inspect_local_artifacts
from ml.evaluation.experiments.tracker import list_experiments, load_experiment
from ml.retrieval.factory import is_faiss_available
from ml.training.readiness import (
    AdaptationLevelType,
    estimate_training_resources,
)
from ml.training.validation import ModelAdaptationLifecycleService
from pipelines.training.runner import evaluate_workspace_readiness

training_router = APIRouter(prefix="/v1/training", tags=["Training"])
evaluation_router = APIRouter(prefix="/v1/evaluation", tags=["Evaluation"])
dashboard_router = APIRouter(prefix="/v1/dashboard", tags=["Dashboard"])

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_PATH_KEYS_TO_STRIP = {
    "experiment_dir",
    "best_checkpoint_dir",
    "best_checkpoint_path",
    "checkpoint_relative_path",
    "relative_artifact_ref",
}


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _sanitize_payload(obj: Any) -> Any:
    """Strip host filesystem path strings cleanly while preserving safe basenames."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _PATH_KEYS_TO_STRIP:
                continue
            if k == "chart_files" and isinstance(v, list):
                cleaned["chart_filenames"] = [Path(str(item)).name for item in v]
                continue
            cleaned[k] = _sanitize_payload(v)
        return cleaned
    if isinstance(obj, list):
        return [_sanitize_payload(item) for item in obj]
    if isinstance(obj, str) and (":\\" in obj or obj.startswith("storage/") or obj.startswith("/")):
        # Convert any filesystem-like strings strictly to safe filename/tail label
        return Path(obj).name
    return obj


def _classify_provenance(exp_type: str, exp_name: str, status: str) -> str:
    low_type = exp_type.lower()
    low_name = exp_name.lower()
    if "blocked" in status.lower():
        return "blocked_experiment"
    if "smoke" in low_type or "smoke" in low_name:
        return "synthetic_training_smoke_test"
    if "synthetic" in low_type or "synthetic" in low_name:
        return "synthetic_algorithm_test"
    if "unseen" in low_name:
        return "unseen_media_evaluation"
    if "held" in low_name or "phase09" in low_name:
        return "held_out_and_fixed_corpus_evaluation"
    return "real_workspace_evaluation"


# ------------------------------------------------------------------
# Read-Only Training Readiness & Experiment Endpoints
# ------------------------------------------------------------------
@training_router.get(
    "/readiness",
    response_model=dict[str, Any],
    summary="Inspect the 13-point Training Readiness Gate and host headroom",
)
def get_training_readiness(
    request: Request,
    level: AdaptationLevelType = Query(default="projection"),
    mode: str = Query(default="real_training"),
) -> dict[str, Any]:
    """Audit live headroom, offline weights, & dataset prerequisites without running training."""
    settings: Settings = request.app.state.settings
    report = evaluate_workspace_readiness(
        settings=settings,
        adaptation_level=level,
        mode="smoke_test" if mode == "smoke_test" else "real_training",
    )
    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {
            **_sanitize_payload(report.to_dict()),
            "resource_estimates_by_level": {
                lvl: estimate_training_resources(adaptation_level=lvl)
                for lvl in (
                    "baseline_frozen",
                    "projection",
                    "lora",
                    "partial_finetune",
                    "full_finetune",
                )
            },
            "execution_policy": "cli_only (`vsa-train`)",
        },
    }


@training_router.get(
    "/experiments",
    response_model=dict[str, Any],
    summary="List saved Phase 10 training and smoke-verification experiments",
)
def list_training_experiments(request: Request) -> dict[str, Any]:
    """List local training experiments with explicit provenance classifications."""
    paths: StoragePaths = request.app.state.storage_paths
    all_exps = list_experiments(paths.experiments_dir)
    filtered = [
        {
            **item,
            "provenance_classification": _classify_provenance(
                str(item.get("experiment_type", "")),
                str(item.get("experiment_name", "")),
                str(item.get("status", "")),
            ),
        }
        for item in all_exps
        if "training" in str(item.get("experiment_type", "")).lower()
        or "smoke" in str(item.get("experiment_type", "")).lower()
        or "projection" in str(item.get("experiment_name", "")).lower()
    ]
    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {"items": filtered, "total": len(filtered)},
    }


@training_router.get(
    "/experiments/{experiment_id}",
    response_model=dict[str, Any],
    summary="Inspect sanitized metadata, metrics, and epoch curves for a training experiment",
)
def get_training_experiment(
    experiment_id: str,
    request: Request,
) -> dict[str, Any]:
    """Return read-only sanitized detail for a saved training/smoke experiment."""
    if not _SAFE_ID_RE.fullmatch(experiment_id):
        raise ValidationAppError("Invalid experiment_id format.")
    paths: StoragePaths = request.app.state.storage_paths
    try:
        ensure_within_directory(paths.experiments_dir / experiment_id, paths.experiments_dir)
        loaded = load_experiment(paths.experiments_dir, experiment_id)
    except FileNotFoundError as exc:
        raise NotFoundError("Experiment run not found.") from exc

    exp_dir = paths.experiments_dir / experiment_id
    history = []
    hist_path = exp_dir / "history.json"
    if hist_path.is_file():
        history = json.loads(hist_path.read_text(encoding="utf-8"))
    charts = (
        sorted(p.name for p in (exp_dir / "charts").iterdir() if p.is_file())
        if (exp_dir / "charts").is_dir()
        else []
    )
    meta = loaded["metadata"]
    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {
            "provenance_classification": _classify_provenance(
                str(meta.get("experiment_type", "")),
                str(meta.get("experiment_name", "")),
                str(meta.get("status", "")),
            ),
            "metadata": _sanitize_payload(meta),
            "metrics": _sanitize_payload(loaded["metrics"]),
            "history": history,
            "chart_filenames": charts,
        },
    }


# ------------------------------------------------------------------
# Read-Only Evaluation & Benchmark Endpoints
# ------------------------------------------------------------------
@evaluation_router.get(
    "/runs",
    response_model=dict[str, Any],
    summary="List local evaluation runs with real vs synthetic vs smoke provenance tags",
)
def list_evaluation_runs(request: Request) -> dict[str, Any]:
    """List saved retrieval/detection/hybrid/phase09 evaluation experiment runs."""
    paths: StoragePaths = request.app.state.storage_paths
    exps = list_experiments(paths.experiments_dir)
    enriched = [
        {
            **item,
            "provenance_classification": _classify_provenance(
                str(item.get("experiment_type", "")),
                str(item.get("experiment_name", "")),
                str(item.get("status", "")),
            ),
        }
        for item in exps
    ]
    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {"items": enriched, "total": len(enriched)},
    }


@evaluation_router.get(
    "/runs/{run_id}",
    response_model=dict[str, Any],
    summary="Inspect sanitized evaluation metrics, strategy comparison, & query failure traces",
)
def get_evaluation_run(run_id: str, request: Request) -> dict[str, Any]:
    """Retrieve sanitized run detail including per-query traces without exposing host paths."""
    if not _SAFE_ID_RE.fullmatch(run_id):
        raise ValidationAppError("Invalid evaluation run_id format.")
    paths: StoragePaths = request.app.state.storage_paths
    try:
        ensure_within_directory(paths.experiments_dir / run_id, paths.experiments_dir)
        loaded = load_experiment(paths.experiments_dir, run_id)
    except FileNotFoundError as exc:
        raise NotFoundError("Evaluation run not found.") from exc

    meta = loaded["metadata"]
    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {
            "provenance_classification": _classify_provenance(
                str(meta.get("experiment_type", "")),
                str(meta.get("experiment_name", "")),
                str(meta.get("status", "")),
            ),
            "metadata": _sanitize_payload(meta),
            "metrics": _sanitize_payload(loaded["metrics"]),
            "per_query": _sanitize_payload(loaded["per_query"]),
        },
    }


@evaluation_router.get(
    "/benchmarks",
    response_model=dict[str, Any],
    summary="List and summarize saved benchmark reports cleanly with provenance labels",
)
def get_evaluation_benchmarks(request: Request) -> dict[str, Any]:
    """Read local benchmark JSON files from datasets/benchmarks/ without host path leaks."""
    paths: StoragePaths = request.app.state.storage_paths
    bdir = paths.datasets_dir / "benchmarks"
    items: list[dict[str, Any]] = []
    if bdir.is_dir():
        for fp in sorted(bdir.glob("*.json")):
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            name = fp.name
            if "smoke" in name.lower():
                prov = "synthetic_training_smoke_test"
            elif "synthetic" in name.lower():
                prov = "synthetic_algorithm_test"
            elif "phase09_eval_report" in name.lower():
                prov = "real_workspace_and_heldout_evaluation"
            else:
                prov = "local_benchmark"
            items.append(
                {
                    "benchmark_name": fp.stem,
                    "filename": name,
                    "provenance_classification": prov,
                    "summary": _sanitize_payload(raw),
                }
            )
    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {"items": items, "total": len(items)},
    }


# ------------------------------------------------------------------
# Lightweight Dashboard Summary Endpoint (Zero Neural Model Loading)
# ------------------------------------------------------------------
@dashboard_router.get(
    "/summary",
    response_model=dict[str, Any],
    summary="Lightweight system, media, index, job, model, and readiness dashboard summary",
)
def get_dashboard_summary(
    request: Request,
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Aggregate SQLite counts & storage metrics efficiently without loading ML weights."""
    settings: Settings = request.app.state.settings
    paths: StoragePaths = request.app.state.storage_paths
    db = request.app.state.db
    hw = getattr(request.app.state, "hardware", None) or detect_hardware(settings.device_preference)
    enc_reg = getattr(request.app.state, "encoder_registry", None)
    det_reg = getattr(request.app.state, "detector_registry", None)
    job_mgr = getattr(request.app.state, "job_manager", None)

    total_images = int(
        session.execute(
            select(func.count(MediaAsset.id)).where(MediaAsset.media_type == "image")
        ).scalar_one()
    )
    total_videos = int(
        session.execute(
            select(func.count(MediaAsset.id)).where(MediaAsset.media_type == "video")
        ).scalar_one()
    )
    ready_media = int(
        session.execute(
            select(func.count(MediaAsset.id)).where(MediaAsset.processing_status == "ready")
        ).scalar_one()
    )
    failed_media = int(
        session.execute(
            select(func.count(MediaAsset.id)).where(MediaAsset.processing_status == "failed")
        ).scalar_one()
    )
    media_bytes = int(
        session.execute(select(func.coalesce(func.sum(MediaAsset.file_size_bytes), 0))).scalar_one()
    )
    total_datasets = int(session.execute(select(func.count(Dataset.id))).scalar_one())
    total_regions = int(session.execute(select(func.count(MediaRegion.id))).scalar_one())
    total_vframes = int(session.execute(select(func.count(VideoFrame.id))).scalar_one())
    total_vsegs = int(session.execute(select(func.count(VideoSegment.id))).scalar_one())

    emb_counts = {
        "image": int(
            session.execute(
                select(func.count(MediaEmbedding.id)).where(
                    MediaEmbedding.processing_status == "ready"
                )
            ).scalar_one()
        ),
        "region": int(
            session.execute(
                select(func.count(RegionEmbedding.id)).where(
                    RegionEmbedding.processing_status == "ready"
                )
            ).scalar_one()
        ),
        "video_frame": int(
            session.execute(
                select(func.count(VideoFrameEmbedding.id)).where(
                    VideoFrameEmbedding.processing_status == "ready"
                )
            ).scalar_one()
        ),
        "video_segment": int(
            session.execute(
                select(func.count(VideoSegmentEmbedding.id)).where(
                    VideoSegmentEmbedding.processing_status == "ready"
                )
            ).scalar_one()
        ),
    }

    indexes = list(session.execute(select(VectorIndex)).scalars().all())
    vec_by_domain = {"image": 0, "region": 0, "video_frame": 0, "video_segment": 0}
    idx_status_counts: dict[str, int] = {"ready": 0, "stale": 0, "unbuilt": 0, "other": 0}
    for idx in indexes:
        if idx.status == "ready":
            idx_status_counts["ready"] += 1
            if idx.index_domain in vec_by_domain:
                vec_by_domain[idx.index_domain] += int(idx.vector_count)
        elif idx.status == "stale":
            idx_status_counts["stale"] += 1
        elif idx.status == "unbuilt":
            idx_status_counts["unbuilt"] += 1
        else:
            idx_status_counts["other"] += 1

    job_rows = session.execute(
        select(ProcessingJob.status, func.count(ProcessingJob.id)).group_by(ProcessingJob.status)
    ).all()
    job_counts = {str(st): int(cnt) for st, cnt in job_rows}
    active_jobs = sum(job_counts.get(k, 0) for k in ("queued", "running", "cancel_requested"))

    lex_docs = int(session.execute(select(func.count(LexicalDocument.id))).scalar_one())
    lex_backend = LexicalIndexService(session, settings).active_backend_type()

    reg_models = int(session.execute(select(func.count(MLModel.id))).scalar_one())
    reg_detectors = int(session.execute(select(func.count(DetectorModel.id))).scalar_one())
    adapted_count = int(session.execute(select(func.count(AdaptedModelVersion.id))).scalar_one())
    active_model = ModelAdaptationLifecycleService(session, settings, paths).resolve_active_model()

    clip_art = inspect_local_artifacts(
        paths.models_dir,
        settings.default_model_id,
        settings.default_model_revision,
        storage_root=paths.storage_dir,
    )
    det_art = inspect_local_detector_artifacts(
        paths.models_dir,
        settings.default_detector_id,
        settings.default_detector_revision,
        storage_root=paths.storage_dir,
        verify_provenance_checksum=False,
    )
    readiness = evaluate_workspace_readiness(settings=settings, adaptation_level="projection")

    def _dir_bytes(directory: Path) -> int:
        if not directory.is_dir():
            return 0
        return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())

    db_status = db.verify_connectivity()

    return {
        "success": True,
        "request_id": _request_id(request),
        "data": {
            "media": {
                "total_images": total_images,
                "total_videos": total_videos,
                "total_media_assets": total_images + total_videos,
                "ready_media": ready_media,
                "failed_media": failed_media,
                "total_datasets": total_datasets,
                "total_detected_regions": total_regions,
                "total_video_frames": total_vframes,
                "total_video_segments": total_vsegs,
            },
            "embeddings_by_domain": emb_counts,
            "indexed_vectors_by_domain": vec_by_domain,
            "indexes": {
                "total_indexes": len(indexes),
                "ready_indexes": idx_status_counts["ready"],
                "stale_indexes": idx_status_counts["stale"],
                "unbuilt_indexes": idx_status_counts["unbuilt"],
                "failed_or_corrupted_indexes": idx_status_counts["other"],
                "vector_backend_active": (
                    "faiss"
                    if (settings.default_vector_backend == "faiss" and is_faiss_available())
                    else "numpy"
                ),
                "faiss_available": is_faiss_available(),
                "lexical_backend": lex_backend,
                "lexical_documents": lex_docs,
            },
            "jobs": {
                "total_jobs": sum(job_counts.values()),
                "active_jobs": active_jobs,
                "queued_jobs": job_counts.get("queued", 0),
                "running_jobs": job_counts.get("running", 0),
                "completed_jobs": job_counts.get("completed", 0)
                + job_counts.get("completed_with_errors", 0),
                "failed_jobs": job_counts.get("failed", 0),
                "interrupted_jobs": job_counts.get("interrupted", 0),
                "cancelled_jobs": job_counts.get("cancelled", 0),
                "counts_by_status": job_counts,
            },
            "models": {
                "registered_embedding_models": reg_models,
                "registered_detector_models": reg_detectors,
                "approved_models_count": len(APPROVED_MODELS),
                "adapted_versions_count": adapted_count,
                "default_model": active_model,
                "default_model_artifacts_available": clip_art.available,
                "default_detector_identifier": settings.default_detector_id,
                "default_detector_artifacts_available": det_art.available,
                "clip_loaded_in_memory": any(
                    getattr(e, "_model", None) is not None for e in enc_reg._encoders.values()
                )
                if enc_reg is not None
                else False,
                "detector_loaded_in_memory": any(
                    getattr(d, "_model", None) is not None for d in det_reg._detectors.values()
                )
                if det_reg is not None and hasattr(det_reg, "_detectors")
                else False,
            },
            "storage_usage_bytes": {
                "media_original_bytes": media_bytes,
                "thumbnails_bytes": _dir_bytes(paths.thumbnails_dir),
                "embeddings_bytes": _dir_bytes(paths.embeddings_dir),
                "indexes_bytes": _dir_bytes(paths.indexes_dir),
                "models_bytes": _dir_bytes(paths.models_dir),
                "database_bytes": paths.database_file.stat().st_size
                if paths.database_file.is_file()
                else 0,
            },
            "system_readiness": {
                "storage_initialized": paths.all_directories_exist(),
                "database_connected": db_status.connected,
                "foreign_keys_enabled": db_status.foreign_keys_enabled,
                "device_selected": hw.selected_device,
                "ram_available_gb": hw.memory_available_gb,
                "worker_max_concurrency": settings.job_max_workers,
                "worker_active": not getattr(job_mgr, "_shutting_down", False),
            },
            "training_readiness": {
                "status": readiness.status,
                "real_training_eligible": readiness.real_training_eligible,
                "smoke_test_eligible": readiness.smoke_test_eligible,
                "blocking_reasons": list(readiness.blocking_reasons),
            },
        },
    }
