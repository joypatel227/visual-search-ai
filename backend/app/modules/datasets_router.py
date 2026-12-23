"""Versioned dataset registration, ingestion, listing, and statistics endpoints."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Body, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import StorageError, ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths, ensure_within_directory, resolve_path
from backend.app.database.models import Dataset, ProcessingJob
from backend.app.database.session import get_db_session
from backend.app.modules.jobs.orchestrator import MediaProcessingOrchestrator
from backend.app.modules.jobs.serializers import serialize_job
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.router import serialize_caption, serialize_media_asset
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.datasets import (
    DatasetAssetItemOut,
    DatasetCreateRequest,
    DatasetDetailData,
    DatasetIngestData,
    DatasetIngestRequest,
    DatasetMediaAttachRequest,
    DatasetOut,
    DatasetProcessRequest,
    DatasetStatisticsOut,
    DatasetUpdateRequest,
    DeleteDatasetData,
    PaginatedDatasetAssetsData,
    PaginatedDatasetsData,
    ProcessingJobOut,
)
from backend.app.schemas.media import DatasetSplitType
from pipelines.ingestion.dataset_service import DatasetIngestionService

router = APIRouter(prefix="/v1/datasets", tags=["Datasets"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _ingestion_service(request: Request, session: Session) -> DatasetIngestionService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    return DatasetIngestionService(session, settings, storage_paths)


def serialize_dataset(dataset: Dataset, *, asset_count: int = 0) -> DatasetOut:
    """Convert ORM Dataset to API schema."""
    return DatasetOut(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        source=dataset.source,
        source_version=dataset.source_version,
        license_information=dataset.license_information,
        dataset_type=dataset.dataset_type,
        asset_count=asset_count,
        created_at=dataset.created_at,
        updated_at=dataset.updated_at,
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=SuccessResponse[DatasetOut],
    summary="Register a new local dataset",
)
def create_dataset(
    payload: DatasetCreateRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DatasetOut]:
    """Create a registered dataset entry."""
    service = _ingestion_service(request, session)
    dataset = service.create_dataset(
        name=payload.name,
        description=payload.description,
        source=payload.source,
        source_version=payload.source_version,
        license_information=payload.license_information,
        dataset_type=payload.dataset_type,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_dataset(dataset, asset_count=0),
    )


@router.get(
    "",
    response_model=SuccessResponse[PaginatedDatasetsData],
    summary="List registered datasets",
)
def list_datasets(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[PaginatedDatasetsData]:
    """List registered datasets with asset membership counts."""
    repo = MediaRepository(session)
    rows, total = repo.list_datasets(limit=limit, offset=offset)
    return SuccessResponse(
        request_id=_request_id(request),
        data=PaginatedDatasetsData(
            items=[serialize_dataset(ds, asset_count=count) for ds, count in rows],
            total=total,
            limit=limit,
            offset=offset,
        ),
    )


@router.get(
    "/{dataset_id}",
    response_model=SuccessResponse[DatasetDetailData],
    summary="Get dataset metadata and computed statistics",
)
def get_dataset(
    dataset_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DatasetDetailData]:
    """Retrieve dataset metadata along with actual computed dataset statistics."""
    service = _ingestion_service(request, session)
    dataset = service.get_dataset(dataset_id)
    stats_dict = service.repo.compute_statistics(dataset_id=dataset.id)
    stats = DatasetStatisticsOut.model_validate(stats_dict)
    return SuccessResponse(
        request_id=_request_id(request),
        data=DatasetDetailData(
            dataset=serialize_dataset(dataset, asset_count=stats.total_dataset_memberships),
            statistics=stats,
        ),
    )


@router.post(
    "/{dataset_id}/ingest",
    response_model=SuccessResponse[DatasetIngestData],
    summary="Ingest a folder or caption manifest located inside the configured datasets root",
)
def ingest_dataset(
    dataset_id: str,
    payload: DatasetIngestRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DatasetIngestData]:
    """Execute bounded local ingestion strictly inside the configured datasets directory."""
    storage_paths: StoragePaths = request.app.state.storage_paths
    datasets_root = storage_paths.datasets_dir.resolve()

    try:
        target = resolve_path(payload.relative_path, base_dir=datasets_root)
        ensure_within_directory(target, datasets_root)
    except StorageError as exc:
        raise ValidationAppError(
            "Dataset ingestion path must stay within the configured datasets directory."
        ) from exc

    service = _ingestion_service(request, session)
    if payload.mode == "folder":
        summary = service.ingest_local_folder(
            dataset_id=dataset_id,
            folder_path=target,
            split=payload.split,
            max_samples=payload.max_samples,
            recursive=payload.recursive,
            authorized_root=datasets_root,
        )
    else:
        summary = service.ingest_caption_manifest(
            dataset_id=dataset_id,
            manifest_path=target,
            max_samples=payload.max_samples,
            authorized_root=datasets_root,
        )

    return SuccessResponse(
        request_id=_request_id(request),
        data=DatasetIngestData(
            dataset_id=summary.dataset.id,
            job=serialize_job(summary.job),
            new_assets_created=summary.new_assets_created,
            duplicate_assets_reused=summary.duplicate_assets_reused,
            memberships_created=summary.memberships_created,
            captions_added=summary.captions_added,
            errors=summary.errors,
        ),
    )


@router.get(
    "/{dataset_id}/assets",
    response_model=SuccessResponse[PaginatedDatasetAssetsData],
    summary="List paginated assets and captions in a dataset",
)
def list_dataset_assets(
    dataset_id: str,
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    split: DatasetSplitType | None = Query(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[PaginatedDatasetAssetsData]:
    """List dataset memberships filtered optionally by split."""
    service = _ingestion_service(request, session)
    service.get_dataset(dataset_id)
    memberships, total = service.repo.list_dataset_assets(
        dataset_id,
        limit=limit,
        offset=offset,
        split=split,
    )
    items: list[DatasetAssetItemOut] = []
    for membership in memberships:
        captions_source = membership.captions or membership.media_asset.captions
        items.append(
            DatasetAssetItemOut(
                dataset_asset_id=membership.id,
                split=membership.split,
                external_sample_id=membership.external_sample_id,
                created_at=membership.created_at,
                media=serialize_media_asset(membership.media_asset),
                captions=[serialize_caption(c) for c in captions_source],
            )
        )

    return SuccessResponse(
        request_id=_request_id(request),
        data=PaginatedDatasetAssetsData(
            dataset_id=dataset_id,
            items=items,
            total=total,
            limit=limit,
            offset=offset,
        ),
    )


@router.patch(
    "/{dataset_id}",
    response_model=SuccessResponse[DatasetOut],
    summary="Update dataset metadata without altering shared media files",
)
def update_dataset(
    dataset_id: str,
    payload: DatasetUpdateRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DatasetOut]:
    """Update editable dataset metadata fields cleanly."""
    service = _ingestion_service(request, session)
    ds = service.update_dataset(
        dataset_id,
        name=payload.name,
        description=payload.description,
        source=payload.source,
        source_version=payload.source_version,
        license_information=payload.license_information,
        dataset_type=payload.dataset_type,
    )
    stats = service.repo.compute_statistics(dataset_id=ds.id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_dataset(ds, asset_count=int(stats["total_dataset_memberships"])),
    )


@router.delete(
    "/{dataset_id}",
    response_model=SuccessResponse[DeleteDatasetData],
    summary="Delete a dataset while preserving shared MediaAsset files",
)
def delete_dataset(
    dataset_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DeleteDatasetData]:
    """Delete dataset registration and memberships cleanly without deleting shared media."""
    service = _ingestion_service(request, session)
    detached_count, preserved_count = service.delete_dataset(dataset_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=DeleteDatasetData(
            dataset_id=dataset_id,
            deleted=True,
            detached_memberships_count=detached_count,
            preserved_media_count=preserved_count,
        ),
    )


@router.post(
    "/{dataset_id}/media/{media_id}",
    response_model=SuccessResponse[dict[str, object]],
    summary="Attach an existing ingested media asset to a dataset",
)
def attach_media_to_dataset(
    dataset_id: str,
    media_id: str,
    request: Request,
    payload: DatasetMediaAttachRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[dict[str, object]]:
    """Attach a ready or existing MediaAsset to a dataset split with optional caption."""
    req = payload or DatasetMediaAttachRequest()
    service = _ingestion_service(request, session)
    created, caps = service.attach_media(
        dataset_id,
        media_id,
        split=req.split,
        external_sample_id=req.external_sample_id,
        caption=req.caption,
        language=req.language,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data={
            "dataset_id": dataset_id,
            "media_id": media_id,
            "membership_created": created,
            "captions_added": caps,
        },
    )


@router.delete(
    "/{dataset_id}/media/{media_id}",
    response_model=SuccessResponse[dict[str, object]],
    summary="Detach a media asset from a dataset without deleting the media asset",
)
def detach_media_from_dataset(
    dataset_id: str,
    media_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[dict[str, object]]:
    """Remove dataset membership cleanly while preserving shared files and asset rows."""
    service = _ingestion_service(request, session)
    removed = service.detach_media(dataset_id, media_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data={"dataset_id": dataset_id, "media_id": media_id, "removed_memberships": removed},
    )


@router.post(
    "/{dataset_id}/process",
    response_model=SuccessResponse[ProcessingJobOut],
    summary="Run or queue idempotent multi-stage processing for all assets in a dataset",
)
def process_dataset(
    dataset_id: str,
    request: Request,
    response: Response,
    payload: DatasetProcessRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ProcessingJobOut]:
    """Queue a durable SQLite background job or execute dataset processing inline."""
    req = payload or DatasetProcessRequest()
    service = _ingestion_service(request, session)
    service.get_dataset(dataset_id)

    options_dict = {
        "generate_embeddings": req.generate_embeddings,
        "detect_objects": req.detect_objects,
        "generate_region_embeddings": req.generate_region_embeddings,
        "process_videos": req.process_videos,
        "sync_indexes": req.sync_indexes,
        "force": req.force,
        "max_assets": req.max_assets,
    }
    if req.run_in_background:
        job_mgr = request.app.state.job_manager
        _, total = service.repo.list_media(
            limit=1, offset=0, processing_status="ready", dataset_id=dataset_id
        )
        job = job_mgr.submit_job(
            job_type="dataset_processing",
            dataset_id=dataset_id,
            options=options_dict,
            total_items=total if req.max_assets is None else min(total, req.max_assets),
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return SuccessResponse(request_id=_request_id(request), data=serialize_job(job))

    orch = MediaProcessingOrchestrator(
        session,
        request.app.state.settings,
        request.app.state.storage_paths,
        request.app.state.encoder_registry,
        request.app.state.index_registry,
        detector_registry=request.app.state.detector_registry,
    )
    lock = request.app.state.ml_inference_lock
    job = ProcessingJob(
        id=str(uuid.uuid4()),
        job_type="dataset_processing",
        status="running",
        dataset_id=dataset_id,
        current_stage="initializing",
        progress_percent=0.0,
        payload_json=json.dumps(options_dict, ensure_ascii=True),
        started_at=datetime.now(UTC),
    )
    session.add(job)
    session.commit()
    try:
        with lock:
            res = orch.process_dataset(
                dataset_id,
                generate_embeddings=req.generate_embeddings,
                detect_objects=req.detect_objects,
                generate_region_embeddings=req.generate_region_embeddings,
                process_videos=req.process_videos,
                sync_indexes=req.sync_indexes,
                force=req.force,
                max_assets=req.max_assets,
            )
        job.total_items = int(res["total_assets"])
        job.processed_items = int(res["processed"])
        job.successful_items = int(res["successful"])
        job.failed_items = int(res["failed"])
        job.skipped_items = int(res["skipped"])
        job.progress_percent = 100.0
        job.current_stage = "completed"
        job.completed_at = datetime.now(UTC)
        job.result_summary_json = json.dumps(res, ensure_ascii=True)
        if res["errors"]:
            job.error_summary = json.dumps(res["errors"][:50], ensure_ascii=True)
            job.status = "completed_with_errors"
        else:
            job.status = "completed"
    except Exception as exc:
        job.status = "failed"
        job.current_stage = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_summary = json.dumps([str(exc)[:1000]], ensure_ascii=True)
    session.commit()
    session.refresh(job)
    return SuccessResponse(request_id=_request_id(request), data=serialize_job(job))
