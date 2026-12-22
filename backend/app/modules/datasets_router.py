"""Versioned dataset registration, ingestion, listing, and statistics endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import StorageError, ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths, ensure_within_directory, resolve_path
from backend.app.database.models import Dataset, ProcessingJob
from backend.app.database.session import get_db_session
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.router import serialize_caption, serialize_media_asset
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.datasets import (
    DatasetAssetItemOut,
    DatasetCreateRequest,
    DatasetDetailData,
    DatasetIngestData,
    DatasetIngestRequest,
    DatasetOut,
    DatasetStatisticsOut,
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


def serialize_job(job: ProcessingJob) -> ProcessingJobOut:
    """Convert ORM ProcessingJob to API schema."""
    errors: list[str] = []
    if job.error_summary:
        try:
            parsed = json.loads(job.error_summary)
            if isinstance(parsed, list):
                errors = [str(item) for item in parsed]
        except json.JSONDecodeError:
            errors = [job.error_summary]

    return ProcessingJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        total_items=job.total_items,
        processed_items=job.processed_items,
        successful_items=job.successful_items,
        failed_items=job.failed_items,
        skipped_items=job.skipped_items,
        error_summary=errors,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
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

