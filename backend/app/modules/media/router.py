"""Versioned media asset endpoints for upload, inspection, serving, and deletion."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    Header,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaAsset, MediaCaption, ProcessingJob
from backend.app.database.session import get_db_session
from backend.app.modules.jobs.orchestrator import MediaProcessingOrchestrator
from backend.app.modules.media.service import MediaService
from backend.app.modules.media.validation import (
    ALLOWED_EXTENSION_TO_FORMAT,
    ALLOWED_VIDEO_EXTENSION_TO_CONTAINER,
)
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.media import (
    BatchMediaUploadData,
    BatchMediaUploadItemOut,
    DatasetSplitType,
    DeleteMediaData,
    MediaAssetDetailOut,
    MediaAssetOut,
    MediaAssetProcessingStatusOut,
    MediaCaptionCreateRequest,
    MediaCaptionOut,
    MediaProcessRequest,
    MediaProcessResponseData,
    MediaSortField,
    MediaType,
    MediaUploadData,
    PaginatedMediaData,
    ProcessingStatusType,
    SortOrderType,
)

router = APIRouter(prefix="/v1/media", tags=["Media"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _service_from_request(request: Request, session: Session) -> MediaService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    return MediaService(session, settings, storage_paths)


def serialize_media_asset(asset: MediaAsset) -> MediaAssetOut:
    """Convert ORM MediaAsset into a path-safe API response model."""
    return MediaAssetOut(
        id=asset.id,
        original_filename=asset.original_filename,
        stored_filename=asset.stored_filename,
        relative_storage_path=asset.relative_storage_path,
        thumbnail_path=asset.thumbnail_path,
        media_type=asset.media_type,
        mime_type=asset.mime_type,
        file_extension=asset.file_extension,
        file_size_bytes=asset.file_size_bytes,
        sha256_hash=asset.sha256_hash,
        width=asset.width,
        height=asset.height,
        duration_ms=asset.duration_ms,
        source_type=asset.source_type,
        source_reference=asset.source_reference,
        processing_status=asset.processing_status,
        processing_error=asset.processing_error,
        created_at=asset.created_at,
        updated_at=asset.updated_at,
        processed_at=asset.processed_at,
        content_url=f"/v1/media/{asset.id}/content",
        thumbnail_url=f"/v1/media/{asset.id}/thumbnail" if asset.thumbnail_path else None,
    )


def serialize_caption(caption: MediaCaption) -> MediaCaptionOut:
    """Convert ORM MediaCaption into API schema."""
    return MediaCaptionOut(
        id=caption.id,
        caption=caption.caption,
        language=caption.language,
        source=caption.source,
        dataset_asset_id=caption.dataset_asset_id,
        created_at=caption.created_at,
    )


@router.post(
    "/upload",
    response_model=SuccessResponse[MediaUploadData],
    summary="Upload and ingest a local image file",
)
async def upload_media(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    source_reference: str | None = Form(default=None),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitType = Form(default="unspecified"),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaUploadData]:
    """Validate, stream-hash, deduplicate, store, and thumbnail an uploaded image."""
    service = _service_from_request(request, session)
    try:
        result = await service.ingest_upload(
            file,
            filename=file.filename,
            content_type=file.content_type,
            source_reference=source_reference,
            dataset_id=dataset_id,
            split=split,
        )
    finally:
        await file.close()

    response.status_code = status.HTTP_200_OK if result.is_duplicate else status.HTTP_201_CREATED
    return SuccessResponse(
        request_id=_request_id(request),
        data=MediaUploadData(
            asset=serialize_media_asset(result.asset),
            is_duplicate=result.is_duplicate,
            membership_created=result.membership_created,
            captions_added=result.captions_added,
        ),
    )


@router.post(
    "/upload/batch",
    response_model=SuccessResponse[BatchMediaUploadData],
    summary="Upload and ingest a bounded batch of images and/or videos",
)
async def upload_media_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitType = Form(default="unspecified"),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[BatchMediaUploadData]:
    """Safely ingest up to max_upload_batch_files mixed image/video uploads sequentially."""
    settings: Settings = request.app.state.settings
    if not files:
        raise ValidationAppError("Provide at least one file for batch upload.")
    if len(files) > settings.max_upload_batch_files:
        raise ValidationAppError(
            f"Batch upload exceeds limit of {settings.max_upload_batch_files} files per request.",
            details={"max_upload_batch_files": settings.max_upload_batch_files},
        )

    service = _service_from_request(request, session)
    outcomes: list[BatchMediaUploadItemOut] = []
    created = dup = failed = 0

    for upload in files:
        fname = upload.filename or "unnamed"
        ext = Path(fname).suffix.lower()
        try:
            if ext in ALLOWED_VIDEO_EXTENSION_TO_CONTAINER or (
                upload.content_type and upload.content_type.lower().startswith("video/")
            ):
                res = await service.ingest_video_upload(
                    upload,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    dataset_id=dataset_id,
                    split=split,
                )
            elif ext in ALLOWED_EXTENSION_TO_FORMAT or (
                upload.content_type and upload.content_type.lower().startswith("image/")
            ):
                res = await service.ingest_upload(
                    upload,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    dataset_id=dataset_id,
                    split=split,
                )
            else:
                raise ValidationAppError(f"Unsupported extension or content-type for '{fname}'.")

            st_label = "duplicate_reused" if res.is_duplicate else "created"
            if res.is_duplicate:
                dup += 1
            else:
                created += 1
            outcomes.append(
                BatchMediaUploadItemOut(
                    filename=fname,
                    status=st_label,
                    asset=serialize_media_asset(res.asset),
                )
            )
        except Exception as exc:
            failed += 1
            outcomes.append(
                BatchMediaUploadItemOut(
                    filename=fname,
                    status="failed",
                    error=str(exc),
                )
            )
        finally:
            await upload.close()

    return SuccessResponse(
        request_id=_request_id(request),
        data=BatchMediaUploadData(
            total_files=len(files),
            created_count=created,
            duplicate_count=dup,
            failed_count=failed,
            items=outcomes,
        ),
    )


@router.get(
    "",
    response_model=SuccessResponse[PaginatedMediaData],
    summary="List paginated media assets with filtering and sorting",
)
def list_media(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    media_type: MediaType | None = Query(default=None),
    processing_status: ProcessingStatusType | None = Query(default=None),
    source_type: str | None = Query(default=None, max_length=32),
    dataset_id: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=255),
    sort_by: MediaSortField = Query(default="created_at"),
    sort_order: SortOrderType = Query(default="desc"),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[PaginatedMediaData]:
    """List ingested media assets with pagination, filename filter, and sort order."""
    service = _service_from_request(request, session)
    items, total = service.list_media(
        limit=limit,
        offset=offset,
        media_type=media_type,
        processing_status=processing_status,
        source_type=source_type,
        dataset_id=dataset_id,
        search_query=search,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=PaginatedMediaData(
            items=[serialize_media_asset(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(items)) < total,
        ),
    )


@router.get(
    "/{media_id}",
    response_model=SuccessResponse[MediaAssetDetailOut],
    summary="Get detailed metadata for a media asset",
)
def get_media(
    media_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaAssetDetailOut]:
    """Retrieve a media asset along with captions, dataset IDs, and stage readiness."""
    service = _service_from_request(request, session)
    asset = service.get_media(media_id)
    base = serialize_media_asset(asset)
    status_dict = service.repo.compute_asset_processing_status(asset)
    detail = MediaAssetDetailOut(
        **base.model_dump(),
        captions=[serialize_caption(c) for c in asset.captions],
        dataset_ids=sorted({m.dataset_id for m in asset.dataset_memberships}),
        processing_details=MediaAssetProcessingStatusOut.model_validate(status_dict),
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=detail,
    )


@router.get(
    "/{media_id}/status",
    response_model=SuccessResponse[MediaAssetProcessingStatusOut],
    summary="Inspect embedding, detection, video, lexical, & index status for a media asset",
)
def get_media_status(
    media_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaAssetProcessingStatusOut]:
    """Inspect granular downstream readiness flags for one asset without loading ML models."""
    service = _service_from_request(request, session)
    asset = service.get_media(media_id)
    status_dict = service.repo.compute_asset_processing_status(asset)
    return SuccessResponse(
        request_id=_request_id(request),
        data=MediaAssetProcessingStatusOut.model_validate(status_dict),
    )


@router.post(
    "/{media_id}/captions",
    status_code=status.HTTP_201_CREATED,
    response_model=SuccessResponse[MediaCaptionOut],
    summary="Attach a manual caption onto an ingested media asset",
)
def add_media_caption(
    media_id: str,
    payload: MediaCaptionCreateRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaCaptionOut]:
    """Persist a verified caption and mark sparse lexical index stale if built."""
    service = _service_from_request(request, session)
    asset = service.get_media(media_id)
    dataset_asset_id: str | None = None
    if payload.dataset_id is not None:
        membership, _ = service.repo.get_or_create_dataset_membership(
            dataset_id=payload.dataset_id,
            media_asset_id=asset.id,
        )
        dataset_asset_id = membership.id
    row, created = service.repo.add_caption_if_missing(
        media_asset_id=asset.id,
        dataset_asset_id=dataset_asset_id,
        caption=payload.caption,
        language=payload.language,
        source=payload.source,
    )
    if created:
        service._mark_lexical_stale_if_built()
    session.commit()
    session.refresh(row)
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_caption(row),
    )


@router.post(
    "/{media_id}/process",
    response_model=SuccessResponse[MediaProcessResponseData],
    summary="Orchestrate idempotent processing stages for an image or video asset",
)
def process_media_asset(
    media_id: str,
    request: Request,
    response: Response,
    payload: MediaProcessRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaProcessResponseData]:
    """Execute or queue idempotent embedding, detection, video sampling, and index sync."""
    req = payload or MediaProcessRequest()
    service = _service_from_request(request, session)
    asset = service.get_media(media_id)

    options_dict = {
        "generate_embedding": req.generate_embedding,
        "detect_objects": req.detect_objects,
        "generate_region_embeddings": req.generate_region_embeddings,
        "sample_video_frames": req.sample_video_frames,
        "generate_video_embeddings": req.generate_video_embeddings,
        "sync_indexes": req.sync_indexes,
        "create_missing_indexes": req.create_missing_indexes,
        "force": req.force,
        "model_id": req.model_id,
    }
    if req.run_in_background:
        job_mgr = request.app.state.job_manager
        job = job_mgr.submit_job(
            job_type="media_processing",
            media_asset_id=asset.id,
            options=options_dict,
            total_items=1,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return SuccessResponse(
            request_id=_request_id(request),
            data=MediaProcessResponseData(
                media_id=asset.id,
                execution_mode="async_job",
                job_id=job.id,
                status=job.status,
                stage_outcomes={},
            ),
        )

    job = ProcessingJob(
        id=str(uuid.uuid4()),
        job_type="media_processing",
        status="running",
        media_asset_id=asset.id,
        current_stage="initializing",
        progress_percent=0.0,
        payload_json=json.dumps(options_dict, ensure_ascii=True),
        total_items=1,
        started_at=datetime.now(UTC),
    )
    session.add(job)
    session.commit()

    orch = MediaProcessingOrchestrator(
        session,
        request.app.state.settings,
        request.app.state.storage_paths,
        request.app.state.encoder_registry,
        request.app.state.index_registry,
        detector_registry=request.app.state.detector_registry,
    )
    lock = request.app.state.ml_inference_lock
    try:
        with lock:
            outcomes = orch.process_media_asset(
                asset.id,
                generate_embedding=req.generate_embedding,
                detect_objects=req.detect_objects,
                generate_region_embeddings=req.generate_region_embeddings,
                sample_video_frames=req.sample_video_frames,
                generate_video_embeddings=req.generate_video_embeddings,
                sync_indexes=req.sync_indexes,
                create_missing_indexes=req.create_missing_indexes,
                force=req.force,
                model_id=req.model_id,
            )
        job.processed_items = 1
        job.successful_items = 1
        job.progress_percent = 100.0
        job.current_stage = "completed"
        job.completed_at = datetime.now(UTC)
        job.status = "completed"
        job.result_summary_json = json.dumps(outcomes, ensure_ascii=True)
        session.commit()
    except Exception as exc:
        job.processed_items = 1
        job.failed_items = 1
        job.status = "failed"
        job.current_stage = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_summary = json.dumps([str(exc)[:1000]], ensure_ascii=True)
        session.commit()
        raise

    return SuccessResponse(
        request_id=_request_id(request),
        data=MediaProcessResponseData(
            media_id=asset.id,
            execution_mode="sync",
            job_id=job.id,
            status=job.status,
            stage_outcomes=outcomes,
        ),
    )


@router.get(
    "/{media_id}/thumbnail",
    summary="Serve generated media thumbnail image",
)
def get_media_thumbnail(
    media_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> FileResponse:
    """Safely serve the generated thumbnail file for a media asset."""
    service = _service_from_request(request, session)
    _asset, thumb_path = service.resolve_thumbnail_file(media_id)
    media_type = "image/webp" if thumb_path.suffix.lower() == ".webp" else "image/jpeg"
    return FileResponse(
        path=thumb_path,
        media_type=media_type,
        filename=thumb_path.name,
        content_disposition_type="inline",
    )


def _parse_single_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse an HTTP Range header (`bytes=start-end`) returning inclusive bounds or None."""
    cleaned = range_header.strip()
    if not cleaned.lower().startswith("bytes="):
        return None
    spec = cleaned[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        return None

    start_raw, end_raw = spec.split("-", maxsplit=1)
    start_raw = start_raw.strip()
    end_raw = end_raw.strip()
    if not start_raw and not end_raw:
        return None

    if not start_raw:
        # Suffix-byte-range-spec: bytes=-N
        if not end_raw.isdigit():
            return None
        suffix_len = int(end_raw)
        if suffix_len <= 0 or file_size <= 0:
            return None
        start = max(0, file_size - suffix_len)
        return start, file_size - 1

    if not start_raw.isdigit():
        return None
    start = int(start_raw)
    if start >= file_size:
        return None

    if not end_raw:
        return start, file_size - 1

    if not end_raw.isdigit():
        return None
    end = min(int(end_raw), file_size - 1)
    if end < start:
        return None
    return start, end


def _iter_file_range(
    path: Path,
    start: int,
    end: int,
    chunk_size: int = 65536,
) -> Iterator[bytes]:
    remaining = (end - start) + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get(
    "/{media_id}/content",
    summary="Serve original stored media file with safe HTTP byte-range support",
)
def get_media_content(
    media_id: str,
    request: Request,
    range_header: str | None = Header(default=None, alias="Range"),
    session: Session = Depends(get_db_session),
) -> Response:
    """Safely serve the original stored media file (200 OK or 206 Partial Content)."""
    service = _service_from_request(request, session)
    asset, file_path = service.resolve_content_file(media_id)
    file_size = file_path.stat().st_size

    if range_header is None:
        return FileResponse(
            path=file_path,
            media_type=asset.mime_type,
            filename=asset.original_filename,
            content_disposition_type="inline",
            headers={"Accept-Ranges": "bytes"},
        )

    parsed_range = _parse_single_byte_range(range_header, file_size)
    if parsed_range is None:
        return Response(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            headers={
                "Content-Range": f"bytes */{file_size}",
                "Accept-Ranges": "bytes",
            },
        )

    start, end = parsed_range
    content_len = (end - start) + 1
    safe_hdr_name = (
        re.sub(
            r"[^A-Za-z0-9._-]",
            "_",
            PureWindowsPath(PurePosixPath(asset.original_filename).name).name,
        )
        or "media"
    )
    return StreamingResponse(
        _iter_file_range(file_path, start, end),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type=asset.mime_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_len),
            "Accept-Ranges": "bytes",
            "Content-Disposition": f'inline; filename="{safe_hdr_name}"',
        },
    )


@router.delete(
    "/{media_id}",
    response_model=SuccessResponse[DeleteMediaData],
    summary="Delete a media asset or detach from a dataset",
)
def delete_media(
    media_id: str,
    request: Request,
    dataset_id: str | None = Query(default=None),
    force: bool = Query(default=False),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DeleteMediaData]:
    """Delete a media asset safely while protecting shared dataset memberships."""
    service = _service_from_request(request, session)
    result = service.delete_media(media_id, dataset_id=dataset_id, force=force)
    return SuccessResponse(
        request_id=_request_id(request),
        data=DeleteMediaData(
            media_id=result.media_id,
            deleted_completely=result.deleted_completely,
            detached_dataset_id=result.detached_dataset_id,
        ),
    )
