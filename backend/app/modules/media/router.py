"""Versioned media asset endpoints for upload, inspection, serving, and deletion."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from fastapi import (
    APIRouter,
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
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaAsset, MediaCaption
from backend.app.database.session import get_db_session
from backend.app.modules.media.service import MediaService
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.media import (
    DatasetSplitType,
    DeleteMediaData,
    MediaAssetDetailOut,
    MediaAssetOut,
    MediaCaptionOut,
    MediaType,
    MediaUploadData,
    PaginatedMediaData,
    ProcessingStatusType,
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


@router.get(
    "",
    response_model=SuccessResponse[PaginatedMediaData],
    summary="List paginated media assets with optional filters",
)
def list_media(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    media_type: MediaType | None = Query(default=None),
    processing_status: ProcessingStatusType | None = Query(default=None),
    source_type: str | None = Query(default=None, max_length=32),
    dataset_id: str | None = Query(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[PaginatedMediaData]:
    """List ingested media assets with pagination and metadata filters."""
    service = _service_from_request(request, session)
    items, total = service.list_media(
        limit=limit,
        offset=offset,
        media_type=media_type,
        processing_status=processing_status,
        source_type=source_type,
        dataset_id=dataset_id,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=PaginatedMediaData(
            items=[serialize_media_asset(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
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
    """Retrieve a media asset along with captions and dataset membership IDs."""
    service = _service_from_request(request, session)
    asset = service.get_media(media_id)
    base = serialize_media_asset(asset)
    detail = MediaAssetDetailOut(
        **base.model_dump(),
        captions=[serialize_caption(c) for c in asset.captions],
        dataset_ids=sorted({m.dataset_id for m in asset.dataset_memberships}),
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=detail,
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
    return StreamingResponse(
        _iter_file_range(file_path, start, end),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type=asset.mime_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_len),
            "Accept-Ranges": "bytes",
            "Content-Disposition": f'inline; filename="{asset.original_filename}"',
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
