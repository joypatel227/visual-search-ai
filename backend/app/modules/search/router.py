"""Versioned API endpoints for vector index management and semantic visual search."""

from __future__ import annotations

from datetime import datetime

import anyio
from fastapi import APIRouter, Body, Depends, File, Form, Query, Request, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.models import VectorIndex
from backend.app.database.session import get_db_session
from backend.app.modules.search.index_service import IndexOperationSummary, VectorIndexService
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    ObjectSearchHitItem,
    ObjectSearchResultBundle,
    SearchFilterParams,
    SearchResultBundle,
    SemanticSearchService,
)
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.detection import (
    GroupedParentHitOut,
    ObjectRegionSearchRequest,
    ObjectSearchFiltersIn,
    ObjectSearchHitOut,
    ObjectSearchResponseData,
    ObjectTextSearchRequest,
    RegionTypeLiteral,
)
from backend.app.schemas.media import DatasetSplitType
from backend.app.schemas.search import (
    DeleteIndexData,
    ImageSearchRequest,
    IndexDomainType,
    SearchFiltersIn,
    SearchHitOut,
    SearchResponseData,
    TextSearchRequest,
    VectorIndexBuildRequest,
    VectorIndexCreateRequest,
    VectorIndexListData,
    VectorIndexOperationData,
    VectorIndexOut,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

indexes_router = APIRouter(prefix="/v1/indexes", tags=["Indexes"])
search_router = APIRouter(prefix="/v1/search", tags=["Search"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _index_service(request: Request, session: Session) -> VectorIndexService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    index_registry: LoadedIndexRegistry = request.app.state.index_registry
    return VectorIndexService(session, settings, storage_paths, index_registry)


def _search_service(request: Request, session: Session) -> SemanticSearchService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    index_registry: LoadedIndexRegistry = request.app.state.index_registry
    detector_registry: DetectorRegistry = request.app.state.detector_registry
    return SemanticSearchService(
        session,
        settings,
        storage_paths,
        encoder_registry,
        index_registry,
        detector_registry=detector_registry,
    )


def _serialize_index(row: VectorIndex) -> VectorIndexOut:
    return VectorIndexOut(
        id=row.id,
        model_id=row.model_id,
        model_identifier=row.model.model_identifier if row.model else None,
        model_revision=row.model.model_revision if row.model else None,
        index_name=row.index_name,
        index_domain=row.index_domain,
        scope_type=row.scope_type,
        dataset_id=row.dataset_id,
        backend_type=row.backend_type,
        index_type=row.index_type,
        similarity_metric=row.similarity_metric,
        embedding_dimension=row.embedding_dimension,
        index_version=row.index_version,
        active_generation=row.active_generation,
        vector_count=row.vector_count,
        relative_index_path=row.relative_index_path,
        index_checksum=row.index_checksum,
        manifest_checksum=row.manifest_checksum,
        status=row.status,
        created_at=row.created_at,
        updated_at=row.updated_at,
        last_built_at=row.last_built_at,
        last_verified_at=row.last_verified_at,
        error_summary=row.error_summary,
    )


def _serialize_operation(summary: IndexOperationSummary) -> VectorIndexOperationData:
    return VectorIndexOperationData(
        index=_serialize_index(summary.index),
        job_id=summary.job.id if summary.job else None,
        job_status=summary.job.status if summary.job else None,
        added_count=summary.added_count,
        updated_count=summary.updated_count,
        removed_count=summary.removed_count,
        skipped_invalid_count=summary.skipped_invalid_count,
        errors=summary.errors,
        estimated_memory_bytes=summary.estimated_memory_bytes,
        artifact_size_bytes=summary.artifact_size_bytes,
        integrity_ok=summary.integrity_ok,
    )


def _to_filter_params(filters: SearchFiltersIn | None) -> SearchFilterParams | None:
    if filters is None:
        return None
    return SearchFilterParams(
        dataset_id=filters.dataset_id,
        split=filters.split,
        media_type=filters.media_type,
        image_format=filters.image_format,
        source_type=filters.source_type,
        min_width=filters.min_width,
        max_width=filters.max_width,
        min_height=filters.min_height,
        max_height=filters.max_height,
        created_after=filters.created_after,
        created_before=filters.created_before,
    )


def _serialize_search_bundle(bundle: SearchResultBundle) -> SearchResponseData:
    index = bundle.index
    return SearchResponseData(
        query_type=bundle.query_type,
        model_id=index.model_id,
        model_identifier=index.model.model_identifier if index.model else None,
        model_revision=index.model.model_revision if index.model else None,
        index_id=index.id,
        index_name=index.index_name,
        index_generation=index.active_generation,
        index_version=index.index_version,
        backend_type=index.backend_type,
        similarity_metric=index.similarity_metric,
        indexed_vector_count=index.vector_count,
        requested_top_k=bundle.requested_top_k,
        returned_count=len(bundle.hits),
        applied_filters=bundle.applied_filters,
        exact_filtering=bundle.exact_filtering,
        index_stale=bundle.index_stale,
        truncation_info=bundle.truncation_info,
        query_encode_ms=bundle.query_encode_ms,
        vector_search_ms=bundle.vector_search_ms,
        metadata_resolve_ms=bundle.metadata_resolve_ms,
        total_ms=bundle.total_ms,
        results=[
            SearchHitOut(
                rank=hit.rank,
                vector_id=hit.vector_id,
                media_id=hit.media_id,
                embedding_id=hit.embedding_id,
                similarity_score=hit.similarity_score,
                width=hit.width,
                height=hit.height,
                mime_type=hit.mime_type,
                file_extension=hit.file_extension,
                original_filename=hit.original_filename,
                source_type=hit.source_type,
                content_url=hit.content_url,
                thumbnail_url=hit.thumbnail_url,
                dataset_memberships=hit.dataset_memberships,
            )
            for hit in bundle.hits
        ],
    )


# ------------------------------------------------------------------
# Vector Index Management Endpoints
# ------------------------------------------------------------------
@indexes_router.get(
    "",
    response_model=SuccessResponse[VectorIndexListData],
    summary="List registered local vector indexes",
)
def list_indexes(
    request: Request,
    model_id: str | None = Query(default=None),
    index_domain: IndexDomainType | None = Query(default=None),
    dataset_id: str | None = Query(default=None),
    index_status: str | None = Query(default=None, alias="status"),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexListData]:
    """List local vector indexes with optional model, domain, dataset, or status filtering."""
    service = _index_service(request, session)
    rows = service.list_indexes(
        model_id=model_id,
        index_domain=index_domain,
        dataset_id=dataset_id,
        status=index_status,
    )
    serialized = [_serialize_index(row) for row in rows]
    return SuccessResponse(
        request_id=_request_id(request),
        data=VectorIndexListData(items=serialized, total=len(serialized)),
    )


@indexes_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=SuccessResponse[VectorIndexOut],
    summary="Register a new local vector index configuration",
)
def create_index(
    payload: VectorIndexCreateRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexOut]:
    """Create a model- and domain-isolated global or dataset-scoped vector index."""
    service = _index_service(request, session)
    row = service.create_index(
        index_name=payload.index_name,
        model_id=payload.model_id,
        index_domain=payload.index_domain,
        scope_type=payload.scope_type,
        dataset_id=payload.dataset_id,
        backend_preference=payload.backend_preference,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_index(row),
    )


@indexes_router.get(
    "/{index_id}",
    response_model=SuccessResponse[VectorIndexOut],
    summary="Inspect vector index configuration and status",
)
def get_index(
    index_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexOut]:
    """Retrieve metadata, checksums, and lifecycle state for a vector index."""
    service = _index_service(request, session)
    row = service.get_index(index_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_index(row),
    )


@indexes_router.post(
    "/{index_id}/build",
    response_model=SuccessResponse[VectorIndexOperationData],
    summary="Build vector index generation from ready embeddings",
)
def build_index(
    index_id: str,
    request: Request,
    payload: VectorIndexBuildRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexOperationData]:
    """Build or activate a full persistent generation of compatible vectors."""
    service = _index_service(request, session)
    summary = service.build_or_rebuild_index(
        index_id,
        rebuild=False,
        limit=payload.limit if payload else None,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_operation(summary),
    )


@indexes_router.post(
    "/{index_id}/sync",
    response_model=SuccessResponse[VectorIndexOperationData],
    summary="Incrementally synchronize vector index with database state",
)
def sync_index(
    index_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexOperationData]:
    """Add new embeddings, update changed checksums, and remove deleted entries."""
    service = _index_service(request, session)
    summary = service.sync_index(index_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_operation(summary),
    )


@indexes_router.post(
    "/{index_id}/rebuild",
    response_model=SuccessResponse[VectorIndexOperationData],
    summary="Rebuild vector index from scratch",
)
def rebuild_index(
    index_id: str,
    request: Request,
    payload: VectorIndexBuildRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexOperationData]:
    """Reconstruct a fresh index generation cleanly from current ready embeddings."""
    service = _index_service(request, session)
    summary = service.build_or_rebuild_index(
        index_id,
        rebuild=True,
        limit=payload.limit if payload else None,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_operation(summary),
    )


@indexes_router.post(
    "/{index_id}/verify",
    response_model=SuccessResponse[VectorIndexOperationData],
    summary="Verify index manifest, checksums, and entry mapping",
)
def verify_index(
    index_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VectorIndexOperationData]:
    """Validate serialized artifacts, checksums, dimensions, and DB mapping integrity."""
    service = _index_service(request, session)
    summary = service.verify_index(index_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_operation(summary),
    )


@indexes_router.delete(
    "/{index_id}",
    response_model=SuccessResponse[DeleteIndexData],
    summary="Delete a vector index and its persisted artifacts",
)
def delete_index(
    index_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DeleteIndexData]:
    """Delete an index record, mapping entries, and persisted generation directory."""
    service = _index_service(request, session)
    deleted_id = service.delete_index(index_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=DeleteIndexData(deleted_index_id=deleted_id),
    )


# ------------------------------------------------------------------
# Semantic Search Endpoints
# ------------------------------------------------------------------
@search_router.post(
    "/text",
    response_model=SuccessResponse[SearchResponseData],
    summary="Search indexed images using natural language text",
)
def search_text(
    payload: TextSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[SearchResponseData]:
    """Encode a natural-language query and retrieve Top-K semantic image matches."""
    service = _search_service(request, session)
    bundle = service.search_by_text(
        query=payload.query,
        index_id=payload.index_id,
        top_k=payload.top_k,
        min_score=payload.min_score,
        truncate=payload.truncate,
        filters=_to_filter_params(payload.filters),
        allow_stale=payload.allow_stale,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_search_bundle(bundle),
    )


# Register /image/upload BEFORE /image/{media_id} so 'upload' never binds to {media_id}.
@search_router.post(
    "/image/upload",
    response_model=SuccessResponse[SearchResponseData],
    summary="Search indexed images using a temporary uploaded query image",
)
async def search_uploaded_image(
    request: Request,
    file: UploadFile = File(...),
    index_id: str | None = Form(default=None),
    top_k: int | None = Form(default=None),
    min_score: float | None = Form(default=None),
    allow_stale: bool = Form(default=False),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitType | None = Form(default=None),
    media_type: str | None = Form(default=None),
    image_format: str | None = Form(default=None),
    source_type: str | None = Form(default=None),
    min_width: int | None = Form(default=None),
    max_width: int | None = Form(default=None),
    min_height: int | None = Form(default=None),
    max_height: int | None = Form(default=None),
    created_after: datetime | None = Form(default=None),
    created_before: datetime | None = Form(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[SearchResponseData]:
    """Validate and encode a temporary query image without adding it to storage or DB."""
    try:
        validated_filters = SearchFiltersIn(
            dataset_id=dataset_id,
            split=split,
            media_type=media_type,
            image_format=image_format,
            source_type=source_type,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            created_after=created_after,
            created_before=created_before,
        )
    except ValueError as exc:
        raise ValidationAppError(str(exc)) from exc

    service = _search_service(request, session)
    temp_path, safe_name = await service.stage_uploaded_query_image(
        file,
        filename=file.filename,
        content_type=file.content_type,
    )
    try:
        filter_params = _to_filter_params(validated_filters)
        if filter_params is not None and not filter_params.has_any():
            filter_params = None

        bundle = await anyio.to_thread.run_sync(
            lambda: service.search_by_local_query_image(
                image_path=temp_path,
                original_filename=safe_name,
                declared_mime=file.content_type,
                index_id=index_id,
                top_k=top_k,
                min_score=min_score,
                filters=filter_params,
                allow_stale=allow_stale,
            )
        )
    finally:
        temp_path.unlink(missing_ok=True)
        await file.close()

    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_search_bundle(bundle),
    )


@search_router.post(
    "/image/{media_id}",
    response_model=SuccessResponse[SearchResponseData],
    summary="Search indexed images using an existing library media asset",
)
def search_by_media(
    media_id: str,
    request: Request,
    payload: ImageSearchRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[SearchResponseData]:
    """Retrieve Top-K semantically similar images for an existing MediaAsset."""
    req = payload or ImageSearchRequest()
    service = _search_service(request, session)
    bundle = service.search_by_media_id(
        media_id=media_id,
        index_id=req.index_id,
        top_k=req.top_k,
        min_score=req.min_score,
        exclude_query_media=req.exclude_query_media,
        generate_embedding_if_missing=req.generate_embedding_if_missing,
        filters=_to_filter_params(req.filters),
        allow_stale=req.allow_stale,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_search_bundle(bundle),
    )


# ------------------------------------------------------------------
# Object-Level & Region-Based Semantic Search Endpoints (Phase 05)
# ------------------------------------------------------------------
def _to_object_filter_params(
    filters: ObjectSearchFiltersIn | None,
) -> ObjectSearchFilterParams | None:
    if filters is None:
        return None
    return ObjectSearchFilterParams(
        dataset_id=filters.dataset_id,
        split=filters.split,
        media_type=filters.media_type,
        image_format=filters.image_format,
        source_type=filters.source_type,
        min_width=filters.min_width,
        max_width=filters.max_width,
        min_height=filters.min_height,
        max_height=filters.max_height,
        created_after=filters.created_after,
        created_before=filters.created_before,
        class_label=filters.class_label,
        min_confidence=filters.min_confidence,
        min_area_pixels=filters.min_area_pixels,
        region_type=filters.region_type,
    )


def _serialize_object_hit(hit: ObjectSearchHitItem) -> ObjectSearchHitOut:
    return ObjectSearchHitOut(
        rank=hit.rank,
        vector_id=hit.vector_id,
        region_id=hit.region_id,
        parent_media_id=hit.parent_media_id,
        embedding_id=hit.embedding_id,
        region_type=hit.region_type,
        class_id=hit.class_id,
        class_label=hit.class_label,
        detector_confidence=hit.detector_confidence,
        bbox_xyxy=list(hit.bbox_xyxy),
        normalized_bbox_xyxy=list(hit.normalized_bbox_xyxy),
        area_pixels=hit.area_pixels,
        source_width=hit.source_width,
        source_height=hit.source_height,
        similarity_score=hit.similarity_score,
        mime_type=hit.mime_type,
        file_extension=hit.file_extension,
        original_filename=hit.original_filename,
        content_url=hit.content_url,
        thumbnail_url=hit.thumbnail_url,
        dataset_memberships=hit.dataset_memberships,
    )


def _serialize_object_bundle(bundle: ObjectSearchResultBundle) -> ObjectSearchResponseData:
    idx = bundle.index
    returned = (
        len(bundle.grouped_hits)
        if bundle.grouping_mode == "parent_image"
        else len(bundle.region_hits)
    )
    return ObjectSearchResponseData(
        query_type=bundle.query_type,
        model_id=idx.model_id,
        model_identifier=idx.model.model_identifier if idx.model else None,
        model_revision=idx.model.model_revision if idx.model else None,
        index_id=idx.id,
        index_name=idx.index_name,
        index_domain=idx.index_domain,
        index_generation=idx.active_generation,
        index_version=idx.index_version,
        backend_type=idx.backend_type,
        similarity_metric=idx.similarity_metric,
        indexed_vector_count=idx.vector_count,
        grouping_mode=bundle.grouping_mode,
        top_k_target=bundle.top_k_target,
        requested_top_k=bundle.requested_top_k,
        returned_count=returned,
        applied_filters=bundle.applied_filters,
        exact_filtering=bundle.exact_filtering,
        index_stale=bundle.index_stale,
        truncation_info=bundle.truncation_info,
        query_encode_ms=bundle.query_encode_ms,
        vector_search_ms=bundle.vector_search_ms,
        metadata_resolve_ms=bundle.metadata_resolve_ms,
        total_ms=bundle.total_ms,
        results=[_serialize_object_hit(h) for h in bundle.region_hits],
        grouped_results=[
            GroupedParentHitOut(
                rank=g.rank,
                parent_media_id=g.parent_media_id,
                max_similarity_score=g.max_similarity_score,
                matched_region_count=g.matched_region_count,
                best_region=_serialize_object_hit(g.best_region),
                matched_regions=[_serialize_object_hit(m) for m in g.matched_regions],
                source_width=g.source_width,
                source_height=g.source_height,
                mime_type=g.mime_type,
                file_extension=g.file_extension,
                original_filename=g.original_filename,
                content_url=g.content_url,
                thumbnail_url=g.thumbnail_url,
                dataset_memberships=g.dataset_memberships,
            )
            for g in bundle.grouped_hits
        ],
    )


@search_router.post(
    "/objects/text",
    response_model=SuccessResponse[ObjectSearchResponseData],
    summary="Search detected object regions using natural language queries",
)
def search_objects_text(
    payload: ObjectTextSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ObjectSearchResponseData]:
    """Encode an object query via CLIP and retrieve Top-K regions or grouped parent images."""
    service = _search_service(request, session)
    bundle = service.search_objects_by_text(
        query=payload.query,
        index_id=payload.index_id,
        top_k=payload.top_k,
        min_score=payload.min_score,
        truncate=payload.truncate,
        group_by_parent_image=payload.group_by_parent_image,
        filters=_to_object_filter_params(payload.filters),
        allow_stale=payload.allow_stale,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_object_bundle(bundle),
    )


@search_router.post(
    "/objects/image/upload",
    response_model=SuccessResponse[ObjectSearchResponseData],
    summary="Search indexed objects using a temporary uploaded image or validated crop",
)
async def search_objects_uploaded_image(
    request: Request,
    file: UploadFile = File(...),
    crop_x1: float | None = Form(default=None),
    crop_y1: float | None = Form(default=None),
    crop_x2: float | None = Form(default=None),
    crop_y2: float | None = Form(default=None),
    index_id: str | None = Form(default=None),
    top_k: int | None = Form(default=None),
    min_score: float | None = Form(default=None),
    group_by_parent_image: bool = Form(default=False),
    allow_stale: bool = Form(default=False),
    class_label: str | None = Form(default=None),
    min_confidence: float | None = Form(default=None),
    min_area_pixels: float | None = Form(default=None),
    region_type: RegionTypeLiteral | None = Form(default=None),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitType | None = Form(default=None),
    media_type: str | None = Form(default=None),
    image_format: str | None = Form(default=None),
    source_type: str | None = Form(default=None),
    min_width: int | None = Form(default=None),
    max_width: int | None = Form(default=None),
    min_height: int | None = Form(default=None),
    max_height: int | None = Form(default=None),
    created_after: datetime | None = Form(default=None),
    created_before: datetime | None = Form(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ObjectSearchResponseData]:
    """Validate optional crop and temporary query image without adding library records."""
    crop_coords = (crop_x1, crop_y1, crop_x2, crop_y2)
    has_any_crop = any(val is not None for val in crop_coords)
    has_all_crop = all(val is not None for val in crop_coords)
    if has_any_crop and not has_all_crop:
        raise ValidationAppError(
            "Provide all four crop coordinates (crop_x1, crop_y1, crop_x2, crop_y2) together."
        )
    crop_box = (
        (float(crop_x1), float(crop_y1), float(crop_x2), float(crop_y2))  # type: ignore[arg-type]
        if has_all_crop
        else None
    )

    try:
        validated_filters = ObjectSearchFiltersIn(
            dataset_id=dataset_id,
            split=split,
            media_type=media_type,
            image_format=image_format,
            source_type=source_type,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            created_after=created_after,
            created_before=created_before,
            class_label=class_label,
            min_confidence=min_confidence,
            min_area_pixels=min_area_pixels,
            region_type=region_type,
        )
    except ValueError as exc:
        raise ValidationAppError(str(exc)) from exc

    service = _search_service(request, session)
    temp_path, safe_name = await service.stage_uploaded_query_image(
        file,
        filename=file.filename,
        content_type=file.content_type,
    )
    try:
        filter_params = _to_object_filter_params(validated_filters)
        if filter_params is not None and not filter_params.has_any():
            filter_params = None

        bundle = await anyio.to_thread.run_sync(
            lambda: service.search_objects_by_local_query_image(
                image_path=temp_path,
                original_filename=safe_name,
                declared_mime=file.content_type,
                crop_box=crop_box,
                index_id=index_id,
                top_k=top_k,
                min_score=min_score,
                group_by_parent_image=group_by_parent_image,
                filters=filter_params,
                allow_stale=allow_stale,
            )
        )
    finally:
        temp_path.unlink(missing_ok=True)
        await file.close()

    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_object_bundle(bundle),
    )


@search_router.post(
    "/objects/region/{region_id}",
    response_model=SuccessResponse[ObjectSearchResponseData],
    summary="Search indexed objects using an existing detected region",
)
def search_objects_by_region(
    region_id: str,
    request: Request,
    payload: ObjectRegionSearchRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ObjectSearchResponseData]:
    """Retrieve Top-K visually/semantically similar object regions."""
    req = payload or ObjectRegionSearchRequest()
    service = _search_service(request, session)
    bundle = service.search_objects_by_region_id(
        region_id=region_id,
        index_id=req.index_id,
        top_k=req.top_k,
        min_score=req.min_score,
        group_by_parent_image=req.group_by_parent_image,
        exclude_query_region=req.exclude_query_region,
        exclude_parent_media=req.exclude_parent_media,
        generate_embedding_if_missing=req.generate_embedding_if_missing,
        filters=_to_object_filter_params(req.filters),
        allow_stale=req.allow_stale,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_object_bundle(bundle),
    )
