"""Versioned API endpoints for object detection, region inspection, and region embeddings."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, Query, Request
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaRegion, RegionEmbedding
from backend.app.database.session import get_db_session
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.detection import (
    BatchDetectData,
    BatchDetectRequest,
    BatchRegionEmbeddingData,
    BatchRegionEmbeddingRequest,
    DetectMediaData,
    DetectMediaRequest,
    DetectorsListData,
    DetectorSummaryOut,
    EncodeRegionData,
    EncodeRegionRequest,
    MediaRegionOut,
    MediaRegionsListData,
    RegionEmbeddingSummaryOut,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry

detectors_router = APIRouter(prefix="/v1/detectors", tags=["Detectors"])
media_detection_router = APIRouter(prefix="/v1/media", tags=["Detection"])
regions_router = APIRouter(prefix="/v1/regions", tags=["Regions"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _detection_service(request: Request, session: Session) -> DetectionAndRegionService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    detector_registry: DetectorRegistry = request.app.state.detector_registry
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    return DetectionAndRegionService(
        session,
        settings,
        storage_paths,
        detector_registry,
        encoder_registry,
    )


def _serialize_region_embedding(
    emb: RegionEmbedding,
    *,
    vector: list[float] | None = None,
) -> RegionEmbeddingSummaryOut:
    return RegionEmbeddingSummaryOut(
        id=emb.id,
        region_id=emb.region_id,
        model_id=emb.model_id,
        model_identifier=emb.model.model_identifier if emb.model else None,
        model_revision=emb.model.model_revision if emb.model else None,
        embedding_dimension=emb.embedding_dimension,
        dtype=emb.dtype,
        normalized=emb.normalized,
        relative_embedding_path=emb.relative_embedding_path,
        source_sha256_hash=emb.source_sha256_hash,
        embedding_checksum=emb.embedding_checksum,
        preprocessing_fingerprint=emb.preprocessing_fingerprint,
        crop_padding_ratio=emb.crop_padding_ratio,
        processing_status=emb.processing_status,
        processing_error=emb.processing_error,
        inference_device=emb.inference_device,
        inference_precision=emb.inference_precision,
        created_at=emb.created_at,
        updated_at=emb.updated_at,
        generated_at=emb.generated_at,
        vector=vector,
    )


def _serialize_region(reg: MediaRegion) -> MediaRegionOut:
    return MediaRegionOut(
        id=reg.id,
        parent_media_asset_id=reg.parent_media_asset_id,
        detection_run_id=reg.detection_run_id,
        region_type=reg.region_type,
        class_id=reg.class_id,
        class_label=reg.class_label,
        confidence=reg.confidence,
        bbox_xyxy=[reg.x1, reg.y1, reg.x2, reg.y2],
        normalized_bbox_xyxy=[
            reg.normalized_x1,
            reg.normalized_y1,
            reg.normalized_x2,
            reg.normalized_y2,
        ],
        area_pixels=reg.area_pixels,
        source_width=reg.source_width,
        source_height=reg.source_height,
        region_fingerprint=reg.region_fingerprint,
        created_at=reg.created_at,
        embeddings=[_serialize_region_embedding(e) for e in reg.embeddings],
    )


@detectors_router.get(
    "",
    response_model=SuccessResponse[DetectorsListData],
    summary="List registered and configured local object detectors",
)
def list_detectors(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DetectorsListData]:
    """Inspect local object-detector provenance, license, and artifact availability."""
    service = _detection_service(request, session)
    entries = [
        DetectorSummaryOut.model_validate(item)
        for item in service.list_registered_and_approved_detectors()
    ]
    return SuccessResponse(
        request_id=_request_id(request),
        data=DetectorsListData(items=entries, total=len(entries)),
    )


# Register static /detect/batch BEFORE /{media_id}/detect to avoid route capture ambiguities.
@media_detection_router.post(
    "/detect/batch",
    response_model=SuccessResponse[BatchDetectData],
    summary="Run bounded batch object detection on a dataset or media selection",
)
def detect_media_batch(
    request: Request,
    payload: BatchDetectRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[BatchDetectData]:
    """Detect objects across ready image assets within a worker thread and record ProcessingJob."""
    req = payload or BatchDetectRequest()
    service = _detection_service(request, session)
    summary = service.detect_dataset_or_media(
        dataset_id=req.dataset_id,
        media_ids=req.media_ids,
        limit=req.limit,
        detector_id=req.detector_id,
        confidence_threshold=req.confidence_threshold,
        iou_threshold=req.iou_threshold,
        max_detections=req.max_detections,
        force=req.force,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=BatchDetectData(
            job_id=summary.job.id,
            job_status=summary.job.status,
            detector_model_id=summary.detector_model.id,
            total_items=summary.job.total_items,
            processed_items=summary.job.processed_items,
            newly_detected=summary.newly_detected,
            reused_existing=summary.reused_existing,
            failed_items=summary.failed_items,
            total_regions=summary.total_regions,
            errors=summary.errors,
        ),
    )


@media_detection_router.post(
    "/{media_id}/detect",
    response_model=SuccessResponse[DetectMediaData],
    summary="Detect objects and store canonical region coordinates for a media asset",
)
def detect_media(
    media_id: str,
    request: Request,
    payload: DetectMediaRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[DetectMediaData]:
    """Execute local object detection cleanly inside FastAPI's worker threadpool."""
    req = payload or DetectMediaRequest()
    service = _detection_service(request, session)
    res = service.detect_media_asset(
        media_id,
        detector_id=req.detector_id,
        model_identifier=req.model_identifier,
        model_revision=req.model_revision,
        confidence_threshold=req.confidence_threshold,
        iou_threshold=req.iou_threshold,
        max_detections=req.max_detections,
        force=req.force,
        device_preference=req.device_preference,
        precision_preference=req.precision_preference,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=DetectMediaData(
            run_id=res.run.id,
            media_asset_id=media_id,
            detector_model_id=res.detector_model.id,
            detector_identifier=res.detector_model.model_identifier,
            detector_revision=res.detector_model.model_revision,
            processing_status=res.run.processing_status,
            detection_count=res.run.detection_count,
            reused=res.reused,
            duration_ms=res.duration_ms,
            regions=[_serialize_region(reg) for reg in res.regions],
        ),
    )


@media_detection_router.get(
    "/{media_id}/regions",
    response_model=SuccessResponse[MediaRegionsListData],
    summary="List detected regions stored for a media asset",
)
def list_media_regions(
    media_id: str,
    request: Request,
    class_label: str | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaRegionsListData]:
    """Return canonical bounding boxes and region metadata for one asset."""
    service = _detection_service(request, session)
    rows = service.list_media_regions(
        media_id,
        class_label=class_label,
        min_confidence=min_confidence,
    )
    serialized = [_serialize_region(reg) for reg in rows]
    return SuccessResponse(
        request_id=_request_id(request),
        data=MediaRegionsListData(
            media_asset_id=media_id,
            total=len(serialized),
            items=serialized,
        ),
    )


# Register static /embeddings/batch BEFORE /{region_id} routes.
@regions_router.post(
    "/embeddings/batch",
    response_model=SuccessResponse[BatchRegionEmbeddingData],
    summary="Generate CLIP embeddings in bounded batches across detected regions",
)
def encode_regions_batch(
    request: Request,
    payload: BatchRegionEmbeddingRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[BatchRegionEmbeddingData]:
    """Extract cropped regions in memory and store Float32 CLIP region embeddings."""
    req = payload or BatchRegionEmbeddingRequest()
    service = _detection_service(request, session)
    summary = service.encode_regions_batch(
        dataset_id=req.dataset_id,
        media_ids=req.media_ids,
        region_ids=req.region_ids,
        limit=req.limit,
        batch_size=req.batch_size,
        regenerate=req.regenerate,
        model_id=req.model_id,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=BatchRegionEmbeddingData(
            job_id=summary.job.id,
            job_status=summary.job.status,
            model_id=summary.model.id,
            model_identifier=summary.model.model_identifier,
            model_revision=summary.model.model_revision,
            total_items=summary.job.total_items,
            processed_items=summary.job.processed_items,
            newly_generated=summary.newly_generated,
            skipped_existing=summary.skipped_existing,
            failed_items=summary.failed_items,
            errors=summary.errors,
        ),
    )


@regions_router.get(
    "/{region_id}",
    response_model=SuccessResponse[MediaRegionOut],
    summary="Inspect a single detected media region",
)
def get_region(
    region_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaRegionOut]:
    """Retrieve canonical coordinates, provenance, and embeddings for one region."""
    service = _detection_service(request, session)
    region = service.get_region(region_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_region(region),
    )


@regions_router.post(
    "/{region_id}/embed",
    response_model=SuccessResponse[EncodeRegionData],
    summary="Generate and persist a CLIP embedding for a detected region",
)
def embed_region(
    region_id: str,
    request: Request,
    payload: EncodeRegionRequest | None = Body(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[EncodeRegionData]:
    """Crop region from parent asset and store normalized Float32 CLIP embedding."""
    req = payload or EncodeRegionRequest()
    service = _detection_service(request, session)
    res = service.encode_region(
        region_id,
        model_id=req.model_id,
        model_identifier=req.model_identifier,
        model_revision=req.model_revision,
        force=req.force,
        device_preference=req.device_preference,
        precision_preference=req.precision_preference,
        return_vector=req.include_vector,
    )
    vec = [float(x) for x in res.vector.tolist()] if res.vector is not None else None
    return SuccessResponse(
        request_id=_request_id(request),
        data=EncodeRegionData(
            embedding=_serialize_region_embedding(res.embedding, vector=vec),
            reused=res.reused,
            inference_ms=res.inference_ms,
        ),
    )
