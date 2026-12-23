"""Versioned API endpoints for local video ingestion, processing, frames, segments, and search."""

from __future__ import annotations

import anyio
from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.models import (
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
    VideoProcessingRun,
    VideoSegment,
)
from backend.app.database.session import get_db_session
from backend.app.modules.media.router import serialize_media_asset
from backend.app.modules.media.service import MediaService
from backend.app.modules.video.search_service import (
    VideoSearchBundle,
    VideoSearchFilterParams,
    VideoSearchService,
)
from backend.app.modules.video.service import VideoIntelligenceService
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.media import DatasetSplitType, MediaUploadData
from backend.app.schemas.video import (
    BatchVideoFrameEmbeddingsData,
    BatchVideoFrameEmbeddingsRequest,
    VideoAggregateHitOut,
    VideoCompositionalSearchRequest,
    VideoFrameDetailOut,
    VideoFrameEmbeddingSummaryOut,
    VideoFrameHitOut,
    VideoFrameOut,
    VideoFrameSearchRequest,
    VideoFramesListData,
    VideoImageSearchRequest,
    VideoMetadataEnvelope,
    VideoMetadataOut,
    VideoProcessingRunOut,
    VideoProcessRequest,
    VideoProcessResponseData,
    VideoScoreAggregationLiteral,
    VideoSearchDomainLiteral,
    VideoSearchFiltersIn,
    VideoSearchResponseData,
    VideoSegmentHitOut,
    VideoSegmentOut,
    VideoSegmentsListData,
    VideoTemporalIntervalHitOut,
    VideoTextSearchRequest,
)
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from ml.video.temporal import TemporalIntervalMatch

video_media_router = APIRouter(prefix="/v1/media", tags=["Videos"])
video_frames_router = APIRouter(prefix="/v1/video", tags=["VideoFrames"])
video_search_router = APIRouter(prefix="/v1/search/video", tags=["VideoSearch"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _media_service(request: Request, session: Session) -> MediaService:
    return MediaService(
        session,
        request.app.state.settings,
        request.app.state.storage_paths,
    )


def _video_service(request: Request, session: Session) -> VideoIntelligenceService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    return VideoIntelligenceService(session, settings, storage_paths, encoder_registry)


def _video_search_service(request: Request, session: Session) -> VideoSearchService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    index_registry: LoadedIndexRegistry = request.app.state.index_registry
    return VideoSearchService(
        session,
        settings,
        storage_paths,
        encoder_registry,
        index_registry,
    )


def _serialize_video_metadata(meta: VideoMetadata) -> VideoMetadataOut:
    return VideoMetadataOut(
        id=meta.id,
        media_asset_id=meta.media_asset_id,
        duration_ms=meta.duration_ms,
        width=meta.width,
        height=meta.height,
        video_codec=meta.video_codec,
        container_format=meta.container_format,
        average_frame_rate=meta.average_frame_rate,
        nominal_frame_rate=meta.nominal_frame_rate,
        time_base=meta.time_base,
        start_time_ms=meta.start_time_ms,
        has_audio=meta.has_audio,
        rotation=meta.rotation,
        is_variable_frame_rate=meta.is_variable_frame_rate,
        created_at=meta.created_at,
        updated_at=meta.updated_at,
    )


def _serialize_run(run: VideoProcessingRun) -> VideoProcessingRunOut:
    return VideoProcessingRunOut(
        id=run.id,
        media_asset_id=run.media_asset_id,
        source_checksum=run.source_checksum,
        sampling_strategy=run.sampling_strategy,
        sampling_config_fingerprint=run.sampling_config_fingerprint,
        sampling_interval_ms=run.sampling_interval_ms,
        maximum_frames=run.maximum_frames,
        scene_threshold=run.scene_threshold,
        segment_window_ms=run.segment_window_ms,
        segment_stride_ms=run.segment_stride_ms,
        processing_status=run.processing_status,
        total_frames=run.total_frames,
        processed_frames=run.processed_frames,
        failed_frames=run.failed_frames,
        error_summary=run.error_summary,
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


def _playback_with_t(media_id: str, timestamp_ms: int) -> str:
    return f"/v1/media/{media_id}/content#t={max(0, timestamp_ms) / 1000.0:.3f}"


def _playback_with_range(media_id: str, start_ms: int, end_ms: int) -> str:
    s = max(0, start_ms) / 1000.0
    e = max(start_ms, end_ms) / 1000.0
    return f"/v1/media/{media_id}/content#t={s:.3f},{e:.3f}"


def _serialize_frame(frame: VideoFrame) -> VideoFrameOut:
    ready_embs = [e for e in frame.embeddings if e.processing_status == "ready"]
    return VideoFrameOut(
        id=frame.id,
        media_asset_id=frame.media_asset_id,
        processing_run_id=frame.processing_run_id,
        frame_number=frame.frame_number,
        timestamp_ms=frame.timestamp_ms,
        timestamp_seconds=round(frame.timestamp_ms / 1000.0, 3),
        width=frame.width,
        height=frame.height,
        thumbnail_relative_path=frame.thumbnail_relative_path,
        thumbnail_url=(
            f"/v1/video/frames/{frame.id}/thumbnail" if frame.thumbnail_relative_path else None
        ),
        playback_url_with_timestamp=_playback_with_t(frame.media_asset_id, frame.timestamp_ms),
        frame_fingerprint=frame.frame_fingerprint,
        embedding_ready=bool(ready_embs),
        embedding_id=ready_embs[0].id if ready_embs else None,
        created_at=frame.created_at,
    )


def _serialize_frame_embedding(emb: VideoFrameEmbedding) -> VideoFrameEmbeddingSummaryOut:
    return VideoFrameEmbeddingSummaryOut(
        id=emb.id,
        video_frame_id=emb.video_frame_id,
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
        processing_status=emb.processing_status,
        inference_device=emb.inference_device,
        inference_precision=emb.inference_precision,
        created_at=emb.created_at,
        generated_at=emb.generated_at,
    )


def _serialize_segment(seg: VideoSegment) -> VideoSegmentOut:
    ready_embs = [e for e in seg.embeddings if e.processing_status == "ready"]
    return VideoSegmentOut(
        id=seg.id,
        media_asset_id=seg.media_asset_id,
        processing_run_id=seg.processing_run_id,
        segment_index=seg.segment_index,
        start_timestamp_ms=seg.start_timestamp_ms,
        end_timestamp_ms=seg.end_timestamp_ms,
        duration_ms=max(0, seg.end_timestamp_ms - seg.start_timestamp_ms),
        segment_strategy=seg.segment_strategy,
        frame_count=seg.frame_count,
        segment_fingerprint=seg.segment_fingerprint,
        playback_url_with_range=_playback_with_range(
            seg.media_asset_id, seg.start_timestamp_ms, seg.end_timestamp_ms
        ),
        embedding_ready=bool(ready_embs),
        embedding_id=ready_embs[0].id if ready_embs else None,
        created_at=seg.created_at,
    )


def _convert_filters(filters: VideoSearchFiltersIn | None) -> VideoSearchFilterParams:
    if filters is None:
        return VideoSearchFilterParams()
    return VideoSearchFilterParams(
        dataset_id=filters.dataset_id,
        split=filters.split,
        source_type=filters.source_type,
        video_codec=filters.video_codec,
        container_format=filters.container_format,
        has_audio=filters.has_audio,
        min_duration_ms=filters.min_duration_ms,
        max_duration_ms=filters.max_duration_ms,
        min_width=filters.min_width,
        max_width=filters.max_width,
        min_height=filters.min_height,
        max_height=filters.max_height,
        min_timestamp_ms=filters.min_timestamp_ms,
        max_timestamp_ms=filters.max_timestamp_ms,
        target_media_id=filters.media_id,
        created_after=filters.created_after,
        created_before=filters.created_before,
    )


def _serialize_interval(rank: int, iv: TemporalIntervalMatch) -> VideoTemporalIntervalHitOut:
    return VideoTemporalIntervalHitOut(
        rank=rank,
        media_id=iv.media_asset_id,
        start_timestamp_ms=iv.start_timestamp_ms,
        end_timestamp_ms=iv.end_timestamp_ms,
        peak_timestamp_ms=iv.peak_timestamp_ms,
        frame_count=iv.frame_count,
        max_similarity=iv.max_similarity,
        mean_similarity=iv.mean_similarity,
        smoothed_peak_similarity=iv.smoothed_peak_similarity,
        matching_frame_ids=list(iv.matching_frame_ids),
        matching_timestamps_ms=list(iv.matching_timestamps_ms),
        playback_url_with_range=_playback_with_range(
            iv.media_asset_id, iv.start_timestamp_ms, iv.end_timestamp_ms
        ),
    )


def _serialize_video_search_bundle(bundle: VideoSearchBundle) -> VideoSearchResponseData:
    frame_hits_out = [
        VideoFrameHitOut(
            rank=fh.rank,
            frame_id=fh.frame.id,
            media_id=fh.asset.id,
            vector_id=fh.vector_id,
            frame_number=fh.frame.frame_number,
            timestamp_ms=fh.frame.timestamp_ms,
            timestamp_seconds=round(fh.frame.timestamp_ms / 1000.0, 3),
            similarity_score=fh.similarity_score,
            width=fh.frame.width,
            height=fh.frame.height,
            thumbnail_url=(
                f"/v1/video/frames/{fh.frame.id}/thumbnail"
                if fh.frame.thumbnail_relative_path
                else None
            ),
            video_content_url=f"/v1/media/{fh.asset.id}/content",
            playback_url_with_timestamp=_playback_with_t(fh.asset.id, fh.frame.timestamp_ms),
        )
        for fh in bundle.frame_hits
    ]
    interval_hits_out = [
        _serialize_interval(idx, iv) for idx, iv in enumerate(bundle.interval_hits, start=1)
    ]
    segment_hits_out = [
        VideoSegmentHitOut(
            rank=sh.rank,
            segment_id=sh.segment.id,
            media_id=sh.asset.id,
            vector_id=sh.vector_id,
            segment_index=sh.segment.segment_index,
            start_timestamp_ms=sh.segment.start_timestamp_ms,
            end_timestamp_ms=sh.segment.end_timestamp_ms,
            frame_count=sh.segment.frame_count,
            aggregation_strategy=sh.aggregation_strategy,
            similarity_score=sh.similarity_score,
            playback_url_with_range=_playback_with_range(
                sh.asset.id, sh.segment.start_timestamp_ms, sh.segment.end_timestamp_ms
            ),
        )
        for sh in bundle.segment_hits
    ]
    video_hits_out = [
        VideoAggregateHitOut(
            rank=vh.rank,
            media_id=vh.asset.id,
            original_filename=vh.asset.original_filename,
            similarity_score=vh.similarity_score,
            max_frame_score=vh.max_frame_score,
            top_k_frame_score=vh.top_k_frame_score,
            mean_frame_score=vh.mean_frame_score,
            best_segment_score=vh.best_segment_score,
            best_timestamp_ms=vh.best_frame.timestamp_ms if vh.best_frame else None,
            best_frame_id=vh.best_frame.id if vh.best_frame else None,
            best_frame_thumbnail_url=(
                f"/v1/video/frames/{vh.best_frame.id}/thumbnail"
                if vh.best_frame and vh.best_frame.thumbnail_relative_path
                else None
            ),
            video_thumbnail_url=(
                f"/v1/media/{vh.asset.id}/thumbnail" if vh.asset.thumbnail_path else None
            ),
            playback_url=f"/v1/media/{vh.asset.id}/content",
            playback_url_with_timestamp=(
                _playback_with_t(vh.asset.id, vh.best_frame.timestamp_ms)
                if vh.best_frame
                else f"/v1/media/{vh.asset.id}/content"
            ),
            matching_frame_count=vh.matching_frame_count,
            duration_ms=vh.video_metadata.duration_ms
            if vh.video_metadata
            else (vh.asset.duration_ms or 0),
            width=vh.asset.width,
            height=vh.asset.height,
            video_codec=vh.video_metadata.video_codec if vh.video_metadata else None,
            container_format=vh.video_metadata.container_format if vh.video_metadata else None,
            has_audio=vh.video_metadata.has_audio if vh.video_metadata else None,
            localized_intervals=[
                _serialize_interval(i, iv) for i, iv in enumerate(vh.localized_intervals, start=1)
            ],
            dataset_memberships=vh.dataset_memberships,
        )
        for vh in bundle.video_hits
    ]

    return VideoSearchResponseData(
        query_mode=bundle.query_mode,
        query_text=bundle.query_text,
        reference_media_id=bundle.reference_media_id,
        reference_frame_id=bundle.reference_frame_id,
        applied_image_weight=bundle.applied_image_weight,
        applied_text_weight=bundle.applied_text_weight,
        search_domain=bundle.search_domain,
        score_aggregation=bundle.score_aggregation,
        model_id=bundle.model_id,
        model_identifier=bundle.model_identifier,
        model_revision=bundle.model_revision,
        frame_index_id=bundle.frame_index.id if bundle.frame_index else None,
        frame_index_name=bundle.frame_index.index_name if bundle.frame_index else None,
        frame_backend_type=bundle.frame_index.backend_type if bundle.frame_index else None,
        segment_index_id=bundle.segment_index.id if bundle.segment_index else None,
        segment_index_name=bundle.segment_index.index_name if bundle.segment_index else None,
        segment_backend_type=bundle.segment_index.backend_type if bundle.segment_index else None,
        eligible_frame_vectors=bundle.eligible_frame_vectors,
        eligible_segment_vectors=bundle.eligible_segment_vectors,
        top_k=bundle.top_k,
        token_count=bundle.token_count,
        truncated=bundle.truncated,
        encode_ms=round(bundle.encode_ms, 3),
        search_ms=round(bundle.search_ms, 3),
        grouping_ms=round(bundle.grouping_ms, 3),
        total_ms=round(bundle.total_ms, 3),
        limitations=bundle.limitations,
        video_hits=video_hits_out,
        frame_hits=frame_hits_out,
        interval_hits=interval_hits_out,
        segment_hits=segment_hits_out,
    )


# ------------------------------------------------------------------
# Video Media Lifecycle Routes
# ------------------------------------------------------------------
@video_media_router.post(
    "/video/upload",
    response_model=SuccessResponse[MediaUploadData],
    summary="Upload and ingest a local video file (MP4, MOV, WebM, MKV)",
)
async def upload_video(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    source_reference: str | None = Form(default=None),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitType = Form(default="unspecified"),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaUploadData]:
    """Stream, FFprobe-validate, SHA-256 deduplicate, store, and thumbnail an uploaded video."""
    service = _media_service(request, session)
    try:
        result = await service.ingest_video_upload(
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


@video_media_router.get(
    "/{media_id}/video/metadata",
    response_model=SuccessResponse[VideoMetadataEnvelope],
    summary="Get FFprobe technical metadata and latest processing run for a video",
)
def get_video_metadata(
    media_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoMetadataEnvelope]:
    service = _video_service(request, session)
    asset, meta, latest_run = service.get_video_metadata(media_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=VideoMetadataEnvelope(
            asset=serialize_media_asset(asset),
            video_metadata=_serialize_video_metadata(meta),
            latest_run=_serialize_run(latest_run) if latest_run else None,
        ),
    )


@video_media_router.post(
    "/{media_id}/video/process",
    response_model=SuccessResponse[VideoProcessResponseData],
    summary="Extract sampled frames, thumbnails, segments, and CLIP embeddings for a video",
)
async def process_video(
    media_id: str,
    request: Request,
    payload: VideoProcessRequest = Body(default_factory=VideoProcessRequest),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoProcessResponseData]:
    service = _video_service(request, session)
    result = await anyio.to_thread.run_sync(
        lambda: service.process_video(
            media_id,
            strategy=payload.strategy,
            interval_ms=payload.interval_ms,
            max_frames=payload.max_frames,
            start_ms=payload.start_ms,
            end_ms=payload.end_ms,
            scene_threshold=payload.scene_threshold,
            max_extract_width=payload.max_extract_width,
            max_extract_height=payload.max_extract_height,
            segment_window_ms=payload.segment_window_ms,
            segment_stride_ms=payload.segment_stride_ms,
            generate_embeddings=payload.generate_embeddings,
            generate_segment_embeddings=payload.generate_segment_embeddings,
            force_reprocess=payload.force_reprocess,
            model_id=payload.model_id,
        )
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=VideoProcessResponseData(
            run=_serialize_run(result.run),
            reused=result.reused,
            frames_extracted=result.frames_extracted,
            segments_created=result.segments_created,
            frame_embeddings_generated=result.frame_embeddings_generated,
            frame_embeddings_reused=result.frame_embeddings_reused,
            segment_embeddings_generated=result.segment_embeddings_generated,
            segment_embeddings_reused=result.segment_embeddings_reused,
            elapsed_ms=round(result.elapsed_ms, 3),
        ),
    )


@video_media_router.get(
    "/{media_id}/video/frames",
    response_model=SuccessResponse[VideoFramesListData],
    summary="List sampled VideoFrame records for a video asset",
)
def list_video_frames(
    media_id: str,
    request: Request,
    processing_run_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoFramesListData]:
    service = _video_service(request, session)
    items, total = service.list_frames(
        media_id,
        processing_run_id=processing_run_id,
        limit=limit,
        offset=offset,
    )
    eff_run_id = processing_run_id or (items[0].processing_run_id if items else None)
    return SuccessResponse(
        request_id=_request_id(request),
        data=VideoFramesListData(
            media_id=media_id,
            processing_run_id=eff_run_id,
            items=[_serialize_frame(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
        ),
    )


@video_media_router.get(
    "/{media_id}/video/segments",
    response_model=SuccessResponse[VideoSegmentsListData],
    summary="List temporal VideoSegment windows for a video asset",
)
def list_video_segments(
    media_id: str,
    request: Request,
    processing_run_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSegmentsListData]:
    service = _video_service(request, session)
    items, total = service.list_segments(
        media_id,
        processing_run_id=processing_run_id,
        limit=limit,
        offset=offset,
    )
    eff_run_id = processing_run_id or (items[0].processing_run_id if items else None)
    return SuccessResponse(
        request_id=_request_id(request),
        data=VideoSegmentsListData(
            media_id=media_id,
            processing_run_id=eff_run_id,
            items=[_serialize_segment(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
        ),
    )


# ------------------------------------------------------------------
# Frame Inspection & Batch Frame/Segment Embeddings
# ------------------------------------------------------------------
@video_frames_router.get(
    "/frames/{frame_id}",
    response_model=SuccessResponse[VideoFrameDetailOut],
    summary="Get detailed metadata and playback reference for a sampled VideoFrame",
)
def get_video_frame(
    frame_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoFrameDetailOut]:
    service = _video_service(request, session)
    frame = service.get_frame_detail(frame_id)
    meta = service.repo.get_video_metadata(frame.media_asset_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=VideoFrameDetailOut(
            frame=_serialize_frame(frame),
            video_asset=serialize_media_asset(frame.media_asset),
            video_metadata=_serialize_video_metadata(meta) if meta else None,
            embeddings=[_serialize_frame_embedding(emb) for emb in frame.embeddings],
        ),
    )


@video_frames_router.get(
    "/frames/{frame_id}/thumbnail",
    summary="Serve generated preview thumbnail for a sampled VideoFrame",
)
def get_video_frame_thumbnail(
    frame_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> FileResponse:
    service = _video_service(request, session)
    _frame, thumb_path = service.resolve_frame_thumbnail_file(frame_id)
    media_type = "image/webp" if thumb_path.suffix.lower() == ".webp" else "image/jpeg"
    return FileResponse(
        path=thumb_path,
        media_type=media_type,
        filename=thumb_path.name,
        content_disposition_type="inline",
    )


@video_frames_router.post(
    "/frames/embeddings/batch",
    response_model=SuccessResponse[BatchVideoFrameEmbeddingsData],
    summary="Generate CLIP Float32 embeddings for sampled frames and pooled segments",
)
async def batch_encode_video_frames(
    request: Request,
    payload: BatchVideoFrameEmbeddingsRequest = Body(
        default_factory=BatchVideoFrameEmbeddingsRequest
    ),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[BatchVideoFrameEmbeddingsData]:
    service = _video_service(request, session)
    summary = await anyio.to_thread.run_sync(
        lambda: service.generate_frame_embeddings_batch(
            dataset_id=payload.dataset_id,
            media_ids=payload.media_ids,
            frame_ids=payload.frame_ids,
            limit=payload.limit,
            batch_size=payload.batch_size,
            regenerate=payload.regenerate,
            generate_segment_embeddings=payload.generate_segment_embeddings,
            model_id=payload.model_id,
        )
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=BatchVideoFrameEmbeddingsData(
            job_id=summary.job.id,
            status=summary.job.status,
            model_id=summary.model.id,
            total_frames=summary.job.total_items,
            processed_frames=summary.job.processed_items,
            newly_generated_frames=summary.newly_generated_frames,
            skipped_existing_frames=summary.skipped_existing_frames,
            failed_frames=summary.failed_frames,
            segment_embeddings_generated=summary.segment_embeddings_generated,
            segment_embeddings_reused=summary.segment_embeddings_reused,
            elapsed_ms=round(summary.elapsed_ms, 3),
            errors=summary.errors,
        ),
    )


# ------------------------------------------------------------------
# Semantic Video Search Routes
# ------------------------------------------------------------------
@video_search_router.post(
    "/text",
    response_model=SuccessResponse[VideoSearchResponseData],
    summary="Natural-language text-to-video and temporal moment localization search",
)
async def search_video_by_text(
    request: Request,
    payload: VideoTextSearchRequest,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSearchResponseData]:
    service = _video_search_service(request, session)
    bundle = await anyio.to_thread.run_sync(
        lambda: service.search_by_text(
            payload.query,
            frame_index_id=payload.frame_index_id,
            segment_index_id=payload.segment_index_id,
            search_domain=payload.search_domain,
            score_aggregation=payload.score_aggregation,
            top_k=payload.top_k,
            top_k_frames_agg=payload.top_k_frames_agg,
            min_score=payload.min_score,
            candidate_pool_size=payload.candidate_pool_size,
            max_gap_ms=payload.max_gap_ms,
            min_interval_frames=payload.min_interval_frames,
            smoothing_window=payload.smoothing_window,
            temporal_nms_iou=payload.temporal_nms_iou,
            truncate=payload.truncate,
            allow_stale=payload.allow_stale,
            filters=_convert_filters(payload.filters),
        )
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_video_search_bundle(bundle),
    )


@video_search_router.post(
    "/image",
    response_model=SuccessResponse[VideoSearchResponseData],
    summary="Indexed image-to-video semantic and timestamp retrieval",
)
async def search_video_by_image(
    request: Request,
    payload: VideoImageSearchRequest,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSearchResponseData]:
    service = _video_search_service(request, session)
    bundle = await anyio.to_thread.run_sync(
        lambda: service.search_by_image(
            payload.media_id,
            frame_index_id=payload.frame_index_id,
            segment_index_id=payload.segment_index_id,
            search_domain=payload.search_domain,
            score_aggregation=payload.score_aggregation,
            top_k=payload.top_k,
            top_k_frames_agg=payload.top_k_frames_agg,
            min_score=payload.min_score,
            candidate_pool_size=payload.candidate_pool_size,
            max_gap_ms=payload.max_gap_ms,
            min_interval_frames=payload.min_interval_frames,
            smoothing_window=payload.smoothing_window,
            temporal_nms_iou=payload.temporal_nms_iou,
            generate_embedding_if_missing=payload.generate_embedding_if_missing,
            allow_stale=payload.allow_stale,
            filters=_convert_filters(payload.filters),
        )
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_video_search_bundle(bundle),
    )


@video_search_router.post(
    "/image/upload",
    response_model=SuccessResponse[VideoSearchResponseData],
    summary="Temporary uploaded image-to-video search without retaining the query image",
)
async def search_video_by_uploaded_image(
    request: Request,
    file: UploadFile = File(...),
    frame_index_id: str | None = Form(default=None),
    segment_index_id: str | None = Form(default=None),
    search_domain: VideoSearchDomainLiteral = Form(default="video_frame"),
    score_aggregation: VideoScoreAggregationLiteral | None = Form(default=None),
    top_k: int | None = Form(default=None),
    min_score: float | None = Form(default=None),
    allow_stale: bool = Form(default=False),
    dataset_id: str | None = Form(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSearchResponseData]:
    service = _video_search_service(request, session)
    try:
        bundle = await service.search_by_uploaded_image(
            file,
            filename=file.filename,
            content_type=file.content_type,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            min_score=min_score,
            allow_stale=allow_stale,
            filters=VideoSearchFilterParams(dataset_id=dataset_id) if dataset_id else None,
        )
    finally:
        await file.close()

    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_video_search_bundle(bundle),
    )


@video_search_router.post(
    "/frame/{frame_id}",
    response_model=SuccessResponse[VideoSearchResponseData],
    summary="Video-frame-to-video-frame semantic and temporal search",
)
async def search_video_by_frame(
    frame_id: str,
    request: Request,
    payload: VideoFrameSearchRequest = Body(default_factory=VideoFrameSearchRequest),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSearchResponseData]:
    service = _video_search_service(request, session)
    bundle = await anyio.to_thread.run_sync(
        lambda: service.search_by_frame(
            frame_id,
            frame_index_id=payload.frame_index_id,
            segment_index_id=payload.segment_index_id,
            search_domain=payload.search_domain,
            score_aggregation=payload.score_aggregation,
            top_k=payload.top_k,
            top_k_frames_agg=payload.top_k_frames_agg,
            min_score=payload.min_score,
            candidate_pool_size=payload.candidate_pool_size,
            max_gap_ms=payload.max_gap_ms,
            min_interval_frames=payload.min_interval_frames,
            smoothing_window=payload.smoothing_window,
            temporal_nms_iou=payload.temporal_nms_iou,
            exclude_query_frame=payload.exclude_query_frame,
            exclude_same_video=payload.exclude_same_video,
            generate_embedding_if_missing=payload.generate_embedding_if_missing,
            allow_stale=payload.allow_stale,
            filters=_convert_filters(payload.filters),
        )
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_video_search_bundle(bundle),
    )


@video_search_router.post(
    "/compositional",
    response_model=SuccessResponse[VideoSearchResponseData],
    summary="Weighted image/frame + text compositional search over indexed videos",
)
async def search_video_compositional(
    request: Request,
    payload: VideoCompositionalSearchRequest,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSearchResponseData]:
    service = _video_search_service(request, session)
    bundle = await anyio.to_thread.run_sync(
        lambda: service.search_compositional(
            reference_media_id=payload.reference_media_id,
            reference_frame_id=payload.reference_frame_id,
            query_text=payload.query_text,
            image_weight=payload.image_weight,
            text_weight=payload.text_weight,
            truncate=payload.truncate,
            exclude_reference_video=payload.exclude_reference_video,
            frame_index_id=payload.frame_index_id,
            segment_index_id=payload.segment_index_id,
            search_domain=payload.search_domain,
            score_aggregation=payload.score_aggregation,
            top_k=payload.top_k,
            top_k_frames_agg=payload.top_k_frames_agg,
            min_score=payload.min_score,
            candidate_pool_size=payload.candidate_pool_size,
            max_gap_ms=payload.max_gap_ms,
            min_interval_frames=payload.min_interval_frames,
            smoothing_window=payload.smoothing_window,
            temporal_nms_iou=payload.temporal_nms_iou,
            allow_stale=payload.allow_stale,
            filters=_convert_filters(payload.filters),
        )
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_video_search_bundle(bundle),
    )


@video_search_router.post(
    "/compositional/upload",
    response_model=SuccessResponse[VideoSearchResponseData],
    summary="Temporary uploaded image + text compositional search over indexed videos",
)
async def search_video_compositional_upload(
    request: Request,
    file: UploadFile = File(...),
    query_text: str | None = Form(default=None),
    image_weight: float | None = Form(default=None),
    text_weight: float | None = Form(default=None),
    truncate: bool = Form(default=False),
    frame_index_id: str | None = Form(default=None),
    segment_index_id: str | None = Form(default=None),
    search_domain: VideoSearchDomainLiteral = Form(default="video_frame"),
    score_aggregation: VideoScoreAggregationLiteral | None = Form(default=None),
    top_k: int | None = Form(default=None),
    min_score: float | None = Form(default=None),
    allow_stale: bool = Form(default=False),
    dataset_id: str | None = Form(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[VideoSearchResponseData]:
    service = _video_search_service(request, session)
    try:
        bundle = await service.search_compositional_upload(
            file,
            filename=file.filename,
            content_type=file.content_type,
            query_text=query_text,
            image_weight=image_weight,
            text_weight=text_weight,
            truncate=truncate,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            min_score=min_score,
            allow_stale=allow_stale,
            filters=VideoSearchFilterParams(dataset_id=dataset_id) if dataset_id else None,
        )
    finally:
        await file.close()

    return SuccessResponse(
        request_id=_request_id(request),
        data=_serialize_video_search_bundle(bundle),
    )
