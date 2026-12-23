"""Video semantic search, temporal interval localization, and multimodal video queries."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import IndexNotReadyError, NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import (
    MediaAsset,
    VectorIndex,
    VideoFrame,
    VideoMetadata,
    VideoSegment,
)
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.storage_service import AsyncReadableUpload, LocalMediaStorageService
from backend.app.modules.media.validation import validate_image_file, validate_precheck_metadata
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.repository import IndexRepository
from backend.app.modules.video.service import VideoIntelligenceService
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import decode_and_verify_image
from ml.retrieval.base import VectorIndexBackend
from ml.retrieval.composition import compose_weighted_embedding, validate_fusion_weight
from ml.retrieval.factory import LoadedIndexRegistry
from ml.retrieval.validation import validate_vectors_for_index
from ml.video.temporal import (
    FrameScoreObservation,
    ScoreAggregationStrategy,
    TemporalIntervalMatch,
    aggregate_video_scores,
    group_matching_frames_into_intervals,
)


@dataclass(frozen=True)
class VideoSearchFilterParams:
    """Validated metadata and timestamp filters for video search queries."""

    dataset_id: str | None = None
    split: str | None = None
    source_type: str | None = None
    video_codec: str | None = None
    container_format: str | None = None
    has_audio: bool | None = None
    min_duration_ms: int | None = None
    max_duration_ms: int | None = None
    min_width: int | None = None
    max_width: int | None = None
    min_height: int | None = None
    max_height: int | None = None
    min_timestamp_ms: int | None = None
    max_timestamp_ms: int | None = None
    target_media_id: str | None = None
    exclude_media_id: str | None = None
    exclude_frame_id: str | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None


@dataclass
class VideoFrameHitItem:
    """Ranked individual frame hit resolved from vector_index_entries."""

    rank: int
    frame: VideoFrame
    asset: MediaAsset
    similarity_score: float
    vector_id: int


@dataclass
class VideoSegmentHitItem:
    """Ranked pooled segment hit resolved from vector_index_entries."""

    rank: int
    segment: VideoSegment
    asset: MediaAsset
    aggregation_strategy: str
    similarity_score: float
    vector_id: int


@dataclass
class VideoAggregateHitItem:
    """Parent video ranked item aggregating frame, segment, and interval evidence."""

    rank: int
    asset: MediaAsset
    video_metadata: VideoMetadata | None
    similarity_score: float
    max_frame_score: float | None
    top_k_frame_score: float | None
    mean_frame_score: float | None
    best_segment_score: float | None
    best_frame: VideoFrame | None
    matching_frame_count: int
    localized_intervals: list[TemporalIntervalMatch]
    dataset_memberships: list[dict[str, str]]


@dataclass
class VideoSearchBundle:
    """Complete video search execution payload with timing and model/index provenance."""

    query_mode: str
    query_text: str | None
    reference_media_id: str | None
    reference_frame_id: str | None
    applied_image_weight: float | None
    applied_text_weight: float | None
    search_domain: str
    score_aggregation: str
    model_id: str
    model_identifier: str | None
    model_revision: str | None
    frame_index: VectorIndex | None
    segment_index: VectorIndex | None
    eligible_frame_vectors: int
    eligible_segment_vectors: int
    top_k: int
    token_count: int | None = None
    truncated: bool = False
    encode_ms: float = 0.0
    search_ms: float = 0.0
    grouping_ms: float = 0.0
    total_ms: float = 0.0
    limitations: list[str] = field(default_factory=list)
    video_hits: list[VideoAggregateHitItem] = field(default_factory=list)
    frame_hits: list[VideoFrameHitItem] = field(default_factory=list)
    interval_hits: list[TemporalIntervalMatch] = field(default_factory=list)
    segment_hits: list[VideoSegmentHitItem] = field(default_factory=list)


class VideoSearchService:
    """Executes text, image, frame, and compositional video retrieval with localization."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
        index_registry: LoadedIndexRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.index_registry = index_registry
        self.repo = IndexRepository(session)
        self.media_repo = MediaRepository(session)
        self.index_service = VectorIndexService(session, settings, storage_paths, index_registry)
        self.emb_service = EmbeddingService(session, settings, storage_paths, encoder_registry)
        self.video_service = VideoIntelligenceService(
            session, settings, storage_paths, encoder_registry
        )
        self.storage = LocalMediaStorageService(storage_paths)

    def _validate_top_k(self, top_k: int | None) -> int:
        effective = top_k if top_k is not None else self.settings.default_top_k
        if effective < 1:
            raise ValidationAppError("top_k must be at least 1.")
        if effective > self.settings.max_top_k:
            raise ValidationAppError(
                f"top_k exceeds configured maximum ({self.settings.max_top_k}).",
                details={"max_top_k": self.settings.max_top_k},
            )
        return effective

    def _resolve_domain_index(
        self,
        *,
        domain: str,
        explicit_index_id: str | None,
        default_name: str,
        dataset_id: str | None,
        allow_stale: bool,
        required: bool,
    ) -> tuple[VectorIndex | None, VectorIndexBackend | None]:
        row: VectorIndex | None = None
        if explicit_index_id is not None:
            row = self.index_service.get_index(explicit_index_id)
            if row.index_domain != domain:
                raise ValidationAppError(
                    f"Vector index '{row.index_name}' has index_domain='{row.index_domain}'; "
                    f"expected '{domain}'."
                )
        else:
            candidates = self.repo.list_indexes(index_domain=domain)
            if dataset_id is not None:
                for item in candidates:
                    if item.dataset_id == dataset_id and (
                        item.status == "ready" or (allow_stale and item.status == "stale")
                    ):
                        row = item
                        break
            if row is None:
                named = self.repo.get_index_by_name(default_name)
                if named is not None and named.index_domain == domain:
                    row = named
            if row is None:
                for item in candidates:
                    if item.status == "ready" or (allow_stale and item.status == "stale"):
                        row = item
                        break

        if row is None:
            if required:
                raise IndexNotReadyError(
                    f"No {domain} vector index is available. "
                    f"Create and build a '{domain}' index first."
                )
            return None, None

        if row.status not in {"ready", "stale"} or (row.status == "stale" and not allow_stale):
            if required:
                return row, self.index_service.load_active_backend(row, allow_stale=allow_stale)
            return None, None

        backend = self.index_service.load_active_backend(row, allow_stale=allow_stale)
        return row, backend

    def _resolve_indexes_for_request(
        self,
        *,
        search_domain: str,
        score_aggregation: str,
        frame_index_id: str | None,
        segment_index_id: str | None,
        filters: VideoSearchFilterParams,
        allow_stale: bool,
    ) -> tuple[
        VectorIndex | None,
        VectorIndexBackend | None,
        VectorIndex | None,
        VectorIndexBackend | None,
        str,
    ]:
        need_frame = search_domain in {"video_frame", "combined"} or score_aggregation in {
            "max_frame",
            "top_k_mean",
            "mean_frame",
            "combined",
        }
        need_segment = search_domain in {"video_segment", "combined"} or score_aggregation in {
            "segment",
            "combined",
        }

        if need_frame:
            frame_row, frame_backend = self._resolve_domain_index(
                domain="video_frame",
                explicit_index_id=frame_index_id,
                default_name=self.settings.default_video_frame_index_name,
                dataset_id=filters.dataset_id,
                allow_stale=allow_stale,
                required=True,
            )
        else:
            frame_row, frame_backend = None, None

        if need_segment:
            segment_row, segment_backend = self._resolve_domain_index(
                domain="video_segment",
                explicit_index_id=segment_index_id,
                default_name=self.settings.default_video_segment_index_name,
                dataset_id=filters.dataset_id,
                allow_stale=allow_stale,
                required=(search_domain == "video_segment" or score_aggregation == "segment"),
            )
        else:
            segment_row, segment_backend = None, None

        if (
            frame_row is not None
            and segment_row is not None
            and frame_row.model_id != segment_row.model_id
        ):
            raise ValidationAppError(
                "video_frame and video_segment indexes must share the same MLModel provenance."
            )

        primary_model_id = (
            frame_row.model_id
            if frame_row is not None
            else (segment_row.model_id if segment_row is not None else "")
        )
        return frame_row, frame_backend, segment_row, segment_backend, primary_model_id

    def _run_video_retrieval(
        self,
        *,
        query_mode: str,
        query_vector: np.ndarray,
        model_id: str,
        frame_index: VectorIndex | None,
        frame_backend: VectorIndexBackend | None,
        segment_index: VectorIndex | None,
        segment_backend: VectorIndexBackend | None,
        search_domain: str,
        score_aggregation: str,
        top_k: int,
        top_k_frames_agg: int,
        min_score: float | None,
        candidate_pool_size: int,
        max_gap_ms: int,
        min_interval_frames: int,
        smoothing_window: int,
        temporal_nms_iou: float | None,
        filters: VideoSearchFilterParams,
        query_text: str | None = None,
        reference_media_id: str | None = None,
        reference_frame_id: str | None = None,
        applied_image_weight: float | None = None,
        applied_text_weight: float | None = None,
        token_count: int | None = None,
        truncated: bool = False,
        encode_ms: float = 0.0,
        limitations: list[str] | None = None,
    ) -> VideoSearchBundle:
        ref_row = frame_index or segment_index
        assert ref_row is not None

        validated_query = validate_vectors_for_index(
            query_vector,
            expected_dim=ref_row.embedding_dimension,
            allow_batch=False,
        )

        search_t0 = time.perf_counter()
        frame_hits: list[VideoFrameHitItem] = []
        frame_obs_by_video: dict[str, list[FrameScoreObservation]] = {}
        eligible_frame_count = 0

        if frame_index is not None and frame_backend is not None:
            eligible_frame_ids = self.repo.find_eligible_video_frame_vector_ids(
                frame_index.id,
                index_dataset_id=frame_index.dataset_id,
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
                target_media_id=filters.target_media_id,
                exclude_media_id=filters.exclude_media_id,
                exclude_frame_id=filters.exclude_frame_id,
                created_after=filters.created_after,
                created_before=filters.created_before,
            )
            eligible_frame_count = len(eligible_frame_ids)
            if eligible_frame_ids:
                pool_k = min(
                    max(candidate_pool_size, top_k * 10),
                    eligible_frame_count,
                )
                raw_frame_hits = frame_backend.search(
                    validated_query,
                    top_k=pool_k,
                    allowed_vector_ids=eligible_frame_ids,
                )
                if min_score is not None:
                    raw_frame_hits = [h for h in raw_frame_hits if h.score >= min_score]

                frame_map = self.repo.get_video_frame_entries_by_vector_ids(
                    frame_index.id,
                    [h.vector_id for h in raw_frame_hits],
                )
                for rank_idx, hit in enumerate(raw_frame_hits, start=1):
                    resolved = frame_map.get(hit.vector_id)
                    if resolved is None:
                        continue
                    _entry, frame, asset, _emb, _meta = resolved
                    frame_hits.append(
                        VideoFrameHitItem(
                            rank=rank_idx,
                            frame=frame,
                            asset=asset,
                            similarity_score=float(hit.score),
                            vector_id=int(hit.vector_id),
                        )
                    )
                    frame_obs_by_video.setdefault(asset.id, []).append(
                        FrameScoreObservation(
                            frame_id=frame.id,
                            media_asset_id=asset.id,
                            timestamp_ms=frame.timestamp_ms,
                            similarity_score=float(hit.score),
                            vector_id=int(hit.vector_id),
                            frame_number=frame.frame_number,
                        )
                    )

        segment_hits: list[VideoSegmentHitItem] = []
        best_segment_by_video: dict[str, tuple[float, MediaAsset, VideoMetadata | None]] = {}
        eligible_seg_count = 0

        if segment_index is not None and segment_backend is not None:
            eligible_seg_ids = self.repo.find_eligible_video_segment_vector_ids(
                segment_index.id,
                index_dataset_id=segment_index.dataset_id,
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
                target_media_id=filters.target_media_id,
                exclude_media_id=filters.exclude_media_id,
                created_after=filters.created_after,
                created_before=filters.created_before,
            )
            eligible_seg_count = len(eligible_seg_ids)
            if eligible_seg_ids:
                seg_pool_k = min(
                    max(candidate_pool_size, top_k * 5),
                    eligible_seg_count,
                )
                raw_seg_hits = segment_backend.search(
                    validated_query,
                    top_k=seg_pool_k,
                    allowed_vector_ids=eligible_seg_ids,
                )
                if min_score is not None:
                    raw_seg_hits = [h for h in raw_seg_hits if h.score >= min_score]

                seg_map = self.repo.get_video_segment_entries_by_vector_ids(
                    segment_index.id,
                    [h.vector_id for h in raw_seg_hits],
                )
                for rank_idx, hit in enumerate(raw_seg_hits, start=1):
                    resolved_seg = seg_map.get(hit.vector_id)
                    if resolved_seg is None:
                        continue
                    _entry, seg, asset, seg_emb, meta = resolved_seg
                    segment_hits.append(
                        VideoSegmentHitItem(
                            rank=rank_idx,
                            segment=seg,
                            asset=asset,
                            aggregation_strategy=seg_emb.aggregation_strategy,
                            similarity_score=float(hit.score),
                            vector_id=int(hit.vector_id),
                        )
                    )
                    prev_best = best_segment_by_video.get(asset.id)
                    if prev_best is None or hit.score > prev_best[0]:
                        best_segment_by_video[asset.id] = (float(hit.score), asset, meta)

        search_ms = (time.perf_counter() - search_t0) * 1000.0
        group_t0 = time.perf_counter()

        all_obs = [obs for items in frame_obs_by_video.values() for obs in items]
        all_intervals = group_matching_frames_into_intervals(
            all_obs,
            max_gap_ms=max_gap_ms,
            min_frames=min_interval_frames,
            smoothing_window=smoothing_window,
            temporal_nms_iou=temporal_nms_iou,
        )
        intervals_by_video: dict[str, list[TemporalIntervalMatch]] = {}
        for iv in all_intervals:
            intervals_by_video.setdefault(iv.media_asset_id, []).append(iv)

        # Aggregate parent videos deterministically.
        candidate_video_ids = sorted(
            set(frame_obs_by_video.keys()) | set(best_segment_by_video.keys())
        )
        memberships_map = self.repo.fetch_dataset_memberships_map(candidate_video_ids)
        video_hits_unsorted: list[VideoAggregateHitItem] = []

        # Quick lookup for frame ORM objects & VideoMetadata
        frame_obj_by_id: dict[str, tuple[VideoFrame, MediaAsset]] = {
            fh.frame.id: (fh.frame, fh.asset) for fh in frame_hits
        }

        for vid_id in candidate_video_ids:
            obs_list = frame_obs_by_video.get(vid_id, [])
            raw_scores = [o.similarity_score for o in obs_list]
            max_f = aggregate_video_scores(raw_scores, strategy="max_frame") if raw_scores else None
            topk_f = (
                aggregate_video_scores(
                    raw_scores,
                    strategy="top_k_mean",
                    top_k=top_k_frames_agg,
                )
                if raw_scores
                else None
            )
            mean_f = (
                aggregate_video_scores(raw_scores, strategy="mean_frame") if raw_scores else None
            )

            seg_entry = best_segment_by_video.get(vid_id)
            best_seg_score = seg_entry[0] if seg_entry is not None else None

            if score_aggregation == "segment":
                if best_seg_score is None:
                    continue
                final_score = best_seg_score
            elif score_aggregation == "combined":
                frame_component = (
                    topk_f
                    if topk_f is not None
                    else (max_f if max_f is not None else best_seg_score)
                )
                if frame_component is not None and best_seg_score is not None:
                    final_score = 0.5 * frame_component + 0.5 * best_seg_score
                elif frame_component is not None:
                    final_score = frame_component
                elif best_seg_score is not None:
                    final_score = best_seg_score
                else:
                    continue
            else:
                agg_key: ScoreAggregationStrategy = (
                    score_aggregation
                    if score_aggregation in {"max_frame", "top_k_mean", "mean_frame"}
                    else "max_frame"
                )
                if raw_scores:
                    final_score = aggregate_video_scores(
                        raw_scores,
                        strategy=agg_key,
                        top_k=top_k_frames_agg,
                    )
                elif best_seg_score is not None:
                    final_score = best_seg_score
                else:
                    continue

            best_frame_obj: VideoFrame | None = None
            asset_obj: MediaAsset | None = None
            if obs_list:
                best_obs = max(obs_list, key=lambda o: (o.similarity_score, -o.timestamp_ms))
                best_frame_obj, asset_obj = frame_obj_by_id[best_obs.frame_id]
            elif seg_entry is not None:
                asset_obj = seg_entry[1]

            if asset_obj is None:
                continue

            vmeta = asset_obj.video_metadata or (seg_entry[2] if seg_entry is not None else None)
            video_hits_unsorted.append(
                VideoAggregateHitItem(
                    rank=0,
                    asset=asset_obj,
                    video_metadata=vmeta,
                    similarity_score=float(final_score),
                    max_frame_score=max_f,
                    top_k_frame_score=topk_f,
                    mean_frame_score=mean_f,
                    best_segment_score=best_seg_score,
                    best_frame=best_frame_obj,
                    matching_frame_count=len(obs_list),
                    localized_intervals=intervals_by_video.get(vid_id, [])[:5],
                    dataset_memberships=memberships_map.get(vid_id, []),
                )
            )

        video_hits_sorted = sorted(
            video_hits_unsorted,
            key=lambda item: (-item.similarity_score, -item.matching_frame_count, item.asset.id),
        )[:top_k]
        video_hits = [
            VideoAggregateHitItem(
                rank=idx,
                asset=item.asset,
                video_metadata=item.video_metadata,
                similarity_score=item.similarity_score,
                max_frame_score=item.max_frame_score,
                top_k_frame_score=item.top_k_frame_score,
                mean_frame_score=item.mean_frame_score,
                best_segment_score=item.best_segment_score,
                best_frame=item.best_frame,
                matching_frame_count=item.matching_frame_count,
                localized_intervals=item.localized_intervals,
                dataset_memberships=item.dataset_memberships,
            )
            for idx, item in enumerate(video_hits_sorted, start=1)
        ]

        grouping_ms = (time.perf_counter() - group_t0) * 1000.0
        total_ms = encode_ms + search_ms + grouping_ms

        return VideoSearchBundle(
            query_mode=query_mode,
            query_text=query_text,
            reference_media_id=reference_media_id,
            reference_frame_id=reference_frame_id,
            applied_image_weight=applied_image_weight,
            applied_text_weight=applied_text_weight,
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            model_id=model_id,
            model_identifier=ref_row.model.model_identifier if ref_row.model else None,
            model_revision=ref_row.model.model_revision if ref_row.model else None,
            frame_index=frame_index,
            segment_index=segment_index,
            eligible_frame_vectors=eligible_frame_count,
            eligible_segment_vectors=eligible_seg_count,
            top_k=top_k,
            token_count=token_count,
            truncated=truncated,
            encode_ms=encode_ms,
            search_ms=search_ms,
            grouping_ms=grouping_ms,
            total_ms=total_ms,
            limitations=list(limitations or []),
            video_hits=video_hits,
            frame_hits=frame_hits[:top_k],
            interval_hits=all_intervals[:top_k],
            segment_hits=segment_hits[:top_k],
        )

    def _resolve_params(
        self,
        *,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        temporal_nms_iou: float | None = None,
    ) -> tuple[str, int, int, int, int, int, float | None]:
        eff_agg = score_aggregation or self.settings.video_default_score_aggregation
        if search_domain == "video_segment" and score_aggregation is None:
            eff_agg = "segment"
        elif search_domain == "combined" and score_aggregation is None:
            eff_agg = "combined"

        eff_k = self._validate_top_k(top_k)
        eff_topk_frames = (
            top_k_frames_agg
            if top_k_frames_agg is not None
            else self.settings.video_top_k_frame_agg
        )
        eff_pool = (
            candidate_pool_size
            if candidate_pool_size is not None
            else self.settings.compositional_candidate_pool_size
        )
        eff_gap = max_gap_ms if max_gap_ms is not None else self.settings.video_temporal_max_gap_ms
        eff_min_frames = (
            min_interval_frames
            if min_interval_frames is not None
            else self.settings.video_temporal_min_frames
        )
        eff_nms = (
            temporal_nms_iou
            if temporal_nms_iou is not None
            else self.settings.video_temporal_nms_iou_threshold
        )
        return eff_agg, eff_k, eff_topk_frames, eff_pool, eff_gap, eff_min_frames, eff_nms

    # ------------------------------------------------------------------
    # Public Video Search Endpoints
    # ------------------------------------------------------------------
    def search_by_text(
        self,
        query: str,
        *,
        frame_index_id: str | None = None,
        segment_index_id: str | None = None,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        min_score: float | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        smoothing_window: int = 1,
        temporal_nms_iou: float | None = None,
        truncate: bool = False,
        allow_stale: bool = False,
        filters: VideoSearchFilterParams | None = None,
    ) -> VideoSearchBundle:
        eff_filters = filters or VideoSearchFilterParams()
        eff_agg, eff_k, eff_tf, eff_pool, eff_gap, eff_mf, eff_nms = self._resolve_params(
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            top_k_frames_agg=top_k_frames_agg,
            candidate_pool_size=candidate_pool_size,
            max_gap_ms=max_gap_ms,
            min_interval_frames=min_interval_frames,
            temporal_nms_iou=temporal_nms_iou,
        )
        f_idx, f_bk, s_idx, s_bk, model_id = self._resolve_indexes_for_request(
            search_domain=search_domain,
            score_aggregation=eff_agg,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            filters=eff_filters,
            allow_stale=allow_stale,
        )

        encoder, _ = self.emb_service.get_or_load_encoder(model_id=model_id)
        try:
            encoded = encoder.encode_texts([query], truncate=truncate)[0]
        except ValueError as exc:
            raise ValidationAppError(str(exc), error_code="text_encoding_error") from exc

        return self._run_video_retrieval(
            query_mode="text_to_video",
            query_vector=encoded.embedding,
            model_id=model_id,
            frame_index=f_idx,
            frame_backend=f_bk,
            segment_index=s_idx,
            segment_backend=s_bk,
            search_domain=search_domain,
            score_aggregation=eff_agg,
            top_k=eff_k,
            top_k_frames_agg=eff_tf,
            min_score=min_score,
            candidate_pool_size=eff_pool,
            max_gap_ms=eff_gap,
            min_interval_frames=eff_mf,
            smoothing_window=smoothing_window,
            temporal_nms_iou=eff_nms,
            filters=eff_filters,
            query_text=query,
            token_count=encoded.used_token_count,
            truncated=encoded.was_truncated,
            encode_ms=encoded.inference_ms,
            limitations=[
                "Frame-level CLIP inference operates on static sampled keyframes "
                "without explicit motion/action modeling."
            ],
        )

    def search_by_image(
        self,
        media_id: str,
        *,
        frame_index_id: str | None = None,
        segment_index_id: str | None = None,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        min_score: float | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        smoothing_window: int = 1,
        temporal_nms_iou: float | None = None,
        generate_embedding_if_missing: bool = True,
        allow_stale: bool = False,
        filters: VideoSearchFilterParams | None = None,
    ) -> VideoSearchBundle:
        eff_filters = filters or VideoSearchFilterParams()
        eff_agg, eff_k, eff_tf, eff_pool, eff_gap, eff_mf, eff_nms = self._resolve_params(
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            top_k_frames_agg=top_k_frames_agg,
            candidate_pool_size=candidate_pool_size,
            max_gap_ms=max_gap_ms,
            min_interval_frames=min_interval_frames,
            temporal_nms_iou=temporal_nms_iou,
        )
        f_idx, f_bk, s_idx, s_bk, model_id = self._resolve_indexes_for_request(
            search_domain=search_domain,
            score_aggregation=eff_agg,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            filters=eff_filters,
            allow_stale=allow_stale,
        )
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Query image media asset not found.")
        if asset.media_type != "image":
            raise ValidationAppError(
                "image_to_video requires an image asset; use frame search for video frames."
            )

        t0 = time.perf_counter()
        existing = self.emb_service.repo.get_embedding_by_asset_and_model(media_id, model_id)
        model_row = self.emb_service.repo.get_model_by_id(model_id)
        if (
            existing is not None
            and model_row is not None
            and self.emb_service.is_embedding_valid(existing, asset, model_row)
        ):
            query_vector = self.emb_service.load_persisted_vector(existing)
            encode_ms = (time.perf_counter() - t0) * 1000.0
        elif generate_embedding_if_missing:
            res = self.emb_service.encode_media_asset(
                media_id, model_id=model_id, return_vector=True
            )
            assert res.vector is not None
            query_vector = res.vector
            encode_ms = res.inference_ms
        else:
            raise IndexNotReadyError(
                "No ready embedding exists for the query image under this index model."
            )

        return self._run_video_retrieval(
            query_mode="image_to_video",
            query_vector=query_vector,
            model_id=model_id,
            frame_index=f_idx,
            frame_backend=f_bk,
            segment_index=s_idx,
            segment_backend=s_bk,
            search_domain=search_domain,
            score_aggregation=eff_agg,
            top_k=eff_k,
            top_k_frames_agg=eff_tf,
            min_score=min_score,
            candidate_pool_size=eff_pool,
            max_gap_ms=eff_gap,
            min_interval_frames=eff_mf,
            smoothing_window=smoothing_window,
            temporal_nms_iou=eff_nms,
            filters=eff_filters,
            reference_media_id=media_id,
            encode_ms=encode_ms,
        )

    async def search_by_uploaded_image(
        self,
        upload_file: AsyncReadableUpload,
        *,
        filename: str | None,
        content_type: str | None,
        frame_index_id: str | None = None,
        segment_index_id: str | None = None,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        min_score: float | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        smoothing_window: int = 1,
        temporal_nms_iou: float | None = None,
        allow_stale: bool = False,
        filters: VideoSearchFilterParams | None = None,
    ) -> VideoSearchBundle:
        """Encode temporary uploaded reference image cleanly and search indexed videos."""
        safe_name, _, _ = validate_precheck_metadata(filename, declared_mime=content_type)
        eff_filters = filters or VideoSearchFilterParams()
        eff_agg, eff_k, eff_tf, eff_pool, eff_gap, eff_mf, eff_nms = self._resolve_params(
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            top_k_frames_agg=top_k_frames_agg,
            candidate_pool_size=candidate_pool_size,
            max_gap_ms=max_gap_ms,
            min_interval_frames=min_interval_frames,
            temporal_nms_iou=temporal_nms_iou,
        )
        f_idx, f_bk, s_idx, s_bk, model_id = self._resolve_indexes_for_request(
            search_domain=search_domain,
            score_aggregation=eff_agg,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            filters=eff_filters,
            allow_stale=allow_stale,
        )

        temp_path, _sha, _size = await self.storage.stream_upload_to_temp(
            upload_file,
            max_bytes=self.settings.max_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        try:
            validate_image_file(
                temp_path,
                original_filename=safe_name,
                declared_mime=content_type,
                max_size_bytes=self.settings.max_upload_size_bytes,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
            )
            encoder, _ = self.emb_service.get_or_load_encoder(model_id=model_id)
            decoded, _ = decode_and_verify_image(
                temp_path,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
                apply_exif_transpose=True,
            )
            try:
                encoded = encoder.encode_images([decoded])[0]
            finally:
                decoded.close()
        finally:
            temp_path.unlink(missing_ok=True)

        return self._run_video_retrieval(
            query_mode="uploaded_image_to_video",
            query_vector=encoded.embedding,
            model_id=model_id,
            frame_index=f_idx,
            frame_backend=f_bk,
            segment_index=s_idx,
            segment_backend=s_bk,
            search_domain=search_domain,
            score_aggregation=eff_agg,
            top_k=eff_k,
            top_k_frames_agg=eff_tf,
            min_score=min_score,
            candidate_pool_size=eff_pool,
            max_gap_ms=eff_gap,
            min_interval_frames=eff_mf,
            smoothing_window=smoothing_window,
            temporal_nms_iou=eff_nms,
            filters=eff_filters,
            encode_ms=encoded.inference_ms,
        )

    def search_by_frame(
        self,
        frame_id: str,
        *,
        frame_index_id: str | None = None,
        segment_index_id: str | None = None,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        min_score: float | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        smoothing_window: int = 1,
        temporal_nms_iou: float | None = None,
        exclude_query_frame: bool = True,
        exclude_same_video: bool = False,
        generate_embedding_if_missing: bool = True,
        allow_stale: bool = False,
        filters: VideoSearchFilterParams | None = None,
    ) -> VideoSearchBundle:
        eff_filters = filters or VideoSearchFilterParams()
        eff_agg, eff_k, eff_tf, eff_pool, eff_gap, eff_mf, eff_nms = self._resolve_params(
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            top_k_frames_agg=top_k_frames_agg,
            candidate_pool_size=candidate_pool_size,
            max_gap_ms=max_gap_ms,
            min_interval_frames=min_interval_frames,
            temporal_nms_iou=temporal_nms_iou,
        )
        f_idx, f_bk, s_idx, s_bk, model_id = self._resolve_indexes_for_request(
            search_domain=search_domain,
            score_aggregation=eff_agg,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            filters=eff_filters,
            allow_stale=allow_stale,
        )
        t0 = time.perf_counter()
        frame = self.video_service.get_frame_detail(frame_id)
        existing = self.video_service.repo.get_frame_embedding_by_frame_and_model(
            frame.id, model_id
        )
        model_row = self.emb_service.repo.get_model_by_id(model_id)
        if (
            existing is not None
            and model_row is not None
            and self.video_service.is_frame_embedding_valid(
                existing, frame, frame.media_asset, model_row
            )
        ):
            query_vector = self.video_service.load_persisted_frame_vector(existing)
        elif generate_embedding_if_missing:
            _, _, query_vector = self.video_service.encode_single_frame_on_demand(
                frame.id,
                model_id=model_id,
            )
        else:
            raise IndexNotReadyError("No ready embedding exists for the query video frame.")
        encode_ms = (time.perf_counter() - t0) * 1000.0

        updated_filters = VideoSearchFilterParams(
            dataset_id=eff_filters.dataset_id,
            split=eff_filters.split,
            source_type=eff_filters.source_type,
            video_codec=eff_filters.video_codec,
            container_format=eff_filters.container_format,
            has_audio=eff_filters.has_audio,
            min_duration_ms=eff_filters.min_duration_ms,
            max_duration_ms=eff_filters.max_duration_ms,
            min_width=eff_filters.min_width,
            max_width=eff_filters.max_width,
            min_height=eff_filters.min_height,
            max_height=eff_filters.max_height,
            min_timestamp_ms=eff_filters.min_timestamp_ms,
            max_timestamp_ms=eff_filters.max_timestamp_ms,
            target_media_id=eff_filters.target_media_id,
            exclude_media_id=(
                frame.media_asset_id if exclude_same_video else eff_filters.exclude_media_id
            ),
            exclude_frame_id=frame.id if exclude_query_frame else eff_filters.exclude_frame_id,
            created_after=eff_filters.created_after,
            created_before=eff_filters.created_before,
        )

        return self._run_video_retrieval(
            query_mode="frame_to_video",
            query_vector=query_vector,
            model_id=model_id,
            frame_index=f_idx,
            frame_backend=f_bk,
            segment_index=s_idx,
            segment_backend=s_bk,
            search_domain=search_domain,
            score_aggregation=eff_agg,
            top_k=eff_k,
            top_k_frames_agg=eff_tf,
            min_score=min_score,
            candidate_pool_size=eff_pool,
            max_gap_ms=eff_gap,
            min_interval_frames=eff_mf,
            smoothing_window=smoothing_window,
            temporal_nms_iou=eff_nms,
            filters=updated_filters,
            reference_frame_id=frame.id,
            encode_ms=encode_ms,
        )

    def search_compositional(
        self,
        *,
        reference_media_id: str | None = None,
        reference_frame_id: str | None = None,
        query_text: str | None = None,
        image_weight: float | None = None,
        text_weight: float | None = None,
        truncate: bool = False,
        exclude_reference_video: bool = False,
        frame_index_id: str | None = None,
        segment_index_id: str | None = None,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        min_score: float | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        smoothing_window: int = 1,
        temporal_nms_iou: float | None = None,
        allow_stale: bool = False,
        filters: VideoSearchFilterParams | None = None,
    ) -> VideoSearchBundle:
        """Weighted multimodal image/frame + text query composition over video frames/segments."""
        if reference_media_id is not None and reference_frame_id is not None:
            raise ValidationAppError(
                "Specify at most one reference_media_id or reference_frame_id."
            )
        cleaned_text = query_text.strip() if query_text else None
        if reference_media_id is None and reference_frame_id is None and not cleaned_text:
            raise ValidationAppError("Provide reference_media_id/reference_frame_id or query_text.")

        eff_filters = filters or VideoSearchFilterParams()
        eff_agg, eff_k, eff_tf, eff_pool, eff_gap, eff_mf, eff_nms = self._resolve_params(
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            top_k_frames_agg=top_k_frames_agg,
            candidate_pool_size=candidate_pool_size,
            max_gap_ms=max_gap_ms,
            min_interval_frames=min_interval_frames,
            temporal_nms_iou=temporal_nms_iou,
        )
        f_idx, f_bk, s_idx, s_bk, model_id = self._resolve_indexes_for_request(
            search_domain=search_domain,
            score_aggregation=eff_agg,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            filters=eff_filters,
            allow_stale=allow_stale,
        )

        alpha = validate_fusion_weight(
            image_weight if image_weight is not None else self.settings.default_image_fusion_weight,
            name="image_weight",
        )
        beta = validate_fusion_weight(
            text_weight if text_weight is not None else self.settings.default_text_fusion_weight,
            name="text_weight",
        )
        if alpha == 0.0 and beta == 0.0:
            raise ValidationAppError("image_weight and text_weight cannot both be 0.")

        t0 = time.perf_counter()
        img_vec: np.ndarray | None = None
        txt_vec: np.ndarray | None = None
        token_count: int | None = None
        truncated = False
        ref_video_id_to_exclude: str | None = None

        if reference_media_id is not None:
            asset = self.media_repo.get_media_by_id(reference_media_id)
            if asset is None:
                raise NotFoundError("Reference image asset not found.")
            if asset.media_type != "image":
                raise ValidationAppError("reference_media_id must point to an image asset.")
            existing = self.emb_service.repo.get_embedding_by_asset_and_model(
                reference_media_id, model_id
            )
            model_row = self.emb_service.repo.get_model_by_id(model_id)
            if (
                existing is not None
                and model_row is not None
                and self.emb_service.is_embedding_valid(existing, asset, model_row)
            ):
                img_vec = self.emb_service.load_persisted_vector(existing)
            else:
                res = self.emb_service.encode_media_asset(
                    reference_media_id, model_id=model_id, return_vector=True
                )
                img_vec = res.vector
        elif reference_frame_id is not None:
            frame, _, vec = self.video_service.encode_single_frame_on_demand(
                reference_frame_id,
                model_id=model_id,
            )
            img_vec = vec
            if exclude_reference_video:
                ref_video_id_to_exclude = frame.media_asset_id

        if cleaned_text is not None:
            encoder, _ = self.emb_service.get_or_load_encoder(model_id=model_id)
            try:
                enc_txt = encoder.encode_texts([cleaned_text], truncate=truncate)[0]
            except ValueError as exc:
                raise ValidationAppError(str(exc), error_code="text_encoding_error") from exc
            txt_vec = enc_txt.embedding
            token_count = enc_txt.used_token_count
            truncated = enc_txt.was_truncated

        composed = compose_weighted_embedding(
            img_vec,
            txt_vec,
            alpha=alpha if img_vec is not None else 0.0,
            beta=beta if txt_vec is not None else 0.0,
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0

        updated_filters = VideoSearchFilterParams(
            dataset_id=eff_filters.dataset_id,
            split=eff_filters.split,
            source_type=eff_filters.source_type,
            video_codec=eff_filters.video_codec,
            container_format=eff_filters.container_format,
            has_audio=eff_filters.has_audio,
            min_duration_ms=eff_filters.min_duration_ms,
            max_duration_ms=eff_filters.max_duration_ms,
            min_width=eff_filters.min_width,
            max_width=eff_filters.max_width,
            min_height=eff_filters.min_height,
            max_height=eff_filters.max_height,
            min_timestamp_ms=eff_filters.min_timestamp_ms,
            max_timestamp_ms=eff_filters.max_timestamp_ms,
            target_media_id=eff_filters.target_media_id,
            exclude_media_id=ref_video_id_to_exclude or eff_filters.exclude_media_id,
            exclude_frame_id=eff_filters.exclude_frame_id,
            created_after=eff_filters.created_after,
            created_before=eff_filters.created_before,
        )

        return self._run_video_retrieval(
            query_mode="compositional_video",
            query_vector=composed.vector,
            model_id=model_id,
            frame_index=f_idx,
            frame_backend=f_bk,
            segment_index=s_idx,
            segment_backend=s_bk,
            search_domain=search_domain,
            score_aggregation=eff_agg,
            top_k=eff_k,
            top_k_frames_agg=eff_tf,
            min_score=min_score,
            candidate_pool_size=eff_pool,
            max_gap_ms=eff_gap,
            min_interval_frames=eff_mf,
            smoothing_window=smoothing_window,
            temporal_nms_iou=eff_nms,
            filters=updated_filters,
            query_text=cleaned_text,
            reference_media_id=reference_media_id,
            reference_frame_id=reference_frame_id,
            applied_image_weight=composed.alpha,
            applied_text_weight=composed.beta,
            token_count=token_count,
            truncated=truncated,
            encode_ms=encode_ms,
            limitations=[
                "Weighted CLIP vector fusion is a training-free baseline and does not guarantee "
                "exact temporal/attribute reasoning."
            ],
        )

    async def search_compositional_upload(
        self,
        upload_file: AsyncReadableUpload,
        *,
        filename: str | None,
        content_type: str | None,
        query_text: str | None = None,
        image_weight: float | None = None,
        text_weight: float | None = None,
        truncate: bool = False,
        frame_index_id: str | None = None,
        segment_index_id: str | None = None,
        search_domain: str = "video_frame",
        score_aggregation: str | None = None,
        top_k: int | None = None,
        top_k_frames_agg: int | None = None,
        min_score: float | None = None,
        candidate_pool_size: int | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        smoothing_window: int = 1,
        temporal_nms_iou: float | None = None,
        allow_stale: bool = False,
        filters: VideoSearchFilterParams | None = None,
    ) -> VideoSearchBundle:
        """Uploaded temporary image + text weighted fusion over indexed video frames/segments."""
        safe_name, _, _ = validate_precheck_metadata(filename, declared_mime=content_type)
        cleaned_text = query_text.strip() if query_text else None
        eff_filters = filters or VideoSearchFilterParams()
        eff_agg, eff_k, eff_tf, eff_pool, eff_gap, eff_mf, eff_nms = self._resolve_params(
            search_domain=search_domain,
            score_aggregation=score_aggregation,
            top_k=top_k,
            top_k_frames_agg=top_k_frames_agg,
            candidate_pool_size=candidate_pool_size,
            max_gap_ms=max_gap_ms,
            min_interval_frames=min_interval_frames,
            temporal_nms_iou=temporal_nms_iou,
        )
        f_idx, f_bk, s_idx, s_bk, model_id = self._resolve_indexes_for_request(
            search_domain=search_domain,
            score_aggregation=eff_agg,
            frame_index_id=frame_index_id,
            segment_index_id=segment_index_id,
            filters=eff_filters,
            allow_stale=allow_stale,
        )
        alpha = validate_fusion_weight(
            image_weight if image_weight is not None else self.settings.default_image_fusion_weight,
            name="image_weight",
        )
        beta = validate_fusion_weight(
            text_weight if text_weight is not None else self.settings.default_text_fusion_weight,
            name="text_weight",
        )
        if alpha == 0.0 and (beta == 0.0 or not cleaned_text):
            raise ValidationAppError(
                "At least image_weight > 0 or weighted non-empty query_text is required."
            )

        t0 = time.perf_counter()
        temp_path, _sha, _size = await self.storage.stream_upload_to_temp(
            upload_file,
            max_bytes=self.settings.max_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        txt_vec: np.ndarray | None = None
        token_count: int | None = None
        truncated = False
        try:
            validate_image_file(
                temp_path,
                original_filename=safe_name,
                declared_mime=content_type,
                max_size_bytes=self.settings.max_upload_size_bytes,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
            )
            encoder, _ = self.emb_service.get_or_load_encoder(model_id=model_id)
            decoded, _ = decode_and_verify_image(
                temp_path,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
                apply_exif_transpose=True,
            )
            try:
                img_vec = encoder.encode_images([decoded])[0].embedding
            finally:
                decoded.close()
        finally:
            temp_path.unlink(missing_ok=True)

        if cleaned_text is not None:
            try:
                enc_txt = encoder.encode_texts([cleaned_text], truncate=truncate)[0]
            except ValueError as exc:
                raise ValidationAppError(str(exc), error_code="text_encoding_error") from exc
            txt_vec = enc_txt.embedding
            token_count = enc_txt.used_token_count
            truncated = enc_txt.was_truncated

        composed = compose_weighted_embedding(
            img_vec,
            txt_vec,
            alpha=alpha,
            beta=beta if txt_vec is not None else 0.0,
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0

        return self._run_video_retrieval(
            query_mode="compositional_video_upload",
            query_vector=composed.vector,
            model_id=model_id,
            frame_index=f_idx,
            frame_backend=f_bk,
            segment_index=s_idx,
            segment_backend=s_bk,
            search_domain=search_domain,
            score_aggregation=eff_agg,
            top_k=eff_k,
            top_k_frames_agg=eff_tf,
            min_score=min_score,
            candidate_pool_size=eff_pool,
            max_gap_ms=eff_gap,
            min_interval_frames=eff_mf,
            smoothing_window=smoothing_window,
            temporal_nms_iou=eff_nms,
            filters=eff_filters,
            query_text=cleaned_text,
            applied_image_weight=composed.alpha,
            applied_text_weight=composed.beta,
            token_count=token_count,
            truncated=truncated,
            encode_ms=encode_ms,
            limitations=[
                "Weighted CLIP vector fusion is a training-free baseline and does not guarantee "
                "exact temporal/attribute reasoning."
            ],
        )
