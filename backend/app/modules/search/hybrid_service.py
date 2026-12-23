"""Phase 08 unified multi-stage hybrid retrieval, constraint filtering, and re-ranking."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    IndexNotReadyError,
    NotFoundError,
    ValidationAppError,
)
from backend.app.core.storage import StoragePaths
from backend.app.database.models import (
    MediaAsset,
    MediaCaption,
    MediaRegion,
    MLModel,
    RegionEmbedding,
    VectorIndex,
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
)
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.lexical_service import LexicalIndexService
from backend.app.modules.search.repository import MIME_BY_FORMAT, IndexRepository
from ml.detection.registry import DetectorRegistry
from ml.embeddings.storage import load_embedding_npy
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.base import VectorIndexBackend
from ml.retrieval.composition import (
    ConceptScoreEvidence,
    compose_weighted_embedding,
    score_positive_negative_concepts,
)
from ml.retrieval.factory import LoadedIndexRegistry
from ml.retrieval.hybrid import (
    ChannelCandidate,
    FusedCandidate,
    RetrievalProfileSpec,
    compute_rrf,
    compute_weighted_score_fusion,
    get_retrieval_profile,
    list_retrieval_profiles,
    normalize_channel_scores,
)
from ml.retrieval.query_analysis import QueryAnalysisResult, analyze_query
from ml.retrieval.reranking import (
    FeatureBasedReranker,
    RerankedItem,
    RerankFeatureVector,
    RetrievalConfidenceSignals,
    apply_mmr_diversification,
    compute_caption_phrase_score,
    compute_exact_filename_score,
    evaluate_retrieval_confidence,
    extract_candidate_features,
    suppress_duplicates,
)
from ml.retrieval.spatial import (
    SpatialPairResult,
    SpatialRegionCandidate,
    SpatialRelationshipType,
    SpatialThresholds,
    evaluate_spatial_constraint_on_regions,
    resolve_coco_label_hint,
)
from ml.video.temporal import (
    FrameScoreObservation,
    TemporalIntervalMatch,
    group_matching_frames_into_intervals,
    pool_frame_embeddings_mean,
)

ALL_HYBRID_DOMAINS: tuple[str, ...] = ("image", "region", "video_frame", "video_segment")

_DOMAIN_TO_CHANNEL: dict[str, str] = {
    "image": "dense_image",
    "region": "dense_region",
    "video_frame": "dense_video_frame",
    "video_segment": "dense_video_segment",
}
_CHANNEL_TO_DOMAIN: dict[str, str] = {v: k for k, v in _DOMAIN_TO_CHANNEL.items()}


@dataclass(frozen=True)
class HybridSearchFilters:
    """Hard metadata, dataset, dimension, and video temporal filters."""

    dataset_id: str | None = None
    split: str | None = None
    media_type: str | None = None
    image_format: str | None = None
    source_type: str | None = None
    min_width: int | None = None
    max_width: int | None = None
    min_height: int | None = None
    max_height: int | None = None
    video_codec: str | None = None
    container_format: str | None = None
    has_audio: bool | None = None
    min_duration_ms: int | None = None
    max_duration_ms: int | None = None
    min_timestamp_ms: int | None = None
    max_timestamp_ms: int | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None


@dataclass(frozen=True)
class HybridSpatialConstraintSpec:
    """Validated structured spatial relationship specification."""

    subject: str
    relationship: SpatialRelationshipType
    object: str
    subject_class_label: str | None = None
    object_class_label: str | None = None
    require_exact_class_match: bool = False
    min_role_similarity: float = 0.16


@dataclass(frozen=True)
class HybridCommonOptions:
    """Unified execution parameters across hybrid search endpoints and CLI."""

    domains: tuple[str, ...] | None = None
    profile: str | None = None
    fusion_method: str | None = None
    rrf_k: int | None = None
    score_normalization: str | None = None
    channel_weights: dict[str, float] | None = None
    dense_candidate_limit: int | None = None
    sparse_candidate_limit: int | None = None
    fused_pool_limit: int | None = None
    rerank_candidate_limit: int | None = None
    enable_reranking: bool | None = None
    enable_near_duplicate_suppression: bool | None = None
    near_duplicate_threshold: float | None = None
    enable_diversity: bool | None = None
    mmr_lambda: float | None = None
    enable_no_match_threshold: bool = False
    min_dense_confidence: float | None = None
    exclude_class_labels: tuple[str, ...] = ()
    image_index_id: str | None = None
    region_index_id: str | None = None
    video_frame_index_id: str | None = None
    video_segment_index_id: str | None = None
    top_k: int | None = None
    truncate: bool = False
    allow_stale: bool = False
    explain: bool = True
    lexical_field_weights: dict[str, float] | None = None
    filters: HybridSearchFilters = field(default_factory=HybridSearchFilters)


@dataclass
class HybridHitBundle:
    """Final ranked item wrapping MediaAsset alongside full stage provenance."""

    rank: int
    asset: MediaAsset
    final_score: float
    initial_rank: int
    initial_score: float
    rank_delta: int
    mmr_score: float | None
    max_similarity_to_selected: float | None
    matched_channels: list[str]
    channel_ranks: dict[str, int]
    channel_raw_scores: dict[str, float]
    matched_region_ids: list[str]
    best_region_id: str | None
    best_region_label: str | None
    best_frame_id: str | None
    best_timestamp_ms: int | None
    localized_intervals: list[dict[str, Any]]
    collapsed_duplicate_ids: list[str]
    dataset_memberships: list[dict[str, str]]
    explanation: dict[str, Any] | None


@dataclass
class HybridSearchBundle:
    """Complete multi-stage hybrid retrieval response payload."""

    query_mode: str
    strategy_name: str
    fusion_method: str
    reranking_enabled: bool
    diversity_enabled: bool
    mmr_lambda: float | None
    lexical_backend: str
    model_id: str | None
    model_identifier: str | None
    model_revision: str | None
    query_analysis: QueryAnalysisResult
    profile_applied: str
    candidate_pool_stats: dict[str, Any]
    confidence_signals: RetrievalConfidenceSignals
    applied_constraints: list[str]
    stage_latencies_ms: dict[str, float]
    limitations: list[str]
    hits: list[HybridHitBundle]


@dataclass
class HybridCompareStrategyResult:
    """Single strategy run returned during side-by-side comparison."""

    strategy_name: str
    fusion_method: str
    reranking_enabled: bool
    diversity_enabled: bool
    total_ms: float
    candidate_pool_count: int
    bundle: HybridSearchBundle


@dataclass
class HybridCompareBundle:
    """Full side-by-side comparison output across multiple retrieval strategies."""

    query: str
    top_k: int
    strategies: list[HybridCompareStrategyResult]


@dataclass
class _ResolvedMediaContext:
    asset: MediaAsset
    video_metadata: VideoMetadata | None
    captions: list[str]
    regions: list[tuple[MediaRegion, RegionEmbedding | None]]
    dataset_memberships: list[dict[str, str]]


class HybridSearchService:
    """Coordinates query analysis, dense+sparse retrieval, fusion, re-ranking, and MMR."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
        index_registry: LoadedIndexRegistry,
        detector_registry: DetectorRegistry | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.index_registry = index_registry
        self.detector_registry = detector_registry
        self.media_repo = MediaRepository(session)
        self.index_repo = IndexRepository(session)
        self.index_service = VectorIndexService(session, settings, storage_paths, index_registry)
        self.emb_service = EmbeddingService(session, settings, storage_paths, encoder_registry)
        self.lexical_service = LexicalIndexService(session, settings)

    def list_profiles(self) -> list[RetrievalProfileSpec]:
        return list_retrieval_profiles()

    def _validate_top_k(self, top_k: int | None) -> int:
        resolved = self.settings.default_top_k if top_k is None else int(top_k)
        if resolved < 1 or resolved > self.settings.max_top_k:
            raise ValidationAppError(f"top_k must be between 1 and {self.settings.max_top_k}.")
        return resolved

    def _validate_domains(self, domains: Sequence[str] | None) -> list[str] | None:
        if domains is None:
            return None
        cleaned: list[str] = []
        for dom in domains:
            val = str(dom).strip().lower()
            if val not in ALL_HYBRID_DOMAINS:
                raise ValidationAppError(
                    f"Unsupported retrieval domain '{dom}'. Allowed: {list(ALL_HYBRID_DOMAINS)}."
                )
            if val not in cleaned:
                cleaned.append(val)
        if not cleaned:
            raise ValidationAppError("domains list must not be empty when specified.")
        return cleaned

    def _resolve_profile(self, name: str | None) -> RetrievalProfileSpec:
        if name is None:
            return get_retrieval_profile("balanced_hybrid")
        try:
            return get_retrieval_profile(name)
        except ValueError as exc:
            raise ValidationAppError(str(exc), error_code="invalid_retrieval_profile") from exc

    def _find_optional_domain_index(
        self,
        *,
        domain: str,
        explicit_index_id: str | None,
        dataset_id: str | None,
        allow_stale: bool,
        required: bool,
    ) -> tuple[VectorIndex | None, VectorIndexBackend | None]:
        row: VectorIndex | None = None
        if explicit_index_id is not None:
            row = self.index_service.get_index(explicit_index_id)
            if row.index_domain != domain:
                raise ValidationAppError(
                    f"Vector index '{row.index_name}' belongs to domain '{row.index_domain}', "
                    f"expected '{domain}'.",
                    error_code="index_domain_mismatch",
                )
        else:
            candidates = self.index_repo.list_indexes(index_domain=domain, dataset_id=dataset_id)
            if not candidates and dataset_id is not None:
                candidates = self.index_repo.list_indexes(index_domain=domain)
            ready = [item for item in candidates if item.status == "ready"]
            if ready:
                row = ready[0]
            elif allow_stale:
                stale = [item for item in candidates if item.status == "stale"]
                row = stale[0] if stale else (candidates[0] if candidates else None)
            elif candidates:
                row = candidates[0]

        if row is None:
            if required:
                raise IndexNotReadyError(
                    f"No '{domain}' vector index is available. Create and build one first."
                )
            return None, None

        if row.status == "stale" and not allow_stale:
            if explicit_index_id is not None or required:
                raise IndexNotReadyError(
                    f"Vector index '{row.index_name}' is stale; synchronize or rebuild it first."
                )
            return None, None

        if row.status not in {"ready", "stale"}:
            if explicit_index_id is not None or required:
                raise IndexNotReadyError(
                    f"Vector index '{row.index_name}' is not ready (status='{row.status}')."
                )
            return None, None

        backend = self.index_service.load_active_backend(row, allow_stale=allow_stale)
        return row, backend

    def _resolve_target_indexes(
        self,
        *,
        target_domains: Sequence[str],
        options: HybridCommonOptions,
    ) -> tuple[
        dict[str, tuple[VectorIndex, VectorIndexBackend]],
        tuple[str | None, str | None, str | None],
        list[str],
    ]:
        """Resolve all requested built domain indexes and strictly enforce single model space."""
        explicit_map = {
            "image": options.image_index_id,
            "region": options.region_index_id,
            "video_frame": options.video_frame_index_id,
            "video_segment": options.video_segment_index_id,
        }
        resolved: dict[str, tuple[VectorIndex, VectorIndexBackend]] = {}
        notes: list[str] = []

        for dom in target_domains:
            explicit_id = explicit_map.get(dom)
            idx_row, backend = self._find_optional_domain_index(
                domain=dom,
                explicit_index_id=explicit_id,
                dataset_id=options.filters.dataset_id,
                allow_stale=options.allow_stale,
                required=(explicit_id is not None),
            )
            if idx_row is not None and backend is not None:
                resolved[dom] = (idx_row, backend)
            else:
                notes.append(f"No built '{dom}' vector index available; channel omitted.")

        if resolved:
            model_ids = {idx.model_id for idx, _ in resolved.values()}
            if len(model_ids) > 1:
                raise ValidationAppError(
                    "Active vector indexes across domains use incompatible embedding models; "
                    "hybrid fusion requires a single compatible model space.",
                    error_code="incompatible_model_spaces",
                    details={dom: idx.model_id for dom, (idx, _) in resolved.items()},
                )
            first_idx = next(iter(resolved.values()))[0]
            model_row = self.session.execute(
                select(MLModel).where(MLModel.id == first_idx.model_id)
            ).scalar_one_or_none()
            model_info = (
                first_idx.model_id,
                model_row.model_identifier if model_row else None,
                model_row.model_revision if model_row else None,
            )
        else:
            model_info = (None, None, None)

        return resolved, model_info, notes

    def _select_target_domains(
        self,
        *,
        query_mode: str,
        profile: RetrievalProfileSpec,
        analysis: QueryAnalysisResult,
        explicit_domains: Sequence[str] | None,
        media_type_filter: str | None,
    ) -> list[str]:
        if explicit_domains is not None:
            return list(explicit_domains)

        if query_mode == "video" or media_type_filter == "video":
            base = ["video_frame", "video_segment"]
        elif media_type_filter == "image":
            base = [
                _CHANNEL_TO_DOMAIN[ch]
                for ch in profile.enabled_channels
                if ch in {"dense_image", "dense_region"}
            ]
            if not base:
                base = ["image", "region"]
        else:
            base = [
                _CHANNEL_TO_DOMAIN[ch]
                for ch in profile.enabled_channels
                if ch in _CHANNEL_TO_DOMAIN
            ]
            if analysis.has_video_cues:
                for vdom in ("video_frame", "video_segment"):
                    if vdom not in base:
                        base.append(vdom)
        return list(dict.fromkeys(base))

    def _resolve_reference_image_vector(
        self,
        *,
        model_id: str | None,
        media_id: str,
        generate_if_missing: bool,
    ) -> tuple[np.ndarray, MediaAsset, float]:
        t0 = time.perf_counter()
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Reference media asset not found.")
        if asset.media_type == "video":
            frames = list(
                self.session.execute(
                    select(VideoFrame, VideoFrameEmbedding)
                    .join(VideoFrameEmbedding, VideoFrameEmbedding.video_frame_id == VideoFrame.id)
                    .where(
                        VideoFrame.media_asset_id == asset.id,
                        VideoFrameEmbedding.processing_status == "ready",
                        *(
                            [VideoFrameEmbedding.model_id == model_id]
                            if model_id is not None
                            else []
                        ),
                    )
                    .order_by(VideoFrame.timestamp_ms.asc())
                    .limit(32)
                ).all()
            )
            if not frames:
                raise ValidationAppError(
                    "Reference video lacks ready frame embeddings; process and encode frames first."
                )
            vecs = [
                load_embedding_npy(self.storage_paths.storage_dir / emb.relative_embedding_path)
                for _, emb in frames
            ]
            pooled = pool_frame_embeddings_mean(vecs)
            return pooled, asset, (time.perf_counter() - t0) * 1000.0

        self.emb_service.resolve_media_image_path(asset)
        target_model_id = model_id
        if target_model_id is not None:
            existing = self.emb_service.repo.get_embedding_by_asset_and_model(
                asset.id, target_model_id
            )
            if (
                existing is not None
                and existing.model is not None
                and self.emb_service.is_embedding_valid(existing, asset, existing.model)
            ):
                vec = self.emb_service.load_persisted_vector(existing)
                return vec, asset, (time.perf_counter() - t0) * 1000.0

        if not generate_if_missing:
            raise ValidationAppError(
                "Reference media asset does not have a valid compatible embedding."
            )
        enc = self.emb_service.encode_media_asset(
            asset.id, model_id=target_model_id, return_vector=True
        )
        assert enc.vector is not None
        return enc.vector, asset, (time.perf_counter() - t0) * 1000.0

    def _resolve_reference_region_vector(
        self,
        *,
        model_id: str | None,
        region_id: str,
    ) -> tuple[np.ndarray, MediaRegion, MediaAsset, float]:
        t0 = time.perf_counter()
        if self.detector_registry is None:
            raise ValidationAppError("DetectorRegistry is required to inspect region references.")
        det_svc = DetectionAndRegionService(
            self.session,
            self.settings,
            self.storage_paths,
            self.detector_registry,
            self.encoder_registry,
        )
        region = det_svc.get_region(region_id)
        asset = region.parent_media_asset
        self.emb_service.resolve_media_image_path(asset)
        if model_id is not None:
            existing = det_svc.repo.get_region_embedding_by_region_and_model(region.id, model_id)
            if existing is not None and det_svc.is_region_embedding_valid(
                existing, region, asset, existing.model
            ):
                vec = det_svc.load_persisted_region_vector(existing)
                return vec, region, asset, (time.perf_counter() - t0) * 1000.0
        enc = det_svc.encode_region(region.id, model_id=model_id, return_vector=True)
        assert enc.vector is not None
        return enc.vector, region, asset, (time.perf_counter() - t0) * 1000.0

    def _resolve_reference_frame_vector(
        self,
        *,
        model_id: str | None,
        frame_id: str,
    ) -> tuple[np.ndarray, VideoFrame, MediaAsset, float]:
        t0 = time.perf_counter()
        frame = self.session.execute(
            select(VideoFrame).where(VideoFrame.id == frame_id)
        ).scalar_one_or_none()
        if frame is None:
            raise NotFoundError("Reference video frame not found.")
        asset = self.media_repo.get_media_by_id(frame.media_asset_id)
        if asset is None:
            raise NotFoundError("Parent video asset for reference frame not found.")
        stmt = select(VideoFrameEmbedding).where(
            VideoFrameEmbedding.video_frame_id == frame.id,
            VideoFrameEmbedding.processing_status == "ready",
        )
        if model_id is not None:
            stmt = stmt.where(VideoFrameEmbedding.model_id == model_id)
        emb = self.session.execute(stmt).scalar_one_or_none()
        if emb is None:
            raise ValidationAppError(
                "Reference video frame lacks a ready embedding; generate embeddings first."
            )
        vec = load_embedding_npy(self.storage_paths.storage_dir / emb.relative_embedding_path)
        return vec, frame, asset, (time.perf_counter() - t0) * 1000.0

    def _encode_texts(
        self,
        *,
        model_id: str | None,
        texts: Sequence[str],
        truncate: bool,
    ) -> tuple[list[np.ndarray], float]:
        if not texts:
            return [], 0.0
        t0 = time.perf_counter()
        encoder, _ = self.emb_service.get_or_load_encoder(model_id=model_id)
        if len(texts) == 1:
            encoded = encoder.encode_text(texts[0], truncate=truncate)
            return [encoded.embedding], (time.perf_counter() - t0) * 1000.0
        encoded_batch = encoder.encode_texts(list(texts), truncate=truncate)
        return [item.embedding for item in encoded_batch], (time.perf_counter() - t0) * 1000.0

    def _asset_matches_hard_filters(
        self,
        ctx: _ResolvedMediaContext,
        filters: HybridSearchFilters,
    ) -> bool:
        asset = ctx.asset
        if asset.processing_status != "ready":
            return False
        if filters.media_type is not None and asset.media_type != filters.media_type:
            return False
        if filters.image_format is not None:
            mime = MIME_BY_FORMAT.get(filters.image_format.strip().lower(), filters.image_format)
            if asset.mime_type != mime:
                return False
        if filters.source_type is not None and asset.source_type != filters.source_type:
            return False
        if filters.min_width is not None and asset.width < filters.min_width:
            return False
        if filters.max_width is not None and asset.width > filters.max_width:
            return False
        if filters.min_height is not None and asset.height < filters.min_height:
            return False
        if filters.max_height is not None and asset.height > filters.max_height:
            return False
        if filters.created_after is not None and asset.created_at < filters.created_after:
            return False
        if filters.created_before is not None and asset.created_at > filters.created_before:
            return False
        if filters.dataset_id is not None or filters.split is not None:
            matched_ds = False
            for m in ctx.dataset_memberships:
                ds_ok = filters.dataset_id is None or m["dataset_id"] == filters.dataset_id
                sp_ok = filters.split is None or m["split"] == filters.split
                if ds_ok and sp_ok:
                    matched_ds = True
                    break
            if not matched_ds:
                return False

        needs_video_meta = any(
            v is not None
            for v in (
                filters.video_codec,
                filters.container_format,
                filters.has_audio,
                filters.min_duration_ms,
                filters.max_duration_ms,
            )
        )
        if needs_video_meta:
            vm = ctx.video_metadata
            if vm is None:
                return False
            if (
                filters.video_codec is not None
                and (vm.video_codec or "").lower() != filters.video_codec.strip().lower()
            ):
                return False
            if filters.container_format is not None and (
                filters.container_format.strip().lower() not in (vm.container_format or "").lower()
            ):
                return False
            if filters.has_audio is not None and vm.has_audio is not filters.has_audio:
                return False
            if filters.min_duration_ms is not None and vm.duration_ms < filters.min_duration_ms:
                return False
            if filters.max_duration_ms is not None and vm.duration_ms > filters.max_duration_ms:
                return False
        return True

    def _prefetch_media_contexts(
        self,
        media_ids: list[str],
        *,
        model_id: str | None,
    ) -> dict[str, _ResolvedMediaContext]:
        if not media_ids:
            return {}
        unique_ids = sorted(set(media_ids))
        assets = list(
            self.session.execute(select(MediaAsset).where(MediaAsset.id.in_(unique_ids)))
            .scalars()
            .all()
        )
        asset_by_id = {a.id: a for a in assets}

        vm_by_id = {
            vm.media_asset_id: vm
            for vm in self.session.execute(
                select(VideoMetadata).where(VideoMetadata.media_asset_id.in_(unique_ids))
            )
            .scalars()
            .all()
        }

        captions_by_id: dict[str, list[str]] = {mid: [] for mid in unique_ids}
        for mid, cap_txt in self.session.execute(
            select(MediaCaption.media_asset_id, MediaCaption.caption).where(
                MediaCaption.media_asset_id.in_(unique_ids)
            )
        ).all():
            captions_by_id.setdefault(str(mid), []).append(str(cap_txt))

        memberships_map = self.index_repo.fetch_dataset_memberships_map(unique_ids)

        regions_by_id: dict[str, list[tuple[MediaRegion, RegionEmbedding | None]]] = {
            mid: [] for mid in unique_ids
        }
        reg_stmt = select(MediaRegion).where(MediaRegion.parent_media_asset_id.in_(unique_ids))
        all_regions = list(self.session.execute(reg_stmt).scalars().all())
        reg_embs_by_reg: dict[str, RegionEmbedding] = {}
        if all_regions and model_id is not None:
            reg_ids = [r.id for r in all_regions]
            for re_row in (
                self.session.execute(
                    select(RegionEmbedding).where(
                        RegionEmbedding.region_id.in_(reg_ids),
                        RegionEmbedding.model_id == model_id,
                        RegionEmbedding.processing_status == "ready",
                    )
                )
                .scalars()
                .all()
            ):
                reg_embs_by_reg[re_row.region_id] = re_row

        for reg in all_regions:
            regions_by_id.setdefault(reg.parent_media_asset_id, []).append(
                (reg, reg_embs_by_reg.get(reg.id))
            )

        out: dict[str, _ResolvedMediaContext] = {}
        for mid, asset in asset_by_id.items():
            out[mid] = _ResolvedMediaContext(
                asset=asset,
                video_metadata=vm_by_id.get(mid),
                captions=captions_by_id.get(mid, []),
                regions=regions_by_id.get(mid, []),
                dataset_memberships=memberships_map.get(mid, []),
            )
        return out

    def _run_dense_channels(
        self,
        *,
        query_vector: np.ndarray,
        resolved_indexes: dict[str, tuple[VectorIndex, VectorIndexBackend]],
        profile: RetrievalProfileSpec,
        channel_weights: dict[str, float],
        filters: HybridSearchFilters,
        dense_budget_override: int | None,
        exclude_media_id: str | None,
        exclude_frame_id: str | None,
        max_gap_ms: int,
        min_interval_frames: int,
    ) -> tuple[
        dict[str, list[ChannelCandidate]],
        dict[str, list[TemporalIntervalMatch]],
        dict[str, np.ndarray],
        dict[str, int],
    ]:
        """Generate parent-level dense candidates per active domain without count inflation."""
        candidates_by_channel: dict[str, list[ChannelCandidate]] = {}
        intervals_by_video: dict[str, list[TemporalIntervalMatch]] = {}
        rep_vectors: dict[str, np.ndarray] = {}
        raw_counts: dict[str, int] = {}

        # Image domain
        if "image" in resolved_indexes and float(channel_weights.get("dense_image", 1.0)) > 0.0:
            idx_row, backend = resolved_indexes["image"]
            ch_name = "dense_image"
            budget = dense_budget_override or profile.channel_budgets.get(ch_name, 80)
            eligible = self.index_repo.find_eligible_vector_ids(
                idx_row.id,
                index_dataset_id=idx_row.dataset_id,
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
                exclude_media_id=exclude_media_id,
            )
            hits = (
                backend.search(query_vector, budget, allowed_vector_ids=eligible)
                if eligible
                else []
            )
            entries = self.index_repo.get_entries_by_vector_ids(
                idx_row.id, [h.vector_id for h in hits]
            )
            vecs = backend.get_vectors_by_ids([h.vector_id for h in hits]) if hits else {}
            raw_counts[ch_name] = len(hits)
            ch_cands: list[ChannelCandidate] = []
            for rank_idx, hit in enumerate(hits, start=1):
                row_tuple = entries.get(hit.vector_id)
                if row_tuple is None:
                    continue
                _entry, asset, _emb = row_tuple
                if hit.vector_id in vecs and asset.id not in rep_vectors:
                    rep_vectors[asset.id] = vecs[hit.vector_id]
                ch_cands.append(
                    ChannelCandidate(
                        candidate_id=f"img:{asset.id}",
                        parent_media_id=asset.id,
                        channel=ch_name,
                        domain="image",
                        rank=rank_idx,
                        raw_score=float(hit.score),
                        model_id=idx_row.model_id,
                        metadata={"vector_id": hit.vector_id},
                    )
                )
            candidates_by_channel[ch_name] = ch_cands

        # Region domain (aggregated strictly via best region per parent, never count summation)
        if "region" in resolved_indexes and float(channel_weights.get("dense_region", 1.0)) > 0.0:
            idx_row, backend = resolved_indexes["region"]
            ch_name = "dense_region"
            budget = dense_budget_override or profile.channel_budgets.get(ch_name, 80)
            fetch_k = min(max(budget * 3, 120), max(1, backend.get_vector_count()))
            eligible = self.index_repo.find_eligible_region_vector_ids(
                idx_row.id,
                index_dataset_id=idx_row.dataset_id,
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
                exclude_media_id=exclude_media_id,
            )
            hits = (
                backend.search(query_vector, fetch_k, allowed_vector_ids=eligible)
                if eligible
                else []
            )
            entries = self.index_repo.get_region_entries_by_vector_ids(
                idx_row.id, [h.vector_id for h in hits]
            )
            vecs = backend.get_vectors_by_ids([h.vector_id for h in hits]) if hits else {}
            raw_counts[ch_name] = len(hits)

            grouped: dict[str, list[tuple[float, int, str, str]]] = {}
            for hit in hits:
                row_tuple = entries.get(hit.vector_id)
                if row_tuple is None:
                    continue
                _entry, region, asset, _emb = row_tuple
                grouped.setdefault(asset.id, []).append(
                    (float(hit.score), int(hit.vector_id), region.id, region.class_label)
                )

            parent_best: list[tuple[float, str, list[tuple[float, int, str, str]]]] = []
            for mid, items in grouped.items():
                items.sort(key=lambda t: (-t[0], t[2]))
                parent_best.append((items[0][0], mid, items))
            parent_best.sort(key=lambda t: (-t[0], t[1]))

            ch_cands = []
            for p_rank, (best_sc, mid, items) in enumerate(parent_best[:budget], start=1):
                _, best_vid, best_rid, best_label = items[0]
                if best_vid in vecs and mid not in rep_vectors:
                    rep_vectors[mid] = vecs[best_vid]
                ch_cands.append(
                    ChannelCandidate(
                        candidate_id=f"reg:{best_rid}",
                        parent_media_id=mid,
                        channel=ch_name,
                        domain="region",
                        rank=p_rank,
                        raw_score=float(best_sc),
                        model_id=idx_row.model_id,
                        region_id=best_rid,
                        metadata={
                            "best_region_label": best_label,
                            "matched_region_ids": [it[2] for it in items[:10]],
                            "matched_region_count": len(items),
                        },
                    )
                )
            candidates_by_channel[ch_name] = ch_cands

        # Video frame domain (aggregated via max_frame + localized temporal intervals)
        if (
            "video_frame" in resolved_indexes
            and float(channel_weights.get("dense_video_frame", 1.0)) > 0.0
        ):
            idx_row, backend = resolved_indexes["video_frame"]
            ch_name = "dense_video_frame"
            budget = dense_budget_override or profile.channel_budgets.get(ch_name, 120)
            fetch_k = min(max(budget * 4, 200), max(1, backend.get_vector_count()))
            eligible = self.index_repo.find_eligible_video_frame_vector_ids(
                idx_row.id,
                index_dataset_id=idx_row.dataset_id,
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
                exclude_media_id=exclude_media_id,
                exclude_frame_id=exclude_frame_id,
                created_after=filters.created_after,
                created_before=filters.created_before,
            )
            hits = (
                backend.search(query_vector, fetch_k, allowed_vector_ids=eligible)
                if eligible
                else []
            )
            entries = self.index_repo.get_video_frame_entries_by_vector_ids(
                idx_row.id, [h.vector_id for h in hits]
            )
            vecs = backend.get_vectors_by_ids([h.vector_id for h in hits]) if hits else {}
            raw_counts[ch_name] = len(hits)

            obs_list: list[FrameScoreObservation] = []
            best_by_video: dict[str, tuple[float, int, VideoFrame]] = {}
            for hit in hits:
                row_tuple = entries.get(hit.vector_id)
                if row_tuple is None:
                    continue
                _entry, frame, asset, _emb, _meta = row_tuple
                obs_list.append(
                    FrameScoreObservation(
                        frame_id=frame.id,
                        media_asset_id=asset.id,
                        timestamp_ms=frame.timestamp_ms,
                        similarity_score=float(hit.score),
                        vector_id=hit.vector_id,
                        frame_number=frame.frame_number,
                    )
                )
                prev = best_by_video.get(asset.id)
                if prev is None or hit.score > prev[0]:
                    best_by_video[asset.id] = (float(hit.score), int(hit.vector_id), frame)

            grouped_intervals = group_matching_frames_into_intervals(
                obs_list,
                max_gap_ms=max_gap_ms,
                min_frames=min_interval_frames,
                smoothing_window=1,
                temporal_nms_iou=self.settings.video_temporal_nms_iou_threshold,
            )
            for iv in grouped_intervals:
                intervals_by_video.setdefault(iv.media_asset_id, []).append(iv)

            ordered_videos = sorted(best_by_video.items(), key=lambda kv: (-kv[1][0], kv[0]))[
                :budget
            ]
            ch_cands = []
            for p_rank, (mid, (best_sc, best_vid, best_frame)) in enumerate(
                ordered_videos, start=1
            ):
                if best_vid in vecs and mid not in rep_vectors:
                    rep_vectors[mid] = vecs[best_vid]
                vid_ivs = intervals_by_video.get(mid, [])
                consistency = (
                    min(1.0, len(vid_ivs[0].matching_frame_ids) / 3.0)
                    if vid_ivs and len(vid_ivs[0].matching_frame_ids) >= 2
                    else None
                )
                ch_cands.append(
                    ChannelCandidate(
                        candidate_id=f"vf:{best_frame.id}",
                        parent_media_id=mid,
                        channel=ch_name,
                        domain="video_frame",
                        rank=p_rank,
                        raw_score=float(best_sc),
                        model_id=idx_row.model_id,
                        frame_id=best_frame.id,
                        timestamp_ms=best_frame.timestamp_ms,
                        metadata={
                            "temporal_consistency": consistency,
                            "matching_frame_count": len(vid_ivs[0].matching_frame_ids)
                            if vid_ivs
                            else 1,
                        },
                    )
                )
            candidates_by_channel[ch_name] = ch_cands

        # Video segment domain (max segment similarity per parent)
        if (
            "video_segment" in resolved_indexes
            and float(channel_weights.get("dense_video_segment", 1.0)) > 0.0
        ):
            idx_row, backend = resolved_indexes["video_segment"]
            ch_name = "dense_video_segment"
            budget = dense_budget_override or profile.channel_budgets.get(ch_name, 80)
            fetch_k = min(max(budget * 3, 120), max(1, backend.get_vector_count()))
            eligible = self.index_repo.find_eligible_video_segment_vector_ids(
                idx_row.id,
                index_dataset_id=idx_row.dataset_id,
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
                exclude_media_id=exclude_media_id,
                created_after=filters.created_after,
                created_before=filters.created_before,
            )
            hits = (
                backend.search(query_vector, fetch_k, allowed_vector_ids=eligible)
                if eligible
                else []
            )
            entries = self.index_repo.get_video_segment_entries_by_vector_ids(
                idx_row.id, [h.vector_id for h in hits]
            )
            vecs = backend.get_vectors_by_ids([h.vector_id for h in hits]) if hits else {}
            raw_counts[ch_name] = len(hits)

            best_seg_by_video: dict[str, tuple[float, int, Any]] = {}
            for hit in hits:
                row_tuple = entries.get(hit.vector_id)
                if row_tuple is None:
                    continue
                _entry, seg, asset, _emb, _meta = row_tuple
                prev = best_seg_by_video.get(asset.id)
                if prev is None or hit.score > prev[0]:
                    best_seg_by_video[asset.id] = (float(hit.score), int(hit.vector_id), seg)

            ordered_segs = sorted(best_seg_by_video.items(), key=lambda kv: (-kv[1][0], kv[0]))[
                :budget
            ]
            ch_cands = []
            for p_rank, (mid, (best_sc, best_vid, seg)) in enumerate(ordered_segs, start=1):
                if best_vid in vecs and mid not in rep_vectors:
                    rep_vectors[mid] = vecs[best_vid]
                ch_cands.append(
                    ChannelCandidate(
                        candidate_id=f"vs:{seg.id}",
                        parent_media_id=mid,
                        channel=ch_name,
                        domain="video_segment",
                        rank=p_rank,
                        raw_score=float(best_sc),
                        model_id=idx_row.model_id,
                        segment_id=seg.id,
                        start_timestamp_ms=seg.start_timestamp_ms,
                        end_timestamp_ms=seg.end_timestamp_ms,
                        timestamp_ms=seg.start_timestamp_ms,
                    )
                )
            candidates_by_channel[ch_name] = ch_cands

        return candidates_by_channel, intervals_by_video, rep_vectors, raw_counts

    def _load_region_vectors_for_media(
        self,
        regions_with_emb: Sequence[tuple[MediaRegion, RegionEmbedding | None]],
        region_backend: VectorIndexBackend | None,
    ) -> list[tuple[MediaRegion, np.ndarray]]:
        """Load region vectors strictly without redundant disk reads when possible."""
        out: list[tuple[MediaRegion, np.ndarray]] = []
        for reg, re_row in regions_with_emb:
            if re_row is None:
                continue
            path = self.storage_paths.storage_dir / re_row.relative_embedding_path
            if path.is_file():
                out.append((reg, load_embedding_npy(path)))
        return out

    def _execute_hybrid_pipeline(
        self,
        *,
        query_mode: str,
        raw_query_text: str | None,
        query_vector: np.ndarray | None,
        image_component_vec: np.ndarray | None,
        text_component_vec: np.ndarray | None,
        resolved_indexes: dict[str, tuple[VectorIndex, VectorIndexBackend]],
        model_info: tuple[str | None, str | None, str | None],
        options: HybridCommonOptions,
        analysis: QueryAnalysisResult,
        profile: RetrievalProfileSpec,
        positive_concept_vecs: dict[str, np.ndarray],
        negative_concept_vecs: dict[str, np.ndarray],
        negative_weight: float,
        spatial_eval_specs: list[tuple[HybridSpatialConstraintSpec, np.ndarray, np.ndarray]],
        require_spatial_satisfaction: bool,
        exclude_media_id: str | None,
        exclude_frame_id: str | None,
        max_gap_ms: int,
        min_interval_frames: int,
        strategy_name: str,
        enable_dense: bool = True,
        enable_sparse: bool = True,
        initial_limitations: Sequence[str] = (),
        encode_ms: float = 0.0,
        analysis_ms: float = 0.0,
    ) -> HybridSearchBundle:
        t_start = time.perf_counter()
        top_k = self._validate_top_k(options.top_k)
        limitations = list(initial_limitations)
        limitations.extend(analysis.parsing_limitations)
        limitations.extend(profile.limitations)

        fusion_method = (options.fusion_method or profile.fusion_method).strip().lower()
        if fusion_method not in {"rrf", "weighted_rrf", "weighted_score"}:
            raise ValidationAppError(f"Unsupported fusion_method '{fusion_method}'.")
        rrf_k = options.rrf_k if options.rrf_k is not None else self.settings.default_rrf_k
        norm_method = (
            (options.score_normalization or self.settings.default_score_normalization)
            .strip()
            .lower()
        )
        if norm_method not in {"minmax", "rank", "zscore"}:
            raise ValidationAppError(f"Unsupported score_normalization '{norm_method}'.")

        channel_weights = dict(profile.channel_weights)
        if options.channel_weights:
            channel_weights.update(options.channel_weights)

        enable_rerank = (
            profile.enable_rerank if options.enable_reranking is None else options.enable_reranking
        )
        enable_dedup = (
            self.settings.hybrid_enable_near_duplicate_suppression
            if options.enable_near_duplicate_suppression is None
            else options.enable_near_duplicate_suppression
        )
        near_dup_thresh = (
            self.settings.hybrid_near_duplicate_threshold
            if options.near_duplicate_threshold is None
            else options.near_duplicate_threshold
        )
        enable_diversity = (
            profile.enable_diversity
            if options.enable_diversity is None
            else options.enable_diversity
        )
        mmr_lambda = profile.mmr_lambda if options.mmr_lambda is None else options.mmr_lambda

        fused_pool_limit = options.fused_pool_limit or self.settings.hybrid_fused_pool_limit
        rerank_limit = options.rerank_candidate_limit or self.settings.hybrid_rerank_candidate_limit

        # 1. Dense Candidate Generation
        t_dense0 = time.perf_counter()
        dense_by_ch: dict[str, list[ChannelCandidate]] = {}
        intervals_by_video: dict[str, list[TemporalIntervalMatch]] = {}
        rep_vectors: dict[str, np.ndarray] = {}
        raw_dense_counts: dict[str, int] = {}

        if enable_dense and query_vector is not None and resolved_indexes:
            dense_by_ch, intervals_by_video, rep_vectors, raw_dense_counts = (
                self._run_dense_channels(
                    query_vector=query_vector,
                    resolved_indexes=resolved_indexes,
                    profile=profile,
                    channel_weights=channel_weights,
                    filters=options.filters,
                    dense_budget_override=options.dense_candidate_limit,
                    exclude_media_id=exclude_media_id,
                    exclude_frame_id=exclude_frame_id,
                    max_gap_ms=max_gap_ms,
                    min_interval_frames=min_interval_frames,
                )
            )
        dense_ms = (time.perf_counter() - t_dense0) * 1000.0

        # 2. Sparse Lexical Candidate Generation
        t_sparse0 = time.perf_counter()
        sparse_candidates: list[ChannelCandidate] = []
        lex_backend = self.lexical_service.active_backend_type()
        sparse_weight = float(channel_weights.get("sparse_lexical", 0.0))
        if enable_sparse and raw_query_text and raw_query_text.strip() and sparse_weight > 0.0:
            sparse_budget = options.sparse_candidate_limit or profile.channel_budgets.get(
                "sparse_lexical", 80
            )
            excl_set = {exclude_media_id} if exclude_media_id else None
            lex_out = self.lexical_service.search_lexical(
                raw_query_text,
                limit=sparse_budget,
                phrases=analysis.lexical_phrases,
                media_type=options.filters.media_type,
                dataset_id=options.filters.dataset_id,
                split=options.filters.split,
                source_type=options.filters.source_type,
                min_width=options.filters.min_width,
                max_width=options.filters.max_width,
                min_height=options.filters.min_height,
                max_height=options.filters.max_height,
                video_codec=options.filters.video_codec,
                container_format=options.filters.container_format,
                has_audio=options.filters.has_audio,
                min_duration_ms=options.filters.min_duration_ms,
                max_duration_ms=options.filters.max_duration_ms,
                exclude_media_ids=excl_set,
                created_after=options.filters.created_after,
                created_before=options.filters.created_before,
                field_weights_override=options.lexical_field_weights,
                allow_unbuilt_empty=True,
                allow_stale=True,
            )
            lex_backend = lex_out.backend_type
            sparse_candidates = lex_out.candidates
            limitations.extend(lex_out.limitations)
        sparse_ms = (time.perf_counter() - t_sparse0) * 1000.0

        all_channels: dict[str, list[ChannelCandidate]] = dict(dense_by_ch)
        if sparse_candidates:
            all_channels["sparse_lexical"] = sparse_candidates

        unique_dense_ids = {c.parent_media_id for ch_list in dense_by_ch.values() for c in ch_list}
        unique_sparse_ids = {c.parent_media_id for c in sparse_candidates}
        pre_constraint_ids = sorted(unique_dense_ids | unique_sparse_ids)

        # 3. Hard Constraint Filtering (NEVER bypassed by rank fusion or re-ranking)
        t_const0 = time.perf_counter()
        applied_constraints: list[str] = []
        if options.filters.media_type:
            applied_constraints.append(f"media_type={options.filters.media_type}")
        if options.filters.dataset_id:
            applied_constraints.append(f"dataset_id={options.filters.dataset_id}")
        if options.filters.image_format:
            applied_constraints.append(f"image_format={options.filters.image_format}")
        if exclude_media_id:
            applied_constraints.append(f"exclude_media_id={exclude_media_id}")

        media_contexts = self._prefetch_media_contexts(
            pre_constraint_ids,
            model_id=model_info[0],
        )

        # Prune candidates failing exact SQL/asset checks (e.g. sparse hits lacking image_format)
        disqualified_ids: set[str] = set()
        for mid in pre_constraint_ids:
            if exclude_media_id and mid == exclude_media_id:
                disqualified_ids.add(mid)
                continue
            ctx = media_contexts.get(mid)
            if ctx is None or not self._asset_matches_hard_filters(ctx, options.filters):
                disqualified_ids.add(mid)

        if options.exclude_class_labels:
            excl_labels = {c.strip().lower() for c in options.exclude_class_labels if c.strip()}
            applied_constraints.append(f"exclude_class_labels={sorted(excl_labels)}")
            remaining_for_class = [m for m in pre_constraint_ids if m not in disqualified_ids]
            disqualified_ids.update(
                self.index_repo.find_media_ids_with_excluded_classes(
                    remaining_for_class, excl_labels
                )
            )

        # Evaluate explicit spatial constraints & concept scoring per parent candidate
        spatial_results_by_media: dict[str, list[SpatialPairResult]] = {}
        spatial_satisfied_by_media: dict[str, bool] = {}
        concept_evidence_by_media: dict[str, ConceptScoreEvidence] = {}

        region_backend = resolved_indexes["region"][1] if "region" in resolved_indexes else None
        image_idx_row = resolved_indexes["image"][0] if "image" in resolved_indexes else None
        image_backend = resolved_indexes["image"][1] if "image" in resolved_indexes else None

        # Pre-load image embeddings for candidates found only via region/lexical when needed
        if (positive_concept_vecs or negative_concept_vecs or query_vector is not None) and (
            image_idx_row is not None and image_backend is not None
        ):
            missing_img_vecs = [
                m for m in pre_constraint_ids if m not in disqualified_ids and m not in rep_vectors
            ]
            if missing_img_vecs:
                eligible_global = self.index_repo.find_eligible_vector_ids(image_idx_row.id)
                id_map = self.index_repo.map_media_ids_to_image_vectors(
                    image_idx_row.id, eligible_global
                )
                needed_vids = [id_map[m][0] for m in missing_img_vecs if m in id_map]
                if needed_vids:
                    loaded_vecs = image_backend.get_vectors_by_ids(needed_vids)
                    for m in missing_img_vecs:
                        tup = id_map.get(m)
                        if tup and tup[0] in loaded_vecs:
                            rep_vectors[m] = loaded_vecs[tup[0]]

        thresholds = SpatialThresholds(
            near_max_edge_distance=self.settings.spatial_near_max_edge_distance,
            near_max_center_distance=self.settings.spatial_near_max_center_distance,
            overlap_min_iou=self.settings.spatial_overlap_min_iou,
            inside_min_containment=self.settings.spatial_inside_min_containment,
        )

        needs_region_vecs = bool(
            spatial_eval_specs or positive_concept_vecs or negative_concept_vecs
        )
        for mid in pre_constraint_ids:
            if mid in disqualified_ids:
                continue
            ctx = media_contexts[mid]
            loaded_reg_vecs: list[tuple[MediaRegion, np.ndarray]] = []
            if needs_region_vecs and ctx.regions:
                loaded_reg_vecs = self._load_region_vectors_for_media(ctx.regions, region_backend)

            if spatial_eval_specs:
                reg_cands = [
                    SpatialRegionCandidate(
                        region_id=reg.id,
                        class_label=reg.class_label,
                        detector_confidence=reg.confidence,
                        normalized_bbox_xyxy=(
                            float(reg.normalized_x1),
                            float(reg.normalized_y1),
                            float(reg.normalized_x2),
                            float(reg.normalized_y2),
                        ),
                        embedding=rvec,
                    )
                    for reg, rvec in loaded_reg_vecs
                ]
                sp_list: list[SpatialPairResult] = []
                all_ok = bool(reg_cands)
                for sp_spec, subj_vec, obj_vec in spatial_eval_specs:
                    if not reg_cands:
                        all_ok = False
                        sp_res = SpatialPairResult(
                            relationship=sp_spec.relationship,
                            subject_query=sp_spec.subject,
                            object_query=sp_spec.object,
                            satisfied=False,
                            pair_score=0.0,
                            subject_region_id=None,
                            object_region_id=None,
                            subject_class_label=None,
                            object_class_label=None,
                            subject_similarity=None,
                            object_similarity=None,
                            subject_class_matched=False,
                            object_class_matched=False,
                            geometry=None,
                        )
                    else:
                        sp_res = evaluate_spatial_constraint_on_regions(
                            reg_cands,
                            subject_query=sp_spec.subject,
                            object_query=sp_spec.object,
                            relationship=sp_spec.relationship,
                            subject_vector=subj_vec,
                            object_vector=obj_vec,
                            subject_class_filter=sp_spec.subject_class_label,
                            object_class_filter=sp_spec.object_class_label,
                            subject_class_hint=resolve_coco_label_hint(sp_spec.subject),
                            object_class_hint=resolve_coco_label_hint(sp_spec.object),
                            require_exact_class_match=sp_spec.require_exact_class_match,
                            min_role_clip_similarity=sp_spec.min_role_similarity,
                            thresholds=thresholds,
                        )
                        all_ok = all_ok and sp_res.satisfied
                    sp_list.append(sp_res)
                spatial_results_by_media[mid] = sp_list
                spatial_satisfied_by_media[mid] = all_ok
                if require_spatial_satisfaction and not all_ok:
                    disqualified_ids.add(mid)
                    continue

            if positive_concept_vecs or negative_concept_vecs:
                global_vec = rep_vectors.get(mid) if ctx.asset.media_type == "image" else None
                concept_ev = score_positive_negative_concepts(
                    global_vec,
                    [rvec for _, rvec in loaded_reg_vecs],
                    positive_concepts=positive_concept_vecs,
                    negative_concepts=negative_concept_vecs,
                    negative_weight=negative_weight,
                )
                concept_evidence_by_media[mid] = concept_ev

        if spatial_eval_specs and require_spatial_satisfaction:
            applied_constraints.append(f"require_spatial_satisfaction({len(spatial_eval_specs)})")

        filtered_channels: dict[str, list[ChannelCandidate]] = {}
        for ch_name, ch_list in all_channels.items():
            kept = [c for c in ch_list if c.parent_media_id not in disqualified_ids]
            if kept:
                filtered_channels[ch_name] = kept

        constraint_ms = (time.perf_counter() - t_const0) * 1000.0
        post_constraint_ids = sorted(
            {c.parent_media_id for ch_list in filtered_channels.values() for c in ch_list}
        )

        # 4. Stage 1 Fusion (RRF / Weighted RRF / Weighted Score)
        t_fus0 = time.perf_counter()
        fused_candidates: list[FusedCandidate]
        if not filtered_channels:
            fused_candidates = []
        elif fusion_method == "rrf":
            fused_candidates = compute_rrf(filtered_channels, k=rrf_k, channel_weights=None)
        elif fusion_method == "weighted_rrf":
            fused_candidates = compute_rrf(
                filtered_channels, k=rrf_k, channel_weights=channel_weights
            )
        else:
            fused_candidates = compute_weighted_score_fusion(
                filtered_channels, normalization=norm_method, channel_weights=channel_weights
            )

        fused_pool = fused_candidates[:fused_pool_limit]
        fusion_ms = (time.perf_counter() - t_fus0) * 1000.0

        # 5. Stage 2 Explainable Heuristic Feature-Based Re-ranking
        t_rerank0 = time.perf_counter()
        norm_fused_map = normalize_channel_scores(
            {f.parent_media_id: f.fused_score for f in fused_pool},
            method="minmax",
        )
        lex_scores_raw = {
            f.parent_media_id: f.channel_raw_scores["sparse_lexical"]
            for f in fused_pool
            if "sparse_lexical" in f.channel_raw_scores
        }
        norm_lex_map = normalize_channel_scores(lex_scores_raw, method="minmax")

        feature_vectors: list[RerankFeatureVector] = []
        fused_by_media: dict[str, FusedCandidate] = {f.parent_media_id: f for f in fused_pool}

        for fc in fused_pool:
            mid = fc.parent_media_id
            ctx = media_contexts[mid]
            g_sem = fc.channel_raw_scores.get("dense_image")
            if g_sem is None and query_vector is not None and ctx.asset.media_type == "image":
                rep_v = rep_vectors.get(mid)
                if rep_v is not None and rep_v.shape == query_vector.shape:
                    g_sem = float(np.clip(np.dot(query_vector, rep_v), -1.0, 1.0))

            r_sem = fc.channel_raw_scores.get("dense_region")
            vf_sem = fc.channel_raw_scores.get("dense_video_frame")
            vs_sem = fc.channel_raw_scores.get("dense_video_segment")
            t_cons = (
                fc.best_frame.metadata.get("temporal_consistency")
                if fc.best_frame is not None
                else None
            )

            exact_fn_score: float | None = None
            cap_phrase_score: float | None = None
            det_conf_score: float | None = None
            if analysis.exact_filename_tokens or analysis.lexical_terms:
                exact_fn_score = compute_exact_filename_score(
                    ctx.asset.original_filename,
                    filename_tokens=analysis.exact_filename_tokens,
                    query_terms=analysis.lexical_terms,
                )
            if ctx.captions and (analysis.normalized_query or analysis.lexical_phrases):
                cap_phrase_score = compute_caption_phrase_score(
                    ctx.captions,
                    normalized_query=analysis.normalized_query,
                    lexical_phrases=analysis.lexical_phrases,
                )
            if analysis.object_class_hints and ctx.regions:
                hint_set = set(analysis.object_class_hints)
                matched_confs = [
                    float(reg.confidence)
                    for reg, _ in ctx.regions
                    if reg.class_label.lower() in hint_set and reg.confidence is not None
                ]
                det_conf_score = max(matched_confs) if matched_confs else 0.0

            sp_sat_score: float | None = None
            if mid in spatial_results_by_media:
                sp_list = spatial_results_by_media[mid]
                if spatial_satisfied_by_media.get(mid, False) and sp_list:
                    sp_sat_score = float(sum(s.pair_score for s in sp_list) / len(sp_list))
                else:
                    sp_sat_score = 0.0

            concept_ev = concept_evidence_by_media.get(mid)
            pos_concept = (
                concept_ev.positive_mean
                if concept_ev is not None and positive_concept_vecs
                else None
            )
            neg_concept = (
                concept_ev.weighted_negative_penalty
                if concept_ev is not None and negative_concept_vecs
                else None
            )

            fv = extract_candidate_features(
                media_asset_id=mid,
                initial_rank=fc.initial_rank,
                initial_score=fc.fused_score,
                normalized_initial_score=norm_fused_map.get(mid, 0.0),
                global_semantic=g_sem,
                best_region_semantic=r_sem,
                lexical_relevance=norm_lex_map.get(mid),
                exact_filename_match=exact_fn_score,
                caption_phrase_match=cap_phrase_score,
                detector_confidence=det_conf_score,
                positive_concept_score=pos_concept,
                negative_concept_penalty=neg_concept,
                spatial_satisfaction=sp_sat_score,
                video_frame_similarity=vf_sem,
                video_segment_similarity=vs_sem,
                temporal_consistency=t_cons,
            )
            feature_vectors.append(fv)

        fv_by_media = {fv.media_asset_id: fv for fv in feature_vectors}
        rerank_weights = dict(profile.rerank_weights)
        if negative_concept_vecs and "negative_concept_penalty" not in rerank_weights:
            rerank_weights["negative_concept_penalty"] = -1.0
        if positive_concept_vecs and "positive_concept_score" not in rerank_weights:
            rerank_weights["positive_concept_score"] = 0.30
        if spatial_eval_specs and "spatial_satisfaction" not in rerank_weights:
            rerank_weights["spatial_satisfaction"] = 0.45

        reranked_items: list[RerankedItem]
        if enable_rerank and feature_vectors:
            reranker = FeatureBasedReranker(
                fused_base_weight=0.50,
                feature_weights=rerank_weights,
            )
            reranked_items = reranker.rerank(
                feature_vectors,
                applied_constraints=applied_constraints,
                rerank_limit=rerank_limit,
            )
        else:
            reranked_items = [
                RerankedItem(
                    media_asset_id=fc.parent_media_id,
                    initial_rank=fc.initial_rank,
                    initial_score=fc.fused_score,
                    final_rank=fc.initial_rank,
                    final_score=fc.fused_score,
                    rank_delta=0,
                    ranking_strategy="stage1_fusion_only",
                    feature_contributions={},
                    applied_constraints=tuple(applied_constraints),
                    limitations=("Second-stage heuristic re-ranking disabled for this query.",),
                )
                for fc in fused_pool
            ]
        rerank_by_media = {item.media_asset_id: item for item in reranked_items}
        rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0

        # 6. Duplicate Suppression & Optional MMR Diversification
        t_div0 = time.perf_counter()
        dedup_input = [
            (
                item.media_asset_id,
                item.final_score,
                media_contexts[item.media_asset_id].asset.sha256_hash,
            )
            for item in reranked_items
        ]
        dedup_out = suppress_duplicates(
            dedup_input,
            embeddings_by_id=rep_vectors,
            enable_near_duplicate_suppression=enable_dedup,
            near_duplicate_threshold=near_dup_thresh,
            exclude_media_ids={exclude_media_id} if exclude_media_id else None,
        )

        selected_order: list[tuple[str, float, float | None, float | None]] = []
        if enable_diversity and dedup_out.kept:
            mmr_in = [(c.media_asset_id, c.score) for c in dedup_out.kept]
            diversified = apply_mmr_diversification(
                mmr_in,
                rep_vectors,
                top_k=top_k,
                lambda_param=mmr_lambda,
            )
            selected_order = [
                (d.media_asset_id, d.relevance_score, d.mmr_score, d.max_similarity_to_selected)
                for d in diversified
            ]
        else:
            selected_order = [
                (c.media_asset_id, c.score, None, None) for c in dedup_out.kept[:top_k]
            ]
        dedup_div_ms = (time.perf_counter() - t_div0) * 1000.0

        # 7. Heuristic Confidence & Optional No-Match Gate
        has_exact_lex = any(
            (fv_by_media[mid].feature_values.get("exact_filename_match", 0.0) >= 0.9)
            or (fv_by_media[mid].feature_values.get("caption_phrase_match", 0.0) >= 0.9)
            for mid, _, _, _ in selected_order
            if mid in fv_by_media
        )
        sem_scores_for_conf: list[float | None] = []
        agree_counts: list[int] = []
        for mid, _, _, _ in selected_order:
            fv = fv_by_media.get(mid)
            fc = fused_by_media[mid]
            agree_counts.append(len(fc.matched_channels))
            sem_vals = [
                v
                for k, v in (
                    ("g", fv.feature_values.get("global_semantic") if fv else None),
                    ("r", fv.feature_values.get("best_region_semantic") if fv else None),
                    ("vf", fv.feature_values.get("video_frame_similarity") if fv else None),
                    ("vs", fv.feature_values.get("video_segment_similarity") if fv else None),
                )
                if v is not None
            ]
            sem_scores_for_conf.append(max(sem_vals) if sem_vals else None)

        min_conf_thresh: float | None = None
        if options.min_dense_confidence is not None:
            min_conf_thresh = options.min_dense_confidence
        elif options.enable_no_match_threshold:
            min_conf_thresh = (
                self.settings.hybrid_no_match_min_dense_score
                if self.settings.hybrid_no_match_min_dense_score is not None
                else 0.235
            )

        confidence = evaluate_retrieval_confidence(
            final_scores=[sc for _, sc, _, _ in selected_order],
            semantic_scores=sem_scores_for_conf,
            channel_agreement_counts=agree_counts,
            constraints_satisfied=True,
            min_dense_confidence=min_conf_thresh,
            has_lexical_exact_match=has_exact_lex,
        )
        if confidence.no_match_triggered and confidence.no_match_reason:
            limitations.append(confidence.no_match_reason)

        # 8. Assemble Final Results (filtering weak tail items when threshold gate is active)
        hits: list[HybridHitBundle] = []
        if not confidence.no_match_triggered or min_conf_thresh is None:
            filtered_order = []
            for idx, entry in enumerate(selected_order):
                mid = entry[0]
                if min_conf_thresh is not None and options.enable_no_match_threshold:
                    item_sem = sem_scores_for_conf[idx]
                    fv = fv_by_media.get(mid)
                    has_strong_lex = bool(
                        fv is not None
                        and (
                            fv.feature_values.get("exact_filename_match", 0.0) >= 0.9
                            or fv.feature_values.get("caption_phrase_match", 0.0) >= 0.9
                        )
                    )
                    if not has_strong_lex and (item_sem is None or item_sem < min_conf_thresh):
                        continue
                filtered_order.append(entry)

            for final_rank_idx, (mid, rel_sc, mmr_sc, max_sim_sel) in enumerate(
                filtered_order, start=1
            ):
                ctx = media_contexts[mid]
                fc = fused_by_media[mid]
                rr_item = rerank_by_media[mid]

                iv_dicts = [
                    {
                        "start_timestamp_ms": iv.start_timestamp_ms,
                        "end_timestamp_ms": iv.end_timestamp_ms,
                        "peak_timestamp_ms": iv.peak_timestamp_ms,
                        "frame_count": iv.frame_count,
                        "max_similarity": round(iv.max_similarity, 6),
                        "mean_similarity": round(iv.mean_similarity, 6),
                        "smoothed_peak_similarity": round(iv.smoothed_peak_similarity, 6),
                        "matching_frame_ids": list(iv.matching_frame_ids),
                        "matching_timestamps_ms": list(iv.matching_timestamps_ms),
                    }
                    for iv in intervals_by_video.get(mid, [])
                ]

                explanation_dict: dict[str, Any] | None = None
                if options.explain:
                    explanation_dict = rr_item.to_explanation_dict()
                    explanation_dict["fusion_strategy"] = fc.fusion_strategy
                    explanation_dict["channel_normalized_scores"] = {
                        k: round(v, 6) for k, v in fc.channel_normalized_scores.items()
                    }
                    if mid in spatial_results_by_media:
                        explanation_dict["spatial_evidence"] = [
                            {
                                "relationship": sp.relationship,
                                "subject_query": sp.subject_query,
                                "object_query": sp.object_query,
                                "satisfied": sp.satisfied,
                                "pair_score": sp.pair_score,
                                "subject_region_id": sp.subject_region_id,
                                "object_region_id": sp.object_region_id,
                                "subject_class_label": sp.subject_class_label,
                                "object_class_label": sp.object_class_label,
                            }
                            for sp in spatial_results_by_media[mid]
                        ]
                    if mid in concept_evidence_by_media:
                        ce = concept_evidence_by_media[mid]
                        explanation_dict["concept_scores"] = {
                            "positive_scores": ce.positive_scores,
                            "negative_scores": ce.negative_scores,
                            "positive_mean": ce.positive_mean,
                            "weighted_negative_penalty": ce.weighted_negative_penalty,
                        }

                best_reg_label = (
                    fc.best_region.metadata.get("best_region_label")
                    if fc.best_region is not None
                    else None
                )
                best_ts: int | None = None
                if fc.best_frame is not None:
                    best_ts = fc.best_frame.timestamp_ms
                elif fc.best_segment is not None:
                    best_ts = fc.best_segment.start_timestamp_ms

                hits.append(
                    HybridHitBundle(
                        rank=final_rank_idx,
                        asset=ctx.asset,
                        final_score=round(float(rel_sc), 6),
                        initial_rank=fc.initial_rank,
                        initial_score=round(float(fc.fused_score), 6),
                        rank_delta=fc.initial_rank - final_rank_idx,
                        mmr_score=round(float(mmr_sc), 6) if mmr_sc is not None else None,
                        max_similarity_to_selected=(
                            round(float(max_sim_sel), 6) if max_sim_sel is not None else None
                        ),
                        matched_channels=list(fc.matched_channels),
                        channel_ranks=dict(fc.channel_ranks),
                        channel_raw_scores={
                            k: round(float(v), 6) for k, v in fc.channel_raw_scores.items()
                        },
                        matched_region_ids=list(fc.matched_region_ids),
                        best_region_id=fc.best_region.region_id if fc.best_region else None,
                        best_region_label=str(best_reg_label) if best_reg_label else None,
                        best_frame_id=fc.best_frame.frame_id if fc.best_frame else None,
                        best_timestamp_ms=best_ts,
                        localized_intervals=iv_dicts,
                        collapsed_duplicate_ids=list(
                            dedup_out.groups_by_representative.get(mid, ())
                        ),
                        dataset_memberships=ctx.dataset_memberships,
                        explanation=explanation_dict,
                    )
                )

        total_ms = (time.perf_counter() - t_start) * 1000.0 + encode_ms + analysis_ms
        deduped_limitations = list(dict.fromkeys(limitations))
        return HybridSearchBundle(
            query_mode=query_mode,
            strategy_name=strategy_name,
            fusion_method=fusion_method,
            reranking_enabled=enable_rerank,
            diversity_enabled=enable_diversity,
            mmr_lambda=round(float(mmr_lambda), 4) if enable_diversity else None,
            lexical_backend=lex_backend,
            model_id=model_info[0],
            model_identifier=model_info[1],
            model_revision=model_info[2],
            query_analysis=analysis,
            profile_applied=profile.name,
            candidate_pool_stats={
                "dense_channel_raw_counts": raw_dense_counts,
                "sparse_lexical_candidates": len(sparse_candidates),
                "unique_dense_parent_candidates": len(unique_dense_ids),
                "unique_sparse_parent_candidates": len(unique_sparse_ids),
                "pre_constraint_unique_candidates": len(pre_constraint_ids),
                "post_constraint_unique_candidates": len(post_constraint_ids),
                "fused_pool_count": len(fused_pool),
                "exact_duplicates_suppressed": dedup_out.exact_duplicates_suppressed,
                "near_duplicates_suppressed": dedup_out.near_duplicates_suppressed,
                "returned_count": len(hits),
            },
            confidence_signals=confidence,
            applied_constraints=applied_constraints,
            stage_latencies_ms={
                "analysis_ms": round(analysis_ms, 3),
                "encode_ms": round(encode_ms, 3),
                "dense_search_ms": round(dense_ms, 3),
                "sparse_search_ms": round(sparse_ms, 3),
                "constraint_filter_ms": round(constraint_ms, 3),
                "fusion_ms": round(fusion_ms, 3),
                "rerank_ms": round(rerank_ms, 3),
                "dedup_diversity_ms": round(dedup_div_ms, 3),
                "total_ms": round(total_ms, 3),
            },
            limitations=deduped_limitations,
            hits=hits,
        )

    def search_text(
        self,
        query: str,
        *,
        options: HybridCommonOptions | None = None,
    ) -> HybridSearchBundle:
        """Execute multi-stage hybrid text search combining dense channels & SQLite FTS5."""
        opts = options or HybridCommonOptions()
        t_an0 = time.perf_counter()
        explicit_domains = self._validate_domains(opts.domains)
        analysis = analyze_query(
            query_text=query,
            media_type_filter=opts.filters.media_type,
            dataset_id=opts.filters.dataset_id,
            has_time_range_filter=(
                opts.filters.min_timestamp_ms is not None
                or opts.filters.max_timestamp_ms is not None
            ),
            profile_override=opts.profile,
            target_domains=explicit_domains,
        )
        profile = self._resolve_profile(opts.profile or analysis.recommended_profile)
        target_domains = self._select_target_domains(
            query_mode="text",
            profile=profile,
            analysis=analysis,
            explicit_domains=explicit_domains,
            media_type_filter=opts.filters.media_type,
        )
        analysis_ms = (time.perf_counter() - t_an0) * 1000.0

        resolved_indexes, model_info, notes = self._resolve_target_indexes(
            target_domains=target_domains, options=opts
        )
        if not resolved_indexes:
            lex_status = self.lexical_service.get_status()
            if lex_status.status == "unbuilt":
                raise IndexNotReadyError(
                    "Neither dense vector indexes nor sparse lexical index are available."
                )

        text_vec: np.ndarray | None = None
        encode_ms = 0.0
        if resolved_indexes:
            vecs, encode_ms = self._encode_texts(
                model_id=model_info[0], texts=[query], truncate=opts.truncate
            )
            text_vec = vecs[0]

        # Auto-parsed NL spatial constraints act strictly as soft evidence features
        # (never elevate uncertain natural-language interpretations into hard filters).
        spatial_eval_specs: list[tuple[HybridSpatialConstraintSpec, np.ndarray, np.ndarray]] = []
        if (
            analysis.spatial_parse is not None
            and analysis.spatial_parse.parsed
            and analysis.spatial_parse.constraints
            and "region" in resolved_indexes
            and resolved_indexes
        ):
            pc = analysis.spatial_parse.constraints[0]
            role_vecs, role_enc_ms = self._encode_texts(
                model_id=model_info[0],
                texts=[pc.subject, pc.object],
                truncate=opts.truncate,
            )
            encode_ms += role_enc_ms
            spatial_eval_specs.append(
                (
                    HybridSpatialConstraintSpec(
                        subject=pc.subject,
                        relationship=pc.relationship,
                        object=pc.object,
                        subject_class_label=None,
                        object_class_label=None,
                        require_exact_class_match=False,
                    ),
                    role_vecs[0],
                    role_vecs[1],
                )
            )

        return self._execute_hybrid_pipeline(
            query_mode="text",
            raw_query_text=query,
            query_vector=text_vec,
            image_component_vec=None,
            text_component_vec=text_vec,
            resolved_indexes=resolved_indexes,
            model_info=model_info,
            options=opts,
            analysis=analysis,
            profile=profile,
            positive_concept_vecs={},
            negative_concept_vecs={},
            negative_weight=self.settings.default_negative_concept_weight,
            spatial_eval_specs=spatial_eval_specs,
            require_spatial_satisfaction=False,
            exclude_media_id=None,
            exclude_frame_id=None,
            max_gap_ms=self.settings.video_temporal_max_gap_ms,
            min_interval_frames=self.settings.video_temporal_min_frames,
            strategy_name=f"hybrid_{profile.name}",
            initial_limitations=notes,
            encode_ms=encode_ms,
            analysis_ms=analysis_ms,
        )

    def search_image(
        self,
        media_id: str,
        *,
        query_text: str | None = None,
        exclude_reference_media: bool = True,
        generate_embedding_if_missing: bool = True,
        options: HybridCommonOptions | None = None,
    ) -> HybridSearchBundle:
        """Hybrid image-similarity retrieval optionally reinforced by lexical text hints."""
        opts = options or HybridCommonOptions()
        t_an0 = time.perf_counter()
        explicit_domains = self._validate_domains(opts.domains)
        analysis = analyze_query(
            query_text=query_text,
            has_reference_image=True,
            media_type_filter=opts.filters.media_type,
            dataset_id=opts.filters.dataset_id,
            has_time_range_filter=(
                opts.filters.min_timestamp_ms is not None
                or opts.filters.max_timestamp_ms is not None
            ),
            profile_override=opts.profile,
            target_domains=explicit_domains,
        )
        profile = self._resolve_profile(opts.profile or analysis.recommended_profile)
        target_domains = self._select_target_domains(
            query_mode="image",
            profile=profile,
            analysis=analysis,
            explicit_domains=explicit_domains,
            media_type_filter=opts.filters.media_type,
        )
        analysis_ms = (time.perf_counter() - t_an0) * 1000.0

        resolved_indexes, model_info, notes = self._resolve_target_indexes(
            target_domains=target_domains, options=opts
        )
        if not resolved_indexes:
            raise IndexNotReadyError(
                "At least one dense vector index is required for image search."
            )

        img_vec, _ref_asset, ref_ms = self._resolve_reference_image_vector(
            model_id=model_info[0],
            media_id=media_id,
            generate_if_missing=generate_embedding_if_missing,
        )
        encode_ms = ref_ms
        text_vec: np.ndarray | None = None
        query_vec = img_vec
        if query_text and query_text.strip():
            t_vecs, txt_ms = self._encode_texts(
                model_id=model_info[0], texts=[query_text], truncate=opts.truncate
            )
            encode_ms += txt_ms
            text_vec = t_vecs[0]
            composed = compose_weighted_embedding(
                img_vec,
                text_vec,
                alpha=0.70,
                beta=0.30,
            )
            query_vec = composed.vector

        return self._execute_hybrid_pipeline(
            query_mode="image",
            raw_query_text=query_text,
            query_vector=query_vec,
            image_component_vec=img_vec,
            text_component_vec=text_vec,
            resolved_indexes=resolved_indexes,
            model_info=model_info,
            options=opts,
            analysis=analysis,
            profile=profile,
            positive_concept_vecs={},
            negative_concept_vecs={},
            negative_weight=self.settings.default_negative_concept_weight,
            spatial_eval_specs=[],
            require_spatial_satisfaction=False,
            exclude_media_id=media_id if exclude_reference_media else None,
            exclude_frame_id=None,
            max_gap_ms=self.settings.video_temporal_max_gap_ms,
            min_interval_frames=self.settings.video_temporal_min_frames,
            strategy_name=f"hybrid_{profile.name}",
            initial_limitations=notes,
            encode_ms=encode_ms,
            analysis_ms=analysis_ms,
        )

    def search_compositional(
        self,
        *,
        reference_media_id: str | None = None,
        reference_region_id: str | None = None,
        reference_frame_id: str | None = None,
        query_text: str | None = None,
        image_weight: float | None = None,
        text_weight: float | None = None,
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        spatial_constraints: Sequence[HybridSpatialConstraintSpec] = (),
        require_spatial_satisfaction: bool = False,
        exclude_reference_media: bool = True,
        options: HybridCommonOptions | None = None,
    ) -> HybridSearchBundle:
        """Hybrid compositional retrieval uniting multimodal fusion, FTS5, concepts, & spatial."""
        opts = options or HybridCommonOptions()
        t_an0 = time.perf_counter()
        explicit_domains = self._validate_domains(opts.domains)
        analysis = analyze_query(
            query_text=query_text,
            has_reference_image=bool(reference_media_id),
            has_reference_region=bool(reference_region_id),
            has_reference_frame=bool(reference_frame_id),
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            explicit_spatial_constraints_count=len(spatial_constraints),
            media_type_filter=opts.filters.media_type,
            dataset_id=opts.filters.dataset_id,
            has_time_range_filter=(
                opts.filters.min_timestamp_ms is not None
                or opts.filters.max_timestamp_ms is not None
            ),
            profile_override=opts.profile,
            target_domains=explicit_domains,
        )
        profile = self._resolve_profile(opts.profile or analysis.recommended_profile)
        target_domains = self._select_target_domains(
            query_mode="compositional",
            profile=profile,
            analysis=analysis,
            explicit_domains=explicit_domains,
            media_type_filter=opts.filters.media_type,
        )
        analysis_ms = (time.perf_counter() - t_an0) * 1000.0

        resolved_indexes, model_info, notes = self._resolve_target_indexes(
            target_domains=target_domains, options=opts
        )
        if not resolved_indexes:
            raise IndexNotReadyError(
                "At least one dense vector index is required for compositional search."
            )

        img_vec: np.ndarray | None = None
        excl_media: str | None = None
        excl_frame: str | None = None
        encode_ms = 0.0

        if reference_media_id is not None:
            img_vec, _a, r_ms = self._resolve_reference_image_vector(
                model_id=model_info[0],
                media_id=reference_media_id,
                generate_if_missing=True,
            )
            encode_ms += r_ms
            if exclude_reference_media:
                excl_media = reference_media_id
        elif reference_region_id is not None:
            img_vec, _reg, parent_asset, r_ms = self._resolve_reference_region_vector(
                model_id=model_info[0], region_id=reference_region_id
            )
            encode_ms += r_ms
            if exclude_reference_media:
                excl_media = parent_asset.id
        elif reference_frame_id is not None:
            img_vec, frame_row, parent_asset, r_ms = self._resolve_reference_frame_vector(
                model_id=model_info[0], frame_id=reference_frame_id
            )
            encode_ms += r_ms
            excl_frame = frame_row.id
            if exclude_reference_media:
                excl_media = parent_asset.id

        # Encode text, positive concepts, negative concepts, and spatial roles in minimal calls
        texts_to_encode: list[str] = []
        txt_idx: int | None = None
        effective_text = query_text.strip() if query_text and query_text.strip() else None
        if effective_text is None and positive_concepts and img_vec is None:
            effective_text = ", ".join(positive_concepts)
        if effective_text is None and spatial_constraints and img_vec is None:
            c0 = spatial_constraints[0]
            effective_text = f"{c0.subject} {c0.relationship.replace('_', ' ')} {c0.object}"

        if effective_text is not None:
            txt_idx = len(texts_to_encode)
            texts_to_encode.append(effective_text)

        pos_start = len(texts_to_encode)
        texts_to_encode.extend(positive_concepts)
        neg_start = len(texts_to_encode)
        texts_to_encode.extend(negative_concepts)

        sp_start = len(texts_to_encode)
        for sp in spatial_constraints:
            texts_to_encode.append(sp.subject)
            texts_to_encode.append(sp.object)

        encoded_list, txt_enc_ms = self._encode_texts(
            model_id=model_info[0], texts=texts_to_encode, truncate=opts.truncate
        )
        encode_ms += txt_enc_ms

        text_vec = encoded_list[txt_idx] if txt_idx is not None else None
        query_vec = self._compose_optional_vectors(
            img_vec,
            text_vec,
            image_weight=image_weight,
            text_weight=text_weight,
        )

        pos_vecs = {
            phrase: encoded_list[pos_start + i] for i, phrase in enumerate(positive_concepts)
        }
        neg_vecs = {
            phrase: encoded_list[neg_start + i] for i, phrase in enumerate(negative_concepts)
        }
        sp_eval_specs = [
            (sp, encoded_list[sp_start + 2 * i], encoded_list[sp_start + 2 * i + 1])
            for i, sp in enumerate(spatial_constraints)
        ]
        if sp_eval_specs and "region" not in resolved_indexes:
            notes.append("No region vector index available for spatial constraint evaluation.")

        neg_w = (
            self.settings.default_negative_concept_weight
            if negative_weight is None
            else negative_weight
        )

        raw_lexical_text = (
            " ".join(
                part
                for part in [
                    query_text or "",
                    " ".join(positive_concepts),
                    " ".join(f"{s.subject} {s.object}" for s in spatial_constraints),
                ]
                if part.strip()
            ).strip()
            or None
        )

        return self._execute_hybrid_pipeline(
            query_mode="compositional",
            raw_query_text=raw_lexical_text,
            query_vector=query_vec,
            image_component_vec=img_vec,
            text_component_vec=text_vec,
            resolved_indexes=resolved_indexes,
            model_info=model_info,
            options=opts,
            analysis=analysis,
            profile=profile,
            positive_concept_vecs=pos_vecs,
            negative_concept_vecs=neg_vecs,
            negative_weight=neg_w,
            spatial_eval_specs=sp_eval_specs,
            require_spatial_satisfaction=require_spatial_satisfaction,
            exclude_media_id=excl_media,
            exclude_frame_id=excl_frame,
            max_gap_ms=self.settings.video_temporal_max_gap_ms,
            min_interval_frames=self.settings.video_temporal_min_frames,
            strategy_name=f"hybrid_{profile.name}",
            initial_limitations=notes,
            encode_ms=encode_ms,
            analysis_ms=analysis_ms,
        )

    def _compose_optional_vectors(
        self,
        img_vec: np.ndarray | None,
        text_vec: np.ndarray | None,
        *,
        image_weight: float | None,
        text_weight: float | None,
    ) -> np.ndarray:
        if img_vec is None and text_vec is not None and image_weight is None:
            return text_vec
        if text_vec is None and img_vec is not None and text_weight is None:
            return img_vec
        alpha = self.settings.default_image_fusion_weight if image_weight is None else image_weight
        beta = self.settings.default_text_fusion_weight if text_weight is None else text_weight
        return compose_weighted_embedding(img_vec, text_vec, alpha=alpha, beta=beta).vector

    def search_video(
        self,
        *,
        query: str | None = None,
        reference_media_id: str | None = None,
        reference_frame_id: str | None = None,
        image_weight: float | None = None,
        text_weight: float | None = None,
        max_gap_ms: int | None = None,
        min_interval_frames: int | None = None,
        exclude_reference_media: bool = False,
        options: HybridCommonOptions | None = None,
    ) -> HybridSearchBundle:
        """Hybrid video search combining frames, segments, FTS5 metadata, and intervals."""
        base_opts = options or HybridCommonOptions()
        eff_filters = HybridSearchFilters(
            dataset_id=base_opts.filters.dataset_id,
            split=base_opts.filters.split,
            media_type="video",
            image_format=base_opts.filters.image_format,
            source_type=base_opts.filters.source_type,
            min_width=base_opts.filters.min_width,
            max_width=base_opts.filters.max_width,
            min_height=base_opts.filters.min_height,
            max_height=base_opts.filters.max_height,
            video_codec=base_opts.filters.video_codec,
            container_format=base_opts.filters.container_format,
            has_audio=base_opts.filters.has_audio,
            min_duration_ms=base_opts.filters.min_duration_ms,
            max_duration_ms=base_opts.filters.max_duration_ms,
            min_timestamp_ms=base_opts.filters.min_timestamp_ms,
            max_timestamp_ms=base_opts.filters.max_timestamp_ms,
            created_after=base_opts.filters.created_after,
            created_before=base_opts.filters.created_before,
        )
        opts = HybridCommonOptions(
            domains=base_opts.domains or ("video_frame", "video_segment"),
            profile=base_opts.profile or "video_scene",
            fusion_method=base_opts.fusion_method,
            rrf_k=base_opts.rrf_k,
            score_normalization=base_opts.score_normalization,
            channel_weights=base_opts.channel_weights,
            dense_candidate_limit=base_opts.dense_candidate_limit,
            sparse_candidate_limit=base_opts.sparse_candidate_limit,
            fused_pool_limit=base_opts.fused_pool_limit,
            rerank_candidate_limit=base_opts.rerank_candidate_limit,
            enable_reranking=base_opts.enable_reranking,
            enable_near_duplicate_suppression=base_opts.enable_near_duplicate_suppression,
            near_duplicate_threshold=base_opts.near_duplicate_threshold,
            enable_diversity=base_opts.enable_diversity,
            mmr_lambda=base_opts.mmr_lambda,
            enable_no_match_threshold=base_opts.enable_no_match_threshold,
            min_dense_confidence=base_opts.min_dense_confidence,
            exclude_class_labels=base_opts.exclude_class_labels,
            image_index_id=base_opts.image_index_id,
            region_index_id=base_opts.region_index_id,
            video_frame_index_id=base_opts.video_frame_index_id,
            video_segment_index_id=base_opts.video_segment_index_id,
            top_k=base_opts.top_k,
            truncate=base_opts.truncate,
            allow_stale=base_opts.allow_stale,
            explain=base_opts.explain,
            filters=eff_filters,
        )

        t_an0 = time.perf_counter()
        explicit_domains = self._validate_domains(opts.domains)
        analysis = analyze_query(
            query_text=query,
            has_reference_image=bool(reference_media_id),
            has_reference_frame=bool(reference_frame_id),
            media_type_filter="video",
            dataset_id=opts.filters.dataset_id,
            has_time_range_filter=(
                opts.filters.min_timestamp_ms is not None
                or opts.filters.max_timestamp_ms is not None
            ),
            profile_override=opts.profile,
            target_domains=explicit_domains,
        )
        profile = self._resolve_profile(opts.profile)
        analysis_ms = (time.perf_counter() - t_an0) * 1000.0

        resolved_indexes, model_info, notes = self._resolve_target_indexes(
            target_domains=explicit_domains or ("video_frame", "video_segment"),
            options=opts,
        )
        if not resolved_indexes:
            raise IndexNotReadyError(
                "At least one video_frame or video_segment vector index is required."
            )

        img_vec: np.ndarray | None = None
        excl_media: str | None = None
        excl_frame: str | None = None
        encode_ms = 0.0

        if reference_media_id is not None:
            img_vec, _, r_ms = self._resolve_reference_image_vector(
                model_id=model_info[0], media_id=reference_media_id, generate_if_missing=False
            )
            encode_ms += r_ms
            if exclude_reference_media:
                excl_media = reference_media_id
        elif reference_frame_id is not None:
            img_vec, frame_row, parent_asset, r_ms = self._resolve_reference_frame_vector(
                model_id=model_info[0], frame_id=reference_frame_id
            )
            encode_ms += r_ms
            excl_frame = frame_row.id
            if exclude_reference_media:
                excl_media = parent_asset.id

        text_vec: np.ndarray | None = None
        if query and query.strip():
            t_vecs, txt_ms = self._encode_texts(
                model_id=model_info[0], texts=[query], truncate=opts.truncate
            )
            encode_ms += txt_ms
            text_vec = t_vecs[0]

        query_vec = self._compose_optional_vectors(
            img_vec,
            text_vec,
            image_weight=image_weight,
            text_weight=text_weight,
        )

        return self._execute_hybrid_pipeline(
            query_mode="video",
            raw_query_text=query,
            query_vector=query_vec,
            image_component_vec=img_vec,
            text_component_vec=text_vec,
            resolved_indexes=resolved_indexes,
            model_info=model_info,
            options=opts,
            analysis=analysis,
            profile=profile,
            positive_concept_vecs={},
            negative_concept_vecs={},
            negative_weight=self.settings.default_negative_concept_weight,
            spatial_eval_specs=[],
            require_spatial_satisfaction=False,
            exclude_media_id=excl_media,
            exclude_frame_id=excl_frame,
            max_gap_ms=(
                self.settings.video_temporal_max_gap_ms if max_gap_ms is None else max_gap_ms
            ),
            min_interval_frames=(
                self.settings.video_temporal_min_frames
                if min_interval_frames is None
                else min_interval_frames
            ),
            strategy_name=f"hybrid_{profile.name}",
            initial_limitations=notes,
            encode_ms=encode_ms,
            analysis_ms=analysis_ms,
        )

    def compare_strategies(
        self,
        *,
        query: str,
        strategies: Sequence[str] = (
            "dense_only",
            "sparse_only",
            "weighted_score",
            "rrf",
            "weighted_rrf",
            "hybrid_rerank",
            "hybrid_rerank_mmr",
        ),
        options: HybridCommonOptions | None = None,
    ) -> HybridCompareBundle:
        """Compare multiple retrieval/fusion/re-ranking/diversity modes on the exact same query."""
        opts = options or HybridCommonOptions()
        top_k = self._validate_top_k(opts.top_k)
        explicit_domains = self._validate_domains(opts.domains)
        t_an0 = time.perf_counter()
        analysis = analyze_query(
            query_text=query,
            media_type_filter=opts.filters.media_type,
            dataset_id=opts.filters.dataset_id,
            has_time_range_filter=(
                opts.filters.min_timestamp_ms is not None
                or opts.filters.max_timestamp_ms is not None
            ),
            profile_override=opts.profile,
            target_domains=explicit_domains,
        )
        base_profile = self._resolve_profile(opts.profile or analysis.recommended_profile)
        target_domains = self._select_target_domains(
            query_mode="text",
            profile=base_profile,
            analysis=analysis,
            explicit_domains=explicit_domains,
            media_type_filter=opts.filters.media_type,
        )
        analysis_ms = (time.perf_counter() - t_an0) * 1000.0

        resolved_indexes, model_info, notes = self._resolve_target_indexes(
            target_domains=target_domains, options=opts
        )
        text_vec: np.ndarray | None = None
        encode_ms = 0.0
        if resolved_indexes:
            t_vecs, encode_ms = self._encode_texts(
                model_id=model_info[0], texts=[query], truncate=opts.truncate
            )
            text_vec = t_vecs[0]

        results: list[HybridCompareStrategyResult] = []
        for strat in strategies:
            strat_clean = str(strat).strip().lower()
            s_enable_dense = strat_clean != "sparse_only"
            s_enable_sparse = strat_clean != "dense_only"
            s_fusion = "weighted_score"
            s_rerank = False
            s_diversity = False
            s_weights = dict(opts.channel_weights or base_profile.channel_weights)

            if strat_clean == "dense_only":
                s_fusion = "weighted_rrf"
                s_weights["sparse_lexical"] = 0.0
            elif strat_clean == "sparse_only":
                s_fusion = "weighted_score"
                if "sparse_lexical" not in s_weights or s_weights["sparse_lexical"] <= 0.0:
                    s_weights["sparse_lexical"] = 1.0
            elif strat_clean == "weighted_score":
                s_fusion = "weighted_score"
            elif strat_clean == "rrf":
                s_fusion = "rrf"
            elif strat_clean == "weighted_rrf":
                s_fusion = "weighted_rrf"
            elif strat_clean == "hybrid_rerank":
                s_fusion = "weighted_rrf"
                s_rerank = True
            elif strat_clean == "hybrid_rerank_mmr":
                s_fusion = "weighted_rrf"
                s_rerank = True
                s_diversity = True
            else:
                raise ValidationAppError(f"Unsupported compare strategy '{strat}'.")

            s_opts = HybridCommonOptions(
                domains=opts.domains,
                profile=base_profile.name,
                fusion_method=s_fusion,
                rrf_k=opts.rrf_k,
                score_normalization=opts.score_normalization,
                channel_weights=s_weights,
                dense_candidate_limit=opts.dense_candidate_limit,
                sparse_candidate_limit=opts.sparse_candidate_limit,
                fused_pool_limit=opts.fused_pool_limit,
                rerank_candidate_limit=opts.rerank_candidate_limit,
                enable_reranking=s_rerank,
                enable_near_duplicate_suppression=opts.enable_near_duplicate_suppression,
                near_duplicate_threshold=opts.near_duplicate_threshold,
                enable_diversity=s_diversity,
                mmr_lambda=opts.mmr_lambda,
                enable_no_match_threshold=opts.enable_no_match_threshold,
                min_dense_confidence=opts.min_dense_confidence,
                exclude_class_labels=opts.exclude_class_labels,
                image_index_id=opts.image_index_id,
                region_index_id=opts.region_index_id,
                video_frame_index_id=opts.video_frame_index_id,
                video_segment_index_id=opts.video_segment_index_id,
                top_k=top_k,
                truncate=opts.truncate,
                allow_stale=opts.allow_stale,
                explain=opts.explain,
                lexical_field_weights=opts.lexical_field_weights,
                filters=opts.filters,
            )

            bundle = self._execute_hybrid_pipeline(
                query_mode="text",
                raw_query_text=query,
                query_vector=text_vec if s_enable_dense else None,
                image_component_vec=None,
                text_component_vec=text_vec if s_enable_dense else None,
                resolved_indexes=resolved_indexes if s_enable_dense else {},
                model_info=model_info if s_enable_dense else (None, None, None),
                options=s_opts,
                analysis=analysis,
                profile=base_profile,
                positive_concept_vecs={},
                negative_concept_vecs={},
                negative_weight=self.settings.default_negative_concept_weight,
                spatial_eval_specs=[],
                require_spatial_satisfaction=False,
                exclude_media_id=None,
                exclude_frame_id=None,
                max_gap_ms=self.settings.video_temporal_max_gap_ms,
                min_interval_frames=self.settings.video_temporal_min_frames,
                strategy_name=strat_clean,
                enable_dense=s_enable_dense,
                enable_sparse=s_enable_sparse,
                initial_limitations=notes,
                encode_ms=encode_ms if s_enable_dense else 0.0,
                analysis_ms=analysis_ms,
            )
            results.append(
                HybridCompareStrategyResult(
                    strategy_name=strat_clean,
                    fusion_method=bundle.fusion_method,
                    reranking_enabled=bundle.reranking_enabled,
                    diversity_enabled=bundle.diversity_enabled,
                    total_ms=bundle.stage_latencies_ms["total_ms"],
                    candidate_pool_count=bundle.candidate_pool_stats[
                        "post_constraint_unique_candidates"
                    ],
                    bundle=bundle,
                )
            )

        return HybridCompareBundle(query=query, top_k=top_k, strategies=results)
