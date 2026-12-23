"""Unified search orchestration delegating cleanly across existing Phase 04-09 engines."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import IndexNotReadyError, ValidationAppError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaAsset, VectorIndex
from backend.app.modules.search.compositional_service import (
    CompositionalSearchService,
    SpatialConstraintSpec,
)
from backend.app.modules.search.hybrid_service import (
    HybridCommonOptions,
    HybridSearchFilters,
    HybridSearchService,
    HybridSpatialConstraintSpec,
)
from backend.app.modules.search.lexical_service import LexicalIndexService
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SearchFilterParams,
    SemanticSearchService,
)
from backend.app.modules.video.search_service import (
    VideoSearchFilterParams,
    VideoSearchService,
)
from backend.app.schemas.unified_search import (
    SearchCapabilitiesData,
    UnifiedImageResultOut,
    UnifiedObjectResultOut,
    UnifiedProfileItemOut,
    UnifiedProfilesData,
    UnifiedSearchFiltersIn,
    UnifiedSearchRequest,
    UnifiedSearchResponseData,
    UnifiedVideoResultOut,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry, is_faiss_available
from ml.retrieval.query_analysis import analyze_query
from ml.training.validation import ModelAdaptationLifecycleService

VALID_MODE_TARGET_MATRIX: dict[str, list[str]] = {
    "semantic": ["image", "region", "video", "video_frame", "video_segment", "all"],
    "lexical": ["image", "video", "all"],
    "hybrid": ["image", "region", "video", "video_frame", "video_segment", "all"],
    "object": ["image", "region"],
    "compositional": ["image", "region", "video", "video_frame", "video_segment", "all"],
    "spatial": ["image", "region", "all"],
    "video": ["video", "video_frame", "video_segment"],
    "auto": ["image", "region", "video", "video_frame", "video_segment", "all"],
}

_SCORE_SEMANTICS_TEXT = (
    "Scores represent mode-specific ranking signals (cosine similarity for dense vectors, "
    "negated BM25 for SQLite FTS5 lexical matches, RRF/weighted fusion, or composite re-ranking) "
    "and are NOT calibrated probabilities. Heterogeneous raw channel scores are combined only "
    "after explicit per-channel normalization inside documented fusion profiles."
)


class UnifiedSearchService:
    """Stateless orchestrator routing unified queries cleanly to verified local search services."""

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
        self.semantic = SemanticSearchService(
            session,
            settings,
            storage_paths,
            encoder_registry,
            index_registry,
            detector_registry=detector_registry,
        )
        self.compositional = CompositionalSearchService(
            session,
            settings,
            storage_paths,
            encoder_registry,
            index_registry,
            detector_registry=detector_registry,
        )
        self.video = VideoSearchService(
            session,
            settings,
            storage_paths,
            encoder_registry,
            index_registry,
        )
        self.hybrid = HybridSearchService(
            session,
            settings,
            storage_paths,
            encoder_registry,
            index_registry,
            detector_registry=detector_registry,
        )
        self.lexical = LexicalIndexService(session, settings)

    # ------------------------------------------------------------------
    # Capabilities & Profiles Inspection (Zero Model Loading)
    # ------------------------------------------------------------------
    def get_capabilities(self) -> SearchCapabilitiesData:
        indexes = list(
            self.session.execute(select(VectorIndex).order_by(VectorIndex.created_at.desc()))
            .scalars()
            .all()
        )
        by_domain_counts: dict[str, int] = {
            "image": 0,
            "region": 0,
            "video_frame": 0,
            "video_segment": 0,
        }
        ready_by_domain: dict[str, list[dict[str, Any]]] = {
            "image": [],
            "region": [],
            "video_frame": [],
            "video_segment": [],
        }
        for idx in indexes:
            if idx.index_domain in by_domain_counts and idx.status == "ready":
                by_domain_counts[idx.index_domain] += int(idx.vector_count)
                ready_by_domain[idx.index_domain].append(
                    {
                        "id": idx.id,
                        "index_name": idx.index_name,
                        "model_id": idx.model_id,
                        "vector_count": idx.vector_count,
                        "backend_type": idx.backend_type,
                        "active_generation": idx.active_generation,
                    }
                )

        active_model = ModelAdaptationLifecycleService(
            self.session, self.settings, self.storage_paths
        ).resolve_active_model()

        return SearchCapabilitiesData(
            supported_modes=list(VALID_MODE_TARGET_MATRIX.keys()),
            supported_targets=["image", "region", "video", "video_frame", "video_segment", "all"],
            valid_mode_target_matrix=VALID_MODE_TARGET_MATRIX,
            vector_backend_active=self.settings.default_vector_backend
            if self.settings.default_vector_backend != "auto"
            else ("faiss" if is_faiss_available() else "numpy"),
            faiss_available=is_faiss_available(),
            lexical_backend_active=self.lexical.active_backend_type(),
            indexed_vectors_by_domain=by_domain_counts,
            ready_indexes_by_domain=ready_by_domain,
            default_model_identifier=str(active_model["model_identifier"]),
            default_model_revision=str(active_model["model_revision"]),
            active_model_source=str(active_model["source"]),
            limitations=[
                "Cosine/BM25/hybrid scores are uncalibrated ranking signals, not probabilities.",
                "Spatial constraints operate on 2D detected COCO boxes without 3D depth modeling.",
                "Video search relies on keyframe/mean-pooled CLIP representations, "
                + "not temporal CNNs.",
            ],
        )

    def get_profiles(self) -> UnifiedProfilesData:
        specs = self.hybrid.list_profiles()
        mode_map = {
            "semantic": ["semantic", "hybrid", "auto"],
            "exact_keyword": ["lexical", "hybrid", "auto"],
            "object_centric": ["object", "hybrid"],
            "spatial": ["spatial", "compositional"],
            "visual_similarity": ["semantic", "compositional"],
            "compositional": ["compositional", "hybrid"],
            "video_scene": ["video", "hybrid"],
            "balanced_hybrid": ["hybrid", "auto"],
        }
        items = [
            UnifiedProfileItemOut(
                name="phase09_validated_hybrid",
                description=(
                    "Phase 09 validation-tuned hybrid preset disabling unverified RT-DETR lexical "
                    "label noise (detector_label_weight=0.0, sparse_channel_weight=0.30, rrf_k=60)."
                ),
                status="validated_default",
                recommended_modes=["hybrid", "auto"],
                enabled_channels=[
                    "dense_image",
                    "dense_region",
                    "sparse_lexical",
                    "dense_video_frame",
                ],
                fusion_method="weighted_rrf",
                channel_weights={
                    "dense_image": 1.0,
                    "dense_region": 0.45,
                    "sparse_lexical": 0.30,
                    "dense_video_frame": 0.85,
                },
                enable_rerank=True,
                rerank_weights={
                    "global_semantic": 0.60,
                    "best_region_semantic": 0.25,
                    "lexical_relevance": 0.15,
                },
                enable_diversity=False,
                mmr_lambda=0.80,
                notes=[
                    "Selected strictly on Phase 09 validation split without touching test labels.",
                    "Held-out fixed-corpus test MRR@5 reached 0.9286 vs dense_only 0.4571.",
                ],
                limitations=[
                    "Validated on small fixed-corpus workspace set; unseen-media transfer untested."
                ],
            )
        ]
        for sp in specs:
            items.append(
                UnifiedProfileItemOut(
                    name=sp.name,
                    description=sp.description,
                    status="baseline_heuristic",
                    recommended_modes=mode_map.get(sp.name, ["hybrid"]),
                    enabled_channels=list(sp.enabled_channels),
                    fusion_method=sp.fusion_method,
                    channel_weights=dict(sp.channel_weights),
                    enable_rerank=sp.enable_rerank,
                    rerank_weights=dict(sp.rerank_weights),
                    enable_diversity=sp.enable_diversity,
                    mmr_lambda=sp.mmr_lambda,
                    notes=["Phase 08 heuristic retrieval profile."],
                    limitations=list(sp.limitations),
                )
            )
        return UnifiedProfilesData(
            validated_default_profile="phase09_validated_hybrid",
            profiles=items,
        )

    # ------------------------------------------------------------------
    # Filter & Option Helpers
    # ------------------------------------------------------------------
    def _effective_filters(self, req: UnifiedSearchRequest) -> UnifiedSearchFiltersIn:
        base = req.filters or UnifiedSearchFiltersIn()
        if req.dataset_id is not None and base.dataset_id is None:
            return base.model_copy(update={"dataset_id": req.dataset_id})
        return base

    def _to_image_filters(self, f: UnifiedSearchFiltersIn) -> SearchFilterParams | None:
        p = SearchFilterParams(
            dataset_id=f.dataset_id,
            split=f.split,
            media_type=f.media_type,
            image_format=f.image_format,
            source_type=f.source_type,
            min_width=f.min_width,
            max_width=f.max_width,
            min_height=f.min_height,
            max_height=f.max_height,
            created_after=f.created_after,
            created_before=f.created_before,
        )
        return p if p.has_any() else None

    def _to_object_filters(self, f: UnifiedSearchFiltersIn) -> ObjectSearchFilterParams | None:
        p = ObjectSearchFilterParams(
            dataset_id=f.dataset_id,
            split=f.split,
            media_type=f.media_type,
            image_format=f.image_format,
            source_type=f.source_type,
            min_width=f.min_width,
            max_width=f.max_width,
            min_height=f.min_height,
            max_height=f.max_height,
            created_after=f.created_after,
            created_before=f.created_before,
            class_label=f.class_label,
            min_confidence=f.min_confidence,
            min_area_pixels=f.min_area_pixels,
        )
        return p if p.has_any() else None

    def _to_video_filters(self, f: UnifiedSearchFiltersIn) -> VideoSearchFilterParams:
        return VideoSearchFilterParams(
            dataset_id=f.dataset_id,
            split=f.split,
            source_type=f.source_type,
            video_codec=f.video_codec,
            container_format=f.container_format,
            has_audio=f.has_audio,
            min_duration_ms=f.min_duration_ms,
            max_duration_ms=f.max_duration_ms,
            min_width=f.min_width,
            max_width=f.max_width,
            min_height=f.min_height,
            max_height=f.max_height,
            min_timestamp_ms=f.min_timestamp_ms,
            max_timestamp_ms=f.max_timestamp_ms,
            created_after=f.created_after,
            created_before=f.created_before,
        )

    def _to_hybrid_options(
        self,
        req: UnifiedSearchRequest,
        f: UnifiedSearchFiltersIn,
        *,
        domains: tuple[str, ...] | None,
    ) -> HybridCommonOptions:
        profile_name = req.profile
        ch_weights = None
        rrf_k = None
        lex_weights = None
        if profile_name == "phase09_validated_hybrid":
            profile_name = "balanced_hybrid"
            rrf_k = 60
            ch_weights = {
                "dense_image": 1.0,
                "dense_region": 0.45,
                "sparse_lexical": 0.30,
                "dense_video_frame": 0.85,
            }
            lex_weights = {
                "original_filename": 2.0,
                "captions_text": 1.8,
                "detector_labels_text": 0.0,
                "dataset_names_text": 1.2,
                "video_metadata_text": 1.0,
                "user_descriptions_text": 1.0,
            }

        return HybridCommonOptions(
            domains=domains,
            profile=profile_name,
            fusion_method=req.fusion_method,
            rrf_k=rrf_k,
            score_normalization=req.score_normalization,
            channel_weights=ch_weights,
            enable_reranking=req.enable_reranking,
            enable_diversity=req.enable_diversity,
            mmr_lambda=req.mmr_lambda,
            enable_no_match_threshold=req.enable_no_match_threshold,
            min_dense_confidence=req.min_score,
            exclude_class_labels=tuple(req.exclude_class_labels),
            image_index_id=req.index_id,
            region_index_id=req.region_index_id,
            video_frame_index_id=req.video_frame_index_id,
            video_segment_index_id=req.video_segment_index_id,
            top_k=req.top_k,
            truncate=req.truncate,
            allow_stale=req.allow_stale,
            explain=req.explain,
            lexical_field_weights=lex_weights,
            filters=HybridSearchFilters(
                dataset_id=f.dataset_id,
                split=f.split,
                media_type=f.media_type,
                image_format=f.image_format,
                source_type=f.source_type,
                min_width=f.min_width,
                max_width=f.max_width,
                min_height=f.min_height,
                max_height=f.max_height,
                video_codec=f.video_codec,
                container_format=f.container_format,
                has_audio=f.has_audio,
                min_duration_ms=f.min_duration_ms,
                max_duration_ms=f.max_duration_ms,
                min_timestamp_ms=f.min_timestamp_ms,
                max_timestamp_ms=f.max_timestamp_ms,
                created_after=f.created_after,
                created_before=f.created_before,
            ),
        )

    def _check_model_compatibility(
        self,
        req: UnifiedSearchRequest,
        used_indexes: list[VectorIndex | None],
    ) -> None:
        if not req.model_id:
            return
        for idx in used_indexes:
            if idx is not None and idx.model_id != req.model_id:
                raise ValidationAppError(
                    f"Requested model_id '{req.model_id}' mismatches active index model "
                    f"'{idx.model_id}'. Build an index for '{req.model_id}' or specify index_id.",
                    error_code="model_index_mismatch",
                )

    # ------------------------------------------------------------------
    # Deterministic Validation & Routing
    # ------------------------------------------------------------------
    def _validate_and_route(
        self,
        req: UnifiedSearchRequest,
        *,
        has_uploaded_image: bool = False,
    ) -> tuple[str, str, list[str], dict[str, Any]]:
        valid_targets = VALID_MODE_TARGET_MATRIX[req.mode]
        if req.target not in valid_targets:
            raise ValidationAppError(
                f"Incompatible search combination: mode='{req.mode}' does not support "
                f"target='{req.target}'. Supported targets for '{req.mode}': {valid_targets}.",
                error_code="invalid_search_combination",
            )

        has_visual = bool(
            has_uploaded_image
            or req.reference_media_id
            or req.reference_region_id
            or req.reference_frame_id
        )
        fallback_reasons: list[str] = []

        if req.mode == "lexical" and not req.query:
            raise ValidationAppError(
                "Lexical search requires a non-empty natural-language or keyword 'query'.",
                error_code="invalid_search_combination",
            )
        if req.mode == "lexical" and has_visual:
            raise ValidationAppError(
                "Lexical search operates purely on text metadata and cannot take a visual input.",
                error_code="invalid_search_combination",
            )
        if req.mode == "object" and has_visual and req.reference_frame_id:
            raise ValidationAppError(
                "Object search does not accept reference_frame_id; "
                + "use image/region or mode='video'.",
                error_code="invalid_search_combination",
            )
        if req.mode == "spatial" and not req.spatial_constraints and not req.query:
            raise ValidationAppError(
                "Spatial search requires structured spatial_constraints or a spatial query string.",
                error_code="invalid_search_combination",
            )

        qa = (
            analyze_query(
                query_text=req.query or "",
                has_reference_image=bool(has_uploaded_image or req.reference_media_id),
                has_reference_region=bool(req.reference_region_id),
                has_reference_frame=bool(req.reference_frame_id),
                positive_concepts=tuple(req.positive_concepts),
                negative_concepts=tuple(req.negative_concepts),
                explicit_spatial_constraints_count=len(req.spatial_constraints),
                media_type_filter=req.filters.media_type if req.filters else None,
                dataset_id=req.dataset_id,
                has_time_range_filter=bool(
                    req.filters
                    and (
                        req.filters.min_timestamp_ms is not None
                        or req.filters.max_timestamp_ms is not None
                    )
                ),
                profile_override=req.profile,
            )
            if req.query
            else None
        )
        resolved_mode = req.mode
        resolved_target = req.target

        if req.mode == "auto":
            if resolved_target in {"video", "video_frame", "video_segment"}:
                resolved_mode = "video"
                fallback_reasons.append(
                    f"Auto-routed target='{resolved_target}' to video retrieval pipeline."
                )
            elif req.spatial_constraints or (
                qa is not None and qa.detected_intent == "spatial" and resolved_target != "video"
            ):
                resolved_mode = "spatial"
                fallback_reasons.append(
                    "Auto-routed to 2D spatial constraint retrieval based on "
                    + "explicit geometry/cues."
                )
            elif (
                (has_visual and req.query)
                or req.positive_concepts
                or req.negative_concepts
                or req.source_description
            ):
                resolved_mode = "compositional"
                fallback_reasons.append(
                    "Auto-routed to compositional fusion (visual + text/concepts)."
                )
            elif resolved_target == "region":
                resolved_mode = "object"
                fallback_reasons.append("Auto-routed target='region' to object-region retrieval.")
            elif req.reference_frame_id:
                resolved_mode = "video"
                resolved_target = "video_frame"
                fallback_reasons.append("Auto-routed reference_frame_id to video_frame search.")
            elif req.reference_region_id:
                resolved_mode = "object"
                resolved_target = "region"
                fallback_reasons.append("Auto-routed reference_region_id to object region search.")
            elif has_visual and not req.query:
                resolved_mode = "semantic"
                fallback_reasons.append(
                    "Auto-routed visual-only query to dense semantic similarity."
                )
            elif resolved_target == "all":
                resolved_mode = "hybrid"
                fallback_reasons.append(
                    "Auto-routed multi-domain target='all' text query to hybrid "
                    + "fusion + re-ranking."
                )
            elif qa is not None and qa.detected_intent == "exact_keyword":
                # Check if lexical index has documents cleanly; fall back to semantic if unbuilt
                lex_st = self.lexical.get_status()
                if lex_st.total_documents > 0:
                    resolved_mode = "hybrid"
                    fallback_reasons.append(
                        "Auto-routed exact/keyword intent to hybrid dense+FTS5 pipeline."
                    )
                else:
                    resolved_mode = "semantic"
                    fallback_reasons.append(
                        "Exact keyword intent detected, but sparse lexical index is empty; "
                        "falling back cleanly to dense semantic retrieval."
                    )
            else:
                # Default image text auto-routing: prefer hybrid if lexical ready, else semantic
                lex_st = self.lexical.get_status()
                if lex_st.total_documents > 0 and not req.min_score:
                    resolved_mode = "hybrid"
                    fallback_reasons.append(
                        "Auto-routed text-to-image search to hybrid retrieval "
                        + "(lexical index active)."
                    )
                else:
                    resolved_mode = "semantic"
                    fallback_reasons.append("Auto-routed to dense semantic image retrieval.")
        else:
            if resolved_mode == "video" and resolved_target == "video":
                resolved_target = "video"
            if resolved_mode == "object" and req.group_by_parent_image:
                fallback_reasons.append("Grouping matched object regions by parent image.")

        qa_summary = (
            {
                "raw_query": qa.raw_query_text,
                "detected_intent": qa.detected_intent,
                "recommended_profile": qa.recommended_profile,
                "lexical_terms": list(qa.lexical_terms),
                "exact_filename_tokens": list(qa.exact_filename_tokens),
                "parsing_limitations": list(qa.parsing_limitations),
            }
            if qa is not None
            else {"reference_only": True}
        )
        return resolved_mode, resolved_target, fallback_reasons, qa_summary

    # ------------------------------------------------------------------
    # Orchestrated Execution (JSON + Uploaded Media Paths)
    # ------------------------------------------------------------------
    def execute_search(
        self,
        req: UnifiedSearchRequest,
        *,
        uploaded_image_path: Path | None = None,
        uploaded_filename: str | None = None,
        uploaded_mime: str | None = None,
        crop_box: tuple[float, float, float, float] | None = None,
    ) -> UnifiedSearchResponseData:
        started = time.perf_counter()
        resolved_mode, resolved_target, fallbacks, qa_summary = self._validate_and_route(
            req,
            has_uploaded_image=uploaded_image_path is not None,
        )
        filters = self._effective_filters(req)
        warnings: list[str] = []

        if crop_box is not None and uploaded_image_path is None:
            raise ValidationAppError("crop_box requires an uploaded image.")

        # 1. Lexical-only mode
        if resolved_mode == "lexical":
            assert req.query is not None
            lex_limit = req.top_k or self.settings.default_top_k
            lex_out = self.lexical.search_lexical(
                req.query,
                limit=lex_limit,
                media_type=(
                    "video"
                    if resolved_target == "video"
                    else ("image" if resolved_target == "image" else filters.media_type)
                ),
                dataset_id=filters.dataset_id,
                split=filters.split,
                source_type=filters.source_type,
                min_width=filters.min_width,
                max_width=filters.max_width,
                min_height=filters.min_height,
                max_height=filters.max_height,
                video_codec=filters.video_codec,
                container_format=filters.container_format,
                has_audio=filters.has_audio,
                min_duration_ms=filters.min_duration_ms,
                max_duration_ms=filters.max_duration_ms,
                created_after=filters.created_after,
                created_before=filters.created_before,
                allow_unbuilt_empty=False,
                allow_stale=True,
            )
            media_ids = [c.parent_media_id for c in lex_out.candidates]
            assets_map = (
                {
                    a.id: a
                    for a in self.session.execute(
                        select(MediaAsset).where(MediaAsset.id.in_(media_ids))
                    )
                    .scalars()
                    .all()
                }
                if media_ids
                else {}
            )
            results = []
            for rank_i, cand in enumerate(lex_out.candidates, start=1):
                asset = assets_map.get(cand.parent_media_id)
                if asset is None:
                    continue
                if asset.media_type == "video":
                    results.append(
                        UnifiedVideoResultOut(
                            result_id=asset.id,
                            result_type="video",
                            parent_media_id=asset.id,
                            video_id=asset.id,
                            rank=rank_i,
                            display_title=asset.original_filename,
                            media_type=asset.media_type,
                            thumbnail_url=f"/v1/media/{asset.id}/thumbnail"
                            if asset.thumbnail_path
                            else None,
                            content_url=f"/v1/media/{asset.id}/content",
                            playback_url=f"/v1/media/{asset.id}/content",
                            retrieval_strategy="lexical_bm25",
                            ranking_score=round(float(cand.raw_score), 6),
                            score_type="fts5_bm25_negated",
                            component_scores={"bm25_relevance": round(float(cand.raw_score), 6)},
                            explanation={
                                "backend_type": lex_out.backend_type,
                                "safe_query": lex_out.safe_fts_query,
                                "matched_terms": list(lex_out.extracted_terms),
                            }
                            if req.explain
                            else None,
                            metadata={
                                "duration_ms": asset.duration_ms,
                                "mime_type": asset.mime_type,
                            },
                        )
                    )
                else:
                    results.append(
                        UnifiedImageResultOut(
                            result_id=asset.id,
                            parent_media_id=asset.id,
                            rank=rank_i,
                            display_title=asset.original_filename,
                            media_type=asset.media_type,
                            thumbnail_url=f"/v1/media/{asset.id}/thumbnail"
                            if asset.thumbnail_path
                            else None,
                            content_url=f"/v1/media/{asset.id}/content",
                            retrieval_strategy="lexical_bm25",
                            ranking_score=round(float(cand.raw_score), 6),
                            score_type="fts5_bm25_negated",
                            component_scores={"bm25_relevance": round(float(cand.raw_score), 6)},
                            explanation={
                                "backend_type": lex_out.backend_type,
                                "safe_query": lex_out.safe_fts_query,
                                "matched_terms": list(lex_out.extracted_terms),
                            }
                            if req.explain
                            else None,
                            metadata={
                                "width": asset.width,
                                "height": asset.height,
                                "mime_type": asset.mime_type,
                            },
                        )
                    )
            total_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return UnifiedSearchResponseData(
                requested_mode=req.mode,
                resolved_mode="lexical",
                requested_target=req.target,
                resolved_target=resolved_target,
                applied_strategy=lex_out.backend_type,
                profile_applied="exact_keyword",
                fallback_reasons=fallbacks,
                query_interpretation=qa_summary,
                candidate_counts={
                    "indexed_documents": lex_out.total_documents,
                    "lexical_hits": len(lex_out.candidates),
                },
                result_count=len(results),
                execution_timing_ms={"lexical_ms": lex_out.search_ms, "total_ms": total_ms},
                warnings=list(lex_out.limitations),
                applied_filters=filters.model_dump(exclude_none=True),
                score_semantics=_SCORE_SEMANTICS_TEXT,
                results=results,
            )

        # 2. Semantic mode
        if resolved_mode == "semantic":
            if resolved_target == "region":
                return self._run_object_mode(
                    req,
                    resolved_mode="semantic",
                    resolved_target="region",
                    fallbacks=fallbacks,
                    qa_summary=qa_summary,
                    filters=filters,
                    uploaded_image_path=uploaded_image_path,
                    uploaded_filename=uploaded_filename,
                    uploaded_mime=uploaded_mime,
                    crop_box=crop_box,
                )
            if resolved_target in {"video", "video_frame", "video_segment"}:
                return self._run_video_mode(
                    req,
                    resolved_mode="semantic",
                    resolved_target=resolved_target,
                    fallbacks=fallbacks,
                    qa_summary=qa_summary,
                    filters=filters,
                    uploaded_image_path=uploaded_image_path,
                    uploaded_filename=uploaded_filename,
                    uploaded_mime=uploaded_mime,
                )
            # Semantic image or fallback if mode="semantic"&target="all"
            if resolved_target == "all":
                fallbacks.append(
                    "Dense semantic-only target='all' delegates to hybrid dense-only "
                    + "channels across available domains."
                )
                return self._run_hybrid_mode(
                    req,
                    resolved_mode="hybrid",
                    resolved_target="all",
                    fallbacks=fallbacks,
                    qa_summary=qa_summary,
                    filters=filters,
                    domains=("image", "region", "video_frame", "video_segment"),
                    uploaded_image_path=uploaded_image_path,
                    uploaded_filename=uploaded_filename,
                    uploaded_mime=uploaded_mime,
                    dense_only_override=True,
                )

            img_filters = self._to_image_filters(filters)
            if uploaded_image_path is not None:
                bundle = self.semantic.search_by_local_query_image(
                    image_path=uploaded_image_path,
                    original_filename=uploaded_filename or "query.png",
                    declared_mime=uploaded_mime,
                    index_id=req.index_id,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    filters=img_filters,
                    allow_stale=req.allow_stale,
                )
            elif req.reference_media_id is not None:
                bundle = self.semantic.search_by_media_id(
                    media_id=req.reference_media_id,
                    index_id=req.index_id,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    exclude_query_media=req.exclude_reference,
                    filters=img_filters,
                    allow_stale=req.allow_stale,
                )
            elif req.query is not None:
                bundle = self.semantic.search_by_text(
                    query=req.query,
                    index_id=req.index_id,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    truncate=req.truncate,
                    filters=img_filters,
                    allow_stale=req.allow_stale,
                )
            else:
                raise ValidationAppError(
                    "Semantic image search requires query text, reference_media_id, "
                    + "or uploaded image."
                )

            self._check_model_compatibility(req, [bundle.index])
            idx = bundle.index
            results = [
                UnifiedImageResultOut(
                    result_id=h.media_id,
                    parent_media_id=h.media_id,
                    rank=h.rank,
                    display_title=h.original_filename,
                    media_type="image",
                    thumbnail_url=h.thumbnail_url,
                    content_url=h.content_url,
                    retrieval_strategy=f"dense_{bundle.query_type}",
                    model_id=idx.model_id,
                    model_identifier=idx.model.model_identifier if idx.model else None,
                    model_revision=idx.model.model_revision if idx.model else None,
                    index_id=idx.id,
                    index_name=idx.index_name,
                    index_generation=idx.active_generation,
                    ranking_score=h.similarity_score,
                    score_type="cosine_similarity",
                    component_scores={"cosine_similarity": h.similarity_score},
                    explanation={"vector_id": h.vector_id, "backend_type": idx.backend_type}
                    if req.explain
                    else None,
                    metadata={
                        "width": h.width,
                        "height": h.height,
                        "mime_type": h.mime_type,
                        "dataset_memberships": h.dataset_memberships,
                    },
                )
                for h in bundle.hits
            ]
            if bundle.index_stale:
                warnings.append(f"Vector index '{idx.index_name}' is stale; sync recommended.")
            return UnifiedSearchResponseData(
                requested_mode=req.mode,
                resolved_mode="semantic",
                requested_target=req.target,
                resolved_target="image",
                applied_strategy=f"dense_{idx.backend_type}",
                fallback_reasons=fallbacks,
                query_interpretation=qa_summary,
                candidate_counts={"indexed_vectors": idx.vector_count},
                result_count=len(results),
                execution_timing_ms={
                    "query_encode_ms": bundle.query_encode_ms,
                    "vector_search_ms": bundle.vector_search_ms,
                    "metadata_resolve_ms": bundle.metadata_resolve_ms,
                    "total_ms": bundle.total_ms,
                },
                warnings=warnings,
                applied_filters=bundle.applied_filters,
                score_semantics=_SCORE_SEMANTICS_TEXT,
                results=results,
            )

        # 3. Object mode
        if resolved_mode == "object":
            return self._run_object_mode(
                req,
                resolved_mode="object",
                resolved_target=resolved_target,
                fallbacks=fallbacks,
                qa_summary=qa_summary,
                filters=filters,
                uploaded_image_path=uploaded_image_path,
                uploaded_filename=uploaded_filename,
                uploaded_mime=uploaded_mime,
                crop_box=crop_box,
            )

        # 4. Compositional & Spatial modes
        if resolved_mode in {"compositional", "spatial"}:
            return self._run_compositional_or_spatial_mode(
                req,
                resolved_mode=resolved_mode,
                resolved_target=resolved_target,
                fallbacks=fallbacks,
                qa_summary=qa_summary,
                filters=filters,
                uploaded_image_path=uploaded_image_path,
                uploaded_filename=uploaded_filename,
                uploaded_mime=uploaded_mime,
                crop_box=crop_box,
            )

        # 5. Video mode
        if resolved_mode == "video":
            return self._run_video_mode(
                req,
                resolved_mode="video",
                resolved_target=resolved_target,
                fallbacks=fallbacks,
                qa_summary=qa_summary,
                filters=filters,
                uploaded_image_path=uploaded_image_path,
                uploaded_filename=uploaded_filename,
                uploaded_mime=uploaded_mime,
            )

        # 6. Hybrid mode
        target_domains: tuple[str, ...] | None = None
        if resolved_target == "image":
            target_domains = ("image", "region")
        elif resolved_target == "region":
            target_domains = ("region",)
        elif resolved_target in {"video", "video_frame"}:
            target_domains = ("video_frame", "video_segment")
        elif resolved_target == "video_segment":
            target_domains = ("video_segment",)
        elif resolved_target == "all":
            target_domains = ("image", "region", "video_frame", "video_segment")

        return self._run_hybrid_mode(
            req,
            resolved_mode="hybrid",
            resolved_target=resolved_target,
            fallbacks=fallbacks,
            qa_summary=qa_summary,
            filters=filters,
            domains=target_domains,
            uploaded_image_path=uploaded_image_path,
            uploaded_filename=uploaded_filename,
            uploaded_mime=uploaded_mime,
            dense_only_override=False,
        )

    # ------------------------------------------------------------------
    # Specialized Dispatch Helpers
    # ------------------------------------------------------------------
    def _run_object_mode(
        self,
        req: UnifiedSearchRequest,
        *,
        resolved_mode: str,
        resolved_target: str,
        fallbacks: list[str],
        qa_summary: dict[str, Any],
        filters: UnifiedSearchFiltersIn,
        uploaded_image_path: Path | None,
        uploaded_filename: str | None,
        uploaded_mime: str | None,
        crop_box: tuple[float, float, float, float] | None,
    ) -> UnifiedSearchResponseData:
        obj_filters = self._to_object_filters(filters)
        region_idx_id = req.region_index_id or (
            req.index_id if resolved_target == "region" else None
        )
        group = req.group_by_parent_image or resolved_target == "image"

        if uploaded_image_path is not None:
            bundle = self.semantic.search_objects_by_local_query_image(
                image_path=uploaded_image_path,
                original_filename=uploaded_filename or "query.png",
                declared_mime=uploaded_mime,
                crop_box=crop_box,
                index_id=region_idx_id,
                top_k=req.top_k,
                min_score=req.min_score,
                group_by_parent_image=group,
                filters=obj_filters,
                allow_stale=req.allow_stale,
            )
        elif req.reference_region_id is not None:
            bundle = self.semantic.search_objects_by_region_id(
                region_id=req.reference_region_id,
                index_id=region_idx_id,
                top_k=req.top_k,
                min_score=req.min_score,
                group_by_parent_image=group,
                exclude_query_region=req.exclude_reference,
                filters=obj_filters,
                allow_stale=req.allow_stale,
            )
        elif req.query is not None:
            bundle = self.semantic.search_objects_by_text(
                query=req.query,
                index_id=region_idx_id,
                top_k=req.top_k,
                min_score=req.min_score,
                truncate=req.truncate,
                group_by_parent_image=group,
                filters=obj_filters,
                allow_stale=req.allow_stale,
            )
        else:
            raise ValidationAppError(
                "Object search requires text query, reference_region_id, or uploaded image/crop."
            )

        idx = bundle.index
        self._check_model_compatibility(req, [idx])
        results: list[Any] = []
        if group:
            for g in bundle.grouped_hits:
                br = g.best_region
                results.append(
                    UnifiedObjectResultOut(
                        result_id=br.region_id,
                        parent_media_id=g.parent_media_id,
                        rank=g.rank,
                        display_title=f"{g.original_filename} ({br.class_label})",
                        media_type="image",
                        thumbnail_url=g.thumbnail_url,
                        content_url=g.content_url,
                        retrieval_strategy="object_parent_grouped",
                        model_id=idx.model_id,
                        model_identifier=idx.model.model_identifier if idx.model else None,
                        model_revision=idx.model.model_revision if idx.model else None,
                        index_id=idx.id,
                        index_name=idx.index_name,
                        index_generation=idx.active_generation,
                        ranking_score=g.max_similarity_score,
                        score_type="cosine_similarity",
                        component_scores={
                            "max_region_similarity": g.max_similarity_score,
                            "detector_confidence": br.detector_confidence,
                        },
                        explanation={
                            "matched_region_count": g.matched_region_count,
                            "matched_region_ids": [m.region_id for m in g.matched_regions],
                        }
                        if req.explain
                        else None,
                        metadata={
                            "original_filename": g.original_filename,
                            "dataset_memberships": g.dataset_memberships,
                        },
                        region_id=br.region_id,
                        object_class=br.class_label,
                        detection_confidence=br.detector_confidence,
                        bbox_xyxy=list(br.bbox_xyxy),
                        normalized_bbox_xyxy=list(br.normalized_bbox_xyxy),
                        source_width=br.source_width,
                        source_height=br.source_height,
                    )
                )
        else:
            for h in bundle.region_hits:
                results.append(
                    UnifiedObjectResultOut(
                        result_id=h.region_id,
                        parent_media_id=h.parent_media_id,
                        rank=h.rank,
                        display_title=f"{h.original_filename} [{h.class_label}]",
                        media_type="image",
                        thumbnail_url=h.thumbnail_url,
                        content_url=h.content_url,
                        retrieval_strategy="object_region_clip",
                        model_id=idx.model_id,
                        model_identifier=idx.model.model_identifier if idx.model else None,
                        model_revision=idx.model.model_revision if idx.model else None,
                        index_id=idx.id,
                        index_name=idx.index_name,
                        index_generation=idx.active_generation,
                        ranking_score=h.similarity_score,
                        score_type="cosine_similarity",
                        component_scores={
                            "cosine_similarity": h.similarity_score,
                            "detector_confidence": h.detector_confidence,
                        },
                        explanation={"vector_id": h.vector_id, "region_type": h.region_type}
                        if req.explain
                        else None,
                        metadata={
                            "original_filename": h.original_filename,
                            "area_pixels": h.area_pixels,
                            "dataset_memberships": h.dataset_memberships,
                        },
                        region_id=h.region_id,
                        object_class=h.class_label,
                        detection_confidence=h.detector_confidence,
                        bbox_xyxy=list(h.bbox_xyxy),
                        normalized_bbox_xyxy=list(h.normalized_bbox_xyxy),
                        source_width=h.source_width,
                        source_height=h.source_height,
                    )
                )

        return UnifiedSearchResponseData(
            requested_mode=req.mode,
            resolved_mode=resolved_mode,
            requested_target=req.target,
            resolved_target="image" if group else "region",
            applied_strategy="object_parent_grouped" if group else "object_region_clip",
            fallback_reasons=fallbacks,
            query_interpretation=qa_summary,
            candidate_counts={"indexed_regions": idx.vector_count},
            result_count=len(results),
            execution_timing_ms={
                "query_encode_ms": bundle.query_encode_ms,
                "vector_search_ms": bundle.vector_search_ms,
                "metadata_resolve_ms": bundle.metadata_resolve_ms,
                "total_ms": bundle.total_ms,
            },
            warnings=[f"Vector index '{idx.index_name}' is stale."] if bundle.index_stale else [],
            applied_filters=bundle.applied_filters,
            score_semantics=_SCORE_SEMANTICS_TEXT,
            results=results,
        )

    def _run_compositional_or_spatial_mode(
        self,
        req: UnifiedSearchRequest,
        *,
        resolved_mode: str,
        resolved_target: str,
        fallbacks: list[str],
        qa_summary: dict[str, Any],
        filters: UnifiedSearchFiltersIn,
        uploaded_image_path: Path | None,
        uploaded_filename: str | None,
        uploaded_mime: str | None,
        crop_box: tuple[float, float, float, float] | None,
    ) -> UnifiedSearchResponseData:
        if resolved_target in {"video", "video_frame", "video_segment"}:
            return self._run_video_mode(
                req,
                resolved_mode=resolved_mode,
                resolved_target=resolved_target,
                fallbacks=fallbacks,
                qa_summary=qa_summary,
                filters=filters,
                uploaded_image_path=uploaded_image_path,
                uploaded_filename=uploaded_filename,
                uploaded_mime=uploaded_mime,
            )

        obj_filters = self._to_object_filters(filters)
        spatial_specs = [
            SpatialConstraintSpec(
                subject=c.subject,
                relationship=c.relationship,
                object=c.object,
                subject_class_label=c.subject_class_label,
                object_class_label=c.object_class_label,
                require_exact_class_match=c.require_exact_class_match,
                min_role_similarity=c.min_role_similarity,
            )
            for c in req.spatial_constraints
        ]
        retrieval_dom = (
            "region"
            if resolved_target == "region"
            else (
                "context"
                if (resolved_mode == "spatial" or spatial_specs or req.positive_concepts)
                else "image"
            )
        )

        if (
            resolved_mode == "spatial"
            and uploaded_image_path is None
            and not req.reference_media_id
            and not req.reference_region_id
        ):
            bundle = self.compositional.search_spatial(
                query=req.query,
                constraints=spatial_specs,
                auto_parse_query=True,
                retrieval_domain=retrieval_dom,
                positive_concepts=req.positive_concepts,
                negative_concepts=req.negative_concepts,
                negative_weight=req.negative_weight,
                exclude_class_labels=req.exclude_class_labels,
                require_spatial_satisfaction=req.require_spatial_satisfaction,
                image_index_id=req.index_id,
                region_index_id=req.region_index_id,
                top_k=req.top_k,
                min_score=req.min_score,
                truncate=req.truncate,
                allow_stale=req.allow_stale,
                filters=obj_filters,
            )
        elif uploaded_image_path is not None:
            bundle = self.compositional.search_uploaded_image_plus_text(
                image_path=uploaded_image_path,
                original_filename=uploaded_filename or "query.png",
                declared_mime=uploaded_mime,
                crop_box=crop_box,
                target_text=req.query,
                source_description=req.source_description,
                strategy=req.composition_strategy,
                retrieval_domain=retrieval_dom,
                image_weight=req.image_weight,
                text_weight=req.text_weight,
                positive_concepts=req.positive_concepts,
                negative_concepts=req.negative_concepts,
                negative_weight=req.negative_weight,
                exclude_class_labels=req.exclude_class_labels,
                spatial_constraints=spatial_specs,
                require_spatial_satisfaction=req.require_spatial_satisfaction,
                image_index_id=req.index_id,
                region_index_id=req.region_index_id,
                top_k=req.top_k,
                min_score=req.min_score,
                truncate=req.truncate,
                allow_stale=req.allow_stale,
                filters=obj_filters,
            )
        elif req.reference_region_id is not None:
            bundle = self.compositional.search_region_plus_text(
                region_id=req.reference_region_id,
                target_text=req.query,
                source_description=req.source_description,
                strategy=req.composition_strategy,
                retrieval_domain=retrieval_dom,
                image_weight=req.image_weight,
                text_weight=req.text_weight,
                positive_concepts=req.positive_concepts,
                negative_concepts=req.negative_concepts,
                negative_weight=req.negative_weight,
                exclude_class_labels=req.exclude_class_labels,
                spatial_constraints=spatial_specs,
                require_spatial_satisfaction=req.require_spatial_satisfaction,
                image_index_id=req.index_id,
                region_index_id=req.region_index_id,
                top_k=req.top_k,
                min_score=req.min_score,
                exclude_parent_media=req.exclude_reference,
                truncate=req.truncate,
                allow_stale=req.allow_stale,
                filters=obj_filters,
            )
        elif req.reference_media_id is not None:
            bundle = self.compositional.search_image_plus_text(
                media_id=req.reference_media_id,
                target_text=req.query,
                source_description=req.source_description,
                strategy=req.composition_strategy,
                retrieval_domain=retrieval_dom,
                image_weight=req.image_weight,
                text_weight=req.text_weight,
                positive_concepts=req.positive_concepts,
                negative_concepts=req.negative_concepts,
                negative_weight=req.negative_weight,
                exclude_class_labels=req.exclude_class_labels,
                spatial_constraints=spatial_specs,
                require_spatial_satisfaction=req.require_spatial_satisfaction,
                image_index_id=req.index_id,
                region_index_id=req.region_index_id,
                top_k=req.top_k,
                min_score=req.min_score,
                exclude_reference_media=req.exclude_reference,
                truncate=req.truncate,
                allow_stale=req.allow_stale,
                filters=obj_filters,
            )
        else:
            bundle = self.compositional.search_concepts(
                query=req.query,
                positive_concepts=req.positive_concepts,
                negative_concepts=req.negative_concepts,
                negative_weight=req.negative_weight,
                exclude_class_labels=req.exclude_class_labels,
                retrieval_domain=retrieval_dom,
                spatial_constraints=spatial_specs,
                require_spatial_satisfaction=req.require_spatial_satisfaction,
                image_index_id=req.index_id,
                region_index_id=req.region_index_id,
                top_k=req.top_k,
                min_score=req.min_score,
                truncate=req.truncate,
                allow_stale=req.allow_stale,
                filters=obj_filters,
            )

        primary_idx = bundle.image_index or bundle.region_index
        self._check_model_compatibility(req, [primary_idx])
        results: list[Any] = []
        for h in bundle.hits:
            asset = h.asset
            results.append(
                UnifiedImageResultOut(
                    result_id=h.region_id or asset.id,
                    parent_media_id=asset.id,
                    rank=h.rank,
                    display_title=asset.original_filename,
                    media_type=asset.media_type,
                    thumbnail_url=f"/v1/media/{asset.id}/thumbnail"
                    if asset.thumbnail_path
                    else None,
                    content_url=f"/v1/media/{asset.id}/content",
                    retrieval_strategy=bundle.search_strategy,
                    model_id=bundle.model_id,
                    model_identifier=bundle.model_identifier,
                    model_revision=bundle.model_revision,
                    index_id=primary_idx.id if primary_idx else None,
                    index_name=primary_idx.index_name if primary_idx else None,
                    index_generation=primary_idx.active_generation if primary_idx else None,
                    ranking_score=h.final_score,
                    score_type="context_compositional",
                    component_scores={
                        "image_similarity": h.image_similarity,
                        "text_similarity": h.text_similarity,
                        "global_similarity": h.global_similarity,
                        "region_similarity": h.region_similarity,
                        "positive_concept_score": h.positive_concept_score,
                        "negative_concept_penalty": h.negative_concept_penalty,
                        "spatial_bonus": h.spatial_bonus,
                    },
                    explanation={
                        "formula": bundle.formula,
                        "all_spatial_satisfied": h.all_spatial_satisfied,
                        "matched_regions": h.matched_regions,
                        "spatial_evidence": [
                            {
                                "relationship": sp.relationship,
                                "satisfied": sp.satisfied,
                                "pair_score": sp.pair_score,
                            }
                            for sp in h.spatial_evidence
                        ],
                    }
                    if req.explain
                    else None,
                    metadata={
                        "width": asset.width,
                        "height": asset.height,
                        "mime_type": asset.mime_type,
                        "dataset_memberships": h.dataset_memberships,
                    },
                )
            )
        return UnifiedSearchResponseData(
            requested_mode=req.mode,
            resolved_mode=resolved_mode,
            requested_target=req.target,
            resolved_target=resolved_target,
            applied_strategy=bundle.search_strategy,
            fallback_reasons=fallbacks,
            query_interpretation={
                **qa_summary,
                "parsed_spatial_query": bundle.parsed_spatial_query,
                "spatial_constraints_count": bundle.spatial_constraints_count,
                "positive_concepts_count": bundle.positive_concepts_count,
                "negative_concepts_count": bundle.negative_concepts_count,
            },
            candidate_counts={"candidate_pool_evaluated": bundle.candidate_pool_evaluated},
            result_count=len(results),
            execution_timing_ms={
                "text_encode_ms": bundle.text_encode_ms,
                "image_encode_ms": bundle.image_encode_ms,
                "composition_ms": bundle.composition_ms,
                "spatial_eval_ms": bundle.spatial_eval_ms,
                "total_ms": bundle.total_ms,
            },
            warnings=list(bundle.limitations),
            applied_filters=bundle.applied_filters,
            score_semantics=_SCORE_SEMANTICS_TEXT,
            results=results,
        )

    def _run_video_mode(
        self,
        req: UnifiedSearchRequest,
        *,
        resolved_mode: str,
        resolved_target: str,
        fallbacks: list[str],
        qa_summary: dict[str, Any],
        filters: UnifiedSearchFiltersIn,
        uploaded_image_path: Path | None,
        uploaded_filename: str | None,
        uploaded_mime: str | None,
    ) -> UnifiedSearchResponseData:
        v_filters = self._to_video_filters(filters)
        if resolved_target == "video_segment":
            s_dom = "video_segment"
            agg = req.video_score_aggregation or "segment"
        elif resolved_target == "video_frame":
            s_dom = "video_frame"
            agg = req.video_score_aggregation or "max_frame"
        else:
            s_dom = "combined"
            agg = req.video_score_aggregation or "combined"

        # Synchronous-compatible dispatch via image file or query
        if uploaded_image_path is not None:
            # Encode directly via semantic image encoder and compose if query provided!
            enc = self.semantic.emb_service.get_or_load_encoder()[0]
            img_vec = enc.encode_image(uploaded_image_path).embedding
            if req.query:
                txt_vec = enc.encode_text(req.query, truncate=req.truncate).embedding
                from ml.retrieval.composition import compose_weighted_embedding

                comp = compose_weighted_embedding(
                    img_vec,
                    txt_vec,
                    image_weight=req.image_weight or 0.5,
                    text_weight=req.text_weight or 0.5,
                )
                q_vec = comp.query_vector
            else:
                q_vec = img_vec
            frame_row, frame_be, seg_row, seg_be, model_id = (
                self.video._resolve_indexes_for_request(
                    search_domain=s_dom,
                    score_aggregation=agg,
                    frame_index_id=req.video_frame_index_id
                    or (req.index_id if resolved_target == "video_frame" else None),
                    segment_index_id=req.video_segment_index_id
                    or (req.index_id if resolved_target == "video_segment" else None),
                    filters=v_filters,
                    allow_stale=req.allow_stale,
                )
            )
            if frame_row is None and seg_row is None:
                raise IndexNotReadyError("No ready video frame or segment vector index found.")
            resolved_k = self.video._validate_top_k(req.top_k)
            bundle = self.video._run_video_retrieval(
                query_mode="uploaded_image_video_search",
                query_vector=q_vec,
                model_id=model_id,
                frame_index=frame_row,
                frame_backend=frame_be,
                segment_index=seg_row,
                segment_backend=seg_be,
                search_domain=s_dom,
                score_aggregation=agg,
                top_k=resolved_k,
                top_k_frames_agg=min(resolved_k, self.settings.video_top_k_frame_agg),
                min_score=req.min_score,
                candidate_pool_size=max(
                    resolved_k * 10, self.settings.compositional_candidate_pool_size
                ),
                max_gap_ms=self.settings.video_temporal_max_gap_ms,
                min_interval_frames=self.settings.video_temporal_min_frames,
                smoothing_window=1,
                temporal_nms_iou=self.settings.video_temporal_nms_iou_threshold,
                filters=v_filters,
                query_text=req.query,
                applied_image_weight=req.image_weight,
                applied_text_weight=req.text_weight,
                encode_ms=0.0,
            )
        elif req.reference_frame_id is not None:
            if req.query:
                bundle = self.video.search_compositional(
                    reference_frame_id=req.reference_frame_id,
                    query_text=req.query,
                    image_weight=req.image_weight,
                    text_weight=req.text_weight,
                    truncate=req.truncate,
                    exclude_reference_video=req.exclude_reference,
                    frame_index_id=req.video_frame_index_id,
                    segment_index_id=req.video_segment_index_id,
                    search_domain=s_dom,
                    score_aggregation=agg,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    allow_stale=req.allow_stale,
                    filters=v_filters,
                )
            else:
                bundle = self.video.search_by_frame(
                    req.reference_frame_id,
                    frame_index_id=req.video_frame_index_id,
                    segment_index_id=req.video_segment_index_id,
                    search_domain=s_dom,
                    score_aggregation=agg,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    exclude_query_frame=req.exclude_reference,
                    allow_stale=req.allow_stale,
                    filters=v_filters,
                )
        elif req.reference_media_id is not None:
            if req.query:
                bundle = self.video.search_compositional(
                    reference_media_id=req.reference_media_id,
                    query_text=req.query,
                    image_weight=req.image_weight,
                    text_weight=req.text_weight,
                    truncate=req.truncate,
                    exclude_reference_video=req.exclude_reference,
                    frame_index_id=req.video_frame_index_id,
                    segment_index_id=req.video_segment_index_id,
                    search_domain=s_dom,
                    score_aggregation=agg,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    allow_stale=req.allow_stale,
                    filters=v_filters,
                )
            else:
                bundle = self.video.search_by_image(
                    req.reference_media_id,
                    frame_index_id=req.video_frame_index_id,
                    segment_index_id=req.video_segment_index_id,
                    search_domain=s_dom,
                    score_aggregation=agg,
                    top_k=req.top_k,
                    min_score=req.min_score,
                    allow_stale=req.allow_stale,
                    filters=v_filters,
                )
        elif req.query is not None:
            bundle = self.video.search_by_text(
                req.query,
                frame_index_id=req.video_frame_index_id
                or (req.index_id if resolved_target == "video_frame" else None),
                segment_index_id=req.video_segment_index_id
                or (req.index_id if resolved_target == "video_segment" else None),
                search_domain=s_dom,
                score_aggregation=agg,
                top_k=req.top_k,
                min_score=req.min_score,
                truncate=req.truncate,
                allow_stale=req.allow_stale,
                filters=v_filters,
            )
        else:
            raise ValidationAppError(
                "Video search requires query text or a visual/frame reference."
            )

        used_idx = [i for i in (bundle.frame_index, bundle.segment_index) if i is not None]
        self._check_model_compatibility(req, used_idx)

        results: list[Any] = []
        if resolved_target == "video_segment":
            for sh in bundle.segment_hits:
                s = sh.segment
                a = sh.asset
                results.append(
                    UnifiedVideoResultOut(
                        result_id=s.id,
                        result_type="video_segment",
                        parent_media_id=a.id,
                        video_id=a.id,
                        segment_id=s.id,
                        rank=sh.rank,
                        display_title=(
                            f"{a.original_filename} "
                            + f"[{s.start_timestamp_ms}-{s.end_timestamp_ms} ms]"
                        ),
                        media_type=a.media_type,
                        thumbnail_url=f"/v1/media/{a.id}/thumbnail" if a.thumbnail_path else None,
                        content_url=f"/v1/media/{a.id}/content",
                        playback_url=(
                            f"/v1/media/{a.id}/content#t={s.start_timestamp_ms / 1000.0:.3f},"
                            + f"{s.end_timestamp_ms / 1000.0:.3f}"
                        ),
                        retrieval_strategy=f"video_{sh.aggregation_strategy}",
                        model_id=bundle.model_id,
                        model_identifier=bundle.model_identifier,
                        model_revision=bundle.model_revision,
                        index_id=bundle.segment_index.id if bundle.segment_index else None,
                        index_name=(
                            bundle.segment_index.index_name if bundle.segment_index else None
                        ),
                        index_generation=bundle.segment_index.active_generation
                        if bundle.segment_index
                        else None,
                        ranking_score=sh.similarity_score,
                        score_type="cosine_similarity",
                        component_scores={"segment_cosine": sh.similarity_score},
                        start_timestamp_ms=s.start_timestamp_ms,
                        end_timestamp_ms=s.end_timestamp_ms,
                        representative_timestamp_ms=(
                            (s.start_timestamp_ms + s.end_timestamp_ms) // 2
                        ),
                        estimated_temporal_boundaries=True,
                        metadata={
                            "segment_index": s.segment_index,
                            "frame_count": s.frame_count,
                            "duration_ms": a.duration_ms,
                        },
                    )
                )
        elif resolved_target == "video_frame":
            for fh_item in bundle.frame_hits:
                fr = fh_item.frame
                a = fh_item.asset
                f_thumb = (
                    f"/v1/video/frames/{fr.id}/thumbnail" if fr.thumbnail_relative_path else None
                )
                results.append(
                    UnifiedVideoResultOut(
                        result_id=fr.id,
                        result_type="video_frame",
                        parent_media_id=a.id,
                        video_id=a.id,
                        frame_id=fr.id,
                        rank=fh_item.rank,
                        display_title=f"{a.original_filename} @ {fr.timestamp_ms} ms",
                        media_type=a.media_type,
                        thumbnail_url=f_thumb
                        or (f"/v1/media/{a.id}/thumbnail" if a.thumbnail_path else None),
                        frame_thumbnail_url=f_thumb,
                        content_url=f"/v1/media/{a.id}/content",
                        playback_url=f"/v1/media/{a.id}/content#t={fr.timestamp_ms / 1000.0:.3f}",
                        retrieval_strategy=f"video_{bundle.search_domain}",
                        model_id=bundle.model_id,
                        model_identifier=bundle.model_identifier,
                        model_revision=bundle.model_revision,
                        index_id=bundle.frame_index.id if bundle.frame_index else None,
                        index_name=bundle.frame_index.index_name if bundle.frame_index else None,
                        index_generation=bundle.frame_index.active_generation
                        if bundle.frame_index
                        else None,
                        ranking_score=fh_item.similarity_score,
                        score_type="cosine_similarity",
                        component_scores={"frame_cosine": fh_item.similarity_score},
                        start_timestamp_ms=fr.timestamp_ms,
                        end_timestamp_ms=fr.timestamp_ms,
                        representative_timestamp_ms=fr.timestamp_ms,
                        estimated_temporal_boundaries=False,
                        metadata={
                            "frame_number": fr.frame_number,
                            "duration_ms": a.duration_ms,
                        },
                    )
                )
        else:
            for vh in bundle.video_hits:
                a = vh.asset
                bf = vh.best_frame
                iv0 = vh.localized_intervals[0] if vh.localized_intervals else None
                start_ms = iv0.start_timestamp_ms if iv0 else (bf.timestamp_ms if bf else 0)
                end_ms = iv0.end_timestamp_ms if iv0 else start_ms
                rep_ms = iv0.representative_timestamp_ms if iv0 else start_ms
                f_thumb = (
                    f"/v1/video/frames/{bf.id}/thumbnail"
                    if (bf and bf.thumbnail_relative_path)
                    else None
                )
                results.append(
                    UnifiedVideoResultOut(
                        result_id=a.id,
                        result_type="video",
                        parent_media_id=a.id,
                        video_id=a.id,
                        frame_id=bf.id if bf else None,
                        rank=vh.rank,
                        display_title=a.original_filename,
                        media_type=a.media_type,
                        thumbnail_url=f_thumb
                        or (f"/v1/media/{a.id}/thumbnail" if a.thumbnail_path else None),
                        frame_thumbnail_url=f_thumb,
                        content_url=f"/v1/media/{a.id}/content",
                        playback_url=(
                            f"/v1/media/{a.id}/content#t="
                            + f"{start_ms / 1000.0:.3f},{end_ms / 1000.0:.3f}"
                        ),
                        retrieval_strategy=f"video_{bundle.score_aggregation}",
                        model_id=bundle.model_id,
                        model_identifier=bundle.model_identifier,
                        model_revision=bundle.model_revision,
                        index_id=(
                            bundle.frame_index.id
                            if bundle.frame_index
                            else (bundle.segment_index.id if bundle.segment_index else None)
                        ),
                        index_name=(
                            bundle.frame_index.index_name
                            if bundle.frame_index
                            else (bundle.segment_index.index_name if bundle.segment_index else None)
                        ),
                        index_generation=(
                            bundle.frame_index.active_generation
                            if bundle.frame_index
                            else (
                                bundle.segment_index.active_generation
                                if bundle.segment_index
                                else None
                            )
                        ),
                        ranking_score=vh.similarity_score,
                        score_type="temporal_aggregation",
                        component_scores={
                            "max_frame_score": vh.max_frame_score,
                            "top_k_frame_score": vh.top_k_frame_score,
                            "mean_frame_score": vh.mean_frame_score,
                            "best_segment_score": vh.best_segment_score,
                        },
                        start_timestamp_ms=start_ms,
                        end_timestamp_ms=end_ms,
                        representative_timestamp_ms=rep_ms,
                        estimated_temporal_boundaries=True,
                        explanation={
                            "matching_frame_count": vh.matching_frame_count,
                            "interval_count": len(vh.localized_intervals),
                        }
                        if req.explain
                        else None,
                        metadata={
                            "duration_ms": a.duration_ms,
                            "dataset_memberships": vh.dataset_memberships,
                        },
                    )
                )

        return UnifiedSearchResponseData(
            requested_mode=req.mode,
            resolved_mode=resolved_mode,
            requested_target=req.target,
            resolved_target=resolved_target,
            applied_strategy=f"video_{bundle.score_aggregation}",
            fallback_reasons=fallbacks,
            query_interpretation=qa_summary,
            candidate_counts={
                "eligible_frame_vectors": bundle.eligible_frame_vectors,
                "eligible_segment_vectors": bundle.eligible_segment_vectors,
            },
            result_count=len(results),
            execution_timing_ms={
                "encode_ms": bundle.encode_ms,
                "search_ms": bundle.search_ms,
                "grouping_ms": bundle.grouping_ms,
                "total_ms": bundle.total_ms,
            },
            warnings=list(bundle.limitations),
            applied_filters=filters.model_dump(exclude_none=True),
            score_semantics=_SCORE_SEMANTICS_TEXT,
            results=results,
        )

    def _run_hybrid_mode(
        self,
        req: UnifiedSearchRequest,
        *,
        resolved_mode: str,
        resolved_target: str,
        fallbacks: list[str],
        qa_summary: dict[str, Any],
        filters: UnifiedSearchFiltersIn,
        domains: tuple[str, ...] | None,
        uploaded_image_path: Path | None,
        uploaded_filename: str | None,
        uploaded_mime: str | None,
        dense_only_override: bool,
    ) -> UnifiedSearchResponseData:
        opts = self._to_hybrid_options(req, filters, domains=domains)
        if dense_only_override:
            opts = HybridCommonOptions(
                **{
                    **asdict(opts),
                    "channel_weights": {
                        "dense_image": 1.0,
                        "dense_region": 0.65,
                        "dense_video_frame": 0.85,
                        "dense_video_segment": 0.70,
                        "sparse_lexical": 0.0,
                    },
                    "enable_reranking": False,
                }
            )

        spatial_specs = [
            HybridSpatialConstraintSpec(
                subject=c.subject,
                relationship=c.relationship,
                object=c.object,
                subject_class_label=c.subject_class_label,
                object_class_label=c.object_class_label,
                require_exact_class_match=c.require_exact_class_match,
                min_role_similarity=c.min_role_similarity,
            )
            for c in req.spatial_constraints
        ]

        if uploaded_image_path is not None:
            # Hybrid uploaded query falls cleanly back to compositional/semantic if no text ref
            if req.query or req.positive_concepts or req.negative_concepts or spatial_specs:
                return self._run_compositional_or_spatial_mode(
                    req,
                    resolved_mode="compositional",
                    resolved_target=resolved_target,
                    fallbacks=[
                        *fallbacks,
                        "Uploaded image routed cleanly through compositional path.",
                    ],
                    qa_summary=qa_summary,
                    filters=filters,
                    uploaded_image_path=uploaded_image_path,
                    uploaded_filename=uploaded_filename,
                    uploaded_mime=uploaded_mime,
                    crop_box=None,
                )
            fallbacks.append("Uploaded visual-only query routed to dense semantic similarity.")
            return self.execute_search(
                req.model_copy(update={"mode": "semantic"}),
                uploaded_image_path=uploaded_image_path,
                uploaded_filename=uploaded_filename,
                uploaded_mime=uploaded_mime,
            )

        if (
            req.reference_media_id is not None
            or req.reference_region_id is not None
            or req.reference_frame_id is not None
        ):
            if req.positive_concepts or req.negative_concepts or spatial_specs:
                bundle = self.hybrid.search_compositional(
                    reference_media_id=req.reference_media_id,
                    reference_region_id=req.reference_region_id,
                    reference_frame_id=req.reference_frame_id,
                    query_text=req.query,
                    image_weight=req.image_weight,
                    text_weight=req.text_weight,
                    positive_concepts=req.positive_concepts,
                    negative_concepts=req.negative_concepts,
                    negative_weight=req.negative_weight,
                    spatial_constraints=spatial_specs,
                    require_spatial_satisfaction=req.require_spatial_satisfaction,
                    exclude_reference_media=req.exclude_reference,
                    options=opts,
                )
            elif req.reference_media_id is not None and not (
                req.reference_region_id or req.reference_frame_id
            ):
                bundle = self.hybrid.search_image(
                    req.reference_media_id,
                    query_text=req.query,
                    exclude_reference_media=req.exclude_reference,
                    options=opts,
                )
            else:
                bundle = self.hybrid.search_compositional(
                    reference_media_id=req.reference_media_id,
                    reference_region_id=req.reference_region_id,
                    reference_frame_id=req.reference_frame_id,
                    query_text=req.query,
                    image_weight=req.image_weight,
                    text_weight=req.text_weight,
                    exclude_reference_media=req.exclude_reference,
                    options=opts,
                )
        elif req.query is not None:
            bundle = self.hybrid.search_text(req.query, options=opts)
        else:
            bundle = self.hybrid.search_compositional(
                positive_concepts=req.positive_concepts,
                negative_concepts=req.negative_concepts,
                spatial_constraints=spatial_specs,
                require_spatial_satisfaction=req.require_spatial_satisfaction,
                options=opts,
            )

        if req.model_id and bundle.model_id and bundle.model_id != req.model_id:
            raise ValidationAppError(
                f"Requested model_id '{req.model_id}' mismatches active model '{bundle.model_id}'.",
                error_code="model_index_mismatch",
            )

        results: list[Any] = []
        for h in bundle.hits:
            a = h.asset
            if a.media_type == "video":
                iv0 = h.localized_intervals[0] if h.localized_intervals else None
                start_ms = (
                    int(iv0.get("start_timestamp_ms", h.best_timestamp_ms or 0))
                    if iv0
                    else int(h.best_timestamp_ms or 0)
                )
                end_ms = int(iv0.get("end_timestamp_ms", start_ms)) if iv0 else start_ms
                rep_ms = (
                    int(
                        iv0.get(
                            "representative_timestamp_ms",
                            iv0.get("best_timestamp_ms", h.best_timestamp_ms or start_ms),
                        )
                    )
                    if iv0
                    else start_ms
                )
                f_thumb = (
                    f"/v1/video/frames/{h.best_frame_id}/thumbnail" if h.best_frame_id else None
                )
                results.append(
                    UnifiedVideoResultOut(
                        result_id=a.id,
                        result_type="video",
                        parent_media_id=a.id,
                        video_id=a.id,
                        frame_id=h.best_frame_id,
                        rank=h.rank,
                        display_title=a.original_filename,
                        media_type=a.media_type,
                        thumbnail_url=f_thumb
                        or (f"/v1/media/{a.id}/thumbnail" if a.thumbnail_path else None),
                        frame_thumbnail_url=f_thumb,
                        content_url=f"/v1/media/{a.id}/content",
                        playback_url=(
                            f"/v1/media/{a.id}/content#t="
                            + f"{start_ms / 1000.0:.3f},{end_ms / 1000.0:.3f}"
                        ),
                        retrieval_strategy=bundle.strategy_name,
                        model_id=bundle.model_id,
                        model_identifier=bundle.model_identifier,
                        model_revision=bundle.model_revision,
                        ranking_score=h.final_score,
                        score_type="composite_rerank"
                        if bundle.reranking_enabled
                        else bundle.fusion_method,
                        component_scores=dict(h.channel_raw_scores),
                        start_timestamp_ms=start_ms,
                        end_timestamp_ms=end_ms,
                        representative_timestamp_ms=rep_ms,
                        estimated_temporal_boundaries=bool(iv0),
                        explanation=h.explanation,
                        metadata={
                            "matched_channels": h.matched_channels,
                            "duration_ms": a.duration_ms,
                            "dataset_memberships": h.dataset_memberships,
                        },
                    )
                )
            else:
                results.append(
                    UnifiedImageResultOut(
                        result_id=h.best_region_id or a.id,
                        parent_media_id=a.id,
                        rank=h.rank,
                        display_title=a.original_filename,
                        media_type=a.media_type,
                        thumbnail_url=f"/v1/media/{a.id}/thumbnail" if a.thumbnail_path else None,
                        content_url=f"/v1/media/{a.id}/content",
                        retrieval_strategy=bundle.strategy_name,
                        model_id=bundle.model_id,
                        model_identifier=bundle.model_identifier,
                        model_revision=bundle.model_revision,
                        ranking_score=h.final_score,
                        score_type="composite_rerank"
                        if bundle.reranking_enabled
                        else bundle.fusion_method,
                        component_scores=dict(h.channel_raw_scores),
                        explanation=h.explanation,
                        metadata={
                            "matched_channels": h.matched_channels,
                            "best_region_label": h.best_region_label,
                            "width": a.width,
                            "height": a.height,
                            "dataset_memberships": h.dataset_memberships,
                        },
                    )
                )

        return UnifiedSearchResponseData(
            requested_mode=req.mode,
            resolved_mode=resolved_mode,
            requested_target=req.target,
            resolved_target=resolved_target,
            applied_strategy=bundle.strategy_name,
            profile_applied=req.profile or bundle.profile_applied,
            fallback_reasons=fallbacks,
            query_interpretation={
                **qa_summary,
                "lexical_backend": bundle.lexical_backend,
                "confidence_signals": asdict(bundle.confidence_signals),
            },
            candidate_counts=bundle.candidate_pool_stats,
            result_count=len(results),
            execution_timing_ms=bundle.stage_latencies_ms,
            warnings=list(bundle.limitations),
            applied_filters=filters.model_dump(exclude_none=True),
            score_semantics=_SCORE_SEMANTICS_TEXT,
            results=results,
        )
