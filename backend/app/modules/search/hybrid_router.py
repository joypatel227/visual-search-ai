"""Versioned API endpoints for Phase 08 hybrid retrieval, profiles, compare, and FTS5."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.session import get_db_session
from backend.app.modules.search.hybrid_service import (
    HybridCommonOptions,
    HybridSearchBundle,
    HybridSearchFilters,
    HybridSearchService,
    HybridSpatialConstraintSpec,
)
from backend.app.modules.search.lexical_service import LexicalIndexService
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.hybrid import (
    HybridCompareRequest,
    HybridCompareResponseData,
    HybridCompareStrategyOut,
    HybridCompositionalSearchRequest,
    HybridFiltersIn,
    HybridHitOut,
    HybridImageSearchRequest,
    HybridQueryAnalysisOut,
    HybridSearchResponseData,
    HybridTextSearchRequest,
    HybridVideoSearchRequest,
    LexicalRebuildData,
    LexicalRebuildRequest,
    LexicalStatusOut,
    LexicalVerifyData,
    RetrievalProfileOut,
    _HybridCommonOptions,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

hybrid_router = APIRouter(prefix="/v1/search/hybrid", tags=["HybridSearch"])
lexical_router = APIRouter(prefix="/v1/search/lexical", tags=["LexicalSearch"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _hybrid_service(request: Request, session: Session) -> HybridSearchService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    index_registry: LoadedIndexRegistry = request.app.state.index_registry
    detector_registry: DetectorRegistry | None = getattr(
        request.app.state, "detector_registry", None
    )
    return HybridSearchService(
        session,
        settings,
        storage_paths,
        encoder_registry,
        index_registry,
        detector_registry,
    )


def _lexical_service(request: Request, session: Session) -> LexicalIndexService:
    return LexicalIndexService(session, request.app.state.settings)


def _to_filters(filters_in: HybridFiltersIn | None) -> HybridSearchFilters:
    if filters_in is None:
        return HybridSearchFilters()
    return HybridSearchFilters(
        dataset_id=filters_in.dataset_id,
        split=filters_in.split,
        media_type=filters_in.media_type,
        image_format=filters_in.image_format,
        source_type=filters_in.source_type,
        min_width=filters_in.min_width,
        max_width=filters_in.max_width,
        min_height=filters_in.min_height,
        max_height=filters_in.max_height,
        video_codec=filters_in.video_codec,
        container_format=filters_in.container_format,
        has_audio=filters_in.has_audio,
        min_duration_ms=filters_in.min_duration_ms,
        max_duration_ms=filters_in.max_duration_ms,
        min_timestamp_ms=filters_in.min_timestamp_ms,
        max_timestamp_ms=filters_in.max_timestamp_ms,
        created_after=filters_in.created_after,
        created_before=filters_in.created_before,
    )


def _to_common_options(payload: _HybridCommonOptions) -> HybridCommonOptions:
    return HybridCommonOptions(
        domains=tuple(payload.domains) if payload.domains is not None else None,
        profile=payload.profile,
        fusion_method=payload.fusion_method,
        rrf_k=payload.rrf_k,
        score_normalization=payload.score_normalization,
        channel_weights=payload.channel_weights,
        dense_candidate_limit=payload.dense_candidate_limit,
        sparse_candidate_limit=payload.sparse_candidate_limit,
        fused_pool_limit=payload.fused_pool_limit,
        rerank_candidate_limit=payload.rerank_candidate_limit,
        enable_reranking=payload.enable_reranking,
        enable_near_duplicate_suppression=payload.enable_near_duplicate_suppression,
        near_duplicate_threshold=payload.near_duplicate_threshold,
        enable_diversity=payload.enable_diversity,
        mmr_lambda=payload.mmr_lambda,
        enable_no_match_threshold=payload.enable_no_match_threshold,
        min_dense_confidence=payload.min_dense_confidence,
        exclude_class_labels=tuple(payload.exclude_class_labels),
        image_index_id=payload.image_index_id,
        region_index_id=payload.region_index_id,
        video_frame_index_id=payload.video_frame_index_id,
        video_segment_index_id=payload.video_segment_index_id,
        top_k=payload.top_k,
        truncate=payload.truncate,
        allow_stale=payload.allow_stale,
        explain=payload.explain,
        filters=_to_filters(payload.filters),
    )


def _serialize_hit(item: Any) -> HybridHitOut:
    asset = item.asset
    return HybridHitOut(
        rank=item.rank,
        media_id=asset.id,
        media_type=asset.media_type,
        original_filename=asset.original_filename,
        mime_type=asset.mime_type,
        width=asset.width,
        height=asset.height,
        duration_ms=asset.duration_ms,
        final_score=item.final_score,
        initial_rank=item.initial_rank,
        initial_score=item.initial_score,
        rank_delta=item.rank_delta,
        mmr_score=item.mmr_score,
        max_similarity_to_selected=item.max_similarity_to_selected,
        matched_channels=item.matched_channels,
        channel_ranks=item.channel_ranks,
        channel_raw_scores=item.channel_raw_scores,
        matched_region_ids=item.matched_region_ids,
        best_region_id=item.best_region_id,
        best_region_label=item.best_region_label,
        best_frame_id=item.best_frame_id,
        best_timestamp_ms=item.best_timestamp_ms,
        localized_intervals=item.localized_intervals,
        collapsed_duplicate_ids=item.collapsed_duplicate_ids,
        content_url=f"/v1/media/{asset.id}/content",
        thumbnail_url=f"/v1/media/{asset.id}/thumbnail" if asset.thumbnail_path else None,
        dataset_memberships=item.dataset_memberships,
        explanation=item.explanation,
    )


def _serialize_bundle(bundle: HybridSearchBundle) -> HybridSearchResponseData:
    qa = bundle.query_analysis
    qa_out = HybridQueryAnalysisOut(
        raw_query_text=qa.raw_query_text,
        normalized_query=qa.normalized_query,
        detected_intent=qa.detected_intent,
        recommended_profile=qa.recommended_profile,
        profile_applied=bundle.profile_applied,
        lexical_terms=list(qa.lexical_terms),
        lexical_phrases=list(qa.lexical_phrases),
        exact_filename_tokens=list(qa.exact_filename_tokens),
        object_class_hints=list(qa.object_class_hints),
        attribute_terms=list(qa.attribute_terms),
        multi_object_detected=qa.multi_object_detected,
        has_video_cues=qa.has_video_cues,
        applicable_channels=list(qa.applicable_channels),
        parsing_limitations=list(qa.parsing_limitations),
    )
    conf_dict = asdict(bundle.confidence_signals)
    conf_dict["notes"] = list(bundle.confidence_signals.notes)
    return HybridSearchResponseData(
        query_mode=bundle.query_mode,
        strategy_name=bundle.strategy_name,
        fusion_method=bundle.fusion_method,
        reranking_enabled=bundle.reranking_enabled,
        diversity_enabled=bundle.diversity_enabled,
        mmr_lambda=bundle.mmr_lambda,
        lexical_backend=bundle.lexical_backend,
        model_id=bundle.model_id,
        model_identifier=bundle.model_identifier,
        model_revision=bundle.model_revision,
        query_analysis=qa_out,
        candidate_pool_stats=bundle.candidate_pool_stats,
        confidence_signals=conf_dict,
        applied_constraints=bundle.applied_constraints,
        stage_latencies_ms=bundle.stage_latencies_ms,
        limitations=bundle.limitations,
        hits=[_serialize_hit(h) for h in bundle.hits],
    )


@hybrid_router.get(
    "/profiles",
    response_model=SuccessResponse[list[RetrievalProfileOut]],
    summary="List configured query-aware hybrid retrieval profiles",
)
def get_hybrid_profiles(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[list[RetrievalProfileOut]]:
    """Return all deterministic query-aware ranking profiles and their heuristic weights."""
    svc = _hybrid_service(request, session)
    out = [
        RetrievalProfileOut(
            name=p.name,
            description=p.description,
            enabled_channels=list(p.enabled_channels),
            channel_budgets=dict(p.channel_budgets),
            fusion_method=p.fusion_method,
            channel_weights=dict(p.channel_weights),
            enable_rerank=p.enable_rerank,
            rerank_weights=dict(p.rerank_weights),
            enable_diversity=p.enable_diversity,
            mmr_lambda=p.mmr_lambda,
            limitations=list(p.limitations),
        )
        for p in svc.list_profiles()
    ]
    return SuccessResponse(request_id=_request_id(request), data=out)


@hybrid_router.post(
    "/text",
    response_model=SuccessResponse[HybridSearchResponseData],
    summary="Hybrid multi-domain dense + SQLite FTS5 text search",
)
def hybrid_text_search(
    payload: HybridTextSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[HybridSearchResponseData]:
    """Execute deterministic query analysis, multi-domain dense+sparse fusion, and re-ranking."""
    svc = _hybrid_service(request, session)
    bundle = svc.search_text(payload.query, options=_to_common_options(payload))
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@hybrid_router.post(
    "/image",
    response_model=SuccessResponse[HybridSearchResponseData],
    summary="Hybrid image similarity search optionally reinforced by lexical text",
)
def hybrid_image_search(
    payload: HybridImageSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[HybridSearchResponseData]:
    """Execute hybrid retrieval seeded by a stored MediaAsset image."""
    svc = _hybrid_service(request, session)
    bundle = svc.search_image(
        payload.media_id,
        query_text=payload.query_text,
        exclude_reference_media=payload.exclude_reference_media,
        generate_embedding_if_missing=payload.generate_embedding_if_missing,
        options=_to_common_options(payload),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@hybrid_router.post(
    "/compositional",
    response_model=SuccessResponse[HybridSearchResponseData],
    summary="Hybrid compositional image/region/frame + text + concept + spatial retrieval",
)
def hybrid_compositional_search(
    payload: HybridCompositionalSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[HybridSearchResponseData]:
    """Execute compositional multimodal hybrid search with hard constraints and re-ranking."""
    svc = _hybrid_service(request, session)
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
        for c in payload.spatial_constraints
    ]
    bundle = svc.search_compositional(
        reference_media_id=payload.reference_media_id,
        reference_region_id=payload.reference_region_id,
        reference_frame_id=payload.reference_frame_id,
        query_text=payload.query_text,
        image_weight=payload.image_weight,
        text_weight=payload.text_weight,
        positive_concepts=payload.positive_concepts,
        negative_concepts=payload.negative_concepts,
        negative_weight=payload.negative_weight,
        spatial_constraints=spatial_specs,
        require_spatial_satisfaction=payload.require_spatial_satisfaction,
        exclude_reference_media=payload.exclude_reference_media,
        options=_to_common_options(payload),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@hybrid_router.post(
    "/video",
    response_model=SuccessResponse[HybridSearchResponseData],
    summary="Hybrid video frame, segment, and lexical search with interval localization",
)
def hybrid_video_search(
    payload: HybridVideoSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[HybridSearchResponseData]:
    """Execute hybrid retrieval scoped to video frames, segments, and video lexical docs."""
    svc = _hybrid_service(request, session)
    bundle = svc.search_video(
        query=payload.query,
        reference_media_id=payload.reference_media_id,
        reference_frame_id=payload.reference_frame_id,
        image_weight=payload.image_weight,
        text_weight=payload.text_weight,
        max_gap_ms=payload.max_gap_ms,
        min_interval_frames=payload.min_interval_frames,
        exclude_reference_media=payload.exclude_reference_media,
        options=_to_common_options(payload),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@hybrid_router.post(
    "/compare",
    response_model=SuccessResponse[HybridCompareResponseData],
    summary="Compare dense, sparse, fusion, re-ranking, and MMR strategies side-by-side",
)
def hybrid_compare_strategies(
    payload: HybridCompareRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[HybridCompareResponseData]:
    """Evaluate multiple retrieval pipelines on identical query and filters."""
    svc = _hybrid_service(request, session)
    compared = svc.compare_strategies(
        query=payload.query,
        strategies=payload.strategies,
        options=_to_common_options(payload),
    )
    strategies_out = [
        HybridCompareStrategyOut(
            strategy_name=item.strategy_name,
            fusion_method=item.fusion_method,
            reranking_enabled=item.reranking_enabled,
            diversity_enabled=item.diversity_enabled,
            total_ms=item.total_ms,
            candidate_pool_count=item.candidate_pool_count,
            top_hits=[_serialize_hit(h) for h in item.bundle.hits],
        )
        for item in compared.strategies
    ]
    return SuccessResponse(
        request_id=_request_id(request),
        data=HybridCompareResponseData(
            query=compared.query,
            top_k=compared.top_k,
            strategies=strategies_out,
        ),
    )


@lexical_router.get(
    "/status",
    response_model=SuccessResponse[LexicalStatusOut],
    summary="Inspect SQLite FTS5 / fallback lexical index state and provenance weights",
)
def lexical_status(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[LexicalStatusOut]:
    """Return current sparse lexical backend capability, document counts, and checksum."""
    svc = _lexical_service(request, session)
    st = svc.get_status()
    return SuccessResponse(
        request_id=_request_id(request),
        data=LexicalStatusOut(
            backend_type=st.backend_type,
            fts5_compiled=st.fts5_compiled,
            status=st.status,
            tokenizer_name=st.tokenizer_name,
            total_documents=st.total_documents,
            ready_media_count=st.ready_media_count,
            fts_row_count=st.fts_row_count,
            field_weights=st.field_weights,
            index_checksum=st.index_checksum,
            last_rebuilt_at=st.last_rebuilt_at,
            last_verified_at=st.last_verified_at,
            error_summary=st.error_summary,
        ),
    )


@lexical_router.post(
    "/rebuild",
    response_model=SuccessResponse[LexicalRebuildData],
    summary="Build or incrementally synchronize the local sparse lexical index",
)
def lexical_rebuild(
    payload: LexicalRebuildRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[LexicalRebuildData]:
    """Populate or synchronize media_lexical_fts and lexical_documents deterministically."""
    svc = _lexical_service(request, session)
    res = svc.rebuild_or_sync(force_rebuild=payload.force_rebuild)
    return SuccessResponse(
        request_id=_request_id(request),
        data=LexicalRebuildData(
            backend_type=res.backend_type,
            status=res.status,
            total_documents=res.total_documents,
            added_count=res.added_count,
            updated_count=res.updated_count,
            skipped_unchanged=res.skipped_unchanged,
            removed_count=res.removed_count,
            index_checksum=res.index_checksum,
            elapsed_ms=res.elapsed_ms,
        ),
    )


@lexical_router.post(
    "/verify",
    response_model=SuccessResponse[LexicalVerifyData],
    summary="Verify lexical_documents, media_lexical_fts, and MediaAsset consistency",
)
def lexical_verify(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[LexicalVerifyData]:
    """Audit sparse index checksums, row counts, and missing or orphaned entries."""
    svc = _lexical_service(request, session)
    res = svc.verify_integrity()
    return SuccessResponse(
        request_id=_request_id(request),
        data=LexicalVerifyData(
            integrity_ok=res.integrity_ok,
            backend_type=res.backend_type,
            status=res.status,
            total_documents=res.total_documents,
            fts_row_count=res.fts_row_count,
            missing_ready_media_count=res.missing_ready_media_count,
            orphaned_document_count=res.orphaned_document_count,
            issues=list(res.issues),
        ),
    )
