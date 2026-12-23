"""Versioned FastAPI endpoints for Phase 06 compositional, concept, and spatial retrieval."""

from __future__ import annotations

import json
from datetime import datetime

import anyio
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.session import get_db_session
from backend.app.modules.search.compositional_service import (
    CompositionalSearchBundle,
    CompositionalSearchService,
    SpatialConstraintSpec,
)
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.compositional import (
    CompositionalHitOut,
    CompositionalQueryInterpretationOut,
    CompositionalSearchResponseData,
    ConceptBreakdownOut,
    ConceptsSearchRequest,
    FusionStrategyLiteral,
    ImageCompositionalSearchRequest,
    MatchedRegionEvidenceOut,
    RegionCompositionalSearchRequest,
    RetrievalDomainLiteral,
    ScoreBreakdownOut,
    SpatialCompositionalSearchRequest,
    SpatialConstraintIn,
    SpatialEvidenceOut,
)
from backend.app.schemas.detection import ObjectSearchFiltersIn, RegionTypeLiteral
from backend.app.schemas.search import DatasetSplitFilterType
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

compositional_router = APIRouter(
    prefix="/v1/search/compositional",
    tags=["Compositional Search"],
)


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _compositional_service(request: Request, session: Session) -> CompositionalSearchService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    index_registry: LoadedIndexRegistry = request.app.state.index_registry
    detector_registry: DetectorRegistry = request.app.state.detector_registry
    return CompositionalSearchService(
        session,
        settings,
        storage_paths,
        encoder_registry,
        index_registry,
        detector_registry=detector_registry,
    )


def _upload_helper_service(request: Request, session: Session) -> SemanticSearchService:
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


def _to_object_filter_params(
    filters: ObjectSearchFiltersIn | None,
) -> ObjectSearchFilterParams | None:
    if filters is None:
        return None
    params = ObjectSearchFilterParams(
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
    return params if params.has_any() else None


def _to_spatial_specs(items: list[SpatialConstraintIn]) -> list[SpatialConstraintSpec]:
    return [
        SpatialConstraintSpec(
            subject=c.subject,
            relationship=c.relationship,
            object=c.object,
            subject_class_label=c.subject_class_label,
            object_class_label=c.object_class_label,
            require_exact_class_match=c.require_exact_class_match,
            min_role_similarity=c.min_role_similarity,
        )
        for c in items
    ]


def _serialize_bundle(bundle: CompositionalSearchBundle) -> CompositionalSearchResponseData:
    primary_idx = bundle.image_index or bundle.region_index
    hits_out: list[CompositionalHitOut] = []
    for h in bundle.hits:
        concept_out = (
            ConceptBreakdownOut(
                positive_scores=h.concepts.positive_scores,
                negative_scores=h.concepts.negative_scores,
                positive_mean=h.concepts.positive_mean,
                negative_penalty_raw=h.concepts.negative_penalty_raw,
                weighted_negative_penalty=h.concepts.weighted_negative_penalty,
            )
            if h.concepts is not None
            else None
        )
        spatial_out = [
            SpatialEvidenceOut(
                relationship=sp.relationship,
                subject_query=sp.subject_query,
                object_query=sp.object_query,
                satisfied=sp.satisfied,
                pair_score=sp.pair_score,
                subject_region_id=sp.subject_region_id,
                object_region_id=sp.object_region_id,
                subject_class_label=sp.subject_class_label,
                object_class_label=sp.object_class_label,
                subject_similarity=sp.subject_similarity,
                object_similarity=sp.object_similarity,
                subject_class_matched=sp.subject_class_matched,
                object_class_matched=sp.object_class_matched,
                edge_distance=sp.geometry.edge_distance if sp.geometry else None,
                center_distance=sp.geometry.center_distance if sp.geometry else None,
                iou=sp.geometry.iou if sp.geometry else None,
                containment_ratio=sp.geometry.containment_ratio if sp.geometry else None,
                geometry_score=sp.geometry.geometry_score if sp.geometry else None,
            )
            for sp in h.spatial_evidence
        ]
        matched_out = [MatchedRegionEvidenceOut(**item) for item in h.matched_regions]

        hits_out.append(
            CompositionalHitOut(
                rank=h.rank,
                parent_media_id=h.parent_media_id,
                region_id=h.region_id,
                vector_id=h.vector_id,
                scores=ScoreBreakdownOut(
                    image_similarity=h.image_similarity,
                    text_similarity=h.text_similarity,
                    global_similarity=h.global_similarity,
                    region_similarity=h.region_similarity,
                    positive_concept_score=h.positive_concept_score,
                    negative_concept_penalty=h.negative_concept_penalty,
                    spatial_bonus=h.spatial_bonus,
                    final_score=h.final_score,
                ),
                concepts=concept_out,
                spatial_evidence=spatial_out,
                all_spatial_satisfied=h.all_spatial_satisfied,
                matched_regions=matched_out,
                width=h.asset.width,
                height=h.asset.height,
                mime_type=h.asset.mime_type,
                file_extension=h.asset.file_extension,
                original_filename=h.asset.original_filename,
                content_url=f"/v1/media/{h.asset.id}/content",
                thumbnail_url=(
                    f"/v1/media/{h.asset.id}/thumbnail" if h.asset.thumbnail_path else None
                ),
                dataset_memberships=h.dataset_memberships,
            )
        )

    return CompositionalSearchResponseData(
        search_strategy=bundle.search_strategy,
        model_id=bundle.model_id,
        model_identifier=bundle.model_identifier,
        model_revision=bundle.model_revision,
        retrieval_domain=bundle.retrieval_domain,
        image_index_id=bundle.image_index.id if bundle.image_index else None,
        region_index_id=bundle.region_index.id if bundle.region_index else None,
        applied_weights=bundle.applied_weights,
        query_interpretation=CompositionalQueryInterpretationOut(
            reference_type=bundle.reference_type,
            reference_id=bundle.reference_id,
            target_text=bundle.target_text,
            source_description=bundle.source_description,
            parsed_spatial_query=bundle.parsed_spatial_query,
            spatial_constraints_count=bundle.spatial_constraints_count,
            positive_concepts_count=bundle.positive_concepts_count,
            negative_concepts_count=bundle.negative_concepts_count,
            excluded_class_labels=bundle.excluded_class_labels,
            formula=bundle.formula,
            raw_composed_norm=bundle.raw_composed_norm,
            score_fusion_scaling_factor=bundle.score_fusion_scaling_factor,
            delta_norm=bundle.delta_norm,
            parse_limitations=bundle.parse_limitations,
        ),
        requested_top_k=bundle.requested_top_k,
        returned_count=len(hits_out),
        candidate_pool_evaluated=bundle.candidate_pool_evaluated,
        exact_candidate_scan=bundle.exact_candidate_scan,
        applied_filters=bundle.applied_filters,
        exact_filtering=True,
        index_stale=bundle.index_stale or bool(primary_idx and primary_idx.status == "stale"),
        truncation_info=bundle.truncation_info,
        reference_lookup_ms=bundle.reference_lookup_ms,
        text_encode_ms=bundle.text_encode_ms,
        image_encode_ms=bundle.image_encode_ms,
        composition_ms=bundle.composition_ms,
        global_search_ms=bundle.global_search_ms,
        region_search_ms=bundle.region_search_ms,
        spatial_eval_ms=bundle.spatial_eval_ms,
        metadata_resolve_ms=bundle.metadata_resolve_ms,
        total_ms=bundle.total_ms,
        results=hits_out,
        limitations=bundle.limitations,
    )


@compositional_router.post(
    "/image",
    response_model=SuccessResponse[CompositionalSearchResponseData],
    summary="Compositional retrieval from a library image + target text/concepts",
)
def compositional_image_search(
    payload: ImageCompositionalSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[CompositionalSearchResponseData]:
    """Compose an indexed image embedding with text modification, concepts, or constraints."""
    service = _compositional_service(request, session)
    bundle = service.search_image_plus_text(
        media_id=payload.media_id,
        target_text=payload.target_text,
        source_description=payload.source_description,
        strategy=payload.strategy,
        retrieval_domain=payload.retrieval_domain,
        image_weight=payload.image_weight,
        text_weight=payload.text_weight,
        text_diff_lambda=payload.text_diff_lambda,
        global_weight=payload.global_weight,
        region_weight=payload.region_weight,
        positive_concepts=payload.positive_concepts,
        negative_concepts=payload.negative_concepts,
        negative_weight=payload.negative_weight,
        exclude_class_labels=payload.exclude_class_labels,
        spatial_constraints=_to_spatial_specs(payload.spatial_constraints),
        spatial_bonus_weight=payload.spatial_bonus_weight,
        require_spatial_satisfaction=payload.require_spatial_satisfaction,
        image_index_id=payload.image_index_id,
        region_index_id=payload.region_index_id,
        top_k=payload.top_k,
        min_score=payload.min_score,
        exclude_reference_media=payload.exclude_reference_media,
        generate_embedding_if_missing=payload.generate_embedding_if_missing,
        truncate=payload.truncate,
        allow_stale=payload.allow_stale,
        candidate_pool_size=payload.candidate_pool_size,
        exact_candidate_scan=payload.exact_candidate_scan,
        filters=_to_object_filter_params(payload.filters),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@compositional_router.post(
    "/region",
    response_model=SuccessResponse[CompositionalSearchResponseData],
    summary="Compositional retrieval from a detected region + target text",
)
def compositional_region_search(
    payload: RegionCompositionalSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[CompositionalSearchResponseData]:
    """Compose a stored MediaRegion embedding with text modifications."""
    service = _compositional_service(request, session)
    bundle = service.search_region_plus_text(
        region_id=payload.region_id,
        target_text=payload.target_text,
        source_description=payload.source_description,
        strategy=payload.strategy,
        retrieval_domain=payload.retrieval_domain,
        image_weight=payload.image_weight,
        text_weight=payload.text_weight,
        text_diff_lambda=payload.text_diff_lambda,
        global_weight=payload.global_weight,
        region_weight=payload.region_weight,
        positive_concepts=payload.positive_concepts,
        negative_concepts=payload.negative_concepts,
        negative_weight=payload.negative_weight,
        exclude_class_labels=payload.exclude_class_labels,
        spatial_constraints=_to_spatial_specs(payload.spatial_constraints),
        spatial_bonus_weight=payload.spatial_bonus_weight,
        require_spatial_satisfaction=payload.require_spatial_satisfaction,
        image_index_id=payload.image_index_id,
        region_index_id=payload.region_index_id,
        top_k=payload.top_k,
        min_score=payload.min_score,
        exclude_query_region=payload.exclude_query_region,
        exclude_parent_media=payload.exclude_parent_media,
        generate_embedding_if_missing=payload.generate_embedding_if_missing,
        truncate=payload.truncate,
        allow_stale=payload.allow_stale,
        candidate_pool_size=payload.candidate_pool_size,
        exact_candidate_scan=payload.exact_candidate_scan,
        filters=_to_object_filter_params(payload.filters),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@compositional_router.post(
    "/upload",
    response_model=SuccessResponse[CompositionalSearchResponseData],
    summary="Compositional retrieval from a temporary uploaded image (or crop) + text",
)
async def compositional_upload_search(
    request: Request,
    file: UploadFile = File(...),
    target_text: str | None = Form(default=None),
    source_description: str | None = Form(default=None),
    strategy: FusionStrategyLiteral = Form(default="weighted_embedding"),
    retrieval_domain: RetrievalDomainLiteral = Form(default="image"),
    image_weight: float | None = Form(default=None),
    text_weight: float | None = Form(default=None),
    text_diff_lambda: float | None = Form(default=None),
    global_weight: float | None = Form(default=None),
    region_weight: float | None = Form(default=None),
    positive_concepts_json: str | None = Form(default=None),
    negative_concepts_json: str | None = Form(default=None),
    negative_weight: float | None = Form(default=None),
    exclude_class_labels_json: str | None = Form(default=None),
    crop_x1: float | None = Form(default=None),
    crop_y1: float | None = Form(default=None),
    crop_x2: float | None = Form(default=None),
    crop_y2: float | None = Form(default=None),
    image_index_id: str | None = Form(default=None),
    region_index_id: str | None = Form(default=None),
    top_k: int | None = Form(default=None),
    min_score: float | None = Form(default=None),
    truncate: bool = Form(default=False),
    allow_stale: bool = Form(default=False),
    exact_candidate_scan: bool = Form(default=False),
    class_label: str | None = Form(default=None),
    min_confidence: float | None = Form(default=None),
    min_area_pixels: float | None = Form(default=None),
    region_type: RegionTypeLiteral | None = Form(default=None),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitFilterType | None = Form(default=None),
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
) -> SuccessResponse[CompositionalSearchResponseData]:
    """Validate uploaded query image/crop temporarily, compose with text, and clean up safely."""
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

    def _parse_json_list(raw: str | None, field_name: str) -> list[str]:
        if raw is None or not raw.strip():
            return []
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValidationAppError(f"{field_name} must be valid JSON array text.") from exc
        if not isinstance(loaded, list) or not all(isinstance(x, str) for x in loaded):
            raise ValidationAppError(f"{field_name} must be a JSON array of strings.")
        return [x.strip() for x in loaded if x.strip()]

    pos_concepts = _parse_json_list(positive_concepts_json, "positive_concepts_json")
    neg_concepts = _parse_json_list(negative_concepts_json, "negative_concepts_json")
    excl_classes = [
        c.lower() for c in _parse_json_list(exclude_class_labels_json, "exclude_class_labels_json")
    ]

    if strategy == "text_difference" and (not source_description or not target_text):
        raise ValidationAppError(
            "text_difference strategy requires both source_description and target_text."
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

    upload_helper = _upload_helper_service(request, session)
    temp_path, safe_name = await upload_helper.stage_uploaded_query_image(
        file,
        filename=file.filename,
        content_type=file.content_type,
    )
    service = _compositional_service(request, session)
    try:
        bundle = await anyio.to_thread.run_sync(
            lambda: service.search_uploaded_image_plus_text(
                image_path=temp_path,
                original_filename=safe_name,
                declared_mime=file.content_type,
                crop_box=crop_box,
                target_text=target_text,
                source_description=source_description,
                strategy=strategy,
                retrieval_domain=retrieval_domain,
                image_weight=image_weight,
                text_weight=text_weight,
                text_diff_lambda=text_diff_lambda,
                global_weight=global_weight,
                region_weight=region_weight,
                positive_concepts=pos_concepts,
                negative_concepts=neg_concepts,
                negative_weight=negative_weight,
                exclude_class_labels=excl_classes,
                image_index_id=image_index_id,
                region_index_id=region_index_id,
                top_k=top_k,
                min_score=min_score,
                truncate=truncate,
                allow_stale=allow_stale,
                exact_candidate_scan=exact_candidate_scan,
                filters=_to_object_filter_params(validated_filters),
            )
        )
    finally:
        temp_path.unlink(missing_ok=True)
        await file.close()

    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@compositional_router.post(
    "/concepts",
    response_model=SuccessResponse[CompositionalSearchResponseData],
    summary="Multi-concept positive/negative and context-aware global+region retrieval",
)
def compositional_concepts_search(
    payload: ConceptsSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[CompositionalSearchResponseData]:
    """Score parent images across global scenes, detected regions, and soft negative concepts."""
    service = _compositional_service(request, session)
    bundle = service.search_concepts(
        query=payload.query,
        positive_concepts=payload.positive_concepts,
        negative_concepts=payload.negative_concepts,
        negative_weight=payload.negative_weight,
        exclude_class_labels=payload.exclude_class_labels,
        retrieval_domain=payload.retrieval_domain,
        global_weight=payload.global_weight,
        region_weight=payload.region_weight,
        spatial_constraints=_to_spatial_specs(payload.spatial_constraints),
        spatial_bonus_weight=payload.spatial_bonus_weight,
        require_spatial_satisfaction=payload.require_spatial_satisfaction,
        image_index_id=payload.image_index_id,
        region_index_id=payload.region_index_id,
        top_k=payload.top_k,
        min_score=payload.min_score,
        truncate=payload.truncate,
        allow_stale=payload.allow_stale,
        candidate_pool_size=payload.candidate_pool_size,
        exact_candidate_scan=payload.exact_candidate_scan,
        filters=_to_object_filter_params(payload.filters),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))


@compositional_router.post(
    "/spatial",
    response_model=SuccessResponse[CompositionalSearchResponseData],
    summary="Context-aware 2D spatial relationship retrieval over parent images",
)
def compositional_spatial_search(
    payload: SpatialCompositionalSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[CompositionalSearchResponseData]:
    """Evaluate structured or deterministically parsed 2D spatial relationships across regions."""
    service = _compositional_service(request, session)
    combined_constraints = list(payload.constraints) + list(payload.spatial_constraints)
    bundle = service.search_spatial(
        query=payload.query,
        constraints=_to_spatial_specs(combined_constraints),
        auto_parse_query=payload.auto_parse_query,
        retrieval_domain=payload.retrieval_domain,
        positive_concepts=payload.positive_concepts,
        negative_concepts=payload.negative_concepts,
        negative_weight=payload.negative_weight,
        exclude_class_labels=payload.exclude_class_labels,
        global_weight=payload.global_weight,
        region_weight=payload.region_weight,
        spatial_bonus_weight=payload.spatial_bonus_weight,
        require_spatial_satisfaction=payload.require_spatial_satisfaction,
        image_index_id=payload.image_index_id,
        region_index_id=payload.region_index_id,
        top_k=payload.top_k,
        min_score=payload.min_score,
        truncate=payload.truncate,
        allow_stale=payload.allow_stale,
        candidate_pool_size=payload.candidate_pool_size,
        exact_candidate_scan=payload.exact_candidate_scan,
        filters=_to_object_filter_params(payload.filters),
    )
    return SuccessResponse(request_id=_request_id(request), data=_serialize_bundle(bundle))
