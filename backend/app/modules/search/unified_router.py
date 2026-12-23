"""Unified Search API endpoints (`/v1/search`, `/upload`, `/capabilities`, `/profiles`)."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from typing import Any

import anyio
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.session import get_db_session
from backend.app.modules.search.unified_service import UnifiedSearchService
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.compositional import FusionStrategyLiteral, SpatialConstraintIn
from backend.app.schemas.hybrid import HybridFusionLiteral
from backend.app.schemas.search import DatasetSplitFilterType
from backend.app.schemas.unified_search import (
    SearchCapabilitiesData,
    SearchModeLiteral,
    SearchTargetLiteral,
    UnifiedProfilesData,
    UnifiedSearchFiltersIn,
    UnifiedSearchRequest,
    UnifiedSearchResponseData,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

unified_search_router = APIRouter(prefix="/v1/search", tags=["UnifiedSearch"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _unified_service(request: Request, session: Session) -> UnifiedSearchService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    encoder_registry: EncoderRegistry = request.app.state.encoder_registry
    index_registry: LoadedIndexRegistry = request.app.state.index_registry
    detector_registry: DetectorRegistry | None = getattr(
        request.app.state, "detector_registry", None
    )
    return UnifiedSearchService(
        session,
        settings,
        storage_paths,
        encoder_registry,
        index_registry,
        detector_registry=detector_registry,
    )


def _ml_lock(request: Request) -> threading.RLock | None:
    return getattr(request.app.state, "ml_inference_lock", None)


@unified_search_router.get(
    "/capabilities",
    response_model=SuccessResponse[SearchCapabilitiesData],
    summary="Inspect supported local search modes, targets, backends, and active indexes",
)
def get_search_capabilities(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[SearchCapabilitiesData]:
    """Return frontend capability matrix and live domain vector counts without loading ML models."""
    svc = _unified_service(request, session)
    return SuccessResponse(
        request_id=_request_id(request),
        data=svc.get_capabilities(),
    )


@unified_search_router.get(
    "/profiles",
    response_model=SuccessResponse[UnifiedProfilesData],
    summary="List validated default and heuristic search ranking profiles",
)
def get_search_profiles(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[UnifiedProfilesData]:
    """Return validated Phase 09 default profile alongside Phase 08 heuristic profiles."""
    svc = _unified_service(request, session)
    return SuccessResponse(
        request_id=_request_id(request),
        data=svc.get_profiles(),
    )


@unified_search_router.post(
    "",
    response_model=SuccessResponse[UnifiedSearchResponseData],
    summary="Execute unified local search across image, region, video, & hybrid modes",
)
def unified_search_endpoint(
    payload: UnifiedSearchRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[UnifiedSearchResponseData]:
    """Validate search intent and execute deterministic local retrieval cleanly."""
    svc = _unified_service(request, session)
    lock = _ml_lock(request)
    if lock is not None:
        with lock:
            data = svc.execute_search(payload)
    else:
        data = svc.execute_search(payload)
    return SuccessResponse(request_id=_request_id(request), data=data)


@unified_search_router.post(
    "/upload",
    response_model=SuccessResponse[UnifiedSearchResponseData],
    summary="Execute unified search seeded by a temporary uploaded image or crop",
)
async def unified_search_upload_endpoint(
    request: Request,
    file: UploadFile = File(...),
    mode: SearchModeLiteral = Form(default="auto"),
    target: SearchTargetLiteral = Form(default="image"),
    query: str | None = Form(default=None),
    source_description: str | None = Form(default=None),
    crop_x1: float | None = Form(default=None),
    crop_y1: float | None = Form(default=None),
    crop_x2: float | None = Form(default=None),
    crop_y2: float | None = Form(default=None),
    positive_concepts_json: str | None = Form(default=None),
    negative_concepts_json: str | None = Form(default=None),
    exclude_class_labels_json: str | None = Form(default=None),
    spatial_constraints_json: str | None = Form(default=None),
    image_weight: float | None = Form(default=None),
    text_weight: float | None = Form(default=None),
    composition_strategy: FusionStrategyLiteral = Form(default="weighted_embedding"),
    fusion_method: HybridFusionLiteral | None = Form(default=None),
    dataset_id: str | None = Form(default=None),
    split: DatasetSplitFilterType | None = Form(default=None),
    model_id: str | None = Form(default=None),
    index_id: str | None = Form(default=None),
    region_index_id: str | None = Form(default=None),
    top_k: int | None = Form(default=None),
    min_score: float | None = Form(default=None),
    group_by_parent_image: bool = Form(default=False),
    allow_stale: bool = Form(default=False),
    explain: bool = Form(default=True),
    created_after: datetime | None = Form(default=None),
    created_before: datetime | None = Form(default=None),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[UnifiedSearchResponseData]:
    """Safely stream temporary upload image and run unified search without ingesting it."""
    crop_vals = (crop_x1, crop_y1, crop_x2, crop_y2)
    if any(v is not None for v in crop_vals) and not all(v is not None for v in crop_vals):
        raise ValidationAppError(
            "Provide all 4 crop coordinates (crop_x1, crop_y1, crop_x2, crop_y2)."
        )
    crop_box = (
        (float(crop_x1), float(crop_y1), float(crop_x2), float(crop_y2))  # type: ignore[arg-type]
        if all(v is not None for v in crop_vals)
        else None
    )

    def _parse_json_list(raw: str | None, name: str) -> list[Any]:
        if not raw or not raw.strip():
            return []
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValidationAppError(f"Invalid JSON in '{name}'.") from exc
        if not isinstance(loaded, list):
            raise ValidationAppError(f"'{name}' must be a JSON array.")
        return loaded

    pos_c = _parse_json_list(positive_concepts_json, "positive_concepts_json")
    neg_c = _parse_json_list(negative_concepts_json, "negative_concepts_json")
    excl_c = _parse_json_list(exclude_class_labels_json, "exclude_class_labels_json")
    sp_raw = _parse_json_list(spatial_constraints_json, "spatial_constraints_json")

    try:
        sp_models = [SpatialConstraintIn.model_validate(item) for item in sp_raw]
        req = UnifiedSearchRequest(
            mode=mode,
            target=target,
            query=query,
            reference_media_id="__uploaded_temp__",
            source_description=source_description,
            positive_concepts=pos_c,
            negative_concepts=neg_c,
            exclude_class_labels=excl_c,
            spatial_constraints=sp_models,
            image_weight=image_weight,
            text_weight=text_weight,
            composition_strategy=composition_strategy,
            fusion_method=fusion_method,
            dataset_id=dataset_id,
            model_id=model_id,
            index_id=index_id,
            region_index_id=region_index_id,
            top_k=top_k,
            min_score=min_score,
            group_by_parent_image=group_by_parent_image,
            allow_stale=allow_stale,
            explain=explain,
            filters=UnifiedSearchFiltersIn(
                dataset_id=dataset_id,
                split=split,
                created_after=created_after,
                created_before=created_before,
            ),
        )
        # Clear sentinel reference so execute_search uses uploaded_image_path
        req = req.model_copy(update={"reference_media_id": None})
    except ValueError as exc:
        raise ValidationAppError(str(exc)) from exc

    svc = _unified_service(request, session)
    temp_path, safe_name = await svc.semantic.stage_uploaded_query_image(
        file,
        filename=file.filename,
        content_type=file.content_type,
    )
    lock = _ml_lock(request)

    def _run() -> UnifiedSearchResponseData:
        if lock is not None:
            with lock:
                return svc.execute_search(
                    req,
                    uploaded_image_path=temp_path,
                    uploaded_filename=safe_name,
                    uploaded_mime=file.content_type,
                    crop_box=crop_box,
                )
        return svc.execute_search(
            req,
            uploaded_image_path=temp_path,
            uploaded_filename=safe_name,
            uploaded_mime=file.content_type,
            crop_box=crop_box,
        )

    try:
        data = await anyio.to_thread.run_sync(_run)
    finally:
        temp_path.unlink(missing_ok=True)
        await file.close()

    return SuccessResponse(request_id=_request_id(request), data=data)
