"""Versioned API endpoints for local model inspection and embedding generation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaEmbedding
from backend.app.database.session import get_db_session
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.embeddings import (
    BatchEmbeddingData,
    BatchEmbeddingRequest,
    EncodedTextItemOut,
    EncodeImageData,
    EncodeImageRequest,
    EncodeTextData,
    EncodeTextRequest,
    MediaEmbeddingOut,
    MediaEmbeddingsListData,
    ModelsListData,
    ModelSummaryOut,
    SimilarityData,
    SimilarityItemOut,
    SimilarityRequest,
)
from ml.detection.model_manager import inspect_local_detector_artifacts
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import is_faiss_available
from ml.training.validation import ModelAdaptationLifecycleService
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline

models_router = APIRouter(prefix="/v1/models", tags=["Models"])
embeddings_router = APIRouter(prefix="/v1/embeddings", tags=["Embeddings"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _embedding_service(request: Request, session: Session) -> EmbeddingService:
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    registry: EncoderRegistry = request.app.state.encoder_registry
    return EmbeddingService(session, settings, storage_paths, registry)


def _serialize_embedding(
    emb: MediaEmbedding,
    *,
    vector: list[float] | None = None,
) -> MediaEmbeddingOut:
    return MediaEmbeddingOut(
        id=emb.id,
        media_asset_id=emb.media_asset_id,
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
        processing_error=emb.processing_error,
        inference_device=emb.inference_device,
        inference_precision=emb.inference_precision,
        created_at=emb.created_at,
        updated_at=emb.updated_at,
        generated_at=emb.generated_at,
        vector=vector,
    )


@models_router.get(
    "",
    response_model=SuccessResponse[ModelsListData],
    summary="List registered and configured local models",
)
def list_models(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ModelsListData]:
    """List local models and artifact readiness without triggering downloads."""
    service = _embedding_service(request, session)
    entries = [
        ModelSummaryOut.model_validate(item)
        for item in service.list_registered_and_approved_models()
    ]
    return SuccessResponse(
        request_id=_request_id(request),
        data=ModelsListData(items=entries, total=len(entries)),
    )


@models_router.get(
    "/status",
    response_model=SuccessResponse[dict[str, object]],
    summary="Inspect model runtime readiness, loaded state, and device compatibility",
)
def get_models_status(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[dict[str, object]]:
    """Return read-only offline availability, loaded flags, and device state."""
    settings: Settings = request.app.state.settings
    paths: StoragePaths = request.app.state.storage_paths
    enc_reg: EncoderRegistry = request.app.state.encoder_registry
    det_reg = getattr(request.app.state, "detector_registry", None)
    service = _embedding_service(request, session)
    default_art = service.resolve_model_status()
    det_art = inspect_local_detector_artifacts(
        paths.models_dir,
        settings.default_detector_id,
        settings.default_detector_revision,
        storage_root=paths.storage_dir,
        verify_provenance_checksum=False,
    )
    loaded_enc = [
        {
            "model_identifier": key[0],
            "model_revision": key[1],
            "device": key[2],
            "precision": key[3],
            "loaded": bool(enc.get_model_info().loaded)
            if hasattr(enc, "_model") and getattr(enc, "_model", None) is not None
            else False,
        }
        for key, enc in enc_reg._encoders.items()
    ]
    loaded_det = (
        [
            {
                "model_identifier": key[0],
                "model_revision": key[1],
                "loaded": getattr(det, "_model", None) is not None,
            }
            for key, det in det_reg._detectors.items()
        ]
        if det_reg is not None and hasattr(det_reg, "_detectors")
        else []
    )
    lifecycle = ModelAdaptationLifecycleService(session, settings, paths)
    active = lifecycle.resolve_active_model()
    return SuccessResponse(
        request_id=_request_id(request),
        data={
            "default_model": active,
            "base_encoder_artifacts_available": default_art.available,
            "base_encoder_artifact_bytes": default_art.artifact_bytes,
            "detector_identifier": settings.default_detector_id,
            "detector_artifacts_available": det_art.available,
            "detector_artifact_bytes": det_art.artifact_bytes,
            "loaded_encoders": loaded_enc,
            "loaded_detectors": loaded_det,
            "device_preference": settings.device_preference,
            "precision_preference": settings.inference_precision,
            "faiss_available": is_faiss_available(),
            "offline_mode": settings.offline_mode,
        },
    )


@models_router.get(
    "/default",
    response_model=SuccessResponse[dict[str, object]],
    summary="Inspect active default embedding model provenance",
)
def get_default_model(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[dict[str, object]]:
    """Return active default model (pretrained baseline or CLI-promoted adapted model)."""
    settings: Settings = request.app.state.settings
    paths: StoragePaths = request.app.state.storage_paths
    lifecycle = ModelAdaptationLifecycleService(session, settings, paths)
    active = lifecycle.resolve_active_model()
    return SuccessResponse(
        request_id=_request_id(request),
        data={
            **active,
            "promotion_management": "cli_controlled_only",
        },
    )


@models_router.get(
    "/adaptations",
    response_model=SuccessResponse[dict[str, object]],
    summary="List registered adapted model versions, training runs, and lifecycle state",
)
def list_model_adaptations(
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[dict[str, object]]:
    """List read-only Phase 10 adaptation versions and runs (promotion stays CLI-only)."""
    settings: Settings = request.app.state.settings
    paths: StoragePaths = request.app.state.storage_paths
    lifecycle = ModelAdaptationLifecycleService(session, settings, paths)
    return SuccessResponse(
        request_id=_request_id(request),
        data={
            "active_default": lifecycle.resolve_active_model(),
            "adapted_versions": lifecycle.list_adapted_versions(),
            "training_runs": lifecycle.list_training_runs(),
            "note": (
                "Model promotion, rollback, and fine-tuning remain strictly "
                "CLI-controlled (`vsa-train`)."
            ),
        },
    )


@models_router.get(
    "/{model_id:path}",
    response_model=SuccessResponse[ModelSummaryOut],
    summary="Inspect a registered or approved local model",
)
def get_model(
    model_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ModelSummaryOut]:
    """Return safe provenance and artifact readiness for a local model ID or slug."""
    service = _embedding_service(request, session)
    detail = service.get_model_detail(model_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=ModelSummaryOut.model_validate(detail),
    )


@embeddings_router.post(
    "/images/{media_id}",
    response_model=SuccessResponse[EncodeImageData],
    summary="Generate and persist an embedding for a ready media asset",
)
def encode_media_image(
    media_id: str,
    request: Request,
    payload: EncodeImageRequest | None = None,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[EncodeImageData]:
    """Encode an ingested image in FastAPI's worker threadpool and store .npy vector."""
    req = payload or EncodeImageRequest()
    service = _embedding_service(request, session)
    res = service.encode_media_asset(
        media_id,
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
        data=EncodeImageData(
            embedding=_serialize_embedding(res.embedding, vector=vec),
            reused=res.reused,
            inference_ms=res.inference_ms,
        ),
    )


@embeddings_router.post(
    "/text",
    response_model=SuccessResponse[EncodeTextData],
    summary="Encode one or more natural language inputs into normalized embeddings",
)
def encode_text_queries(
    payload: EncodeTextRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[EncodeTextData]:
    """Encode bounded text inputs in memory without persisting user queries."""
    if payload.text is not None and payload.texts is not None:
        raise ValidationAppError("Provide either 'text' or 'texts', not both.")
    if payload.text is not None:
        inputs = [payload.text]
    elif payload.texts is not None:
        inputs = payload.texts
    else:
        raise ValidationAppError("Provide 'text' or non-empty 'texts'.")

    service = _embedding_service(request, session)
    model, results = service.encode_texts(
        inputs,
        truncate=payload.truncate,
        model_id=payload.model_id,
        model_identifier=payload.model_identifier,
        model_revision=payload.model_revision,
        device_preference=payload.device_preference,
        precision_preference=payload.precision_preference,
    )
    items = [
        EncodedTextItemOut(
            index=idx,
            embedding_dimension=int(r.embedding.shape[0]),
            raw_norm=round(r.raw_norm, 6),
            original_token_count=r.original_token_count,
            used_token_count=r.used_token_count,
            max_context_tokens=r.max_context_tokens,
            was_truncated=r.was_truncated,
            inference_ms=r.inference_ms,
            device=r.device,
            precision=r.precision,
            vector=[float(x) for x in r.embedding.tolist()] if payload.include_vector else None,
        )
        for idx, r in enumerate(results)
    ]
    return SuccessResponse(
        request_id=_request_id(request),
        data=EncodeTextData(
            model_id=model.id,
            model_identifier=model.model_identifier,
            model_revision=model.model_revision,
            items=items,
        ),
    )


@embeddings_router.post(
    "/batch",
    response_model=SuccessResponse[BatchEmbeddingData],
    summary="Generate embeddings in bounded batches for ready media assets",
)
def generate_batch_embeddings(
    request: Request,
    payload: BatchEmbeddingRequest | None = None,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[BatchEmbeddingData]:
    """Run bounded batch embedding generation without creating vector indexes."""
    req = payload or BatchEmbeddingRequest()
    settings: Settings = request.app.state.settings
    storage_paths: StoragePaths = request.app.state.storage_paths
    registry: EncoderRegistry = request.app.state.encoder_registry

    pipeline = BatchEmbeddingPipeline(session, settings, storage_paths, registry)
    summary = pipeline.run(
        dataset_id=req.dataset_id,
        media_ids=req.media_ids,
        limit=req.limit,
        batch_size=req.batch_size,
        regenerate=req.regenerate,
        model_id=req.model_id,
        model_identifier=req.model_identifier,
        model_revision=req.model_revision,
        device_preference=req.device_preference,
        precision_preference=req.precision_preference,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=BatchEmbeddingData(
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


@embeddings_router.get(
    "/media/{media_id}",
    response_model=SuccessResponse[MediaEmbeddingsListData],
    summary="Inspect persisted embedding metadata for a media asset",
)
def get_media_embeddings(
    media_id: str,
    request: Request,
    include_vector: bool = Query(default=False),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[MediaEmbeddingsListData]:
    """List persisted embeddings for a media asset; vectors returned only on explicit request."""
    service = _embedding_service(request, session)
    rows = service.list_media_embeddings(media_id, include_vector=include_vector)
    return SuccessResponse(
        request_id=_request_id(request),
        data=MediaEmbeddingsListData(
            media_asset_id=media_id,
            items=[_serialize_embedding(emb, vector=vec) for emb, vec in rows],
        ),
    )


@embeddings_router.post(
    "/similarity",
    response_model=SuccessResponse[SimilarityData],
    summary="Compute geometric similarity across text and/or media inputs",
)
def compute_similarity_endpoint(
    payload: SimilarityRequest,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[SimilarityData]:
    """Compute cosine similarity, dot product, and Euclidean distance across inputs."""
    service = _embedding_service(request, session)
    model, comps = service.compute_similarity(
        query_text=payload.query_text,
        query_media_id=payload.query_media_id,
        target_texts=payload.target_texts,
        target_media_ids=payload.target_media_ids,
        truncate=payload.truncate,
        model_id=payload.model_id,
        model_identifier=payload.model_identifier,
        model_revision=payload.model_revision,
    )
    return SuccessResponse(
        request_id=_request_id(request),
        data=SimilarityData(
            model_id=model.id,
            model_identifier=model.model_identifier,
            model_revision=model.model_revision,
            comparisons=[
                SimilarityItemOut(
                    target=c.target_label,
                    cosine_similarity=c.cosine_similarity,
                    dot_product=c.dot_product,
                    euclidean_distance=c.euclidean_distance,
                )
                for c in comps
            ],
        ),
    )
