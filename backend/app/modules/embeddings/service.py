"""Embedding generation, versioning, invalidation, persistence, and similarity service."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths, ensure_within_directory
from backend.app.database.models import (
    MediaAsset,
    MediaEmbedding,
    MLModel,
    VectorIndex,
    VectorIndexEntry,
)
from backend.app.modules.embeddings.repository import EmbeddingRepository
from backend.app.modules.media.repository import MediaRepository
from ml.embeddings.math import cosine_similarity, dot_product, euclidean_distance
from ml.embeddings.storage import (
    EmbeddingStorageError,
    load_embedding_npy,
    save_embedding_npy,
)
from ml.encoders.base import EncodedTextResult, EncoderModelInfo, MultimodalEncoder
from ml.encoders.model_manager import (
    APPROVED_MODELS,
    LocalModelStatus,
    inspect_local_artifacts,
)
from ml.encoders.registry import EncoderRegistry


@dataclass(frozen=True)
class EncodeMediaResult:
    """Outcome of single-image embedding generation or valid cache reuse."""

    embedding: MediaEmbedding
    model: MLModel
    reused: bool
    inference_ms: float
    vector: np.ndarray | None = None


@dataclass(frozen=True)
class SimilarityPairResult:
    """Computed geometric comparison between two normalized embeddings."""

    target_label: str
    cosine_similarity: float
    dot_product: float
    euclidean_distance: float


class EmbeddingService:
    """Coordinates local encoder loading, .npy storage, invalidation, and similarity."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.repo = EmbeddingRepository(session)
        self.media_repo = MediaRepository(session)

    def resolve_model_status(
        self,
        *,
        model_identifier: str | None = None,
        model_revision: str | None = None,
    ) -> LocalModelStatus:
        """Inspect local artifact readiness without loading model weights."""
        return inspect_local_artifacts(
            self.storage_paths.models_dir,
            model_identifier or self.settings.default_model_id,
            model_revision or self.settings.default_model_revision,
            storage_root=self.storage_paths.storage_dir,
        )

    def list_registered_and_approved_models(self) -> list[dict[str, Any]]:
        """List registered DB model records alongside configured local model availability."""
        db_models = self.repo.list_models()
        entries: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str, str]] = set()

        for row in db_models:
            artifact_status = inspect_local_artifacts(
                self.storage_paths.models_dir,
                row.model_identifier,
                row.model_revision,
                storage_root=self.storage_paths.storage_dir,
            )
            spec = APPROVED_MODELS.get(row.model_identifier)
            seen_keys.add(
                (
                    row.model_identifier,
                    row.model_revision,
                    row.preprocessing_fingerprint,
                    row.tokenizer_fingerprint,
                )
            )
            entries.append(
                {
                    "id": row.id,
                    "registered": True,
                    "provider": row.provider,
                    "model_identifier": row.model_identifier,
                    "model_revision": row.model_revision,
                    "architecture": row.architecture,
                    "embedding_dimension": row.embedding_dimension,
                    "relative_artifact_ref": row.model_artifact_reference,
                    "artifacts_available": artifact_status.available,
                    "weight_format": artifact_status.weight_format,
                    "artifact_bytes": artifact_status.artifact_bytes,
                    "preprocessing_fingerprint": row.preprocessing_fingerprint,
                    "tokenizer_fingerprint": row.tokenizer_fingerprint,
                    "license": spec.license_name if spec else None,
                    "limitations": spec.limitations if spec else None,
                    "created_at": row.created_at,
                }
            )

        # Include configured baseline model if not yet persisted to ml_models
        default_status = self.resolve_model_status()
        default_key = (
            default_status.model_identifier,
            default_status.model_revision,
            default_status.preprocessing_fingerprint,
            default_status.tokenizer_fingerprint,
        )
        if not any(k[0] == default_key[0] and k[1] == default_key[1] for k in seen_keys):
            spec = APPROVED_MODELS.get(default_status.model_identifier)
            entries.append(
                {
                    "id": default_status.model_identifier,
                    "registered": False,
                    "provider": default_status.provider,
                    "model_identifier": default_status.model_identifier,
                    "model_revision": default_status.model_revision,
                    "architecture": default_status.architecture,
                    "embedding_dimension": spec.expected_embedding_dim if spec else 512,
                    "relative_artifact_ref": default_status.relative_artifact_ref,
                    "artifacts_available": default_status.available,
                    "weight_format": default_status.weight_format,
                    "artifact_bytes": default_status.artifact_bytes,
                    "preprocessing_fingerprint": default_status.preprocessing_fingerprint,
                    "tokenizer_fingerprint": default_status.tokenizer_fingerprint,
                    "license": spec.license_name if spec else None,
                    "limitations": spec.limitations if spec else None,
                    "created_at": None,
                }
            )
        return entries

    def get_model_detail(self, model_ref: str) -> dict[str, Any]:
        """Return safe model detail by MLModel UUID or model identifier."""
        db_row = self.repo.get_model_by_id(model_ref)
        if db_row is not None:
            for item in self.list_registered_and_approved_models():
                if item["id"] == db_row.id:
                    return item

        for item in self.list_registered_and_approved_models():
            if item["model_identifier"] == model_ref:
                return item

        raise NotFoundError("Model not found.")

    def _resolve_embedding_abs_path(self, relative_path: str) -> Path:
        candidate = self.storage_paths.storage_dir / relative_path
        return ensure_within_directory(candidate, self.storage_paths.embeddings_dir)

    def _build_relative_embedding_path(
        self, model_id: str, media_asset_id: str
    ) -> tuple[Path, str]:
        target = ensure_within_directory(
            self.storage_paths.embeddings_dir / model_id / f"{media_asset_id}.npy",
            self.storage_paths.embeddings_dir,
        )
        rel = target.relative_to(self.storage_paths.storage_dir).as_posix()
        return target, rel

    def is_embedding_valid(
        self,
        embedding: MediaEmbedding,
        asset: MediaAsset,
        model: MLModel,
    ) -> bool:
        """Check whether an existing embedding remains valid for content, model, and config."""
        if embedding.processing_status != "ready":
            return False
        if embedding.source_sha256_hash != asset.sha256_hash:
            return False
        if embedding.preprocessing_fingerprint != model.preprocessing_fingerprint:
            return False
        if embedding.embedding_dimension != model.embedding_dimension:
            return False
        abs_path = self._resolve_embedding_abs_path(embedding.relative_embedding_path)
        return abs_path.is_file()

    def get_or_load_encoder(
        self,
        *,
        model_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        device_preference: str | None = None,
        precision_preference: str | None = None,
    ) -> tuple[MultimodalEncoder, MLModel]:
        """Resolve encoder, load it offline if needed, and register its MLModel provenance."""
        target_id = model_identifier
        target_rev = model_revision
        if model_id is not None:
            db_model = self.repo.get_model_by_id(model_id)
            if db_model is None:
                if model_id in APPROVED_MODELS:
                    target_id = model_id
                else:
                    raise NotFoundError("Target MLModel was not found.")
            else:
                target_id = db_model.model_identifier
                target_rev = db_model.model_revision

        encoder = self.encoder_registry.get_encoder(
            model_identifier=target_id,
            model_revision=target_rev,
            device_preference=device_preference,
            precision_preference=precision_preference,
            load_immediately=True,
        )
        info: EncoderModelInfo = encoder.get_model_info()
        model_row = self.repo.get_or_create_model(info)
        self.session.commit()
        self.session.refresh(model_row)
        return encoder, model_row

    def resolve_media_image_path(self, asset: MediaAsset) -> Path:
        """Verify ready status and resolve original stored image path safely."""
        if asset.media_type != "image":
            raise ValidationAppError("Only image assets can be encoded in Phase 03.")
        if asset.processing_status != "ready":
            raise ValidationAppError(
                f"Media asset '{asset.id}' is not ready for encoding "
                f"(status='{asset.processing_status}')."
            )
        image_path = ensure_within_directory(
            self.storage_paths.storage_dir / asset.relative_storage_path,
            self.storage_paths.images_dir,
        )
        if not image_path.is_file():
            raise NotFoundError("Original stored image file is missing from disk.")
        return image_path

    def persist_encoded_vector(
        self,
        *,
        asset: MediaAsset,
        model: MLModel,
        vector: np.ndarray,
        inference_device: str,
        inference_precision: str,
    ) -> MediaEmbedding:
        """Atomically persist a Float32 .npy embedding and update SQLite metadata."""
        target_abs, rel_path = self._build_relative_embedding_path(model.id, asset.id)
        existing = self.repo.get_embedding_by_asset_and_model(asset.id, model.id)

        if existing is None:
            record = MediaEmbedding(
                id=str(uuid.uuid4()),
                media_asset_id=asset.id,
                model_id=model.id,
                embedding_dimension=model.embedding_dimension,
                dtype="float32",
                normalized=True,
                relative_embedding_path=rel_path,
                source_sha256_hash=asset.sha256_hash,
                embedding_checksum="0" * 64,
                preprocessing_fingerprint=model.preprocessing_fingerprint,
                processing_status="processing",
                inference_device=inference_device,
                inference_precision=inference_precision,
            )
            self.session.add(record)
            self.session.flush()
        else:
            record = existing
            record.processing_status = "processing"
            record.processing_error = None
            record.relative_embedding_path = rel_path
            record.source_sha256_hash = asset.sha256_hash
            record.preprocessing_fingerprint = model.preprocessing_fingerprint
            record.inference_device = inference_device
            record.inference_precision = inference_precision
            self.session.flush()

        wrote_file = False
        try:
            checksum = save_embedding_npy(target_abs, vector)
            wrote_file = True
            record.embedding_dimension = int(vector.shape[0])
            record.dtype = "float32"
            record.normalized = True
            record.embedding_checksum = checksum
            record.processing_status = "ready"
            record.processing_error = None
            record.generated_at = datetime.now(UTC)
            affected_indexes = list(
                self.session.execute(
                    select(VectorIndexEntry.index_id)
                    .distinct()
                    .where(VectorIndexEntry.media_embedding_id == record.id)
                )
                .scalars()
                .all()
            )
            if affected_indexes:
                self.session.execute(
                    update(VectorIndexEntry)
                    .where(VectorIndexEntry.media_embedding_id == record.id)
                    .values(sync_state="stale")
                )
                self.session.execute(
                    update(VectorIndex)
                    .where(
                        VectorIndex.id.in_(affected_indexes),
                        VectorIndex.status == "ready",
                    )
                    .values(status="stale")
                )
            self.session.commit()
            self.session.refresh(record)
            return record
        except Exception as exc:
            self.session.rollback()
            if wrote_file and target_abs.exists():
                target_abs.unlink(missing_ok=True)
            raise ValidationAppError("Failed to persist generated embedding cleanly.") from exc

    def record_embedding_failure(
        self,
        *,
        asset: MediaAsset,
        model: MLModel,
        error_message: str,
        inference_device: str,
        inference_precision: str,
    ) -> MediaEmbedding:
        """Record safe per-item failure metadata without leaving broken vector files."""
        target_abs, rel_path = self._build_relative_embedding_path(model.id, asset.id)
        if target_abs.exists():
            target_abs.unlink(missing_ok=True)

        existing = self.repo.get_embedding_by_asset_and_model(asset.id, model.id)
        if existing is None:
            record = MediaEmbedding(
                id=str(uuid.uuid4()),
                media_asset_id=asset.id,
                model_id=model.id,
                embedding_dimension=model.embedding_dimension,
                dtype="float32",
                normalized=True,
                relative_embedding_path=rel_path,
                source_sha256_hash=asset.sha256_hash,
                embedding_checksum="",
                preprocessing_fingerprint=model.preprocessing_fingerprint,
                processing_status="failed",
                processing_error=error_message[:1000],
                inference_device=inference_device,
                inference_precision=inference_precision,
            )
            self.session.add(record)
        else:
            record = existing
            record.processing_status = "failed"
            record.processing_error = error_message[:1000]
            record.inference_device = inference_device
            record.inference_precision = inference_precision
        self.session.commit()
        self.session.refresh(record)
        return record

    def encode_media_asset(
        self,
        media_id: str,
        *,
        model_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        force: bool = False,
        device_preference: str | None = None,
        precision_preference: str | None = None,
        return_vector: bool = False,
    ) -> EncodeMediaResult:
        """Generate or reuse a persisted normalized embedding for a ready MediaAsset."""
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")
        image_path = self.resolve_media_image_path(asset)

        encoder, model = self.get_or_load_encoder(
            model_id=model_id,
            model_identifier=model_identifier,
            model_revision=model_revision,
            device_preference=device_preference,
            precision_preference=precision_preference,
        )

        existing = self.repo.get_embedding_by_asset_and_model(asset.id, model.id)
        if existing is not None and not force and self.is_embedding_valid(existing, asset, model):
            vec = self.load_persisted_vector(existing) if return_vector else None
            return EncodeMediaResult(
                embedding=existing,
                model=model,
                reused=True,
                inference_ms=0.0,
                vector=vec,
            )

        encoded = encoder.encode_image(image_path)
        record = self.persist_encoded_vector(
            asset=asset,
            model=model,
            vector=encoded.embedding,
            inference_device=encoded.device,
            inference_precision=encoded.precision,
        )
        return EncodeMediaResult(
            embedding=record,
            model=model,
            reused=False,
            inference_ms=encoded.inference_ms,
            vector=encoded.embedding if return_vector else None,
        )

    def encode_texts(
        self,
        texts: list[str],
        *,
        truncate: bool = False,
        model_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        device_preference: str | None = None,
        precision_preference: str | None = None,
    ) -> tuple[MLModel, list[EncodedTextResult]]:
        """Encode one or more text queries in memory without persisting user queries."""
        if len(texts) > self.settings.max_text_inputs_per_request:
            raise ValidationAppError(
                f"Text batch size {len(texts)} exceeds maximum allowed "
                f"({self.settings.max_text_inputs_per_request})."
            )
        encoder, model = self.get_or_load_encoder(
            model_id=model_id,
            model_identifier=model_identifier,
            model_revision=model_revision,
            device_preference=device_preference,
            precision_preference=precision_preference,
        )
        results = encoder.encode_texts(
            texts,
            truncate=truncate,
            max_characters=self.settings.max_text_characters,
        )
        return model, results

    def load_persisted_vector(self, embedding: MediaEmbedding) -> np.ndarray:
        """Load and checksum-verify a persisted Float32 .npy embedding."""
        abs_path = self._resolve_embedding_abs_path(embedding.relative_embedding_path)
        try:
            return load_embedding_npy(
                abs_path,
                expected_dim=embedding.embedding_dimension,
                expected_checksum=embedding.embedding_checksum,
            )
        except EmbeddingStorageError as exc:
            raise ValidationAppError(str(exc), error_code="corrupted_embedding") from exc

    def list_media_embeddings(
        self,
        media_id: str,
        *,
        include_vector: bool = False,
    ) -> list[tuple[MediaEmbedding, list[float] | None]]:
        """Return persisted embedding metadata (and optional vector) for a media asset."""
        if self.media_repo.get_media_by_id(media_id) is None:
            raise NotFoundError("Media asset not found.")
        rows = self.repo.list_embeddings_for_media(media_id)
        output: list[tuple[MediaEmbedding, list[float] | None]] = []
        for row in rows:
            vec_list: list[float] | None = None
            if include_vector and row.processing_status == "ready":
                vec = self.load_persisted_vector(row)
                vec_list = [float(x) for x in vec.tolist()]
            output.append((row, vec_list))
        return output

    def compute_similarity(
        self,
        *,
        query_text: str | None = None,
        query_media_id: str | None = None,
        target_texts: list[str] | None = None,
        target_media_ids: list[str] | None = None,
        truncate: bool = False,
        model_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
    ) -> tuple[MLModel, list[SimilarityPairResult]]:
        """Compute uncalibrated geometric similarity across text and/or media inputs."""
        if bool(query_text is not None) == bool(query_media_id is not None):
            raise ValidationAppError("Provide exactly one of query_text or query_media_id.")
        has_targets = bool(target_texts) or bool(target_media_ids)
        if not has_targets:
            raise ValidationAppError(
                "Provide at least one target in target_texts or target_media_ids."
            )

        encoder, model = self.get_or_load_encoder(
            model_id=model_id,
            model_identifier=model_identifier,
            model_revision=model_revision,
        )

        if query_text is not None:
            q_vec = encoder.encode_text(
                query_text,
                truncate=truncate,
                max_characters=self.settings.max_text_characters,
            ).embedding
        else:
            assert query_media_id is not None
            q_res = self.encode_media_asset(
                query_media_id,
                model_id=model.id,
                return_vector=True,
            )
            assert q_res.vector is not None
            q_vec = q_res.vector

        comparisons: list[SimilarityPairResult] = []
        if target_texts:
            encoded_targets = encoder.encode_texts(
                target_texts,
                truncate=truncate,
                max_characters=self.settings.max_text_characters,
            )
            for txt, enc in zip(target_texts, encoded_targets, strict=True):
                comparisons.append(
                    SimilarityPairResult(
                        target_label=f"text:{txt}",
                        cosine_similarity=round(cosine_similarity(q_vec, enc.embedding), 6),
                        dot_product=round(dot_product(q_vec, enc.embedding), 6),
                        euclidean_distance=round(euclidean_distance(q_vec, enc.embedding), 6),
                    )
                )

        if target_media_ids:
            for mid in target_media_ids:
                m_res = self.encode_media_asset(mid, model_id=model.id, return_vector=True)
                assert m_res.vector is not None
                comparisons.append(
                    SimilarityPairResult(
                        target_label=f"media:{mid}",
                        cosine_similarity=round(cosine_similarity(q_vec, m_res.vector), 6),
                        dot_product=round(dot_product(q_vec, m_res.vector), 6),
                        euclidean_distance=round(euclidean_distance(q_vec, m_res.vector), 6),
                    )
                )

        return model, comparisons
