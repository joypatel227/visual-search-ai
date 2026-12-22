"""SQLAlchemy repository for registered ML models and persisted media embeddings."""

from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import and_, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import DatasetAsset, MediaAsset, MediaEmbedding, MLModel
from ml.encoders.base import EncoderModelInfo


class EmbeddingRepository:
    """Database access layer for MLModel and MediaEmbedding records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # MLModel operations
    # ------------------------------------------------------------------
    def get_model_by_id(self, model_id: str) -> MLModel | None:
        return self.session.execute(
            select(MLModel).where(MLModel.id == model_id)
        ).scalar_one_or_none()

    def get_model_by_identity(
        self,
        *,
        provider: str,
        model_identifier: str,
        model_revision: str,
        preprocessing_fingerprint: str,
        tokenizer_fingerprint: str,
    ) -> MLModel | None:
        stmt = select(MLModel).where(
            MLModel.provider == provider,
            MLModel.model_identifier == model_identifier,
            MLModel.model_revision == model_revision,
            MLModel.preprocessing_fingerprint == preprocessing_fingerprint,
            MLModel.tokenizer_fingerprint == tokenizer_fingerprint,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_models(self) -> list[MLModel]:
        stmt = select(MLModel).order_by(MLModel.created_at.desc(), MLModel.model_identifier.asc())
        return list(self.session.execute(stmt).scalars().all())

    def get_or_create_model(self, info: EncoderModelInfo) -> MLModel:
        existing = self.get_model_by_identity(
            provider=info.provider,
            model_identifier=info.model_identifier,
            model_revision=info.model_revision,
            preprocessing_fingerprint=info.preprocessing_fingerprint,
            tokenizer_fingerprint=info.tokenizer_fingerprint,
        )
        if existing is not None:
            return existing

        model_row = MLModel(
            provider=info.provider,
            model_identifier=info.model_identifier,
            model_revision=info.model_revision,
            architecture=info.architecture,
            embedding_dimension=info.embedding_dimension,
            model_artifact_reference=info.relative_artifact_ref,
            model_configuration=json.dumps(info.model_configuration, sort_keys=True),
            preprocessing_fingerprint=info.preprocessing_fingerprint,
            tokenizer_fingerprint=info.tokenizer_fingerprint,
        )
        try:
            with self.session.begin_nested():
                self.session.add(model_row)
                self.session.flush()
            return model_row
        except IntegrityError:
            winner = self.get_model_by_identity(
                provider=info.provider,
                model_identifier=info.model_identifier,
                model_revision=info.model_revision,
                preprocessing_fingerprint=info.preprocessing_fingerprint,
                tokenizer_fingerprint=info.tokenizer_fingerprint,
            )
            if winner is None:
                raise
            return winner

    # ------------------------------------------------------------------
    # MediaEmbedding operations
    # ------------------------------------------------------------------
    def get_embedding_by_asset_and_model(
        self,
        media_asset_id: str,
        model_id: str,
    ) -> MediaEmbedding | None:
        stmt = (
            select(MediaEmbedding)
            .options(selectinload(MediaEmbedding.model))
            .where(
                MediaEmbedding.media_asset_id == media_asset_id,
                MediaEmbedding.model_id == model_id,
            )
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_embeddings_for_media(self, media_asset_id: str) -> list[MediaEmbedding]:
        stmt = (
            select(MediaEmbedding)
            .options(selectinload(MediaEmbedding.model))
            .where(MediaEmbedding.media_asset_id == media_asset_id)
            .order_by(MediaEmbedding.created_at.desc())
        )
        return list(self.session.execute(stmt).scalars().all())

    def list_embeddings_for_model(
        self,
        *,
        model_id: str | None = None,
        limit: int = 1000,
    ) -> list[MediaEmbedding]:
        stmt = (
            select(MediaEmbedding)
            .options(
                selectinload(MediaEmbedding.model),
                selectinload(MediaEmbedding.media_asset),
            )
            .order_by(MediaEmbedding.created_at.asc(), MediaEmbedding.id.asc())
            .limit(limit)
        )
        if model_id is not None:
            stmt = stmt.where(MediaEmbedding.model_id == model_id)
        return list(self.session.execute(stmt).scalars().all())

    def fetch_ready_media_batch(
        self,
        *,
        batch_size: int,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        after_created_at: datetime | None = None,
        after_id: str | None = None,
    ) -> list[MediaAsset]:
        """Fetch ready image assets deterministically in bounded keyset pages."""
        stmt = select(MediaAsset).where(
            MediaAsset.media_type == "image",
            MediaAsset.processing_status == "ready",
        )
        if dataset_id is not None:
            stmt = stmt.where(
                MediaAsset.id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        if media_ids is not None:
            stmt = stmt.where(MediaAsset.id.in_(media_ids))

        if after_created_at is not None and after_id is not None:
            stmt = stmt.where(
                or_(
                    MediaAsset.created_at > after_created_at,
                    and_(
                        MediaAsset.created_at == after_created_at,
                        MediaAsset.id > after_id,
                    ),
                )
            )

        stmt = stmt.order_by(MediaAsset.created_at.asc(), MediaAsset.id.asc()).limit(batch_size)
        return list(self.session.execute(stmt).scalars().all())
