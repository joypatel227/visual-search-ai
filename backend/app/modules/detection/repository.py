"""SQLAlchemy repository for detectors, detection runs, media regions, and region embeddings."""

from __future__ import annotations

import json

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    DatasetAsset,
    DetectionRun,
    DetectorModel,
    MediaAsset,
    MediaRegion,
    RegionEmbedding,
)
from ml.detection.base import DetectorModelInfo


class DetectionRepository:
    """Database access layer for detector metadata, runs, regions, and region embeddings."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # DetectorModel operations
    # ------------------------------------------------------------------
    def get_detector_model_by_id(self, detector_model_id: str) -> DetectorModel | None:
        return self.session.execute(
            select(DetectorModel).where(DetectorModel.id == detector_model_id)
        ).scalar_one_or_none()

    def get_detector_model_by_identity(
        self,
        *,
        provider: str,
        model_identifier: str,
        model_revision: str,
        preprocessing_fingerprint: str,
        weights_sha256: str,
    ) -> DetectorModel | None:
        stmt = select(DetectorModel).where(
            DetectorModel.provider == provider,
            DetectorModel.model_identifier == model_identifier,
            DetectorModel.model_revision == model_revision,
            DetectorModel.preprocessing_fingerprint == preprocessing_fingerprint,
            DetectorModel.weights_sha256 == weights_sha256,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_detector_models(self) -> list[DetectorModel]:
        stmt = select(DetectorModel).order_by(
            DetectorModel.created_at.desc(),
            DetectorModel.model_identifier.asc(),
        )
        return list(self.session.execute(stmt).scalars().all())

    def get_or_create_detector_model(self, info: DetectorModelInfo) -> DetectorModel:
        existing = self.get_detector_model_by_identity(
            provider=info.provider,
            model_identifier=info.model_identifier,
            model_revision=info.model_revision,
            preprocessing_fingerprint=info.preprocessing_fingerprint,
            weights_sha256=info.weights_sha256,
        )
        if existing is not None:
            return existing

        row = DetectorModel(
            provider=info.provider,
            model_identifier=info.model_identifier,
            model_revision=info.model_revision,
            architecture=info.architecture,
            num_classes=info.num_classes,
            model_artifact_reference=info.relative_artifact_ref,
            weights_sha256=info.weights_sha256,
            model_configuration=json.dumps(info.model_configuration, sort_keys=True),
            preprocessing_fingerprint=info.preprocessing_fingerprint,
            license_name=info.license_name,
        )
        try:
            with self.session.begin_nested():
                self.session.add(row)
                self.session.flush()
            return row
        except IntegrityError:
            winner = self.get_detector_model_by_identity(
                provider=info.provider,
                model_identifier=info.model_identifier,
                model_revision=info.model_revision,
                preprocessing_fingerprint=info.preprocessing_fingerprint,
                weights_sha256=info.weights_sha256,
            )
            if winner is None:
                raise
            return winner

    # ------------------------------------------------------------------
    # DetectionRun & MediaRegion operations
    # ------------------------------------------------------------------
    def get_detection_run_by_id(self, run_id: str) -> DetectionRun | None:
        stmt = (
            select(DetectionRun)
            .options(selectinload(DetectionRun.detector_model), selectinload(DetectionRun.regions))
            .where(DetectionRun.id == run_id)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_ready_run_dedup(
        self,
        *,
        media_asset_id: str,
        detector_model_id: str,
        source_media_checksum: str,
        detection_config_fingerprint: str,
    ) -> DetectionRun | None:
        stmt = (
            select(DetectionRun)
            .options(selectinload(DetectionRun.detector_model), selectinload(DetectionRun.regions))
            .where(
                DetectionRun.media_asset_id == media_asset_id,
                DetectionRun.detector_model_id == detector_model_id,
                DetectionRun.source_media_checksum == source_media_checksum,
                DetectionRun.detection_config_fingerprint == detection_config_fingerprint,
                DetectionRun.processing_status == "ready",
            )
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_region_by_id(self, region_id: str) -> MediaRegion | None:
        stmt = (
            select(MediaRegion)
            .options(
                selectinload(MediaRegion.parent_media_asset),
                selectinload(MediaRegion.detection_run).selectinload(DetectionRun.detector_model),
                selectinload(MediaRegion.embeddings).selectinload(RegionEmbedding.model),
            )
            .where(MediaRegion.id == region_id)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_regions_for_media(
        self,
        media_asset_id: str,
        *,
        class_label: str | None = None,
        min_confidence: float | None = None,
        detection_run_id: str | None = None,
    ) -> list[MediaRegion]:
        stmt = (
            select(MediaRegion)
            .options(selectinload(MediaRegion.embeddings))
            .where(MediaRegion.parent_media_asset_id == media_asset_id)
            .order_by(
                MediaRegion.confidence.desc().nullslast(),
                MediaRegion.area_pixels.desc(),
                MediaRegion.id.asc(),
            )
        )
        if class_label is not None:
            stmt = stmt.where(MediaRegion.class_label == class_label.strip().lower())
        if min_confidence is not None:
            stmt = stmt.where(MediaRegion.confidence >= min_confidence)
        if detection_run_id is not None:
            stmt = stmt.where(MediaRegion.detection_run_id == detection_run_id)
        return list(self.session.execute(stmt).scalars().all())

    def list_regions_for_scope(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        limit: int = 1000,
    ) -> list[MediaRegion]:
        stmt = (
            select(MediaRegion)
            .join(MediaAsset, MediaAsset.id == MediaRegion.parent_media_asset_id)
            .options(
                selectinload(MediaRegion.parent_media_asset),
                selectinload(MediaRegion.embeddings),
            )
            .where(MediaAsset.processing_status == "ready")
            .order_by(MediaRegion.created_at.asc(), MediaRegion.id.asc())
            .limit(limit)
        )
        if media_ids is not None:
            if not media_ids:
                return []
            stmt = stmt.where(MediaRegion.parent_media_asset_id.in_(media_ids))
        elif dataset_id is not None:
            stmt = stmt.where(
                MediaRegion.parent_media_asset_id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        return list(self.session.execute(stmt).scalars().all())

    # ------------------------------------------------------------------
    # RegionEmbedding operations
    # ------------------------------------------------------------------
    def get_region_embedding_by_region_and_model(
        self,
        region_id: str,
        model_id: str,
    ) -> RegionEmbedding | None:
        stmt = (
            select(RegionEmbedding)
            .options(selectinload(RegionEmbedding.model))
            .where(
                RegionEmbedding.region_id == region_id,
                RegionEmbedding.model_id == model_id,
            )
        )
        return self.session.execute(stmt).scalar_one_or_none()
