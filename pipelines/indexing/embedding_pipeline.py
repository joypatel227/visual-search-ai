"""Bounded batch embedding generation pipeline with resume and version isolation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaAsset, MLModel, ProcessingJob
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from ml.encoders.registry import EncoderRegistry

logger = logging.getLogger(__name__)


@dataclass
class BatchEmbeddingSummary:
    """Summary of a bounded batch embedding generation run."""

    job: ProcessingJob
    model: MLModel
    newly_generated: int = 0
    skipped_existing: int = 0
    failed_items: int = 0
    errors: list[str] = field(default_factory=list)


class BatchEmbeddingPipeline:
    """Generates and persists Float32 embeddings in bounded deterministic batches."""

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
        self.media_repo = MediaRepository(session)
        self.embedding_service = EmbeddingService(
            session, settings, storage_paths, encoder_registry
        )

    def run(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        limit: int | None = None,
        batch_size: int | None = None,
        regenerate: bool = False,
        model_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        device_preference: str | None = None,
        precision_preference: str | None = None,
    ) -> BatchEmbeddingSummary:
        """Process ready media assets deterministically without loading full datasets into RAM."""
        if dataset_id is not None and self.media_repo.get_dataset_by_id(dataset_id) is None:
            raise NotFoundError("Target dataset not found.")
        if limit is not None and limit <= 0:
            raise ValidationAppError("limit must be a positive integer.")

        effective_batch = batch_size or self.settings.inference_batch_size
        if effective_batch <= 0:
            raise ValidationAppError("batch_size must be a positive integer.")

        encoder, model = self.embedding_service.get_or_load_encoder(
            model_id=model_id,
            model_identifier=model_identifier,
            model_revision=model_revision,
            device_preference=device_preference,
            precision_preference=precision_preference,
        )
        device_info = encoder.get_device_info()
        active_device = str(device_info.get("selected_device", "cpu"))
        active_precision = str(device_info.get("selected_precision", "fp32"))

        job = self.media_repo.create_job("batch_embedding", total_items=0)
        self.session.commit()

        summary = BatchEmbeddingSummary(job=job, model=model)
        after_created_at: datetime | None = None
        after_id: str | None = None
        seen_count = 0

        while True:
            remaining = None if limit is None else max(0, limit - seen_count)
            if remaining == 0:
                break
            page_limit = effective_batch if remaining is None else min(effective_batch, remaining)

            batch_assets = self.embedding_service.repo.fetch_ready_media_batch(
                batch_size=page_limit,
                dataset_id=dataset_id,
                media_ids=media_ids,
                after_created_at=after_created_at,
                after_id=after_id,
            )
            if not batch_assets:
                break

            seen_count += len(batch_assets)
            after_created_at = batch_assets[-1].created_at
            after_id = batch_assets[-1].id
            job.total_items += len(batch_assets)

            to_encode: list[tuple[MediaAsset, Path]] = []
            for asset in batch_assets:
                existing = self.embedding_service.repo.get_embedding_by_asset_and_model(
                    asset.id, model.id
                )
                if (
                    existing is not None
                    and not regenerate
                    and self.embedding_service.is_embedding_valid(existing, asset, model)
                ):
                    job.processed_items += 1
                    job.skipped_items += 1
                    summary.skipped_existing += 1
                    continue

                try:
                    img_path = self.embedding_service.resolve_media_image_path(asset)
                    to_encode.append((asset, img_path))
                except Exception as exc:
                    job.processed_items += 1
                    job.failed_items += 1
                    summary.failed_items += 1
                    summary.errors.append(f"{asset.id}: {exc}")
                    self.embedding_service.record_embedding_failure(
                        asset=asset,
                        model=model,
                        error_message=str(exc),
                        inference_device=active_device,
                        inference_precision=active_precision,
                    )

            if to_encode:
                try:
                    encoded_batch = encoder.encode_images([path for _, path in to_encode])
                    for (asset, _), enc in zip(to_encode, encoded_batch, strict=True):
                        self.embedding_service.persist_encoded_vector(
                            asset=asset,
                            model=model,
                            vector=enc.embedding,
                            inference_device=enc.device,
                            inference_precision=enc.precision,
                        )
                        job.processed_items += 1
                        job.successful_items += 1
                        summary.newly_generated += 1
                except Exception as batch_exc:
                    logger.warning(
                        "Batch encoding encountered error (%s); falling back per item.",
                        batch_exc,
                    )
                    for asset, img_path in to_encode:
                        job.processed_items += 1
                        try:
                            enc = encoder.encode_image(img_path)
                            self.embedding_service.persist_encoded_vector(
                                asset=asset,
                                model=model,
                                vector=enc.embedding,
                                inference_device=enc.device,
                                inference_precision=enc.precision,
                            )
                            job.successful_items += 1
                            summary.newly_generated += 1
                        except Exception as item_exc:
                            job.failed_items += 1
                            summary.failed_items += 1
                            summary.errors.append(f"{asset.id}: {item_exc}")
                            self.embedding_service.record_embedding_failure(
                                asset=asset,
                                model=model,
                                error_message=str(item_exc),
                                inference_device=active_device,
                                inference_precision=active_precision,
                            )

            self.session.commit()

        job.completed_at = datetime.now(UTC)
        if summary.errors and summary.newly_generated == 0 and summary.skipped_existing == 0:
            job.status = "failed"
        elif summary.errors:
            job.status = "completed_with_errors"
        else:
            job.status = "completed"
        if summary.errors:
            job.error_summary = json.dumps(summary.errors[:50], ensure_ascii=False)

        self.session.commit()
        self.session.refresh(job)
        return summary
