"""Object detection orchestration, region persistence, and CLIP region embedding generation."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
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
    DetectionRun,
    DetectorModel,
    LexicalIndexState,
    MediaAsset,
    MediaRegion,
    MLModel,
    ProcessingJob,
    RegionEmbedding,
    VectorIndex,
    VectorIndexEntry,
)
from backend.app.modules.detection.repository import DetectionRepository
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from ml.detection.base import BoundingBox, DetectorModelInfo, ObjectDetector
from ml.detection.model_manager import (
    APPROVED_DETECTORS,
    inspect_local_detector_artifacts,
)
from ml.detection.regions import (
    compute_region_fingerprint,
    extract_region_from_image,
)
from ml.detection.registry import DetectorRegistry
from ml.embeddings.storage import load_embedding_npy, save_embedding_npy
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import decode_and_verify_image


def compute_detection_config_fingerprint(
    *,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
    min_region_width: int,
    min_region_height: int,
    min_region_area: int,
) -> str:
    """Stable hash of detection postprocessing thresholds preventing duplicate runs."""
    payload = {
        "confidence_threshold": round(float(confidence_threshold), 6),
        "iou_threshold": round(float(iou_threshold), 6),
        "max_detections": int(max_detections),
        "min_region_width": int(min_region_width),
        "min_region_height": int(min_region_height),
        "min_region_area": int(min_region_area),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass
class DetectMediaResult:
    """Outcome of running or reusing object detection on one MediaAsset."""

    run: DetectionRun
    detector_model: DetectorModel
    regions: list[MediaRegion]
    reused: bool
    duration_ms: float


@dataclass
class EncodeRegionResult:
    """Outcome of generating or reusing a Float32 CLIP embedding for one MediaRegion."""

    embedding: RegionEmbedding
    model: MLModel
    reused: bool
    inference_ms: float
    vector: np.ndarray | None = None


@dataclass
class BatchRegionEmbeddingSummary:
    """Outcome summary of bounded batch region embedding generation."""

    job: ProcessingJob
    model: MLModel
    newly_generated: int = 0
    skipped_existing: int = 0
    failed_items: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class BatchDetectionSummary:
    """Outcome summary of bounded dataset/media object detection."""

    job: ProcessingJob
    detector_model: DetectorModel
    newly_detected: int = 0
    reused_existing: int = 0
    failed_items: int = 0
    total_regions: int = 0
    errors: list[str] = field(default_factory=list)


class DetectionAndRegionService:
    """Coordinates offline object detection, canonical region creation, and region CLIP encoding."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        detector_registry: DetectorRegistry,
        encoder_registry: EncoderRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.detector_registry = detector_registry
        self.encoder_registry = encoder_registry
        self.repo = DetectionRepository(session)
        self.media_repo = MediaRepository(session)
        self.emb_service = EmbeddingService(session, settings, storage_paths, encoder_registry)

    # ------------------------------------------------------------------
    # Detector inspection & lazy resolution
    # ------------------------------------------------------------------
    def list_registered_and_approved_detectors(self) -> list[dict[str, Any]]:
        """List registered DB detectors plus configured approved local detectors."""
        db_rows = self.repo.list_detector_models()
        entries: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for row in db_rows:
            seen.add((row.model_identifier, row.model_revision))
            try:
                st = inspect_local_detector_artifacts(
                    self.storage_paths.models_dir,
                    row.model_identifier,
                    row.model_revision,
                    storage_root=self.storage_paths.storage_dir,
                    verify_provenance_checksum=False,
                )
                available = st.available
                artifact_bytes = st.artifact_bytes
                weight_format = st.weight_format
                requires_nms = st.requires_nms
                closed_vocab = st.closed_vocabulary
            except ValidationAppError:
                available = False
                artifact_bytes = 0
                weight_format = None
                requires_nms = False
                closed_vocab = True

            spec = APPROVED_DETECTORS.get(row.model_identifier)
            entries.append(
                {
                    "id": row.id,
                    "registered": True,
                    "provider": row.provider,
                    "model_identifier": row.model_identifier,
                    "model_revision": row.model_revision,
                    "architecture": row.architecture,
                    "num_classes": row.num_classes,
                    "relative_artifact_ref": row.model_artifact_reference,
                    "weights_sha256": row.weights_sha256,
                    "artifacts_available": available,
                    "weight_format": weight_format,
                    "artifact_bytes": artifact_bytes,
                    "preprocessing_fingerprint": row.preprocessing_fingerprint,
                    "requires_nms": requires_nms,
                    "closed_vocabulary": closed_vocab,
                    "license": row.license_name,
                    "limitations": spec.limitations if spec else None,
                    "created_at": row.created_at,
                }
            )

        default_key = (
            self.settings.default_detector_id,
            self.settings.default_detector_revision,
        )
        if default_key not in seen and default_key[0] in APPROVED_DETECTORS:
            spec = APPROVED_DETECTORS[default_key[0]]
            st = inspect_local_detector_artifacts(
                self.storage_paths.models_dir,
                default_key[0],
                default_key[1],
                storage_root=self.storage_paths.storage_dir,
                verify_provenance_checksum=False,
            )
            entries.append(
                {
                    "id": st.model_identifier,
                    "registered": False,
                    "provider": st.provider,
                    "model_identifier": st.model_identifier,
                    "model_revision": st.model_revision,
                    "architecture": st.architecture,
                    "num_classes": st.num_classes,
                    "relative_artifact_ref": st.relative_artifact_ref,
                    "weights_sha256": st.weights_sha256,
                    "artifacts_available": st.available,
                    "weight_format": st.weight_format,
                    "artifact_bytes": st.artifact_bytes,
                    "preprocessing_fingerprint": st.preprocessing_fingerprint,
                    "requires_nms": st.requires_nms,
                    "closed_vocabulary": st.closed_vocabulary,
                    "license": spec.license_name,
                    "limitations": spec.limitations,
                    "created_at": None,
                }
            )
        return entries

    def get_or_load_detector(
        self,
        *,
        detector_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        device_preference: str | None = None,
        precision_preference: str | None = None,
    ) -> tuple[ObjectDetector, DetectorModel]:
        """Resolve detector offline, register provenance row, and verify weights checksum."""
        target_id = model_identifier
        target_rev = model_revision
        if detector_id is not None:
            db_det = self.repo.get_detector_model_by_id(detector_id)
            if db_det is not None:
                target_id = db_det.model_identifier
                target_rev = db_det.model_revision
            elif detector_id in APPROVED_DETECTORS:
                target_id = detector_id
            else:
                raise NotFoundError("Target DetectorModel was not found.")

        detector = self.detector_registry.get_detector(
            model_identifier=target_id,
            model_revision=target_rev,
            device_preference=device_preference,
            precision_preference=precision_preference,
            load_immediately=True,
        )
        info: DetectorModelInfo = detector.get_model_info()
        row = self.repo.get_or_create_detector_model(info)
        self.session.commit()
        self.session.refresh(row)
        return detector, row

    # ------------------------------------------------------------------
    # Object Detection & Region Creation
    # ------------------------------------------------------------------
    def _resolve_ready_media_path(self, asset: MediaAsset) -> Path:
        return self.emb_service.resolve_media_image_path(asset)

    def detect_media_asset(
        self,
        media_id: str,
        *,
        detector_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
        force: bool = False,
        device_preference: str | None = None,
        precision_preference: str | None = None,
    ) -> DetectMediaResult:
        """Detect objects on a ready image asset, deduplicating identical runs safely."""
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")
        image_path = self._resolve_ready_media_path(asset)

        conf = (
            self.settings.detection_confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        iou = (
            self.settings.detection_iou_threshold if iou_threshold is None else float(iou_threshold)
        )
        max_det = (
            self.settings.max_detections_per_image
            if max_detections is None
            else int(max_detections)
        )
        if not (0.0 < conf < 1.0):
            raise ValidationAppError("confidence_threshold must be strictly within (0.0, 1.0).")
        if not (0.0 < iou <= 1.0):
            raise ValidationAppError("iou_threshold must be within (0.0, 1.0].")
        if max_det < 1 or max_det > 200:
            raise ValidationAppError("max_detections must be between 1 and 200.")

        detector, det_model = self.get_or_load_detector(
            detector_id=detector_id,
            model_identifier=model_identifier,
            model_revision=model_revision,
            device_preference=device_preference,
            precision_preference=precision_preference,
        )
        cfg_fp = compute_detection_config_fingerprint(
            confidence_threshold=conf,
            iou_threshold=iou,
            max_detections=max_det,
            min_region_width=self.settings.min_region_width,
            min_region_height=self.settings.min_region_height,
            min_region_area=self.settings.min_region_area,
        )

        if not force:
            existing_run = self.repo.get_ready_run_dedup(
                media_asset_id=asset.id,
                detector_model_id=det_model.id,
                source_media_checksum=asset.sha256_hash,
                detection_config_fingerprint=cfg_fp,
            )
            if existing_run is not None:
                regions = self.repo.list_regions_for_media(
                    asset.id,
                    detection_run_id=existing_run.id,
                )
                return DetectMediaResult(
                    run=existing_run,
                    detector_model=det_model,
                    regions=regions,
                    reused=True,
                    duration_ms=existing_run.duration_ms or 0.0,
                )

        run = DetectionRun(
            id=str(uuid.uuid4()),
            media_asset_id=asset.id,
            detector_model_id=det_model.id,
            source_media_checksum=asset.sha256_hash,
            detection_config_fingerprint=cfg_fp,
            confidence_threshold=conf,
            iou_threshold=iou,
            max_detections=max_det,
            processing_status="processing",
            detection_count=0,
        )
        self.session.add(run)
        self.session.flush()

        # If force=True and an older ready run matches this dedup key, retire it first
        if force:
            old_ready = self.repo.get_ready_run_dedup(
                media_asset_id=asset.id,
                detector_model_id=det_model.id,
                source_media_checksum=asset.sha256_hash,
                detection_config_fingerprint=cfg_fp,
            )
            if old_ready is not None and old_ready.id != run.id:
                affected_idx = list(
                    self.session.execute(
                        select(VectorIndexEntry.index_id)
                        .distinct()
                        .join(MediaRegion, MediaRegion.id == VectorIndexEntry.region_id)
                        .where(MediaRegion.detection_run_id == old_ready.id)
                    )
                    .scalars()
                    .all()
                )
                old_region_paths = list(
                    self.session.execute(
                        select(RegionEmbedding.relative_embedding_path)
                        .join(MediaRegion, MediaRegion.id == RegionEmbedding.region_id)
                        .where(MediaRegion.detection_run_id == old_ready.id)
                    )
                    .scalars()
                    .all()
                )
                self.session.delete(old_ready)
                self.session.flush()
                if affected_idx:
                    self.session.execute(
                        update(VectorIndex)
                        .where(VectorIndex.id.in_(affected_idx), VectorIndex.status == "ready")
                        .values(status="stale")
                    )
                for rel_reg in old_region_paths:
                    (self.storage_paths.storage_dir / rel_reg).unlink(missing_ok=True)

        try:
            det_out = detector.detect_image(
                image_path,
                confidence_threshold=conf,
                iou_threshold=iou,
                max_detections=max_det,
            )
            created_regions: list[MediaRegion] = []
            for item in det_out.detections:
                nx1, ny1, nx2, ny2 = item.bbox.as_normalized_xyxy()
                fp = compute_region_fingerprint(
                    media_sha256_hash=asset.sha256_hash,
                    region_type="detected",
                    class_id=item.class_id,
                    class_label=item.class_label,
                    bbox=item.bbox,
                )
                reg = MediaRegion(
                    id=str(uuid.uuid4()),
                    parent_media_asset_id=asset.id,
                    detection_run_id=run.id,
                    region_type="detected",
                    class_id=item.class_id,
                    class_label=item.class_label,
                    confidence=item.confidence,
                    x1=item.bbox.x1,
                    y1=item.bbox.y1,
                    x2=item.bbox.x2,
                    y2=item.bbox.y2,
                    normalized_x1=round(nx1, 6),
                    normalized_y1=round(ny1, 6),
                    normalized_x2=round(nx2, 6),
                    normalized_y2=round(ny2, 6),
                    area_pixels=round(item.bbox.area, 3),
                    source_width=item.bbox.image_width,
                    source_height=item.bbox.image_height,
                    region_fingerprint=fp,
                )
                self.session.add(reg)
                created_regions.append(reg)

            run.processing_status = "ready"
            run.detection_count = len(created_regions)
            run.duration_ms = det_out.inference_ms
            run.completed_at = datetime.now(UTC)
            if created_regions:
                lex_state = self.session.execute(
                    select(LexicalIndexState).where(LexicalIndexState.id == "default")
                ).scalar_one_or_none()
                if lex_state is not None and lex_state.status == "ready":
                    lex_state.status = "stale"
            self.session.commit()
            self.session.refresh(run)
            for reg in created_regions:
                self.session.refresh(reg)

            return DetectMediaResult(
                run=run,
                detector_model=det_model,
                regions=created_regions,
                reused=False,
                duration_ms=det_out.inference_ms,
            )
        except Exception as exc:
            self.session.rollback()
            fail_run = DetectionRun(
                id=run.id,
                media_asset_id=asset.id,
                detector_model_id=det_model.id,
                source_media_checksum=asset.sha256_hash,
                detection_config_fingerprint=cfg_fp,
                confidence_threshold=conf,
                iou_threshold=iou,
                max_detections=max_det,
                processing_status="failed",
                detection_count=0,
                error_message=str(exc)[:1000],
                completed_at=datetime.now(UTC),
            )
            self.session.add(fail_run)
            self.session.commit()
            if isinstance(exc, (ValidationAppError, NotFoundError)):
                raise
            raise ValidationAppError(f"Object detection failed: {exc}") from exc

    def detect_dataset_or_media(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        limit: int | None = None,
        detector_id: str | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
        force: bool = False,
    ) -> BatchDetectionSummary:
        """Run bounded object detection across selected media or dataset assets."""
        _detector, det_model = self.get_or_load_detector(detector_id=detector_id)
        job = self.media_repo.create_job("object_detection", total_items=0)
        self.session.commit()

        target_assets: list[MediaAsset] = []
        if media_ids is not None:
            for mid in media_ids[: (limit or len(media_ids))]:
                asset = self.media_repo.get_media_by_id(mid)
                if (
                    asset is not None
                    and asset.processing_status == "ready"
                    and asset.media_type == "image"
                ):
                    target_assets.append(asset)
        else:
            batch_rows, _total = self.media_repo.list_media(
                limit=limit or 1000,
                offset=0,
                media_type="image",
                processing_status="ready",
                dataset_id=dataset_id,
            )
            target_assets = batch_rows

        job.total_items = len(target_assets)
        summary = BatchDetectionSummary(job=job, detector_model=det_model)

        for asset in target_assets:
            job.processed_items += 1
            try:
                res = self.detect_media_asset(
                    asset.id,
                    detector_id=det_model.id,
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                    force=force,
                )
                summary.total_regions += len(res.regions)
                if res.reused:
                    summary.reused_existing += 1
                    job.skipped_items += 1
                else:
                    summary.newly_detected += 1
                    job.successful_items += 1
            except Exception as exc:
                summary.failed_items += 1
                job.failed_items += 1
                summary.errors.append(f"{asset.id}: {exc}")

        job.completed_at = datetime.now(UTC)
        job.status = "completed_with_errors" if summary.errors else "completed"
        if summary.errors:
            job.error_summary = json.dumps(summary.errors[:50], ensure_ascii=False)
        self.session.commit()
        self.session.refresh(job)
        return summary

    # ------------------------------------------------------------------
    # Region Inspection & CLIP Region Embeddings
    # ------------------------------------------------------------------
    def get_region(self, region_id: str) -> MediaRegion:
        region = self.repo.get_region_by_id(region_id)
        if region is None:
            raise NotFoundError("Media region not found.")
        return region

    def list_media_regions(
        self,
        media_id: str,
        *,
        class_label: str | None = None,
        min_confidence: float | None = None,
    ) -> list[MediaRegion]:
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")
        return self.repo.list_regions_for_media(
            media_id,
            class_label=class_label,
            min_confidence=min_confidence,
        )

    def _build_relative_region_embedding_path(
        self,
        model_id: str,
        region_id: str,
    ) -> tuple[Path, str]:
        target = ensure_within_directory(
            self.storage_paths.embeddings_dir / "regions" / model_id / f"{region_id}.npy",
            self.storage_paths.embeddings_dir,
        )
        rel = target.relative_to(self.storage_paths.storage_dir).as_posix()
        return target, rel

    def is_region_embedding_valid(
        self,
        reg_emb: RegionEmbedding,
        region: MediaRegion,
        asset: MediaAsset,
        model: MLModel,
    ) -> bool:
        """Verify stored region embedding matches parent content, model, and padding config."""
        if reg_emb.processing_status != "ready":
            return False
        if reg_emb.source_sha256_hash != asset.sha256_hash:
            return False
        if region.detection_run and region.detection_run.source_media_checksum != asset.sha256_hash:
            return False
        if reg_emb.preprocessing_fingerprint != model.preprocessing_fingerprint:
            return False
        if reg_emb.embedding_dimension != model.embedding_dimension:
            return False
        if abs(reg_emb.crop_padding_ratio - self.settings.region_context_padding_ratio) > 1e-6:
            return False
        abs_path = ensure_within_directory(
            self.storage_paths.storage_dir / reg_emb.relative_embedding_path,
            self.storage_paths.embeddings_dir,
        )
        return abs_path.is_file()

    def load_persisted_region_vector(self, reg_emb: RegionEmbedding) -> np.ndarray:
        abs_path = ensure_within_directory(
            self.storage_paths.storage_dir / reg_emb.relative_embedding_path,
            self.storage_paths.embeddings_dir,
        )
        return load_embedding_npy(
            abs_path,
            expected_dim=reg_emb.embedding_dimension,
            expected_checksum=reg_emb.embedding_checksum,
        )

    def _persist_region_vector(
        self,
        *,
        region: MediaRegion,
        asset: MediaAsset,
        model: MLModel,
        vector: np.ndarray,
        inference_device: str,
        inference_precision: str,
    ) -> RegionEmbedding:
        target_abs, rel_path = self._build_relative_region_embedding_path(model.id, region.id)
        existing = self.repo.get_region_embedding_by_region_and_model(region.id, model.id)

        if existing is None:
            record = RegionEmbedding(
                id=str(uuid.uuid4()),
                region_id=region.id,
                model_id=model.id,
                embedding_dimension=model.embedding_dimension,
                dtype="float32",
                normalized=True,
                relative_embedding_path=rel_path,
                source_sha256_hash=asset.sha256_hash,
                embedding_checksum="0" * 64,
                preprocessing_fingerprint=model.preprocessing_fingerprint,
                crop_padding_ratio=self.settings.region_context_padding_ratio,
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
            record.crop_padding_ratio = self.settings.region_context_padding_ratio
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
                    .where(VectorIndexEntry.region_embedding_id == record.id)
                )
                .scalars()
                .all()
            )
            if affected_indexes:
                self.session.execute(
                    update(VectorIndexEntry)
                    .where(VectorIndexEntry.region_embedding_id == record.id)
                    .values(sync_state="stale")
                )
                self.session.execute(
                    update(VectorIndex)
                    .where(VectorIndex.id.in_(affected_indexes), VectorIndex.status == "ready")
                    .values(status="stale")
                )
            self.session.commit()
            self.session.refresh(record)
            return record
        except Exception as exc:
            self.session.rollback()
            if wrote_file and target_abs.exists():
                target_abs.unlink(missing_ok=True)
            raise ValidationAppError("Failed to persist generated region embedding.") from exc

    def encode_region(
        self,
        region_id: str,
        *,
        model_id: str | None = None,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        force: bool = False,
        device_preference: str | None = None,
        precision_preference: str | None = None,
        return_vector: bool = False,
    ) -> EncodeRegionResult:
        """Crop a region from its EXIF-oriented parent image and generate a CLIP embedding."""
        region = self.get_region(region_id)
        asset = region.parent_media_asset
        image_path = self._resolve_ready_media_path(asset)

        encoder, model = self.emb_service.get_or_load_encoder(
            model_id=model_id,
            model_identifier=model_identifier,
            model_revision=model_revision,
            device_preference=device_preference,
            precision_preference=precision_preference,
        )

        if not force:
            existing = self.repo.get_region_embedding_by_region_and_model(region.id, model.id)
            if existing is not None and self.is_region_embedding_valid(
                existing, region, asset, model
            ):
                vec = self.load_persisted_region_vector(existing) if return_vector else None
                return EncodeRegionResult(
                    embedding=existing,
                    model=model,
                    reused=True,
                    inference_ms=0.0,
                    vector=vec,
                )

        decoded, _meta = decode_and_verify_image(
            image_path,
            max_pixels=self.settings.max_image_pixels,
            max_dimension=self.settings.max_image_dimension,
            apply_exif_transpose=True,
        )
        try:
            bbox = BoundingBox(
                x1=region.x1,
                y1=region.y1,
                x2=region.x2,
                y2=region.y2,
                image_width=region.source_width,
                image_height=region.source_height,
            )
            extracted = extract_region_from_image(
                decoded,
                bbox,
                media_sha256_hash=asset.sha256_hash,
                region_type=region.region_type,
                class_id=region.class_id,
                class_label=region.class_label,
                padding_ratio=self.settings.region_context_padding_ratio,
                min_width=self.settings.min_region_width,
                min_height=self.settings.min_region_height,
                rgba_background=self.settings.rgba_background_color,
            )
            try:
                encoded = encoder.encode_images([extracted.image])[0]
            finally:
                extracted.image.close()
        finally:
            decoded.close()

        record = self._persist_region_vector(
            region=region,
            asset=asset,
            model=model,
            vector=encoded.embedding,
            inference_device=encoded.device,
            inference_precision=encoded.precision,
        )
        return EncodeRegionResult(
            embedding=record,
            model=model,
            reused=False,
            inference_ms=encoded.inference_ms,
            vector=encoded.embedding if return_vector else None,
        )

    def encode_regions_batch(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        region_ids: list[str] | None = None,
        limit: int | None = None,
        batch_size: int | None = None,
        regenerate: bool = False,
        model_id: str | None = None,
    ) -> BatchRegionEmbeddingSummary:
        """Encode detected regions in bounded batches while grouping crops by parent image."""
        encoder, model = self.emb_service.get_or_load_encoder(model_id=model_id)
        job = self.media_repo.create_job("region_embedding_generation", total_items=0)
        self.session.commit()

        if region_ids is not None:
            regions = [
                r for rid in region_ids if (r := self.repo.get_region_by_id(rid)) is not None
            ]
        else:
            regions = self.repo.list_regions_for_scope(
                dataset_id=dataset_id,
                media_ids=media_ids,
                limit=limit or 2000,
            )

        if limit is not None:
            regions = regions[:limit]

        job.total_items = len(regions)
        summary = BatchRegionEmbeddingSummary(job=job, model=model)
        eff_batch = max(1, min(batch_size or self.settings.inference_batch_size, 32))

        pending: list[tuple[MediaRegion, MediaAsset]] = []
        for reg in regions:
            asset = reg.parent_media_asset
            if not regenerate:
                existing = self.repo.get_region_embedding_by_region_and_model(reg.id, model.id)
                if existing is not None and self.is_region_embedding_valid(
                    existing, reg, asset, model
                ):
                    job.processed_items += 1
                    job.skipped_items += 1
                    summary.skipped_existing += 1
                    continue
            pending.append((reg, asset))

        # Encode in bounded chunks; group decoded parent images per chunk to minimize disk reads
        for start in range(0, len(pending), eff_batch):
            chunk = pending[start : start + eff_batch]
            decoded_cache: dict[str, Any] = {}
            crop_pairs: list[tuple[MediaRegion, MediaAsset, Any]] = []
            try:
                for reg, asset in chunk:
                    try:
                        if asset.id not in decoded_cache:
                            img_path = self._resolve_ready_media_path(asset)
                            dec, _m = decode_and_verify_image(
                                img_path,
                                max_pixels=self.settings.max_image_pixels,
                                max_dimension=self.settings.max_image_dimension,
                                apply_exif_transpose=True,
                            )
                            decoded_cache[asset.id] = dec
                        bbox = BoundingBox(
                            x1=reg.x1,
                            y1=reg.y1,
                            x2=reg.x2,
                            y2=reg.y2,
                            image_width=reg.source_width,
                            image_height=reg.source_height,
                        )
                        extracted = extract_region_from_image(
                            decoded_cache[asset.id],
                            bbox,
                            media_sha256_hash=asset.sha256_hash,
                            region_type=reg.region_type,
                            class_id=reg.class_id,
                            class_label=reg.class_label,
                            padding_ratio=self.settings.region_context_padding_ratio,
                            min_width=self.settings.min_region_width,
                            min_height=self.settings.min_region_height,
                            rgba_background=self.settings.rgba_background_color,
                        )
                        crop_pairs.append((reg, asset, extracted.image))
                    except Exception as exc:
                        job.processed_items += 1
                        job.failed_items += 1
                        summary.failed_items += 1
                        summary.errors.append(f"{reg.id}: {exc}")

                if crop_pairs:
                    encoded_list = encoder.encode_images([item[2] for item in crop_pairs])
                    for (reg, asset, _img), enc_res in zip(crop_pairs, encoded_list, strict=True):
                        job.processed_items += 1
                        try:
                            self._persist_region_vector(
                                region=reg,
                                asset=asset,
                                model=model,
                                vector=enc_res.embedding,
                                inference_device=enc_res.device,
                                inference_precision=enc_res.precision,
                            )
                            job.successful_items += 1
                            summary.newly_generated += 1
                        except Exception as exc:
                            job.failed_items += 1
                            summary.failed_items += 1
                            summary.errors.append(f"{reg.id}: {exc}")
            finally:
                for _r, _a, crop_img in crop_pairs:
                    crop_img.close()
                for dec_img in decoded_cache.values():
                    dec_img.close()

        job.completed_at = datetime.now(UTC)
        job.status = "completed_with_errors" if summary.errors else "completed"
        if summary.errors:
            job.error_summary = json.dumps(summary.errors[:50], ensure_ascii=False)
        self.session.commit()
        self.session.refresh(job)
        return summary
