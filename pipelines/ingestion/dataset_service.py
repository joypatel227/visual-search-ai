"""Shared dataset registration, folder/manifest ingestion, and integrity verification."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ConflictError, NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths, ensure_within_directory
from backend.app.database.models import (
    Dataset,
    DatasetAsset,
    MediaAsset,
    ProcessingJob,
    VectorIndex,
)
from backend.app.modules.media.hashing import compute_sha256_file
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.service import MediaService
from backend.app.modules.media.validation import ALLOWED_EXTENSION_TO_FORMAT
from ml.preprocessing.image import ImageProcessingError, decode_and_verify_image
from pipelines.ingestion.manifests import iter_manifest_samples

logger = logging.getLogger(__name__)


@dataclass
class IngestionSummary:
    """Execution outcome for folder or caption manifest dataset ingestion."""

    job: ProcessingJob
    dataset: Dataset
    new_assets_created: int = 0
    duplicate_assets_reused: int = 0
    memberships_created: int = 0
    captions_added: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class IntegrityCheckSummary:
    """Outcome of verifying stored media files against database hashes and decoding."""

    job: ProcessingJob
    verified_ok: int = 0
    failed_assets: list[dict[str, str]] = field(default_factory=list)


class DatasetIngestionService:
    """Reusable dataset ingestion, statistics, and integrity verification service."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.repo = MediaRepository(session)
        self.media_service = MediaService(session, settings, storage_paths)

    def create_dataset(
        self,
        *,
        name: str,
        description: str = "",
        source: str = "local",
        source_version: str | None = None,
        license_information: str | None = None,
        dataset_type: str = "custom",
    ) -> Dataset:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValidationAppError("Dataset name must not be empty.")
        if self.repo.get_dataset_by_name(cleaned_name) is not None:
            raise ConflictError(
                f"Dataset '{cleaned_name}' already exists.",
                error_code="duplicate_dataset",
            )
        dataset = Dataset(
            name=cleaned_name,
            description=description.strip(),
            source=source.strip() or "local",
            source_version=source_version.strip() if source_version else None,
            license_information=license_information.strip() if license_information else None,
            dataset_type=dataset_type,
        )
        self.repo.create_dataset(dataset)
        self.session.commit()
        self.session.refresh(dataset)
        return dataset

    def get_or_create_dataset(
        self,
        *,
        name: str,
        description: str = "",
        source: str = "local",
        source_version: str | None = None,
        license_information: str | None = None,
        dataset_type: str = "custom",
    ) -> Dataset:
        existing = self.repo.get_dataset_by_name(name.strip())
        if existing is not None:
            return existing
        return self.create_dataset(
            name=name,
            description=description,
            source=source,
            source_version=source_version,
            license_information=license_information,
            dataset_type=dataset_type,
        )

    def get_dataset(self, dataset_id: str) -> Dataset:
        dataset = self.repo.get_dataset_by_id(dataset_id)
        if dataset is None:
            raise NotFoundError("Dataset not found.")
        return dataset

    def update_dataset(
        self,
        dataset_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        source: str | None = None,
        source_version: str | None = None,
        license_information: str | None = None,
        dataset_type: str | None = None,
    ) -> Dataset:
        dataset = self.get_dataset(dataset_id)
        if name is not None:
            cleaned = name.strip()
            if not cleaned:
                raise ValidationAppError("Dataset name must not be empty.")
            existing = self.repo.get_dataset_by_name(cleaned)
            if existing is not None and existing.id != dataset.id:
                raise ConflictError(
                    f"Dataset '{cleaned}' already exists.",
                    error_code="duplicate_dataset",
                )
            dataset.name = cleaned
        if description is not None:
            dataset.description = description.strip()
        if source is not None:
            dataset.source = source.strip() or "local"
        if source_version is not None:
            dataset.source_version = source_version.strip() or None
        if license_information is not None:
            dataset.license_information = license_information.strip() or None
        if dataset_type is not None:
            dataset.dataset_type = dataset_type
        self.session.commit()
        self.session.refresh(dataset)
        return dataset

    def delete_dataset(self, dataset_id: str) -> tuple[int, int]:
        """Delete dataset & memberships/scoped indexes while preserving shared MediaAsset files."""
        dataset = self.get_dataset(dataset_id)
        memberships = list(
            self.session.execute(select(DatasetAsset).where(DatasetAsset.dataset_id == dataset.id))
            .scalars()
            .all()
        )
        preserved_ids = {m.media_asset_id for m in memberships}
        detached_count = len(memberships)

        # Clean dataset-scoped VectorIndex records cleanly without removing shared media assets
        scoped_indexes = list(
            self.session.execute(select(VectorIndex).where(VectorIndex.dataset_id == dataset.id))
            .scalars()
            .all()
        )
        for idx_row in scoped_indexes:
            self.session.delete(idx_row)

        self.session.delete(dataset)
        self.media_service._mark_lexical_stale_if_built()
        self.session.commit()
        return detached_count, len(preserved_ids)

    def attach_media(
        self,
        dataset_id: str,
        media_id: str,
        *,
        split: str = "unspecified",
        external_sample_id: str | None = None,
        caption: str | None = None,
        language: str = "en",
    ) -> tuple[bool, int]:
        self.get_dataset(dataset_id)
        asset = self.repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")
        cap_arg = [(caption, language, "manual")] if (caption and caption.strip()) else None
        created, caps = self.media_service._attach_dataset_and_captions(
            asset_id=asset.id,
            dataset_id=dataset_id,
            split=split,
            external_sample_id=external_sample_id,
            captions=cap_arg,
        )
        if created or caps > 0:
            self.media_service._mark_lexical_stale_if_built()
        self.session.commit()
        return created, caps

    def detach_media(self, dataset_id: str, media_id: str) -> int:
        self.get_dataset(dataset_id)
        rows = list(
            self.session.execute(
                select(DatasetAsset).where(
                    DatasetAsset.dataset_id == dataset_id,
                    DatasetAsset.media_asset_id == media_id,
                )
            )
            .scalars()
            .all()
        )
        if not rows:
            raise NotFoundError("Media asset is not a member of the target dataset.")
        for row in rows:
            self.session.delete(row)
        self.media_service._mark_lexical_stale_if_built()
        self.session.commit()
        return len(rows)

    @staticmethod
    def _discover_folder_files(
        folder_path: Path,
        *,
        recursive: bool,
        max_samples: int | None,
    ) -> list[Path]:
        iterator = folder_path.rglob("*") if recursive else folder_path.iterdir()
        discovered: list[Path] = []
        for candidate in sorted(iterator, key=lambda p: p.as_posix().lower()):
            if not candidate.is_file():
                continue
            if candidate.name.startswith("."):
                continue
            if candidate.suffix.lower() not in ALLOWED_EXTENSION_TO_FORMAT:
                continue
            discovered.append(candidate)
            if max_samples is not None and len(discovered) >= max_samples:
                break
        return discovered

    @staticmethod
    def _finalize_job(
        job: ProcessingJob,
        *,
        errors: list[str],
    ) -> None:
        job.completed_at = datetime.now(UTC)
        if errors and job.successful_items == 0 and job.skipped_items == 0:
            job.status = "failed"
        elif errors:
            job.status = "completed_with_errors"
        else:
            job.status = "completed"
        if errors:
            job.error_summary = json.dumps(errors[:50], ensure_ascii=False)

    def ingest_local_folder(
        self,
        *,
        dataset_id: str,
        folder_path: Path,
        split: str = "unspecified",
        max_samples: int | None = None,
        recursive: bool = True,
        authorized_root: Path | None = None,
    ) -> IngestionSummary:
        """Ingest supported images from a local directory in bounded per-file iterations."""
        dataset = self.get_dataset(dataset_id)
        resolved_folder = folder_path.resolve()
        if authorized_root is not None:
            ensure_within_directory(resolved_folder, authorized_root.resolve())
        if not resolved_folder.is_dir():
            raise ValidationAppError("Target dataset folder does not exist.")
        if max_samples is not None and max_samples <= 0:
            raise ValidationAppError("max_samples must be a positive integer.")

        files = self._discover_folder_files(
            resolved_folder,
            recursive=recursive,
            max_samples=max_samples,
        )
        job = self.repo.create_job("folder_ingestion", total_items=len(files))
        self.session.commit()

        summary = IngestionSummary(job=job, dataset=dataset)
        for file_path in files:
            rel_ref = file_path.relative_to(resolved_folder).as_posix()
            job.processed_items += 1
            try:
                result = self.media_service.ingest_local_file(
                    file_path,
                    source_type="local_folder",
                    source_reference=rel_ref,
                    dataset_id=dataset.id,
                    split=split,
                )
                if result.is_duplicate:
                    summary.duplicate_assets_reused += 1
                else:
                    summary.new_assets_created += 1

                if result.membership_created:
                    summary.memberships_created += 1
                    job.successful_items += 1
                elif result.is_duplicate:
                    job.skipped_items += 1
                else:
                    job.successful_items += 1
            except Exception as exc:
                self.session.rollback()
                job.failed_items += 1
                safe_msg = f"{file_path.name}: {exc}"
                summary.errors.append(safe_msg)
                logger.warning("Folder ingestion skipped %s: %s", file_path.name, exc)

        self._finalize_job(job, errors=summary.errors)
        self.session.commit()
        self.session.refresh(job)
        return summary

    def ingest_caption_manifest(
        self,
        *,
        dataset_id: str,
        manifest_path: Path,
        max_samples: int | None = None,
        authorized_root: Path | None = None,
    ) -> IngestionSummary:
        """Ingest images, splits, and captions from a validated JSON/JSONL manifest."""
        dataset = self.get_dataset(dataset_id)
        resolved_manifest = manifest_path.resolve()
        manifest_root = (authorized_root or resolved_manifest.parent).resolve()
        ensure_within_directory(resolved_manifest, manifest_root)

        if max_samples is not None and max_samples <= 0:
            raise ValidationAppError("max_samples must be a positive integer.")

        job = self.repo.create_job("manifest_ingestion", total_items=0)
        self.session.commit()

        summary = IngestionSummary(job=job, dataset=dataset)
        count = 0
        for index, sample, resolved_image, parse_error in iter_manifest_samples(
            resolved_manifest,
            authorized_root=manifest_root,
        ):
            if max_samples is not None and count >= max_samples:
                break
            count += 1
            job.total_items += 1
            job.processed_items += 1

            if parse_error is not None or sample is None or resolved_image is None:
                job.failed_items += 1
                summary.errors.append(parse_error or f"Manifest entry {index}: invalid sample.")
                continue

            try:
                captions_payload = [(c.text, c.language, c.source) for c in sample.captions]
                rel_ref = resolved_image.relative_to(manifest_root).as_posix()
                result = self.media_service.ingest_local_file(
                    resolved_image,
                    source_type="caption_manifest",
                    source_reference=rel_ref,
                    dataset_id=dataset.id,
                    split=sample.split,
                    external_sample_id=sample.external_sample_id,
                    captions=captions_payload,
                )
                if result.is_duplicate:
                    summary.duplicate_assets_reused += 1
                else:
                    summary.new_assets_created += 1

                if result.membership_created:
                    summary.memberships_created += 1
                    job.successful_items += 1
                elif result.captions_added > 0:
                    job.successful_items += 1
                else:
                    job.skipped_items += 1

                summary.captions_added += result.captions_added
            except Exception as exc:
                self.session.rollback()
                job.failed_items += 1
                summary.errors.append(f"Manifest entry {index} ({sample.image_path}): {exc}")

        self._finalize_job(job, errors=summary.errors)
        self.session.commit()
        self.session.refresh(job)
        return summary

    def verify_media_integrity(
        self,
        *,
        dataset_id: str | None = None,
        limit: int | None = None,
    ) -> IntegrityCheckSummary:
        """Verify stored media files exist, match SHA-256 hashes, and decode cleanly."""
        if dataset_id is not None:
            self.get_dataset(dataset_id)

        assets, _ = self.repo.list_media(
            limit=limit or 10_000,
            offset=0,
            dataset_id=dataset_id,
        )
        job = self.repo.create_job("integrity_verification", total_items=len(assets))
        self.session.commit()

        summary = IntegrityCheckSummary(job=job)
        for asset in assets:
            job.processed_items += 1
            try:
                content_path = self.media_service.storage.resolve_stored_file(
                    asset.relative_storage_path,
                    expected_root=self.storage_paths.images_dir,
                )
                if not content_path.is_file():
                    raise ValidationAppError("Original stored image file missing.")
                if content_path.stat().st_size != asset.file_size_bytes:
                    raise ValidationAppError("Stored file size mismatch.")

                actual_hash = compute_sha256_file(
                    content_path,
                    chunk_size=self.settings.upload_stream_chunk_bytes,
                )
                if actual_hash != asset.sha256_hash:
                    raise ValidationAppError("SHA-256 integrity mismatch.")

                decoded, _ = decode_and_verify_image(
                    content_path,
                    max_pixels=self.settings.max_image_pixels,
                    max_dimension=self.settings.max_image_dimension,
                    apply_exif_transpose=True,
                )
                decoded.close()

                if asset.thumbnail_path:
                    thumb_path = self.media_service.storage.resolve_stored_file(
                        asset.thumbnail_path,
                        expected_root=self.storage_paths.thumbnails_dir,
                    )
                    if not thumb_path.is_file():
                        raise ValidationAppError("Generated thumbnail file missing.")

                job.successful_items += 1
                summary.verified_ok += 1
            except (ValidationAppError, ImageProcessingError, OSError) as exc:
                job.failed_items += 1
                summary.failed_assets.append(
                    {
                        "media_id": asset.id,
                        "stored_filename": asset.stored_filename,
                        "error": str(exc),
                    }
                )

        errors = [f"{item['media_id']}: {item['error']}" for item in summary.failed_assets]
        self._finalize_job(job, errors=errors)
        self.session.commit()
        self.session.refresh(job)
        return summary

    def get_failed_records(
        self,
        *,
        job_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, object]:
        """Return failed media assets and recent failed/partial ingestion jobs."""
        failed_media = list(
            self.session.execute(
                select(MediaAsset)
                .where(MediaAsset.processing_status == "failed")
                .order_by(MediaAsset.updated_at.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        if job_id is not None:
            job = self.repo.get_job_by_id(job_id)
            if job is None:
                raise NotFoundError("Processing job not found.")
            jobs = [job]
        else:
            jobs = [
                j
                for j in self.repo.list_jobs(limit=limit)
                if j.failed_items > 0 or j.status in {"failed", "completed_with_errors"}
            ]

        return {
            "failed_media_assets": [
                {
                    "id": item.id,
                    "original_filename": item.original_filename,
                    "processing_error": item.processing_error,
                    "updated_at": item.updated_at.isoformat(),
                }
                for item in failed_media
            ],
            "jobs_with_errors": [
                {
                    "id": j.id,
                    "job_type": j.job_type,
                    "status": j.status,
                    "failed_items": j.failed_items,
                    "error_summary": json.loads(j.error_summary) if j.error_summary else [],
                    "completed_at": j.completed_at.isoformat() if j.completed_at else None,
                }
                for j in jobs
            ],
        }
