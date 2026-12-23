"""Core media ingestion, deduplication, status lifecycle, and deletion service."""

from __future__ import annotations

import contextlib
import io
import logging
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConflictError,
    NotFoundError,
    StorageError,
    ValidationAppError,
)
from backend.app.core.storage import StoragePaths
from backend.app.database.models import (
    LexicalDocument,
    LexicalIndexState,
    MediaAsset,
    MediaEmbedding,
    MediaRegion,
    RegionEmbedding,
    VectorIndex,
    VectorIndexEntry,
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
    VideoSegmentEmbedding,
)
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.storage_service import (
    AsyncReadableUpload,
    LocalMediaStorageService,
)
from backend.app.modules.media.validation import (
    FORMAT_TO_CANONICAL_EXT,
    validate_image_file,
    validate_precheck_metadata,
    validate_video_file,
    validate_video_precheck_metadata,
)
from ml.preprocessing.thumbnail import (
    ThumbnailConfig,
    ThumbnailGenerationError,
    generate_thumbnail,
    thumbnail_extension,
)
from ml.video.ffmpeg import (
    VideoProcessingError,
    extract_single_frame_png_bytes,
    resolve_ffmpeg_toolchain,
)
from ml.video.frames import save_pil_thumbnail_atomic

logger = logging.getLogger(__name__)

VALID_PROCESSING_TRANSITIONS: dict[str, set[str]] = {
    "pending": {"processing", "failed"},
    "processing": {"ready", "failed"},
    "failed": {"processing"},
    "ready": set(),
}


@dataclass(frozen=True)
class IngestMediaResult:
    """Outcome of ingesting an uploaded or local image file."""

    asset: MediaAsset
    is_duplicate: bool
    membership_created: bool
    captions_added: int


@dataclass(frozen=True)
class DeleteMediaResult:
    """Outcome of deleting or detaching a media asset."""

    media_id: str
    deleted_completely: bool
    detached_dataset_id: str | None = None


class MediaService:
    """Coordinates media validation, exact deduplication, storage, and thumbnails."""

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
        self.storage = LocalMediaStorageService(storage_paths)

    def _mark_lexical_stale_if_built(self) -> None:
        lex_state = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        if lex_state is not None and lex_state.status == "ready":
            lex_state.status = "stale"

    def _thumbnail_config(self) -> ThumbnailConfig:
        return ThumbnailConfig(
            max_width=self.settings.thumbnail_max_width,
            max_height=self.settings.thumbnail_max_height,
            quality=self.settings.thumbnail_quality,
            output_format=self.settings.thumbnail_format,
            rgba_background=self.settings.rgba_background_color,
        )

    @staticmethod
    def transition_status(
        asset: MediaAsset,
        new_status: str,
        *,
        error_message: str | None = None,
    ) -> None:
        """Enforce explicit media asset processing state transitions."""
        current = asset.processing_status
        allowed = VALID_PROCESSING_TRANSITIONS.get(current, set())
        if new_status not in allowed:
            raise ValidationAppError(
                f"Invalid media processing transition from '{current}' to '{new_status}'."
            )
        asset.processing_status = new_status
        if new_status == "ready":
            asset.processing_error = None
            asset.processed_at = datetime.now(UTC)
        elif new_status == "failed":
            asset.processing_error = error_message or "Media processing failed."
        elif new_status == "processing":
            asset.processing_error = None

    async def ingest_upload(
        self,
        upload_file: AsyncReadableUpload,
        *,
        filename: str | None,
        content_type: str | None,
        source_reference: str | None = None,
        dataset_id: str | None = None,
        split: str = "unspecified",
    ) -> IngestMediaResult:
        """Stream, validate, deduplicate, store, and thumbnail an uploaded image."""
        safe_name, _ext, _expected_fmt = validate_precheck_metadata(
            filename,
            declared_mime=content_type,
        )
        if dataset_id is not None and self.repo.get_dataset_by_id(dataset_id) is None:
            raise NotFoundError("Target dataset was not found.")

        temp_path, sha256_hash, _size_bytes = await self.storage.stream_upload_to_temp(
            upload_file,
            max_bytes=self.settings.max_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        return self._ingest_staged_file(
            temp_path=temp_path,
            sha256_hash=sha256_hash,
            original_filename=safe_name,
            declared_mime=content_type,
            source_type="upload",
            source_reference=source_reference,
            dataset_id=dataset_id,
            split=split,
        )

    def ingest_local_file(
        self,
        file_path: Path,
        *,
        source_type: str,
        source_reference: str | None = None,
        dataset_id: str | None = None,
        split: str = "unspecified",
        external_sample_id: str | None = None,
        captions: list[tuple[str, str, str]] | None = None,
    ) -> IngestMediaResult:
        """Validate, deduplicate, store, and thumbnail a local image without modifying source."""
        if dataset_id is not None and self.repo.get_dataset_by_id(dataset_id) is None:
            raise NotFoundError("Target dataset was not found.")

        temp_path, sha256_hash, _size_bytes = self.storage.copy_local_file_to_temp(
            file_path,
            max_bytes=self.settings.max_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        return self._ingest_staged_file(
            temp_path=temp_path,
            sha256_hash=sha256_hash,
            original_filename=file_path.name,
            declared_mime=None,
            source_type=source_type,
            source_reference=source_reference,
            dataset_id=dataset_id,
            split=split,
            external_sample_id=external_sample_id,
            captions=captions,
        )

    def _attach_dataset_and_captions(
        self,
        *,
        asset_id: str,
        dataset_id: str | None,
        split: str,
        external_sample_id: str | None,
        captions: list[tuple[str, str, str]] | None,
    ) -> tuple[bool, int]:
        membership_created = False
        dataset_asset_id: str | None = None
        if dataset_id is not None:
            membership, membership_created = self.repo.get_or_create_dataset_membership(
                dataset_id=dataset_id,
                media_asset_id=asset_id,
                split=split,
                external_sample_id=external_sample_id,
            )
            dataset_asset_id = membership.id

        captions_added = 0
        if captions:
            for text_value, language, caption_source in captions:
                cleaned = text_value.strip()
                if not cleaned:
                    continue
                _, created = self.repo.add_caption_if_missing(
                    media_asset_id=asset_id,
                    dataset_asset_id=dataset_asset_id,
                    caption=cleaned,
                    language=language or "en",
                    source=caption_source or "manifest",
                )
                if created:
                    captions_added += 1

        return membership_created, captions_added

    def _ingest_staged_file(
        self,
        *,
        temp_path: Path,
        sha256_hash: str,
        original_filename: str,
        declared_mime: str | None,
        source_type: str,
        source_reference: str | None,
        dataset_id: str | None,
        split: str,
        external_sample_id: str | None = None,
        captions: list[tuple[str, str, str]] | None = None,
    ) -> IngestMediaResult:
        stored_rel_path: str | None = None
        thumb_rel_path: str | None = None

        try:
            validated = validate_image_file(
                temp_path,
                original_filename=original_filename,
                declared_mime=declared_mime,
                max_size_bytes=self.settings.max_upload_size_bytes,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
            )

            existing = self.repo.get_media_by_sha256(sha256_hash)
            if existing is not None and existing.processing_status == "ready":
                # Verify stored file still exists on disk before reusing.
                stored_file = self.storage.resolve_stored_file(
                    existing.relative_storage_path,
                    expected_root=self.storage_paths.images_dir,
                )
                if stored_file.is_file():
                    temp_path.unlink(missing_ok=True)
                    membership_created, captions_added = self._attach_dataset_and_captions(
                        asset_id=existing.id,
                        dataset_id=dataset_id,
                        split=split,
                        external_sample_id=external_sample_id,
                        captions=captions,
                    )
                    if membership_created or captions_added > 0:
                        self._mark_lexical_stale_if_built()
                    self.session.commit()
                    return IngestMediaResult(
                        asset=existing,
                        is_duplicate=True,
                        membership_created=membership_created,
                        captions_added=captions_added,
                    )

            canonical_ext = FORMAT_TO_CANONICAL_EXT[validated.format_name]
            thumb_cfg = self._thumbnail_config()
            thumb_ext = thumbnail_extension(thumb_cfg.output_format)

            if existing is not None and existing.processing_status == "failed":
                asset = existing
                self.transition_status(asset, "processing")
                stored_filename = asset.stored_filename
                thumb_filename = f"{asset.id}{thumb_ext}"
            else:
                asset_id = str(uuid.uuid4())
                stored_filename = f"{asset_id}{canonical_ext}"
                thumb_filename = f"{asset_id}{thumb_ext}"
                asset = MediaAsset(
                    id=asset_id,
                    original_filename=validated.original_filename,
                    stored_filename=stored_filename,
                    relative_storage_path=(
                        (self.storage_paths.images_dir / stored_filename)
                        .relative_to(self.storage_paths.storage_dir)
                        .as_posix()
                    ),
                    thumbnail_path=None,
                    media_type="image",
                    mime_type=validated.mime_type,
                    file_extension=canonical_ext,
                    file_size_bytes=validated.file_size_bytes,
                    sha256_hash=sha256_hash,
                    width=validated.width,
                    height=validated.height,
                    duration_ms=None,
                    source_type=source_type,
                    source_reference=source_reference,
                    processing_status="pending",
                )
                try:
                    self.repo.add_media(asset)
                    self.transition_status(asset, "processing")
                    self.session.flush()
                except IntegrityError:
                    # Handle concurrent ingestion of identical content safely.
                    self.session.rollback()
                    temp_path.unlink(missing_ok=True)
                    winner = self.repo.get_media_by_sha256(sha256_hash)
                    if winner is None:
                        raise
                    membership_created, captions_added = self._attach_dataset_and_captions(
                        asset_id=winner.id,
                        dataset_id=dataset_id,
                        split=split,
                        external_sample_id=external_sample_id,
                        captions=captions,
                    )
                    self.session.commit()
                    return IngestMediaResult(
                        asset=winner,
                        is_duplicate=True,
                        membership_created=membership_created,
                        captions_added=captions_added,
                    )

            stored_abs_path, stored_rel_path = self.storage.promote_temp_image(
                temp_path,
                stored_filename,
            )
            thumb_abs_path, thumb_rel_path = self.storage.resolve_thumbnail_destination(
                thumb_filename
            )
            generate_thumbnail(
                stored_abs_path,
                thumb_abs_path,
                config=thumb_cfg,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
            )

            asset.relative_storage_path = stored_rel_path
            asset.thumbnail_path = thumb_rel_path
            self.transition_status(asset, "ready")

            membership_created, captions_added = self._attach_dataset_and_captions(
                asset_id=asset.id,
                dataset_id=dataset_id,
                split=split,
                external_sample_id=external_sample_id,
                captions=captions,
            )
            self._mark_lexical_stale_if_built()
            self.session.commit()
            self.session.refresh(asset)

            return IngestMediaResult(
                asset=asset,
                is_duplicate=False,
                membership_created=membership_created,
                captions_added=captions_added,
            )
        except Exception as exc:
            self.session.rollback()
            temp_path.unlink(missing_ok=True)
            if thumb_rel_path is not None:
                self.storage.delete_stored_relative_path(thumb_rel_path)
            if stored_rel_path is not None:
                self.storage.delete_stored_relative_path(stored_rel_path)
            if isinstance(exc, ThumbnailGenerationError):
                raise StorageError("Thumbnail generation failed during ingestion.") from exc
            raise

    async def ingest_video_upload(
        self,
        upload_file: AsyncReadableUpload,
        *,
        filename: str | None,
        content_type: str | None,
        source_reference: str | None = None,
        dataset_id: str | None = None,
        split: str = "unspecified",
    ) -> IngestMediaResult:
        """Stream, validate via FFprobe, deduplicate, store, and thumbnail an uploaded video."""
        safe_name, _ext, _expected_container = validate_video_precheck_metadata(
            filename,
            declared_mime=content_type,
        )
        if dataset_id is not None and self.repo.get_dataset_by_id(dataset_id) is None:
            raise NotFoundError("Target dataset was not found.")

        temp_path, sha256_hash, _size_bytes = await self.storage.stream_video_upload_to_temp(
            upload_file,
            max_bytes=self.settings.max_video_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        return self._ingest_staged_video(
            temp_path=temp_path,
            sha256_hash=sha256_hash,
            original_filename=safe_name,
            declared_mime=content_type,
            source_type="upload",
            source_reference=source_reference,
            dataset_id=dataset_id,
            split=split,
        )

    def ingest_local_video(
        self,
        file_path: Path,
        *,
        source_type: str = "local_folder",
        source_reference: str | None = None,
        dataset_id: str | None = None,
        split: str = "unspecified",
        external_sample_id: str | None = None,
        captions: list[tuple[str, str, str]] | None = None,
    ) -> IngestMediaResult:
        """Validate, deduplicate, store, and thumbnail a local video without altering source."""
        if dataset_id is not None and self.repo.get_dataset_by_id(dataset_id) is None:
            raise NotFoundError("Target dataset was not found.")

        temp_path, sha256_hash, _size_bytes = self.storage.copy_local_video_to_temp(
            file_path,
            max_bytes=self.settings.max_video_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        return self._ingest_staged_video(
            temp_path=temp_path,
            sha256_hash=sha256_hash,
            original_filename=file_path.name,
            declared_mime=None,
            source_type=source_type,
            source_reference=source_reference or str(file_path),
            dataset_id=dataset_id,
            split=split,
            external_sample_id=external_sample_id,
            captions=captions,
        )

    def _ingest_staged_video(
        self,
        *,
        temp_path: Path,
        sha256_hash: str,
        original_filename: str,
        declared_mime: str | None,
        source_type: str,
        source_reference: str | None,
        dataset_id: str | None,
        split: str,
        external_sample_id: str | None = None,
        captions: list[tuple[str, str, str]] | None = None,
    ) -> IngestMediaResult:
        stored_rel_path: str | None = None
        thumb_rel_path: str | None = None

        try:
            validated = validate_video_file(
                temp_path,
                original_filename=original_filename,
                declared_mime=declared_mime,
                max_size_bytes=self.settings.max_video_upload_size_bytes,
                max_duration_ms=self.settings.max_video_duration_ms,
                max_width=self.settings.max_video_width,
                max_height=self.settings.max_video_height,
                ffmpeg_override=self.settings.ffmpeg_executable_override,
                ffprobe_override=self.settings.ffprobe_executable_override,
                timeout_seconds=self.settings.ffprobe_timeout_seconds,
            )

            existing = self.repo.get_media_by_sha256(sha256_hash)
            if existing is not None and existing.processing_status == "ready":
                stored_file = self.storage.resolve_stored_file(
                    existing.relative_storage_path,
                    expected_root=self.storage_paths.videos_dir,
                )
                if stored_file.is_file():
                    temp_path.unlink(missing_ok=True)
                    membership_created, captions_added = self._attach_dataset_and_captions(
                        asset_id=existing.id,
                        dataset_id=dataset_id,
                        split=split,
                        external_sample_id=external_sample_id,
                        captions=captions,
                    )
                    if membership_created or captions_added > 0:
                        self._mark_lexical_stale_if_built()
                    self.session.commit()
                    return IngestMediaResult(
                        asset=existing,
                        is_duplicate=True,
                        membership_created=membership_created,
                        captions_added=captions_added,
                    )

            probed = validated.probed
            canonical_ext = validated.file_extension
            thumb_cfg = self._thumbnail_config()
            thumb_ext = thumbnail_extension(thumb_cfg.output_format)

            if existing is not None and existing.processing_status == "failed":
                asset = existing
                self.transition_status(asset, "processing")
                stored_filename = asset.stored_filename
                thumb_filename = f"{asset.id}{thumb_ext}"
            else:
                asset_id = str(uuid.uuid4())
                stored_filename = f"{asset_id}{canonical_ext}"
                thumb_filename = f"{asset_id}{thumb_ext}"
                asset = MediaAsset(
                    id=asset_id,
                    original_filename=validated.original_filename,
                    stored_filename=stored_filename,
                    relative_storage_path=(
                        (self.storage_paths.videos_dir / stored_filename)
                        .relative_to(self.storage_paths.storage_dir)
                        .as_posix()
                    ),
                    thumbnail_path=None,
                    media_type="video",
                    mime_type=validated.mime_type,
                    file_extension=canonical_ext,
                    file_size_bytes=probed.file_size_bytes,
                    sha256_hash=sha256_hash,
                    width=probed.width,
                    height=probed.height,
                    duration_ms=probed.duration_ms,
                    source_type=source_type,
                    source_reference=source_reference,
                    processing_status="pending",
                )
                try:
                    self.repo.add_media(asset)
                    self.transition_status(asset, "processing")
                    self.session.flush()
                except IntegrityError:
                    self.session.rollback()
                    temp_path.unlink(missing_ok=True)
                    winner = self.repo.get_media_by_sha256(sha256_hash)
                    if winner is None:
                        raise
                    membership_created, captions_added = self._attach_dataset_and_captions(
                        asset_id=winner.id,
                        dataset_id=dataset_id,
                        split=split,
                        external_sample_id=external_sample_id,
                        captions=captions,
                    )
                    if membership_created or captions_added > 0:
                        self._mark_lexical_stale_if_built()
                    self.session.commit()
                    return IngestMediaResult(
                        asset=winner,
                        is_duplicate=True,
                        membership_created=membership_created,
                        captions_added=captions_added,
                    )

            stored_abs_path, stored_rel_path = self.storage.promote_temp_video(
                temp_path,
                stored_filename,
            )
            thumb_abs_path, thumb_rel_path = self.storage.resolve_thumbnail_destination(
                thumb_filename
            )

            toolchain = resolve_ffmpeg_toolchain(
                ffmpeg_override=self.settings.ffmpeg_executable_override,
                ffprobe_override=self.settings.ffprobe_executable_override,
            )
            cover_png = extract_single_frame_png_bytes(
                stored_abs_path,
                timestamp_ms=0,
                max_width=thumb_cfg.max_width,
                max_height=thumb_cfg.max_height,
                toolchain=toolchain,
                timeout_seconds=self.settings.ffmpeg_timeout_seconds,
                video_width=probed.width,
                video_height=probed.height,
            )
            with Image.open(io.BytesIO(cover_png)) as cover_img:
                save_pil_thumbnail_atomic(cover_img, thumb_abs_path, config=thumb_cfg)

            meta_row = self.session.execute(
                select(VideoMetadata).where(VideoMetadata.media_asset_id == asset.id)
            ).scalar_one_or_none()
            if meta_row is None:
                meta_row = VideoMetadata(
                    media_asset_id=asset.id,
                    duration_ms=probed.duration_ms,
                    width=probed.width,
                    height=probed.height,
                    video_codec=probed.video_codec,
                    container_format=probed.container_format,
                    average_frame_rate=probed.average_frame_rate,
                    nominal_frame_rate=probed.nominal_frame_rate,
                    time_base=probed.time_base,
                    start_time_ms=probed.start_time_ms,
                    has_audio=probed.has_audio,
                    rotation=probed.rotation,
                    is_variable_frame_rate=probed.is_variable_frame_rate,
                )
                self.session.add(meta_row)
            else:
                meta_row.duration_ms = probed.duration_ms
                meta_row.width = probed.width
                meta_row.height = probed.height
                meta_row.video_codec = probed.video_codec
                meta_row.container_format = probed.container_format
                meta_row.average_frame_rate = probed.average_frame_rate
                meta_row.nominal_frame_rate = probed.nominal_frame_rate
                meta_row.time_base = probed.time_base
                meta_row.start_time_ms = probed.start_time_ms
                meta_row.has_audio = probed.has_audio
                meta_row.rotation = probed.rotation
                meta_row.is_variable_frame_rate = probed.is_variable_frame_rate

            asset.relative_storage_path = stored_rel_path
            asset.thumbnail_path = thumb_rel_path
            asset.duration_ms = probed.duration_ms
            self.transition_status(asset, "ready")

            membership_created, captions_added = self._attach_dataset_and_captions(
                asset_id=asset.id,
                dataset_id=dataset_id,
                split=split,
                external_sample_id=external_sample_id,
                captions=captions,
            )
            self._mark_lexical_stale_if_built()
            self.session.commit()
            self.session.refresh(asset)

            return IngestMediaResult(
                asset=asset,
                is_duplicate=False,
                membership_created=membership_created,
                captions_added=captions_added,
            )
        except Exception as exc:
            self.session.rollback()
            temp_path.unlink(missing_ok=True)
            if thumb_rel_path is not None:
                self.storage.delete_stored_relative_path(thumb_rel_path)
            if stored_rel_path is not None:
                self.storage.delete_stored_relative_path(stored_rel_path)
            if isinstance(exc, (ThumbnailGenerationError, VideoProcessingError)):
                raise StorageError("Video thumbnail extraction failed during ingestion.") from exc
            raise

    def get_media(self, media_id: str) -> MediaAsset:
        asset = self.repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")
        return asset

    def list_media(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        media_type: str | None = None,
        processing_status: str | None = None,
        source_type: str | None = None,
        dataset_id: str | None = None,
        search_query: str | None = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
    ) -> tuple[list[MediaAsset], int]:
        return self.repo.list_media(
            limit=limit,
            offset=offset,
            media_type=media_type,
            processing_status=processing_status,
            source_type=source_type,
            dataset_id=dataset_id,
            search_query=search_query,
            sort_by=sort_by,
            sort_order=sort_order,
        )

    def resolve_content_file(self, media_id: str) -> tuple[MediaAsset, Path]:
        asset = self.get_media(media_id)
        expected_root = (
            self.storage_paths.videos_dir
            if asset.media_type == "video"
            else self.storage_paths.images_dir
        )
        path = self.storage.resolve_stored_file(
            asset.relative_storage_path,
            expected_root=expected_root,
        )
        if not path.is_file():
            raise NotFoundError("Stored media file is missing from disk.")
        return asset, path

    def resolve_thumbnail_file(self, media_id: str) -> tuple[MediaAsset, Path]:
        asset = self.get_media(media_id)
        if not asset.thumbnail_path:
            raise NotFoundError("Media thumbnail has not been generated.")
        path = self.storage.resolve_stored_file(
            asset.thumbnail_path,
            expected_root=self.storage_paths.thumbnails_dir,
        )
        if not path.is_file():
            raise NotFoundError("Stored thumbnail file is missing from disk.")
        return asset, path

    def delete_media(
        self,
        media_id: str,
        *,
        dataset_id: str | None = None,
        force: bool = False,
    ) -> DeleteMediaResult:
        """Delete a media asset or detach a single shared dataset membership safely."""
        asset = self.get_media(media_id)
        memberships = self.repo.list_dataset_memberships_for_media(media_id)
        distinct_datasets = {m.dataset_id for m in memberships}

        if dataset_id is not None:
            if dataset_id not in distinct_datasets:
                raise NotFoundError("Media asset does not belong to the specified dataset.")
            if len(distinct_datasets) > 1:
                self.repo.delete_dataset_memberships_for_media(
                    dataset_id=dataset_id,
                    media_asset_id=media_id,
                )
                affected_dataset_indexes = list(
                    self.session.execute(
                        select(VectorIndexEntry.index_id)
                        .join(VectorIndex, VectorIndex.id == VectorIndexEntry.index_id)
                        .where(
                            VectorIndexEntry.media_asset_id == media_id,
                            VectorIndex.dataset_id == dataset_id,
                            VectorIndex.status == "ready",
                        )
                    )
                    .scalars()
                    .all()
                )
                if affected_dataset_indexes:
                    self.session.execute(
                        update(VectorIndex)
                        .where(VectorIndex.id.in_(affected_dataset_indexes))
                        .values(status="stale")
                    )
                self.session.commit()
                return DeleteMediaResult(
                    media_id=media_id,
                    deleted_completely=False,
                    detached_dataset_id=dataset_id,
                )

        if len(distinct_datasets) > 1 and not force:
            raise ConflictError(
                "Media asset is shared across multiple datasets; pass dataset_id to detach "
                "one dataset or force=true to delete the asset everywhere.",
                error_code="shared_dataset_membership",
                details={"dataset_count": len(distinct_datasets)},
            )

        rel_storage = asset.relative_storage_path
        rel_thumb = asset.thumbnail_path
        embedding_paths = list(
            self.session.execute(
                select(MediaEmbedding.relative_embedding_path).where(
                    MediaEmbedding.media_asset_id == media_id
                )
            )
            .scalars()
            .all()
        )
        region_embedding_paths = list(
            self.session.execute(
                select(RegionEmbedding.relative_embedding_path)
                .join(MediaRegion, MediaRegion.id == RegionEmbedding.region_id)
                .where(MediaRegion.parent_media_asset_id == media_id)
            )
            .scalars()
            .all()
        )
        video_frame_thumb_paths = list(
            self.session.execute(
                select(VideoFrame.thumbnail_relative_path).where(
                    VideoFrame.media_asset_id == media_id,
                    VideoFrame.thumbnail_relative_path.is_not(None),
                )
            )
            .scalars()
            .all()
        )
        video_frame_embedding_paths = list(
            self.session.execute(
                select(VideoFrameEmbedding.relative_embedding_path).where(
                    VideoFrameEmbedding.media_asset_id == media_id
                )
            )
            .scalars()
            .all()
        )
        video_segment_embedding_paths = list(
            self.session.execute(
                select(VideoSegmentEmbedding.relative_embedding_path).where(
                    VideoSegmentEmbedding.media_asset_id == media_id
                )
            )
            .scalars()
            .all()
        )
        affected_index_ids = list(
            self.session.execute(
                select(VectorIndexEntry.index_id)
                .distinct()
                .where(VectorIndexEntry.media_asset_id == media_id)
            )
            .scalars()
            .all()
        )
        self.repo.delete_media(asset)
        if affected_index_ids:
            self.session.execute(
                update(VectorIndex)
                .where(
                    VectorIndex.id.in_(affected_index_ids),
                    VectorIndex.status == "ready",
                )
                .values(status="stale")
            )
        # Keep sparse lexical index consistent immediately upon media deletion.
        lex_state = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        if lex_state is not None:
            with contextlib.suppress(Exception):
                self.session.execute(
                    text("DELETE FROM media_lexical_fts WHERE media_asset_id = :mid"),
                    {"mid": media_id},
                )
            remaining_docs = self.session.execute(
                select(LexicalDocument.id).where(LexicalDocument.media_asset_id != media_id)
            ).all()
            lex_state.total_documents = len(remaining_docs)
            if lex_state.status == "ready":
                lex_state.status = "stale"
        self.session.commit()

        self.storage.delete_stored_relative_path(rel_storage)
        self.storage.delete_stored_relative_path(rel_thumb)
        for rel_emb in embedding_paths:
            self.storage.delete_stored_relative_path(rel_emb)
        for rel_reg_emb in region_embedding_paths:
            self.storage.delete_stored_relative_path(rel_reg_emb)
        for rel_frame_thumb in video_frame_thumb_paths:
            self.storage.delete_stored_relative_path(rel_frame_thumb)
        for rel_vf_emb in video_frame_embedding_paths:
            self.storage.delete_stored_relative_path(rel_vf_emb)
        for rel_vs_emb in video_segment_embedding_paths:
            self.storage.delete_stored_relative_path(rel_vs_emb)
        video_frame_dir = self.storage_paths.thumbnails_dir / "video_frames" / media_id
        if video_frame_dir.is_dir():
            shutil.rmtree(video_frame_dir, ignore_errors=True)
        return DeleteMediaResult(media_id=media_id, deleted_completely=True)
