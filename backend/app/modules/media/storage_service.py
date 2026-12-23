"""Atomic local filesystem media staging, promotion, and cleanup."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Protocol

from backend.app.core.exceptions import PayloadTooLargeError, StorageError, ValidationAppError
from backend.app.core.storage import StoragePaths, ensure_within_directory


class AsyncReadableUpload(Protocol):
    """Minimal async upload interface satisfied by FastAPI UploadFile."""

    async def read(self, size: int = -1) -> bytes: ...


class LocalMediaStorageService:
    """Handles bounded streaming writes, atomic moves, and safe local file cleanup."""

    def __init__(self, storage_paths: StoragePaths) -> None:
        self.storage_paths = storage_paths

    @property
    def _temp_dir(self) -> Path:
        temp_dir = self.storage_paths.images_dir / ".tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir

    @property
    def _video_temp_dir(self) -> Path:
        temp_dir = self.storage_paths.videos_dir / ".tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir

    async def _stream_upload_to_dir(
        self,
        upload_file: AsyncReadableUpload,
        *,
        staging_dir: Path,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
        too_large_detail_key: str = "max_upload_size_bytes",
    ) -> tuple[Path, str, int]:
        temp_path = staging_dir / f"upload_{uuid.uuid4().hex}.tmp"
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with temp_path.open("wb") as handle:
                while True:
                    chunk = await upload_file.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise PayloadTooLargeError(
                            "Uploaded file exceeds maximum configured size.",
                            details={too_large_detail_key: max_bytes},
                        )
                    hasher.update(chunk)
                    handle.write(chunk)

            if total_bytes <= 0:
                raise ValidationAppError("Uploaded file is empty.")

            return temp_path, hasher.hexdigest(), total_bytes
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    def _copy_local_to_dir(
        self,
        source_path: Path,
        *,
        staging_dir: Path,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
        too_large_detail_key: str = "max_upload_size_bytes",
    ) -> tuple[Path, str, int]:
        if not source_path.is_file():
            raise ValidationAppError("Source file does not exist.")

        temp_path = staging_dir / f"local_{uuid.uuid4().hex}.tmp"
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with source_path.open("rb") as src, temp_path.open("wb") as dst:
                while True:
                    chunk = src.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise PayloadTooLargeError(
                            "Source file exceeds maximum configured size.",
                            details={too_large_detail_key: max_bytes},
                        )
                    hasher.update(chunk)
                    dst.write(chunk)

            if total_bytes <= 0:
                raise ValidationAppError("Source file is empty.")

            return temp_path, hasher.hexdigest(), total_bytes
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    async def stream_upload_to_temp(
        self,
        upload_file: AsyncReadableUpload,
        *,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
    ) -> tuple[Path, str, int]:
        """Stream an uploaded image to a temporary file while hashing and enforcing limits."""
        return await self._stream_upload_to_dir(
            upload_file,
            staging_dir=self._temp_dir,
            max_bytes=max_bytes,
            chunk_size=chunk_size,
        )

    async def stream_video_upload_to_temp(
        self,
        upload_file: AsyncReadableUpload,
        *,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
    ) -> tuple[Path, str, int]:
        """Stream an uploaded video to local D-drive staging while hashing and enforcing limits."""
        return await self._stream_upload_to_dir(
            upload_file,
            staging_dir=self._video_temp_dir,
            max_bytes=max_bytes,
            chunk_size=chunk_size,
            too_large_detail_key="max_video_upload_size_bytes",
        )

    def copy_local_file_to_temp(
        self,
        source_path: Path,
        *,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
    ) -> tuple[Path, str, int]:
        """Copy a local image file into staging via bounded reads without modifying source."""
        return self._copy_local_to_dir(
            source_path,
            staging_dir=self._temp_dir,
            max_bytes=max_bytes,
            chunk_size=chunk_size,
        )

    def copy_local_video_to_temp(
        self,
        source_path: Path,
        *,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
    ) -> tuple[Path, str, int]:
        """Copy a local video file into staging via bounded reads without modifying source."""
        return self._copy_local_to_dir(
            source_path,
            staging_dir=self._video_temp_dir,
            max_bytes=max_bytes,
            chunk_size=chunk_size,
            too_large_detail_key="max_video_upload_size_bytes",
        )

    def promote_temp_image(self, temp_path: Path, stored_filename: str) -> tuple[Path, str]:
        """Atomically move a staged image file into storage/images/ and return relative path."""
        target_path = ensure_within_directory(
            self.storage_paths.images_dir / stored_filename,
            self.storage_paths.images_dir,
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(temp_path, target_path)
        except OSError as exc:
            raise StorageError("Failed to store validated image file.") from exc

        relative_path = target_path.relative_to(self.storage_paths.storage_dir).as_posix()
        return target_path, relative_path

    def promote_temp_video(self, temp_path: Path, stored_filename: str) -> tuple[Path, str]:
        """Atomically move a staged video file into storage/videos/ and return relative path."""
        target_path = ensure_within_directory(
            self.storage_paths.videos_dir / stored_filename,
            self.storage_paths.videos_dir,
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(temp_path, target_path)
        except OSError as exc:
            raise StorageError("Failed to store validated video file.") from exc

        relative_path = target_path.relative_to(self.storage_paths.storage_dir).as_posix()
        return target_path, relative_path

    def resolve_thumbnail_destination(self, thumbnail_filename: str) -> tuple[Path, str]:
        """Return safe absolute and storage-relative paths for a thumbnail file."""
        target_path = ensure_within_directory(
            self.storage_paths.thumbnails_dir / thumbnail_filename,
            self.storage_paths.thumbnails_dir,
        )
        relative_path = target_path.relative_to(self.storage_paths.storage_dir).as_posix()
        return target_path, relative_path

    def resolve_video_frame_thumbnail_destination(
        self,
        video_id: str,
        run_id: str,
        thumbnail_filename: str,
    ) -> tuple[Path, str]:
        """Return safe absolute and storage-relative paths for a video frame preview thumbnail."""
        target_path = ensure_within_directory(
            self.storage_paths.thumbnails_dir
            / "video_frames"
            / video_id
            / run_id
            / thumbnail_filename,
            self.storage_paths.thumbnails_dir,
        )
        relative_path = target_path.relative_to(self.storage_paths.storage_dir).as_posix()
        return target_path, relative_path

    def resolve_stored_file(self, relative_path: str, *, expected_root: Path) -> Path:
        """Resolve a stored relative path safely inside its authorized root directory."""
        candidate = self.storage_paths.storage_dir / relative_path
        return ensure_within_directory(candidate, expected_root)

    def delete_stored_relative_path(self, relative_path: str | None) -> None:
        """Delete a file inside storage_dir if it exists, blocking path traversal."""
        if not relative_path:
            return
        candidate = ensure_within_directory(
            self.storage_paths.storage_dir / relative_path,
            self.storage_paths.storage_dir,
        )
        if candidate.is_file():
            candidate.unlink(missing_ok=True)
