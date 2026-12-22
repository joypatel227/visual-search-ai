"""Tests for media validation, SHA-256 hashing, duplicate handling, and rollback cleanup."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    PayloadTooLargeError,
    StorageError,
    UnsupportedMediaTypeError,
    ValidationAppError,
)
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.hashing import compute_sha256_file
from backend.app.modules.media.service import MediaService
from backend.app.modules.media.validation import sanitize_filename, validate_image_file


def _create_image_file(path: Path, fmt: str, size: tuple[int, int] = (64, 48)) -> Path:
    img = Image.new("RGB", size, color=(30, 90, 180))
    img.save(path, format=fmt)
    return path


def test_sha256_streaming_hash_matches_reference(tmp_path: Path) -> None:
    """Chunked SHA-256 computation matches full-buffer hashlib output."""
    sample = tmp_path / "bytes.bin"
    payload = b"visual-search-ai-chunk-" * 1500
    sample.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert compute_sha256_file(sample, chunk_size=1024) == expected


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("../../etc/passwd.jpg", "passwd.jpg"),
        (r"C:\Users\alice\photo (1).png", "photo_1.png"),
        ("valid-image_01.WEBP", "valid-image_01.webp"),
    ],
)
def test_sanitize_filename_strips_traversal_and_unsafe_chars(
    raw_name: str,
    expected: str,
) -> None:
    """Filename sanitization strips directory traversal and unsafe characters."""
    assert sanitize_filename(raw_name) == expected


def test_validation_rejects_bad_extensions_mimes_empty_corrupt_and_oversized(
    tmp_path: Path,
) -> None:
    """Validator rejects unsupported, mismatched, empty, corrupted, and oversized inputs."""
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    with pytest.raises(ValidationAppError):
        validate_image_file(
            empty,
            original_filename="empty.jpg",
            max_size_bytes=1024 * 1024,
            max_pixels=10_000_000,
            max_dimension=4096,
        )

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")
    with pytest.raises(UnsupportedMediaTypeError):
        validate_image_file(
            video,
            original_filename="clip.mp4",
            max_size_bytes=1024 * 1024,
            max_pixels=10_000_000,
            max_dimension=4096,
        )

    gif = tmp_path / "anim.gif"
    Image.new("RGB", (16, 16)).save(gif, format="GIF")
    with pytest.raises(UnsupportedMediaTypeError):
        validate_image_file(
            gif,
            original_filename="anim.gif",
            max_size_bytes=1024 * 1024,
            max_pixels=10_000_000,
            max_dimension=4096,
        )

    valid_png = _create_image_file(tmp_path / "real.png", "PNG")
    with pytest.raises(UnsupportedMediaTypeError):
        validate_image_file(
            valid_png,
            original_filename="real.png",
            declared_mime="text/plain",
            max_size_bytes=1024 * 1024,
            max_pixels=10_000_000,
            max_dimension=4096,
        )

    spoofed_ext = tmp_path / "spoofed.jpg"
    spoofed_ext.write_bytes(valid_png.read_bytes())
    with pytest.raises(UnsupportedMediaTypeError):
        validate_image_file(
            spoofed_ext,
            original_filename="spoofed.jpg",
            declared_mime="image/jpeg",
            max_size_bytes=1024 * 1024,
            max_pixels=10_000_000,
            max_dimension=4096,
        )

    corrupt = tmp_path / "corrupt.webp"
    corrupt.write_bytes(b"RIFF0000WEBPbad")
    with pytest.raises(ValidationAppError):
        validate_image_file(
            corrupt,
            original_filename="corrupt.webp",
            max_size_bytes=1024 * 1024,
            max_pixels=10_000_000,
            max_dimension=4096,
        )

    with pytest.raises(PayloadTooLargeError):
        validate_image_file(
            valid_png,
            original_filename="real.png",
            max_size_bytes=10,
            max_pixels=10_000_000,
            max_dimension=4096,
        )


def test_failed_thumbnail_rolls_back_db_and_leaves_no_orphaned_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Processing failure cleans up staged/promoted files and preserves clean DB state."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
    )
    paths = initialize_storage(settings, base_dir=tmp_path)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)

    src_img = _create_image_file(tmp_path / "sample.jpg", "JPEG")

    def _boom(*_args: object, **_kwargs: object) -> None:
        from ml.preprocessing.thumbnail import ThumbnailGenerationError

        raise ThumbnailGenerationError("Simulated disk error")

    monkeypatch.setattr("backend.app.modules.media.service.generate_thumbnail", _boom)

    try:
        with db.session_scope() as session:
            service = MediaService(session, settings, paths)
            with pytest.raises(StorageError):
                service.ingest_local_file(src_img, source_type="local_folder")

        # Verify zero stored images, thumbnails, temp files, or DB rows remain.
        stored_images = [p for p in paths.images_dir.rglob("*") if p.is_file()]
        stored_thumbs = [p for p in paths.thumbnails_dir.rglob("*") if p.is_file()]
        assert stored_images == []
        assert stored_thumbs == []
        with db.session_scope() as session:
            service = MediaService(session, settings, paths)
            items, total = service.list_media()
            assert total == 0
            assert items == []
    finally:
        db.dispose()


def test_media_status_transitions_and_retry_behavior(tmp_path: Path) -> None:
    """State transitions enforce valid lifecycle paths including failed -> processing -> ready."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
    )
    paths = initialize_storage(settings, base_dir=tmp_path)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    src_img = _create_image_file(tmp_path / "retry.png", "PNG")

    try:
        with db.session_scope() as session:
            service = MediaService(session, settings, paths)
            res = service.ingest_local_file(src_img, source_type="local_folder")
            asset = res.asset
            assert asset.processing_status == "ready"
            with pytest.raises(ValidationAppError):
                service.transition_status(asset, "pending")

            # Simulate failed asset retry path via explicit state machine
            asset.processing_status = "pending"
            service.transition_status(asset, "processing")
            service.transition_status(asset, "failed", error_message="Transient failure")
            assert asset.processing_status == "failed"

        # Re-ingesting identical hash retries the failed record cleanly back to ready.
        with db.session_scope() as session:
            service = MediaService(session, settings, paths)
            retried = service.ingest_local_file(src_img, source_type="local_folder")
            assert retried.asset.processing_status == "ready"
            assert retried.asset.processing_error is None
    finally:
        db.dispose()
