"""Secure image format, integrity, MIME, dimension, and filename validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from backend.app.core.exceptions import (
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationAppError,
)
from ml.preprocessing.image import (
    ImageDecompressionLimitError,
    ImageProcessingError,
    decode_and_verify_image,
)
from ml.video.ffmpeg import (
    ALLOWED_VIDEO_EXTENSION_TO_CONTAINER,
    ALLOWED_VIDEO_MIME_TO_CONTAINERS,
    CONTAINER_TO_CANONICAL_MIME,
    ProbedVideoMetadata,
    VideoToolUnavailableError,
    VideoValidationError,
    probe_video_file,
)

ALLOWED_EXTENSION_TO_FORMAT: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
}

FORMAT_TO_CANONICAL_EXT: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

ALLOWED_MIME_TO_FORMAT: dict[str, str] = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}

RESERVED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
)

_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ValidatedImageInfo:
    """Validated media metadata verified from actual file contents."""

    original_filename: str
    file_extension: str
    format_name: str
    mime_type: str
    file_size_bytes: int
    width: int
    height: int
    mode: str
    channels: int
    has_exif: bool
    exif_orientation: int | None


def sanitize_filename(raw_filename: str | None) -> str:
    """Extract and sanitize a safe filename independent of client path separators."""
    if not raw_filename or "\x00" in raw_filename:
        raise ValidationAppError("Invalid or missing filename.")

    stripped = raw_filename.strip()
    # Handle both POSIX and Windows separators regardless of server OS.
    posix_name = PurePosixPath(stripped).name
    basename = PureWindowsPath(posix_name).name
    if not basename or basename in {".", ".."}:
        raise ValidationAppError("Invalid filename.")

    stem = Path(basename).stem
    ext = Path(basename).suffix.lower()
    safe_stem = _SAFE_STEM_PATTERN.sub("_", stem).strip("._-") or "media"
    safe_name = f"{safe_stem[:180]}{ext[:16]}"
    return safe_name[:255]


def validate_precheck_metadata(
    filename: str | None,
    declared_mime: str | None = None,
) -> tuple[str, str, str]:
    """Validate filename safety, extension support, and declared MIME type before saving."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext in RESERVED_VIDEO_EXTENSIONS:
        raise UnsupportedMediaTypeError(
            "Video formats are reserved for a future phase and are not supported yet."
        )

    expected_format = ALLOWED_EXTENSION_TO_FORMAT.get(ext)
    if expected_format is None:
        raise UnsupportedMediaTypeError(
            "Unsupported file extension. Supported formats: JPEG, PNG, WebP."
        )

    if declared_mime is not None and declared_mime.strip():
        normalized_mime = declared_mime.split(";")[0].strip().lower()
        mime_format = ALLOWED_MIME_TO_FORMAT.get(normalized_mime)
        if mime_format is None:
            raise UnsupportedMediaTypeError(
                "Unsupported MIME type. Supported media types: image/jpeg, image/png, image/webp."
            )
        if mime_format != expected_format:
            raise UnsupportedMediaTypeError("Declared MIME type does not match the file extension.")

    return safe_name, ext, expected_format


def validate_image_file(
    file_path: Path,
    *,
    original_filename: str,
    declared_mime: str | None = None,
    max_size_bytes: int,
    max_pixels: int,
    max_dimension: int,
) -> ValidatedImageInfo:
    """Validate file existence, byte bounds, format consistency, and image integrity."""
    if not file_path.is_file():
        raise ValidationAppError("Target image file does not exist.")

    safe_name, ext, expected_format = validate_precheck_metadata(
        original_filename,
        declared_mime=declared_mime,
    )

    file_size = file_path.stat().st_size
    if file_size <= 0:
        raise ValidationAppError("Uploaded or referenced image file is empty.")
    if file_size > max_size_bytes:
        raise PayloadTooLargeError(
            "File size exceeds maximum configured upload limit.",
            details={"max_upload_size_bytes": max_size_bytes},
        )

    try:
        decoded, meta = decode_and_verify_image(
            file_path,
            max_pixels=max_pixels,
            max_dimension=max_dimension,
            apply_exif_transpose=True,
        )
        decoded.close()
    except ImageDecompressionLimitError as exc:
        raise ValidationAppError(str(exc), error_code="image_limit_exceeded") from exc
    except ImageProcessingError as exc:
        raise ValidationAppError(str(exc), error_code="corrupted_image") from exc

    if meta.format_name not in FORMAT_TO_MIME:
        raise UnsupportedMediaTypeError(
            "Decoded image format is unsupported. Supported formats: JPEG, PNG, WebP."
        )
    if meta.format_name != expected_format:
        raise UnsupportedMediaTypeError("Decoded image content does not match the file extension.")

    return ValidatedImageInfo(
        original_filename=safe_name,
        file_extension=ext,
        format_name=meta.format_name,
        mime_type=FORMAT_TO_MIME[meta.format_name],
        file_size_bytes=file_size,
        width=meta.width,
        height=meta.height,
        mode=meta.mode,
        channels=meta.channels,
        has_exif=meta.has_exif,
        exif_orientation=meta.exif_orientation,
    )


@dataclass(frozen=True)
class ValidatedVideoInfo:
    """Validated video container and stream metadata verified via FFprobe."""

    original_filename: str
    file_extension: str
    canonical_container: str
    mime_type: str
    probed: ProbedVideoMetadata


def validate_video_precheck_metadata(
    filename: str | None,
    declared_mime: str | None = None,
) -> tuple[str, str, str]:
    """Validate safe video filename, approved container extension, and optional MIME type."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    expected_container = ALLOWED_VIDEO_EXTENSION_TO_CONTAINER.get(ext)
    if expected_container is None:
        raise UnsupportedMediaTypeError(
            "Unsupported video extension. Supported formats: MP4, MOV, WebM, MKV."
        )

    if declared_mime is not None and declared_mime.strip():
        normalized_mime = declared_mime.split(";")[0].strip().lower()
        if normalized_mime != "application/octet-stream":
            allowed_containers = ALLOWED_VIDEO_MIME_TO_CONTAINERS.get(normalized_mime)
            if allowed_containers is None:
                raise UnsupportedMediaTypeError(
                    "Unsupported video MIME type. Supported formats: MP4, MOV, WebM, MKV."
                )
            if expected_container not in allowed_containers:
                raise UnsupportedMediaTypeError(
                    "Declared MIME type does not match the video file extension."
                )

    return safe_name, ext, expected_container


def validate_video_file(
    file_path: Path,
    *,
    original_filename: str,
    declared_mime: str | None = None,
    max_size_bytes: int,
    max_duration_ms: int,
    max_width: int,
    max_height: int,
    ffmpeg_override: str | None = None,
    ffprobe_override: str | None = None,
    timeout_seconds: int = 20,
) -> ValidatedVideoInfo:
    """Validate local video container, streams, duration, and resolution via FFprobe."""
    if not file_path.is_file():
        raise ValidationAppError("Target video file does not exist.")

    safe_name, _ext, expected_container = validate_video_precheck_metadata(
        original_filename,
        declared_mime=declared_mime,
    )

    file_size = file_path.stat().st_size
    if file_size <= 0:
        raise ValidationAppError("Uploaded or referenced video file is empty.")
    if file_size > max_size_bytes:
        raise PayloadTooLargeError(
            "Video file size exceeds maximum configured upload limit.",
            details={"max_video_upload_size_bytes": max_size_bytes},
        )

    from ml.video.ffmpeg import resolve_ffmpeg_toolchain

    try:
        toolchain = resolve_ffmpeg_toolchain(
            ffmpeg_override=ffmpeg_override,
            ffprobe_override=ffprobe_override,
        )
        probed = probe_video_file(
            file_path,
            expected_container=expected_container,
            max_size_bytes=max_size_bytes,
            max_duration_ms=max_duration_ms,
            max_width=max_width,
            max_height=max_height,
            toolchain=toolchain,
            timeout_seconds=timeout_seconds,
        )
    except VideoToolUnavailableError as exc:
        raise ValidationAppError(str(exc), error_code="video_tools_unavailable") from exc
    except VideoValidationError as exc:
        raise ValidationAppError(str(exc), error_code="invalid_video_file") from exc

    canonical_ext = f".{probed.canonical_container}"
    canonical_mime = CONTAINER_TO_CANONICAL_MIME[probed.canonical_container]
    return ValidatedVideoInfo(
        original_filename=safe_name,
        file_extension=canonical_ext,
        canonical_container=probed.canonical_container,
        mime_type=canonical_mime,
        probed=probed,
    )
