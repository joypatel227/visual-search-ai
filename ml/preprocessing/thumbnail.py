"""Lightweight aspect-ratio-preserving thumbnail generation utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from ml.preprocessing.image import (
    ImageProcessingError,
    convert_image_to_rgb,
    decode_and_verify_image,
)


class ThumbnailGenerationError(RuntimeError):
    """Raised when thumbnail generation or atomic persistence fails."""


@dataclass(frozen=True)
class ThumbnailConfig:
    """Configuration controlling generated thumbnail bounds and compression."""

    max_width: int = 384
    max_height: int = 384
    quality: int = 85
    output_format: Literal["WEBP", "JPEG"] = "WEBP"
    rgba_background: tuple[int, int, int] = (255, 255, 255)


def thumbnail_extension(output_format: Literal["WEBP", "JPEG"]) -> str:
    """Return canonical lowercase file extension for thumbnail format."""
    return ".webp" if output_format.upper() == "WEBP" else ".jpg"


def generate_thumbnail(
    source_path: Path,
    destination_path: Path,
    config: ThumbnailConfig | None = None,
    *,
    max_pixels: int = 50_000_000,
    max_dimension: int = 16384,
) -> tuple[int, int]:
    """Generate an EXIF-corrected, aspect-preserving thumbnail without upscaling.

    Writes atomically via a temporary sibling file so failed runs leave no partial artifact.
    Returns the final ``(width, height)`` of the thumbnail.
    """
    cfg = config or ThumbnailConfig()
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination_path.with_name(f".tmp_{destination_path.name}")

    decoded: Image.Image | None = None
    rgb_image: Image.Image | None = None
    try:
        decoded, _ = decode_and_verify_image(
            source_path,
            max_pixels=max_pixels,
            max_dimension=max_dimension,
            apply_exif_transpose=True,
        )
        rgb_image = convert_image_to_rgb(decoded, rgba_background=cfg.rgba_background)
        # Pillow thumbnail() preserves aspect ratio and never upscales smaller images.
        rgb_image.thumbnail(
            (cfg.max_width, cfg.max_height),
            Image.Resampling.LANCZOS,
        )
        save_kwargs: dict[str, object] = {
            "format": cfg.output_format,
            "quality": cfg.quality,
        }
        if cfg.output_format == "JPEG":
            save_kwargs["optimize"] = True
        elif cfg.output_format == "WEBP":
            save_kwargs["method"] = 4

        rgb_image.save(temp_path, **save_kwargs)
        os.replace(temp_path, destination_path)
        return rgb_image.size
    except (ImageProcessingError, OSError, ValueError) as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise ThumbnailGenerationError("Failed to generate media thumbnail.") from exc
    finally:
        if rgb_image is not None:
            rgb_image.close()
        if decoded is not None:
            decoded.close()

