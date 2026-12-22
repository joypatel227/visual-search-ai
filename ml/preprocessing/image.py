"""Reusable image preprocessing, metadata extraction, and NumPy conversion utilities."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import ExifTags, Image, ImageFile, ImageOps, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = False

FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

_ORIENTATION_TAG: int = next(
    (tag for tag, name in ExifTags.TAGS.items() if name == "Orientation"),
    274,
)


class ImageProcessingError(ValueError):
    """Raised when image decoding, verification, or preprocessing fails."""


class ImageDecompressionLimitError(ImageProcessingError):
    """Raised when an image exceeds configured pixel or dimension safety limits."""


@dataclass(frozen=True)
class ImageMetadata:
    """Extracted structural metadata for a decoded image."""

    width: int
    height: int
    format_name: str
    mime_type: str
    mode: str
    channels: int
    has_exif: bool
    exif_orientation: int | None


@dataclass(frozen=True)
class ImagePreprocessingConfig:
    """Explicit, model-agnostic image preprocessing configuration."""

    apply_exif_transpose: bool = True
    convert_rgb: bool = True
    rgba_background: tuple[int, int, int] = (255, 255, 255)
    target_size: tuple[int, int] | None = None
    resize_mode: Literal["contain", "cover"] = "contain"
    allow_upscale: bool = True
    center_crop_size: tuple[int, int] | None = None
    rescale_0_1: bool = False
    normalize_mean: tuple[float, ...] | None = None
    normalize_std: tuple[float, ...] | None = None
    output_layout: Literal["HWC", "CHW"] = "HWC"


def _extract_exif_orientation(image: Image.Image) -> tuple[bool, int | None]:
    try:
        exif = image.getexif()
    except Exception:
        return False, None
    if not exif:
        return False, None
    raw_orientation = exif.get(_ORIENTATION_TAG)
    orientation = int(raw_orientation) if isinstance(raw_orientation, int) else None
    return True, orientation


def _mode_channels(mode: str) -> int:
    return len(Image.getmodebandnames(mode))


def decode_and_verify_image(
    source: Path | bytes,
    *,
    max_pixels: int = 50_000_000,
    max_dimension: int = 16384,
    apply_exif_transpose: bool = True,
) -> tuple[Image.Image, ImageMetadata]:
    """Decode, verify integrity, guard against decompression bombs, and extract metadata."""
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            def _open_stream() -> Image.Image:
                if isinstance(source, Path):
                    return Image.open(source)
                return Image.open(io.BytesIO(source))

            # Pass 1: verify structural integrity and header dimensions
            with _open_stream() as probed:
                fmt = (probed.format or "").upper()
                raw_width, raw_height = probed.size
                if raw_width <= 0 or raw_height <= 0:
                    raise ImageProcessingError("Image has invalid non-positive dimensions.")
                if raw_width > max_dimension or raw_height > max_dimension:
                    raise ImageDecompressionLimitError(
                        "Image dimensions exceed configured maximum dimension limit."
                    )
                if raw_width * raw_height > max_pixels:
                    raise ImageDecompressionLimitError(
                        "Image pixel count exceeds configured maximum pixel limit."
                    )
                probed.verify()

            # Pass 2: full pixel decode and optional EXIF orientation correction
            with _open_stream() as decoded:
                decoded.load()
                has_exif, exif_orientation = _extract_exif_orientation(decoded)
                if apply_exif_transpose:
                    oriented = ImageOps.exif_transpose(decoded)
                    if oriented is not decoded:
                        oriented.load()
                        image_out = oriented
                    else:
                        image_out = decoded.copy()
                else:
                    image_out = decoded.copy()

            width, height = image_out.size
            if width <= 0 or height <= 0:
                image_out.close()
                raise ImageProcessingError("Decoded image has invalid dimensions.")
            if width > max_dimension or height > max_dimension or (width * height) > max_pixels:
                image_out.close()
                raise ImageDecompressionLimitError(
                    "Oriented image dimensions exceed configured safety limits."
                )

            mime_type = FORMAT_TO_MIME.get(fmt, "application/octet-stream")
            metadata = ImageMetadata(
                width=width,
                height=height,
                format_name=fmt,
                mime_type=mime_type,
                mode=image_out.mode,
                channels=_mode_channels(image_out.mode),
                has_exif=has_exif,
                exif_orientation=exif_orientation,
            )
            return image_out, metadata

    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageDecompressionLimitError(
            "Image exceeds decompression bomb pixel limits."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        if isinstance(exc, ImageProcessingError):
            raise
        raise ImageProcessingError("Image file is corrupted or cannot be decoded.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit


def convert_image_to_rgb(
    image: Image.Image,
    *,
    rgba_background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Convert RGB, grayscale, palette, or alpha images cleanly into 3-channel RGB."""
    mode = image.mode
    if mode == "RGB":
        return image.copy()

    if mode == "P":
        has_transparency = "transparency" in image.info
        converted = image.convert("RGBA" if has_transparency else "RGB")
        if converted.mode == "RGB":
            return converted
        mode = converted.mode
        image = converted

    if mode in {"RGBA", "LA", "PA"}:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, rgba_background)
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background

    return image.convert("RGB")


def resize_preserve_aspect(
    image: Image.Image,
    target_size: tuple[int, int],
    *,
    mode: Literal["contain", "cover"] = "contain",
    allow_upscale: bool = True,
) -> Image.Image:
    """Resize an image while preserving its aspect ratio."""
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ImageProcessingError("Target resize dimensions must be positive.")

    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        raise ImageProcessingError("Source image has non-positive dimensions.")

    if mode == "contain":
        scale = min(target_w / src_w, target_h / src_h)
    else:
        scale = max(target_w / src_w, target_h / src_h)

    if not allow_upscale:
        scale = min(scale, 1.0)

    new_w = max(1, round(src_w * scale))
    new_h = max(1, round(src_h * scale))
    if (new_w, new_h) == (src_w, src_h):
        return image.copy()

    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def center_crop_image(
    image: Image.Image,
    crop_size: tuple[int, int],
) -> Image.Image:
    """Center-crop an image to exact (width, height) dimensions."""
    crop_w, crop_h = crop_size
    if crop_w <= 0 or crop_h <= 0:
        raise ImageProcessingError("Center crop dimensions must be positive.")

    src_w, src_h = image.size
    if crop_w > src_w or crop_h > src_h:
        raise ImageProcessingError(
            "Center crop size exceeds image dimensions; resize before cropping."
        )

    left = (src_w - crop_w) // 2
    top = (src_h - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h))


def image_to_numpy(
    image: Image.Image,
    *,
    rescale_0_1: bool = False,
    mean: tuple[float, ...] | None = None,
    std: tuple[float, ...] | None = None,
    layout: Literal["HWC", "CHW"] = "HWC",
) -> np.ndarray:
    """Convert a Pillow image into a NumPy array with optional rescaling and normalization."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, np.newaxis]

    if rescale_0_1 or mean is not None or std is not None:
        array = array.astype(np.float32)
        if rescale_0_1:
            array = array / 255.0

    channels = array.shape[2]
    if mean is not None:
        if len(mean) != channels:
            raise ImageProcessingError("Normalization mean length does not match image channels.")
        mean_arr = np.asarray(mean, dtype=np.float32).reshape((1, 1, channels))
        array = array - mean_arr

    if std is not None:
        if len(std) != channels:
            raise ImageProcessingError("Normalization std length does not match image channels.")
        std_arr = np.asarray(std, dtype=np.float32).reshape((1, 1, channels))
        if np.any(std_arr == 0):
            raise ImageProcessingError("Normalization std values must be non-zero.")
        array = array / std_arr

    if layout == "CHW":
        array = np.transpose(array, (2, 0, 1))

    return np.ascontiguousarray(array)


def preprocess_image(
    source: Path | Image.Image,
    config: ImagePreprocessingConfig | None = None,
    *,
    max_pixels: int = 50_000_000,
    max_dimension: int = 16384,
) -> np.ndarray:
    """Apply an explicit preprocessing pipeline and return a NumPy array."""
    cfg = config or ImagePreprocessingConfig()

    owned_image: Image.Image | None = None
    if isinstance(source, Path):
        owned_image, _ = decode_and_verify_image(
            source,
            max_pixels=max_pixels,
            max_dimension=max_dimension,
            apply_exif_transpose=cfg.apply_exif_transpose,
        )
        working = owned_image
    else:
        working = ImageOps.exif_transpose(source) if cfg.apply_exif_transpose else source.copy()

    try:
        if cfg.convert_rgb:
            working = convert_image_to_rgb(working, rgba_background=cfg.rgba_background)

        if cfg.target_size is not None:
            working = resize_preserve_aspect(
                working,
                cfg.target_size,
                mode=cfg.resize_mode,
                allow_upscale=cfg.allow_upscale,
            )

        if cfg.center_crop_size is not None:
            working = center_crop_image(working, cfg.center_crop_size)

        return image_to_numpy(
            working,
            rescale_0_1=cfg.rescale_0_1,
            mean=cfg.normalize_mean,
            std=cfg.normalize_std,
            layout=cfg.output_layout,
        )
    finally:
        if owned_image is not None:
            owned_image.close()
