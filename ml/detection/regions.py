"""Canonical region cropping, context padding, RGB normalization, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ml.detection.base import BoundingBox
from ml.detection.boxes import BoundingBoxValidationError, clip_and_validate_box
from ml.preprocessing.image import convert_image_to_rgb, decode_and_verify_image


@dataclass(frozen=True)
class ExtractedRegion:
    """Validated RGB region crop and canonical geometry metadata ready for CLIP encoding."""

    image: Image.Image
    canonical_box: BoundingBox
    padded_box: BoundingBox
    padding_ratio: float
    region_fingerprint: str


def apply_context_padding(
    box: BoundingBox,
    *,
    padding_ratio: float = 0.0,
) -> BoundingBox:
    """Expand a canonical XYXY bounding box symmetrically by padding_ratio and clip to bounds."""
    if padding_ratio < 0.0 or padding_ratio > 0.5:
        raise BoundingBoxValidationError("context_padding_ratio must be within [0.0, 0.5].")
    if padding_ratio == 0.0:
        return box

    pad_w = box.width * padding_ratio
    pad_h = box.height * padding_ratio
    return clip_and_validate_box(
        box.x1 - pad_w,
        box.y1 - pad_h,
        box.x2 + pad_w,
        box.y2 + pad_h,
        image_width=box.image_width,
        image_height=box.image_height,
        min_width=1.0,
        min_height=1.0,
        min_area=1.0,
        clip=True,
    )


def compute_region_fingerprint(
    *,
    media_sha256_hash: str,
    region_type: str,
    class_id: int | None,
    class_label: str,
    bbox: BoundingBox,
) -> str:
    """Compute deterministic SHA-256 identity for a region within a media hash."""
    payload = {
        "media_sha256_hash": media_sha256_hash,
        "region_type": region_type,
        "class_id": class_id,
        "class_label": class_label.strip().lower(),
        "x1": round(bbox.x1, 3),
        "y1": round(bbox.y1, 3),
        "x2": round(bbox.x2, 3),
        "y2": round(bbox.y2, 3),
        "image_width": bbox.image_width,
        "image_height": bbox.image_height,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def extract_region_from_image(
    source_image: Image.Image,
    bbox: BoundingBox,
    *,
    media_sha256_hash: str = "",
    region_type: str = "detected",
    class_id: int | None = None,
    class_label: str = "object",
    padding_ratio: float = 0.05,
    min_width: int = 8,
    min_height: int = 8,
    rgba_background: tuple[int, int, int] = (255, 255, 255),
) -> ExtractedRegion:
    """Crop an EXIF-corrected RGB image along clipped coordinates without modifying the source."""
    rgb_source = convert_image_to_rgb(source_image, rgba_background=rgba_background)
    img_w, img_h = rgb_source.size
    canonical = clip_and_validate_box(
        bbox.x1,
        bbox.y1,
        bbox.x2,
        bbox.y2,
        image_width=img_w,
        image_height=img_h,
        min_width=float(min_width),
        min_height=float(min_height),
        min_area=float(min_width * min_height),
        clip=True,
    )
    padded = apply_context_padding(canonical, padding_ratio=padding_ratio)

    ix1 = max(0, min(img_w - 1, round(padded.x1)))
    iy1 = max(0, min(img_h - 1, round(padded.y1)))
    ix2 = max(ix1 + 1, min(img_w, round(padded.x2)))
    iy2 = max(iy1 + 1, min(img_h, round(padded.y2)))

    if (ix2 - ix1) < min_width or (iy2 - iy1) < min_height:
        raise BoundingBoxValidationError(
            f"Rounded crop {ix2 - ix1}x{iy2 - iy1} is smaller than {min_width}x{min_height}."
        )

    cropped = rgb_source.crop((ix1, iy1, ix2, iy2))
    fingerprint = compute_region_fingerprint(
        media_sha256_hash=media_sha256_hash,
        region_type=region_type,
        class_id=class_id,
        class_label=class_label,
        bbox=canonical,
    )
    return ExtractedRegion(
        image=cropped,
        canonical_box=canonical,
        padded_box=padded,
        padding_ratio=padding_ratio,
        region_fingerprint=fingerprint,
    )


def extract_region_from_path(
    image_path: Path,
    bbox: BoundingBox,
    *,
    media_sha256_hash: str = "",
    region_type: str = "detected",
    class_id: int | None = None,
    class_label: str = "object",
    padding_ratio: float = 0.05,
    min_width: int = 8,
    min_height: int = 8,
    max_pixels: int = 50_000_000,
    max_dimension: int = 16384,
    rgba_background: tuple[int, int, int] = (255, 255, 255),
) -> ExtractedRegion:
    """Decode an original image path safely with EXIF orientation and extract a region crop."""
    decoded, _meta = decode_and_verify_image(
        image_path,
        max_pixels=max_pixels,
        max_dimension=max_dimension,
        apply_exif_transpose=True,
    )
    try:
        return extract_region_from_image(
            decoded,
            bbox,
            media_sha256_hash=media_sha256_hash,
            region_type=region_type,
            class_id=class_id,
            class_label=class_label,
            padding_ratio=padding_ratio,
            min_width=min_width,
            min_height=min_height,
            rgba_background=rgba_background,
        )
    finally:
        decoded.close()
