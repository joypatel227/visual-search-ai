"""Bounding-box geometry, coordinate conversions, validation, IoU, and NMS utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ml.detection.base import BoundingBox, DetectedObject


class BoundingBoxValidationError(ValueError):
    """Raised when bounding-box coordinates or dimensions are invalid."""


def _ensure_image_dims(image_width: int, image_height: int) -> None:
    if image_width <= 0 or image_height <= 0:
        raise BoundingBoxValidationError(
            f"Source image dimensions must be positive (got {image_width}x{image_height})."
        )


def _check_finite_coords(coords: Sequence[float]) -> None:
    for val in coords:
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise BoundingBoxValidationError("Bounding-box coordinates contain NaN or Infinity.")


def xywh_to_xyxy(
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[float, float, float, float]:
    """Convert top-left (x, y, width, height) to (x1, y1, x2, y2)."""
    _check_finite_coords((x, y, w, h))
    if w <= 0.0 or h <= 0.0:
        raise BoundingBoxValidationError("XYWH width and height must be positive.")
    return (float(x), float(y), float(x) + float(w), float(y) + float(h))


def normalized_to_pixel_xyxy(
    nx1: float,
    ny1: float,
    nx2: float,
    ny2: float,
    *,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert normalized [0, 1] XYXY coordinates into pixel XYXY coordinates."""
    _ensure_image_dims(image_width, image_height)
    _check_finite_coords((nx1, ny1, nx2, ny2))
    return (
        float(nx1) * float(image_width),
        float(ny1) * float(image_height),
        float(nx2) * float(image_width),
        float(ny2) * float(image_height),
    )


def map_resized_box_to_original(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    resized_width: int,
    resized_height: int,
    original_width: int,
    original_height: int,
    pad_left: float = 0.0,
    pad_top: float = 0.0,
    pad_right: float = 0.0,
    pad_bottom: float = 0.0,
) -> tuple[float, float, float, float]:
    """Map coordinates from a resized or letterboxed model canvas back to original pixels."""
    _ensure_image_dims(original_width, original_height)
    content_w = float(resized_width) - float(pad_left) - float(pad_right)
    content_h = float(resized_height) - float(pad_top) - float(pad_bottom)
    if content_w <= 0.0 or content_h <= 0.0:
        raise BoundingBoxValidationError("Letterboxed content dimensions must be positive.")
    _check_finite_coords((x1, y1, x2, y2))
    scale_x = float(original_width) / content_w
    scale_y = float(original_height) / content_h
    return (
        (float(x1) - float(pad_left)) * scale_x,
        (float(y1) - float(pad_top)) * scale_y,
        (float(x2) - float(pad_left)) * scale_x,
        (float(y2) - float(pad_top)) * scale_y,
    )


def map_box_after_exif_orientation(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    raw_width: int,
    raw_height: int,
    orientation: int,
) -> tuple[float, float, float, float, int, int]:
    """Transform pre-EXIF pixel XYXY box into post-EXIF canonical pixel space."""
    _ensure_image_dims(raw_width, raw_height)
    _check_finite_coords((x1, y1, x2, y2))
    w = float(raw_width)
    h = float(raw_height)

    if orientation == 1:
        return (x1, y1, x2, y2, raw_width, raw_height)
    if orientation == 2:  # Horizontal flip
        return (w - x2, y1, w - x1, y2, raw_width, raw_height)
    if orientation == 3:  # 180 deg
        return (w - x2, h - y2, w - x1, h - y1, raw_width, raw_height)
    if orientation == 4:  # Vertical flip
        return (x1, h - y2, x2, h - y1, raw_width, raw_height)
    if orientation == 5:  # Transpose (flip top-left to bottom-right diagonal)
        return (y1, x1, y2, x2, raw_height, raw_width)
    if orientation == 6:  # 90 deg CW (270 deg CCW)
        return (h - y2, x1, h - y1, x2, raw_height, raw_width)
    if orientation == 7:  # Transverse
        return (h - y2, w - x2, h - y1, w - x1, raw_height, raw_width)
    if orientation == 8:  # 270 deg CW (90 deg CCW)
        return (y1, w - x2, y2, w - x1, raw_height, raw_width)
    raise BoundingBoxValidationError(f"Unsupported EXIF orientation code: {orientation}.")


def clip_and_validate_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    image_width: int,
    image_height: int,
    min_width: float = 1.0,
    min_height: float = 1.0,
    min_area: float = 1.0,
    clip: bool = True,
) -> BoundingBox:
    """Validate finite non-inverted XYXY coordinates, clip optionally, and check min size."""
    _ensure_image_dims(image_width, image_height)
    _check_finite_coords((x1, y1, x2, y2))

    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    if fx2 <= fx1 or fy2 <= fy1:
        raise BoundingBoxValidationError("Bounding box is inverted or zero-sized.")

    if clip:
        fx1 = max(0.0, min(fx1, float(image_width)))
        fy1 = max(0.0, min(fy1, float(image_height)))
        fx2 = max(0.0, min(fx2, float(image_width)))
        fy2 = max(0.0, min(fy2, float(image_height)))
    elif fx1 < 0.0 or fy1 < 0.0 or fx2 > float(image_width) or fy2 > float(image_height):
        raise BoundingBoxValidationError("Bounding box lies outside image dimensions.")

    if fx2 <= fx1 or fy2 <= fy1:
        raise BoundingBoxValidationError("Bounding box is empty after clipping to image bounds.")

    box = BoundingBox(
        x1=round(fx1, 3),
        y1=round(fy1, 3),
        x2=round(fx2, 3),
        y2=round(fy2, 3),
        image_width=image_width,
        image_height=image_height,
    )
    if box.width < min_width or box.height < min_height or box.area < min_area:
        raise BoundingBoxValidationError(
            f"Region {box.width:.1f}x{box.height:.1f} (area {box.area:.1f}) is below minimum "
            f"thresholds ({min_width}x{min_height}, area {min_area})."
        )
    return box


def compute_iou(
    box_a: BoundingBox | Sequence[float], box_b: BoundingBox | Sequence[float]
) -> float:
    """Compute exact Intersection-over-Union between two XYXY boxes."""
    ax1, ay1, ax2, ay2 = box_a.as_xyxy() if isinstance(box_a, BoundingBox) else box_a[:4]
    bx1, by1, bx2, by2 = box_b.as_xyxy() if isinstance(box_b, BoundingBox) else box_b[:4]

    inter_x1 = max(float(ax1), float(bx1))
    inter_y1 = max(float(ay1), float(by1))
    inter_x2 = min(float(ax2), float(bx2))
    inter_y2 = min(float(ay2), float(by2))

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, float(ax2) - float(ax1)) * max(0.0, float(ay2) - float(ay1))
    area_b = max(0.0, float(bx2) - float(bx1)) * max(0.0, float(by2) - float(by1))
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def compute_iou_matrix(
    boxes_a: Sequence[BoundingBox | Sequence[float]],
    boxes_b: Sequence[BoundingBox | Sequence[float]],
) -> np.ndarray:
    """Compute pairwise [len(boxes_a), len(boxes_b)] IoU matrix."""
    n_a = len(boxes_a)
    n_b = len(boxes_b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float32)

    arr_a = np.asarray(
        [b.as_xyxy() if isinstance(b, BoundingBox) else b[:4] for b in boxes_a],
        dtype=np.float32,
    )
    arr_b = np.asarray(
        [b.as_xyxy() if isinstance(b, BoundingBox) else b[:4] for b in boxes_b],
        dtype=np.float32,
    )

    tl = np.maximum(arr_a[:, None, :2], arr_b[None, :, :2])
    br = np.minimum(arr_a[:, None, 2:], arr_b[None, :, 2:])
    wh = np.maximum(0.0, br - tl)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.maximum(0.0, arr_a[:, 2] - arr_a[:, 0]) * np.maximum(0.0, arr_a[:, 3] - arr_a[:, 1])
    area_b = np.maximum(0.0, arr_b[:, 2] - arr_b[:, 0]) * np.maximum(0.0, arr_b[:, 3] - arr_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def apply_class_aware_nms(
    detections: Sequence[DetectedObject],
    *,
    iou_threshold: float = 0.5,
    max_detections: int | None = None,
) -> list[DetectedObject]:
    """Suppress overlapping same-class detections ordered deterministically by confidence."""
    if iou_threshold <= 0.0 or iou_threshold > 1.0:
        raise BoundingBoxValidationError("iou_threshold must be within (0.0, 1.0].")
    if not detections:
        return []

    ordered = sorted(
        detections,
        key=lambda d: (-d.confidence, d.class_id, -d.bbox.area, d.bbox.x1, d.bbox.y1),
    )

    kept: list[DetectedObject] = []
    for cand in ordered:
        duplicate = False
        for prev in kept:
            if (
                prev.class_id == cand.class_id
                and compute_iou(prev.bbox, cand.bbox) >= iou_threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
            if max_detections is not None and len(kept) >= max_detections:
                break
    return kept


def validate_detection_outputs(
    detections: Sequence[DetectedObject],
    *,
    image_width: int,
    image_height: int,
    min_region_width: float = 8.0,
    min_region_height: float = 8.0,
    min_region_area: float = 64.0,
) -> list[DetectedObject]:
    """Filter and verify finite boxes, confidence bounds, and canonical image geometry."""
    valid: list[DetectedObject] = []
    for det in detections:
        if not (0.0 <= det.confidence <= 1.0) or not math.isfinite(det.confidence):
            continue
        if not det.class_label or not det.class_label.strip():
            continue
        try:
            clipped_box = clip_and_validate_box(
                det.bbox.x1,
                det.bbox.y1,
                det.bbox.x2,
                det.bbox.y2,
                image_width=image_width,
                image_height=image_height,
                min_width=min_region_width,
                min_height=min_region_height,
                min_area=min_region_area,
                clip=True,
            )
        except BoundingBoxValidationError:
            continue
        valid.append(
            DetectedObject(
                class_id=int(det.class_id),
                class_label=det.class_label.strip().lower(),
                confidence=round(float(det.confidence), 6),
                bbox=clipped_box,
                detector_model_id=det.detector_model_id,
                detector_revision=det.detector_revision,
            )
        )
    return valid
