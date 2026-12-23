"""Unit tests for bounding-box geometry, EXIF mapping, IoU, NMS, and region extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.detection.base import BoundingBox, DetectedObject
from ml.detection.boxes import (
    BoundingBoxValidationError,
    apply_class_aware_nms,
    clip_and_validate_box,
    compute_iou,
    compute_iou_matrix,
    map_box_after_exif_orientation,
    map_resized_box_to_original,
    normalized_to_pixel_xyxy,
    validate_detection_outputs,
    xywh_to_xyxy,
)
from ml.detection.regions import (
    apply_context_padding,
    compute_region_fingerprint,
    extract_region_from_image,
    extract_region_from_path,
)


def test_box_conversions_clipping_and_invalid_rejections() -> None:
    """Verify XYWH, normalized->pixel, resized/letterbox unmapping, clipping, and validation."""
    assert xywh_to_xyxy(10.0, 20.0, 30.0, 40.0) == (10.0, 20.0, 40.0, 60.0)
    assert normalized_to_pixel_xyxy(0.1, 0.2, 0.5, 0.8, image_width=100, image_height=200) == (
        10.0,
        40.0,
        50.0,
        160.0,
    )

    # Letterbox canvas 640x640 with 80px vertical padding for 800x600 (scale 0.8 -> 640x480)
    mapped = map_resized_box_to_original(
        64.0,
        80.0 + 48.0,
        640.0,
        80.0 + 480.0,
        resized_width=640,
        resized_height=640,
        original_width=800,
        original_height=600,
        pad_top=80.0,
        pad_bottom=80.0,
    )
    assert mapped == pytest.approx((80.0, 60.0, 800.0, 600.0), abs=1e-4)

    clipped = clip_and_validate_box(
        -15.0,
        10.0,
        120.0,
        250.0,
        image_width=100,
        image_height=200,
        min_width=8.0,
        min_height=8.0,
        min_area=64.0,
    )
    assert clipped.as_xyxy() == (0.0, 10.0, 100.0, 200.0)

    with pytest.raises(BoundingBoxValidationError):
        clip_and_validate_box(50.0, 10.0, 20.0, 90.0, image_width=100, image_height=100)
    with pytest.raises(BoundingBoxValidationError):
        clip_and_validate_box(float("nan"), 10.0, 40.0, 50.0, image_width=100, image_height=100)
    with pytest.raises(BoundingBoxValidationError):
        clip_and_validate_box(
            0.0,
            0.0,
            3.0,
            3.0,
            image_width=100,
            image_height=100,
            min_width=8.0,
            min_height=8.0,
        )


def test_iou_matrix_and_class_aware_nms() -> None:
    """Verify exact IoU calculation, pairwise matrix, and class-aware NMS deduplication."""
    b1 = BoundingBox(0.0, 0.0, 100.0, 100.0, 200, 200)
    b2 = BoundingBox(50.0, 0.0, 150.0, 100.0, 200, 200)
    # intersection=50*100=5000, union=10000+10000-5000=15000 -> 1/3
    assert compute_iou(b1, b2) == pytest.approx(1.0 / 3.0, abs=1e-6)
    mat = compute_iou_matrix([b1], [b1, b2])
    assert mat.shape == (1, 2)
    assert mat[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert mat[0, 1] == pytest.approx(1.0 / 3.0, abs=1e-6)

    d_high = DetectedObject(0, "car", 0.92, b1, "det", "r1")
    d_dup = DetectedObject(
        0,
        "car",
        0.75,
        BoundingBox(10.0, 0.0, 110.0, 100.0, 200, 200),
        "det",
        "r1",
    )  # IoU = 90/110 = 0.818 >= 0.50 -> suppressed
    d_other_cls = DetectedObject(1, "truck", 0.80, b1, "det", "r1")

    kept = apply_class_aware_nms([d_dup, d_other_cls, d_high], iou_threshold=0.50)
    assert [(d.class_label, d.confidence) for d in kept] == [("car", 0.92), ("truck", 0.80)]

    invalid_det = DetectedObject(0, "car", 1.5, b1, "det", "r1")
    assert validate_detection_outputs([d_high, invalid_det], image_width=200, image_height=200) == [
        d_high
    ]


def test_exif_orientation_box_mapping_and_region_crop_extraction(tmp_path: Path) -> None:
    """Verify EXIF rotation aligns pixel coordinates with decoded region crops cleanly."""
    # Store rotated 90 deg CCW (raw 80x120) with EXIF Orientation=6 (rotate 90 CW on decode)
    img_raw = Image.new("RGB", (80, 120), color=(240, 240, 240))
    exif_bytes = img_raw.getexif()
    exif_bytes[274] = 6  # Orientation = 6
    ImageDraw.Draw(img_raw).rectangle((20, 10, 60, 50), fill=(210, 30, 30))
    exif_path = tmp_path / "exif_rot6.jpg"
    img_raw.save(exif_path, format="JPEG", exif=exif_bytes)

    nx1, ny1, nx2, ny2, cw, ch = map_box_after_exif_orientation(
        20.0,
        10.0,
        60.0,
        50.0,
        raw_width=80,
        raw_height=120,
        orientation=6,
    )
    assert (cw, ch) == (120, 80)

    ext = extract_region_from_path(
        exif_path,
        BoundingBox(nx1, ny1, nx2, ny2, cw, ch),
        media_sha256_hash="a" * 64,
        region_type="detected",
        class_id=0,
        class_label="marker",
        padding_ratio=0.0,
        min_width=10,
        min_height=10,
    )
    try:
        arr = np.asarray(ext.image)
        assert arr.mean(axis=(0, 1))[0] > 170  # Dominant red inside extracted canonical box!
    finally:
        ext.image.close()

    # Alpha PNG compositing & padding boundary clipping + deterministic fingerprint
    rgba = Image.new("RGBA", (100, 100), color=(0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle((0, 0, 30, 30), fill=(20, 40, 220, 255))
    box = BoundingBox(0.0, 0.0, 30.0, 30.0, 100, 100)
    padded = apply_context_padding(box, padding_ratio=0.10)
    assert padded.x1 == 0.0 and padded.x2 == 33.0
    reg = extract_region_from_image(rgba, box, media_sha256_hash="b" * 64, padding_ratio=0.05)
    try:
        assert reg.image.mode == "RGB"
        fp2 = compute_region_fingerprint(
            media_sha256_hash="b" * 64,
            region_type="detected",
            class_id=None,
            class_label="object",
            bbox=box,
        )
        assert reg.region_fingerprint == fp2
    finally:
        reg.image.close()
