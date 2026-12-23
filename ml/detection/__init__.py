"""Modular local object detection, bounding-box processing, and region extraction."""

from ml.detection.base import (
    BoundingBox,
    DetectedObject,
    DetectorModelInfo,
    ImageDetectionResult,
    ObjectDetector,
)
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
from ml.detection.hf_detector import HFObjectDetector
from ml.detection.model_manager import (
    APPROVED_DETECTORS,
    ApprovedDetectorSpec,
    LocalDetectorStatus,
    download_approved_detector,
    get_approved_detector_spec,
    inspect_local_detector_artifacts,
    require_local_detector_artifacts,
)
from ml.detection.regions import (
    ExtractedRegion,
    apply_context_padding,
    compute_region_fingerprint,
    extract_region_from_image,
    extract_region_from_path,
)
from ml.detection.registry import DetectorRegistry

__all__ = [
    "APPROVED_DETECTORS",
    "ApprovedDetectorSpec",
    "BoundingBox",
    "BoundingBoxValidationError",
    "DetectedObject",
    "DetectorModelInfo",
    "DetectorRegistry",
    "ExtractedRegion",
    "HFObjectDetector",
    "ImageDetectionResult",
    "LocalDetectorStatus",
    "ObjectDetector",
    "apply_class_aware_nms",
    "apply_context_padding",
    "clip_and_validate_box",
    "compute_iou",
    "compute_iou_matrix",
    "compute_region_fingerprint",
    "download_approved_detector",
    "extract_region_from_image",
    "extract_region_from_path",
    "get_approved_detector_spec",
    "inspect_local_detector_artifacts",
    "map_box_after_exif_orientation",
    "map_resized_box_to_original",
    "normalized_to_pixel_xyxy",
    "require_local_detector_artifacts",
    "validate_detection_outputs",
    "xywh_to_xyxy",
]
