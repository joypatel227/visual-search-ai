"""Abstract object detector contracts and typed detection data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class BoundingBox:
    """Canonical bounding box in original EXIF-corrected image pixel coordinates (XYXY)."""

    x1: float
    y1: float
    x2: float
    y2: float
    image_width: int
    image_height: int

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_xywh(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)

    def as_normalized_xyxy(self) -> tuple[float, float, float, float]:
        return (
            self.x1 / float(self.image_width),
            self.y1 / float(self.image_height),
            self.x2 / float(self.image_width),
            self.y2 / float(self.image_height),
        )


@dataclass(frozen=True)
class DetectedObject:
    """Validated object detection tied to canonical image coordinates and provenance."""

    class_id: int
    class_label: str
    confidence: float
    bbox: BoundingBox
    detector_model_id: str
    detector_revision: str


@dataclass(frozen=True)
class ImageDetectionResult:
    """Structured output returned by single-image or batch object detection."""

    source_width: int
    source_height: int
    detector_model_id: str
    detector_revision: str
    confidence_threshold: float
    iou_threshold: float
    max_detections: int
    inference_ms: float
    device: str
    precision: str
    detections: list[DetectedObject] = field(default_factory=list)


@dataclass(frozen=True)
class DetectorModelInfo:
    """Runtime detector configuration, checksum, and execution device metadata."""

    provider: str
    model_identifier: str
    model_revision: str
    architecture: str
    num_classes: int
    id2label: dict[int, str]
    requires_nms: bool
    closed_vocabulary: bool
    preprocessing_fingerprint: str
    weight_format: str | None
    weights_sha256: str
    artifact_bytes: int
    relative_artifact_ref: str
    license_name: str
    loaded: bool
    device: str
    precision: str
    model_configuration: dict[str, Any] = field(default_factory=dict)


class ObjectDetector(ABC):
    """Shared offline-safe contract for lightweight local object detectors."""

    @abstractmethod
    def load(self) -> None:
        """Load detector weights and image processor strictly from local artifacts."""

    @abstractmethod
    def unload(self) -> None:
        """Release detector weights and free memory cleanly."""

    @abstractmethod
    def detect_image(
        self,
        source: Path | Image.Image,
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> ImageDetectionResult:
        """Detect objects in one image and map boxes to original EXIF-oriented coordinates."""

    @abstractmethod
    def detect_batch(
        self,
        sources: Sequence[Path | Image.Image],
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> list[ImageDetectionResult]:
        """Detect objects across a bounded sequence of images."""

    @abstractmethod
    def get_model_info(self) -> DetectorModelInfo:
        """Return detector provenance, configuration, and active device metadata."""

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Return explicit threshold, size, and NMS configuration parameters."""

    @abstractmethod
    def get_device_info(self) -> dict[str, Any]:
        """Return active execution device and numerical precision metadata."""
