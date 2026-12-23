"""Lazy object-detector registry keeping detection weights out of app startup."""

from __future__ import annotations

import threading
from pathlib import Path

from backend.app.core.config import Settings
from ml.detection.base import ObjectDetector
from ml.detection.hf_detector import HFObjectDetector


class DetectorRegistry:
    """Thread-safe cache of lazily instantiated object detectors."""

    def __init__(self, settings: Settings, models_dir: Path, storage_root: Path) -> None:
        self.settings = settings
        self.models_dir = models_dir
        self.storage_root = storage_root
        self._lock = threading.RLock()
        self._detectors: dict[tuple[str, str, str, str], ObjectDetector] = {}

    def get_detector(
        self,
        *,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        device_preference: str | None = None,
        precision_preference: str | None = None,
        load_immediately: bool = False,
    ) -> ObjectDetector:
        """Return or create a configured detector without loading weights prematurely."""
        model_id = (model_identifier or self.settings.default_detector_id).strip()
        revision = (model_revision or self.settings.default_detector_revision).strip()
        device = (device_preference or self.settings.device_preference).strip().lower()
        precision = (precision_preference or self.settings.inference_precision).strip().lower()
        key = (model_id, revision, device, precision)

        with self._lock:
            detector = self._detectors.get(key)
            if detector is None:
                detector = HFObjectDetector(
                    models_dir=self.models_dir,
                    storage_root=self.storage_root,
                    model_identifier=model_id,
                    model_revision=revision,
                    device_preference=device,
                    precision_preference=precision,
                    default_confidence_threshold=self.settings.detection_confidence_threshold,
                    default_iou_threshold=self.settings.detection_iou_threshold,
                    default_max_detections=self.settings.max_detections_per_image,
                    min_region_width=float(self.settings.min_region_width),
                    min_region_height=float(self.settings.min_region_height),
                    min_region_area=float(self.settings.min_region_area),
                    rgba_background=self.settings.rgba_background_color,
                    max_image_pixels=self.settings.max_image_pixels,
                    max_image_dimension=self.settings.max_image_dimension,
                    allow_trust_remote_code=self.settings.allow_trust_remote_code,
                    strict_device=False,
                    strict_precision=(precision == "fp16"),
                )
                self._detectors[key] = detector

        if load_immediately:
            detector.load()
        return detector

    def register_detector(
        self,
        key: tuple[str, str, str, str],
        detector: ObjectDetector,
    ) -> None:
        """Register a deterministic mock or custom detector for isolated testing."""
        with self._lock:
            self._detectors[key] = detector

    def unload_all(self) -> None:
        """Unload all active detectors and free RAM cleanly on shutdown."""
        with self._lock:
            for detector in self._detectors.values():
                detector.unload()
            self._detectors.clear()
