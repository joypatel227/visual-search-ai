"""Offline-safe Hugging Face lightweight object detectors (RT-DETR R18vd & YOLOS-Tiny)."""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from backend.app.core.exceptions import (
    InferenceExecutionError,
    ValidationAppError,
)
from backend.app.core.hardware import InferenceDeviceSelection, resolve_inference_execution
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
)
from ml.detection.model_manager import (
    LocalDetectorStatus,
    inspect_local_detector_artifacts,
    require_local_detector_artifacts,
)
from ml.encoders.model_manager import configure_hf_environment
from ml.preprocessing.image import (
    ImageDecompressionLimitError,
    ImageProcessingError,
    convert_image_to_rgb,
    decode_and_verify_image,
)


class HFObjectDetector(ObjectDetector):
    """Pure-PIL local object detector backed by Transformers RT-DETR or YOLOS models."""

    def __init__(
        self,
        *,
        models_dir: Path,
        storage_root: Path | None = None,
        model_identifier: str = "PekingU/rtdetr_r18vd",
        model_revision: str = "ac77a11ff0170a41b771c03264987f8ce2b0d753",
        device_preference: str = "auto",
        precision_preference: str = "auto",
        default_confidence_threshold: float = 0.45,
        default_iou_threshold: float = 0.50,
        default_max_detections: int = 25,
        min_region_width: float = 12.0,
        min_region_height: float = 12.0,
        min_region_area: float = 144.0,
        rgba_background: tuple[int, int, int] = (255, 255, 255),
        max_image_pixels: int = 50_000_000,
        max_image_dimension: int = 16384,
        allow_trust_remote_code: bool = False,
        strict_device: bool = False,
        strict_precision: bool = True,
    ) -> None:
        if allow_trust_remote_code:
            raise ValidationAppError(
                "trust_remote_code execution is disabled by local security policy."
            )
        self.models_dir = models_dir
        self.storage_root = storage_root or models_dir.parent
        self.model_identifier = model_identifier
        self.model_revision = model_revision
        self.device_preference = device_preference
        self.precision_preference = precision_preference
        self.default_confidence_threshold = default_confidence_threshold
        self.default_iou_threshold = default_iou_threshold
        self.default_max_detections = default_max_detections
        self.min_region_width = min_region_width
        self.min_region_height = min_region_height
        self.min_region_area = min_region_area
        self.rgba_background = rgba_background
        self.max_image_pixels = max_image_pixels
        self.max_image_dimension = max_image_dimension
        self.strict_device = strict_device
        self.strict_precision = strict_precision

        self._lock = threading.RLock()
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._artifact_status: LocalDetectorStatus | None = None
        self._device_selection: InferenceDeviceSelection | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None or self._processor is None:
            self.load()

    def load(self) -> None:
        """Load detector weights strictly from local Safetensors/configs in eval mode."""
        with self._lock:
            if self._model is not None:
                return

            status = require_local_detector_artifacts(
                self.models_dir,
                self.model_identifier,
                self.model_revision,
                storage_root=self.storage_root,
            )
            configure_hf_environment(self.models_dir, offline_mode=True)

            import torch
            from transformers import (
                RTDetrForObjectDetection,
                RTDetrImageProcessorPil,
                YolosForObjectDetection,
                YolosImageProcessorPil,
            )

            try:
                selection = resolve_inference_execution(
                    self.device_preference,
                    self.precision_preference,
                    strict_device=self.strict_device,
                    strict_precision=self.strict_precision,
                )
            except ValueError as exc:
                raise ValidationAppError(str(exc), error_code="unsupported_execution") from exc

            try:
                use_safetensors = status.weight_format == "safetensors"
                if status.architecture == "RTDetrForObjectDetection":
                    processor = RTDetrImageProcessorPil.from_pretrained(
                        str(status.local_dir),
                        local_files_only=True,
                    )
                    model = RTDetrForObjectDetection.from_pretrained(
                        str(status.local_dir),
                        local_files_only=True,
                        trust_remote_code=False,
                        use_safetensors=use_safetensors,
                    )
                elif status.architecture == "YolosForObjectDetection":
                    processor = YolosImageProcessorPil.from_pretrained(
                        str(status.local_dir),
                        local_files_only=True,
                    )
                    model = YolosForObjectDetection.from_pretrained(
                        str(status.local_dir),
                        local_files_only=True,
                        trust_remote_code=False,
                        use_safetensors=use_safetensors,
                    )
                else:
                    raise InferenceExecutionError(
                        f"Unsupported detector architecture: {status.architecture}",
                        error_code="model_loading_error",
                    )

                model.eval()
                target_dtype = (
                    torch.float16 if selection.selected_precision == "fp16" else torch.float32
                )
                model = model.to(device=torch.device(selection.selected_device), dtype=target_dtype)

                self._torch = torch
                self._model = model
                self._processor = processor
                self._artifact_status = status
                self._device_selection = selection
            except Exception as exc:
                if isinstance(exc, InferenceExecutionError):
                    raise
                raise InferenceExecutionError(
                    f"Failed to load local detector '{self.model_identifier}': {exc}",
                    error_code="model_loading_error",
                ) from exc

    def unload(self) -> None:
        """Unload model weights and release memory cleanly."""
        with self._lock:
            self._model = None
            self._processor = None
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
            gc.collect()

    def _prepare_rgb_image(self, source: Path | Image.Image) -> Image.Image:
        if isinstance(source, Path):
            decoded, _meta = decode_and_verify_image(
                source,
                max_pixels=self.max_image_pixels,
                max_dimension=self.max_image_dimension,
                apply_exif_transpose=True,
            )
            try:
                return convert_image_to_rgb(decoded, rgba_background=self.rgba_background)
            finally:
                decoded.close()
        return convert_image_to_rgb(source, rgba_background=self.rgba_background)

    def _validate_thresholds(
        self,
        confidence_threshold: float | None,
        iou_threshold: float | None,
        max_detections: int | None,
    ) -> tuple[float, float, int]:
        conf = (
            self.default_confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        iou = self.default_iou_threshold if iou_threshold is None else float(iou_threshold)
        max_det = self.default_max_detections if max_detections is None else int(max_detections)
        if not (0.0 < conf < 1.0):
            raise ValidationAppError("confidence_threshold must be strictly within (0.0, 1.0).")
        if not (0.0 < iou <= 1.0):
            raise ValidationAppError("iou_threshold must be within (0.0, 1.0].")
        if max_det < 1 or max_det > 200:
            raise ValidationAppError("max_detections must be between 1 and 200.")
        return conf, iou, max_det

    def detect_image(
        self,
        source: Path | Image.Image,
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> ImageDetectionResult:
        return self.detect_batch(
            [source],
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )[0]

    def detect_batch(
        self,
        sources: Sequence[Path | Image.Image],
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> list[ImageDetectionResult]:
        if not sources:
            return []
        conf, iou, max_det = self._validate_thresholds(
            confidence_threshold,
            iou_threshold,
            max_detections,
        )

        prepared_images: list[Image.Image] = []
        try:
            for src in sources:
                try:
                    prepared_images.append(self._prepare_rgb_image(src))
                except (ImageProcessingError, ImageDecompressionLimitError) as exc:
                    raise ValidationAppError(str(exc)) from exc

            with self._lock:
                self._ensure_loaded()
                assert self._torch is not None
                assert self._model is not None
                assert self._processor is not None
                assert self._artifact_status is not None
                assert self._device_selection is not None

                torch = self._torch
                status = self._artifact_status
                sel = self._device_selection

                target_sizes = torch.tensor(
                    [[img.height, img.width] for img in prepared_images],
                    dtype=torch.long,
                )
                inputs = self._processor(images=prepared_images, return_tensors="pt")
                moved_inputs = {
                    k: (
                        v.to(
                            device=torch.device(sel.selected_device),
                            dtype=(
                                torch.float16
                                if sel.selected_precision == "fp16"
                                and sel.selected_device == "cuda"
                                and v.is_floating_point()
                                else v.dtype
                            ),
                        )
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in inputs.items()
                }

                start = time.perf_counter()
                with torch.inference_mode():
                    outputs = self._model(**moved_inputs)
                if sel.selected_device == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_ms = (time.perf_counter() - start) * 1000.0
                per_image_ms = batch_ms / float(len(prepared_images))

                post_processed = self._processor.post_process_object_detection(
                    outputs,
                    threshold=conf,
                    target_sizes=target_sizes.to(outputs.pred_boxes.device),
                )

                results: list[ImageDetectionResult] = []
                for img, raw_out in zip(prepared_images, post_processed, strict=True):
                    scores_list = raw_out["scores"].detach().cpu().tolist()
                    labels_list = raw_out["labels"].detach().cpu().tolist()
                    boxes_list = raw_out["boxes"].detach().cpu().tolist()

                    candidates: list[DetectedObject] = []
                    for score_val, label_id_val, box_coords in zip(
                        scores_list,
                        labels_list,
                        boxes_list,
                        strict=True,
                    ):
                        class_id = int(label_id_val)
                        label_name = status.id2label.get(class_id)
                        if not label_name or label_name == "n/a":
                            label_name = (
                                str(self._model.config.id2label.get(class_id, f"class_{class_id}"))
                                .strip()
                                .lower()
                            )
                            if label_name == "n/a":
                                continue
                        try:
                            bbox: BoundingBox = clip_and_validate_box(
                                float(box_coords[0]),
                                float(box_coords[1]),
                                float(box_coords[2]),
                                float(box_coords[3]),
                                image_width=img.width,
                                image_height=img.height,
                                min_width=self.min_region_width,
                                min_height=self.min_region_height,
                                min_area=self.min_region_area,
                                clip=True,
                            )
                        except BoundingBoxValidationError:
                            continue

                        candidates.append(
                            DetectedObject(
                                class_id=class_id,
                                class_label=label_name,
                                confidence=round(float(score_val), 6),
                                bbox=bbox,
                                detector_model_id=status.model_identifier,
                                detector_revision=status.model_revision,
                            )
                        )

                    if status.requires_nms:
                        filtered = apply_class_aware_nms(
                            candidates,
                            iou_threshold=iou,
                            max_detections=max_det,
                        )
                    else:
                        filtered = sorted(
                            candidates,
                            key=lambda d: (-d.confidence, d.class_id, -d.bbox.area),
                        )[:max_det]

                    results.append(
                        ImageDetectionResult(
                            source_width=img.width,
                            source_height=img.height,
                            detector_model_id=status.model_identifier,
                            detector_revision=status.model_revision,
                            confidence_threshold=conf,
                            iou_threshold=iou,
                            max_detections=max_det,
                            inference_ms=round(per_image_ms, 3),
                            device=sel.selected_device,
                            precision=sel.selected_precision,
                            detections=filtered,
                        )
                    )
                return results
        finally:
            for img in prepared_images:
                img.close()

    def get_model_info(self) -> DetectorModelInfo:
        status = self._artifact_status or inspect_local_detector_artifacts(
            self.models_dir,
            self.model_identifier,
            self.model_revision,
            storage_root=self.storage_root,
        )
        device = self._device_selection.selected_device if self._device_selection else "cpu"
        precision = self._device_selection.selected_precision if self._device_selection else "fp32"
        return DetectorModelInfo(
            provider=status.provider,
            model_identifier=status.model_identifier,
            model_revision=status.model_revision,
            architecture=status.architecture,
            num_classes=status.num_classes,
            id2label=status.id2label,
            requires_nms=status.requires_nms,
            closed_vocabulary=status.closed_vocabulary,
            preprocessing_fingerprint=status.preprocessing_fingerprint,
            weight_format=status.weight_format,
            weights_sha256=status.weights_sha256,
            artifact_bytes=status.artifact_bytes,
            relative_artifact_ref=status.relative_artifact_ref,
            license_name=status.license_name,
            loaded=self._model is not None,
            device=device,
            precision=precision,
            model_configuration=status.model_configuration,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "model_identifier": self.model_identifier,
            "model_revision": self.model_revision,
            "default_confidence_threshold": self.default_confidence_threshold,
            "default_iou_threshold": self.default_iou_threshold,
            "default_max_detections": self.default_max_detections,
            "min_region_width": self.min_region_width,
            "min_region_height": self.min_region_height,
            "min_region_area": self.min_region_area,
        }

    def get_device_info(self) -> dict[str, Any]:
        sel = self._device_selection
        return {
            "device_preference": self.device_preference,
            "precision_preference": self.precision_preference,
            "selected_device": sel.selected_device if sel else None,
            "selected_precision": sel.selected_precision if sel else None,
            "loaded": self._model is not None,
        }
