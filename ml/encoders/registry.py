"""Lazy encoder lifecycle registry keeping heavy models out of app startup."""

from __future__ import annotations

import threading
from pathlib import Path

from backend.app.core.config import Settings
from ml.encoders.base import MultimodalEncoder
from ml.encoders.clip_encoder import CLIPMultimodalEncoder


class EncoderRegistry:
    """Thread-safe cache of lazily instantiated multimodal encoders."""

    def __init__(self, settings: Settings, models_dir: Path, storage_root: Path) -> None:
        self.settings = settings
        self.models_dir = models_dir
        self.storage_root = storage_root
        self._lock = threading.RLock()
        self._encoders: dict[tuple[str, str, str, str], MultimodalEncoder] = {}

    def get_encoder(
        self,
        *,
        model_identifier: str | None = None,
        model_revision: str | None = None,
        device_preference: str | None = None,
        precision_preference: str | None = None,
        load_immediately: bool = False,
    ) -> MultimodalEncoder:
        """Return or create an encoder instance without loading until needed."""
        model_id = (model_identifier or self.settings.default_model_id).strip()
        revision = (model_revision or self.settings.default_model_revision).strip()
        device = (device_preference or self.settings.device_preference).strip().lower()
        precision = (precision_preference or self.settings.inference_precision).strip().lower()
        key = (model_id, revision, device, precision)

        with self._lock:
            encoder = self._encoders.get(key)
            if encoder is None:
                encoder = CLIPMultimodalEncoder(
                    models_dir=self.models_dir,
                    storage_root=self.storage_root,
                    model_identifier=model_id,
                    model_revision=revision,
                    device_preference=device,
                    precision_preference=precision,
                    rgba_background=self.settings.rgba_background_color,
                    max_image_pixels=self.settings.max_image_pixels,
                    max_image_dimension=self.settings.max_image_dimension,
                    allow_trust_remote_code=self.settings.allow_trust_remote_code,
                    strict_device=False,
                    strict_precision=(precision == "fp16"),
                )
                self._encoders[key] = encoder

        if load_immediately:
            encoder.load()
        return encoder

    def register_encoder(
        self,
        key: tuple[str, str, str, str],
        encoder: MultimodalEncoder,
    ) -> None:
        """Inject a deterministic mock or custom encoder for testing."""
        with self._lock:
            self._encoders[key] = encoder

    def unload_all(self) -> None:
        """Unload all cached encoders cleanly on shutdown."""
        with self._lock:
            for encoder in self._encoders.values():
                encoder.unload()
            self._encoders.clear()
