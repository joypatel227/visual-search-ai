"""Abstract multimodal encoder contract for local vision-language inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class EncodedImageResult:
    """Normalized Float32 image embedding and inference metadata."""

    embedding: np.ndarray
    raw_norm: float
    inference_ms: float
    device: str
    precision: str


@dataclass(frozen=True)
class EncodedTextResult:
    """Normalized Float32 text embedding with explicit tokenization metadata."""

    embedding: np.ndarray
    raw_norm: float
    original_token_count: int
    used_token_count: int
    max_context_tokens: int
    was_truncated: bool
    inference_ms: float
    device: str
    precision: str


@dataclass(frozen=True)
class EncoderModelInfo:
    """Runtime model configuration, provenance, and active device metadata."""

    provider: str
    model_identifier: str
    model_revision: str
    architecture: str
    embedding_dimension: int
    max_context_tokens: int
    image_input_size: int | None
    patch_size: int | None
    preprocessing_fingerprint: str
    tokenizer_fingerprint: str
    weight_format: str | None
    artifact_bytes: int
    relative_artifact_ref: str
    loaded: bool
    device: str
    precision: str
    model_configuration: dict[str, Any] = field(default_factory=dict)
    decision_notes: list[str] = field(default_factory=list)


class MultimodalEncoder(ABC):
    """Shared contract for CLIP, SigLIP, and future dual-encoder models."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights and processors locally using offline-safe settings."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and free host/device memory cleanly."""

    @abstractmethod
    def encode_image(self, source: Path | Image.Image) -> EncodedImageResult:
        """Encode a single local image into a normalized Float32 embedding."""

    @abstractmethod
    def encode_images(self, sources: Sequence[Path | Image.Image]) -> list[EncodedImageResult]:
        """Encode a bounded batch of local images into normalized Float32 embeddings."""

    @abstractmethod
    def encode_text(
        self,
        text: str,
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> EncodedTextResult:
        """Encode a single text input into a normalized Float32 embedding."""

    @abstractmethod
    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> list[EncodedTextResult]:
        """Encode multiple text inputs into normalized Float32 embeddings."""

    @abstractmethod
    def get_model_info(self) -> EncoderModelInfo:
        """Return runtime model provenance, architecture, and execution info."""

    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Return the projected multimodal embedding dimensionality."""

    @abstractmethod
    def get_preprocessing_config(self) -> dict[str, Any]:
        """Return active model-specific image preprocessing configuration."""

    @abstractmethod
    def get_device_info(self) -> dict[str, Any]:
        """Return active execution device, precision, and decision notes."""
