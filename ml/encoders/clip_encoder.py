"""Local OpenAI CLIP ViT-B/32 encoder using PyTorch and Hugging Face Transformers."""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.app.core.exceptions import (
    InferenceExecutionError,
    ValidationAppError,
)
from backend.app.core.hardware import InferenceDeviceSelection, resolve_inference_execution
from ml.embeddings.math import l2_norm, l2_normalize
from ml.encoders.base import (
    EncodedImageResult,
    EncodedTextResult,
    EncoderModelInfo,
    MultimodalEncoder,
)
from ml.encoders.model_manager import (
    LocalModelStatus,
    configure_hf_environment,
    get_approved_model_spec,
    inspect_local_artifacts,
    require_local_artifacts,
)
from ml.preprocessing.image import (
    ImageDecompressionLimitError,
    ImageProcessingError,
    convert_image_to_rgb,
    decode_and_verify_image,
)


def extract_projected_tensor(outputs: Any, *, torch_module: Any) -> Any:
    """Extract projected feature tensor across Transformers 4.x and 5.x outputs.

    In Transformers 5.x, ``CLIPModel.get_image_features`` and ``get_text_features``
    return a ``BaseModelOutputWithPooling`` where ``pooler_output`` holds the
    projected embedding, while Transformers 4.x returns a raw ``torch.Tensor``.
    """
    if isinstance(outputs, torch_module.Tensor):
        return outputs

    pooler_output = getattr(outputs, "pooler_output", None)
    if isinstance(pooler_output, torch_module.Tensor):
        return pooler_output

    if isinstance(outputs, (tuple, list)):
        if len(outputs) > 1 and isinstance(outputs[1], torch_module.Tensor):
            return outputs[1]
        if len(outputs) == 1 and isinstance(outputs[0], torch_module.Tensor):
            return outputs[0]

    raise InferenceExecutionError(
        f"Unsupported CLIP feature output container: {type(outputs).__name__}."
    )


class CLIPMultimodalEncoder(MultimodalEncoder):
    """Offline-capable OpenAI CLIP ViT-B/32 encoder using local model artifacts."""

    def __init__(
        self,
        *,
        models_dir: Path,
        storage_root: Path | None = None,
        model_identifier: str = "openai/clip-vit-base-patch32",
        model_revision: str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        device_preference: str = "auto",
        precision_preference: str = "auto",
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
        self.rgba_background = rgba_background
        self.max_image_pixels = max_image_pixels
        self.max_image_dimension = max_image_dimension
        self.strict_device = strict_device
        self.strict_precision = strict_precision

        self._lock = threading.RLock()
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._artifact_status: LocalModelStatus | None = None
        self._device_selection: InferenceDeviceSelection | None = None
        self._embedding_dim: int | None = None
        self._max_context_tokens: int | None = None
        self._image_input_size: int | None = None
        self._patch_size: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None or self._processor is None or self._tokenizer is None:
            self.load()

    def load(self) -> None:
        """Validate local artifacts and load CLIP weights in eval mode offline."""
        with self._lock:
            if self._model is not None:
                return

            status = require_local_artifacts(
                self.models_dir,
                self.model_identifier,
                self.model_revision,
                storage_root=self.storage_root,
            )
            configure_hf_environment(self.models_dir, offline_mode=True)

            import torch
            from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

            try:
                selection = resolve_inference_execution(
                    self.device_preference,
                    self.precision_preference,
                    strict_device=self.strict_device,
                    strict_precision=self.strict_precision,
                )
            except ValueError as exc:
                raise ValidationAppError(str(exc), error_code="unsupported_execution") from exc

            use_safetensors = status.weight_format == "safetensors"
            target_dtype = (
                torch.float16 if selection.selected_precision == "fp16" else torch.float32
            )

            spec = get_approved_model_spec(self.model_identifier)
            is_siglip = spec.model_family in {"SigLIP", "SigLIP2"}
            if is_siglip:
                processor = AutoProcessor.from_pretrained(
                    str(status.local_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                )
                model = AutoModel.from_pretrained(
                    str(status.local_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=use_safetensors,
                )
            else:
                processor = CLIPProcessor.from_pretrained(
                    str(status.local_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                )
                model = CLIPModel.from_pretrained(
                    str(status.local_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=use_safetensors,
                )
            model.eval()
            model.to(device=torch.device(selection.selected_device), dtype=target_dtype)

            cfg = model.config
            vision_cfg = getattr(cfg, "vision_config", None)
            text_cfg = getattr(cfg, "text_config", None)

            self._torch = torch
            self._model = model
            self._processor = processor
            self._tokenizer = processor.tokenizer
            self._artifact_status = status
            self._device_selection = selection
            proj_dim = getattr(cfg, "projection_dim", None) or getattr(
                text_cfg, "hidden_size", spec.expected_embedding_dim
            )
            self._embedding_dim = int(proj_dim)
            self._image_input_size = (
                int(vision_cfg.image_size) if getattr(vision_cfg, "image_size", None) else None
            )
            self._patch_size = (
                int(vision_cfg.patch_size) if getattr(vision_cfg, "patch_size", None) else None
            )
            text_ctx = getattr(text_cfg, "max_position_embeddings", None)
            tok_ctx = getattr(self._tokenizer, "model_max_length", None)
            if isinstance(text_ctx, int) and text_ctx > 0:
                self._max_context_tokens = text_ctx
            elif isinstance(tok_ctx, int) and 0 < tok_ctx < 100_000:
                self._max_context_tokens = tok_ctx
            else:
                self._max_context_tokens = 77

    def unload(self) -> None:
        """Release model weights and reclaim host/CUDA memory."""
        with self._lock:
            was_cuda = (
                self._device_selection is not None
                and self._device_selection.selected_device == "cuda"
            )
            self._model = None
            self._processor = None
            self._tokenizer = None
            gc.collect()
            if was_cuda and self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()

    def _synchronize_if_cuda(self) -> None:
        if (
            self._torch is not None
            and self._device_selection is not None
            and self._device_selection.selected_device == "cuda"
            and self._torch.cuda.is_available()
        ):
            self._torch.cuda.synchronize()

    def _prepare_rgb_image(self, source: Path | Image.Image) -> tuple[Image.Image, bool]:
        """Decode (if path), apply EXIF correction, and convert RGBA/grayscale to RGB."""
        if isinstance(source, Path):
            try:
                decoded, _ = decode_and_verify_image(
                    source,
                    max_pixels=self.max_image_pixels,
                    max_dimension=self.max_image_dimension,
                    apply_exif_transpose=True,
                )
            except (ImageDecompressionLimitError, ImageProcessingError) as exc:
                raise ValidationAppError(str(exc), error_code="invalid_image") from exc
            try:
                rgb = convert_image_to_rgb(decoded, rgba_background=self.rgba_background)
            finally:
                decoded.close()
            return rgb, True

        if not isinstance(source, Image.Image):
            raise ValidationAppError("Image source must be a local Path or PIL Image.")

        from PIL import ImageOps

        oriented = ImageOps.exif_transpose(source)
        try:
            rgb = convert_image_to_rgb(oriented, rgba_background=self.rgba_background)
        finally:
            if oriented is not source:
                oriented.close()
        return rgb, True

    def encode_image(self, source: Path | Image.Image) -> EncodedImageResult:
        """Encode one local image path or PIL image into a normalized Float32 vector."""
        return self.encode_images([source])[0]

    def encode_images(self, sources: Sequence[Path | Image.Image]) -> list[EncodedImageResult]:
        """Encode a bounded batch of local images into normalized Float32 embeddings."""
        if not sources:
            raise ValidationAppError("At least one image source is required for encoding.")

        with self._lock:
            self._ensure_loaded()
            assert self._torch is not None
            assert self._device_selection is not None
            torch = self._torch
            device = torch.device(self._device_selection.selected_device)
            dtype = (
                torch.float16
                if self._device_selection.selected_precision == "fp16"
                else torch.float32
            )

            prepared: list[Image.Image] = []
            try:
                for src in sources:
                    img, _owned = self._prepare_rgb_image(src)
                    prepared.append(img)

                inputs = self._processor(images=prepared, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)

                self._synchronize_if_cuda()
                started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        raw_out = self._model.get_image_features(pixel_values=pixel_values)
                        feat_tensor = extract_projected_tensor(raw_out, torch_module=torch)
                        vectors = feat_tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
                except torch.OutOfMemoryError as exc:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    raise InferenceExecutionError(
                        "Inference ran out of memory while encoding image batch.",
                        status_code=503,
                        error_code="out_of_memory",
                    ) from exc
                self._synchronize_if_cuda()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
            finally:
                for img in prepared:
                    img.close()

            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)

            norm_batch = l2_normalize(vectors)
            raw_norms = l2_norm(vectors)
            per_item_ms = round(elapsed_ms / len(sources), 3)

            results: list[EncodedImageResult] = []
            for idx in range(len(sources)):
                norm_val = (
                    float(raw_norms[idx]) if isinstance(raw_norms, np.ndarray) else float(raw_norms)
                )
                results.append(
                    EncodedImageResult(
                        embedding=np.ascontiguousarray(norm_batch[idx], dtype=np.float32),
                        raw_norm=norm_val,
                        inference_ms=per_item_ms,
                        device=self._device_selection.selected_device,
                        precision=self._device_selection.selected_precision,
                    )
                )
            return results

    def encode_text(
        self,
        text: str,
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> EncodedTextResult:
        """Encode a single text query into a normalized Float32 embedding."""
        return self.encode_texts([text], truncate=truncate, max_characters=max_characters)[0]

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> list[EncodedTextResult]:
        """Validate, tokenize, encode, and L2-normalize text inputs with truncation tracking."""
        if not texts:
            raise ValidationAppError("At least one text string is required for encoding.")

        cleaned_texts: list[str] = []
        for idx, raw in enumerate(texts):
            if not isinstance(raw, str):
                raise ValidationAppError(f"Text input at index {idx} must be a string.")
            cleaned = raw.strip()
            if not cleaned:
                raise ValidationAppError(f"Text input at index {idx} must not be empty.")
            if len(cleaned) > max_characters:
                raise ValidationAppError(
                    f"Text input at index {idx} exceeds maximum character limit ({max_characters})."
                )
            cleaned_texts.append(cleaned)

        with self._lock:
            self._ensure_loaded()
            assert self._torch is not None
            assert self._device_selection is not None
            assert self._max_context_tokens is not None
            torch = self._torch
            max_ctx = self._max_context_tokens
            device = torch.device(self._device_selection.selected_device)

            # First pass without truncation to inspect exact token count per input.
            raw_token_batch = self._tokenizer(
                cleaned_texts,
                truncation=False,
                padding=False,
                verbose=False,
            )
            token_counts = [len(ids) for ids in raw_token_batch["input_ids"]]
            truncated_flags: list[bool] = []
            for idx, tok_len in enumerate(token_counts):
                if tok_len > max_ctx and not truncate:
                    raise ValidationAppError(
                        f"Text input at index {idx} requires {tok_len} tokens, exceeding model "
                        f"context length of {max_ctx}. Pass truncate=true to allow truncation.",
                        error_code="text_context_exceeded",
                        details={
                            "index": idx,
                            "token_count": tok_len,
                            "max_context_tokens": max_ctx,
                        },
                    )
                truncated_flags.append(tok_len > max_ctx)

            spec = get_approved_model_spec(self.model_identifier)
            pad_mode: bool | str = (
                "max_length" if spec.model_family in {"SigLIP", "SigLIP2"} else True
            )
            encoded_inputs = self._tokenizer(
                cleaned_texts,
                padding=pad_mode,
                truncation=True,
                max_length=max_ctx,
                return_tensors="pt",
            )
            input_ids = encoded_inputs["input_ids"].to(device=device)
            attention_mask = (
                encoded_inputs["attention_mask"].to(device=device)
                if "attention_mask" in encoded_inputs
                else None
            )

            self._synchronize_if_cuda()
            started = time.perf_counter()
            try:
                with torch.inference_mode():
                    text_kwargs = {"input_ids": input_ids}
                    if attention_mask is not None:
                        text_kwargs["attention_mask"] = attention_mask
                    raw_out = self._model.get_text_features(**text_kwargs)
                    feat_tensor = extract_projected_tensor(raw_out, torch_module=torch)
                    vectors = feat_tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
            except torch.OutOfMemoryError as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                raise InferenceExecutionError(
                    "Inference ran out of memory while encoding text batch.",
                    status_code=503,
                    error_code="out_of_memory",
                ) from exc
            self._synchronize_if_cuda()
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)

            norm_batch = l2_normalize(vectors)
            raw_norms = l2_norm(vectors)
            per_item_ms = round(elapsed_ms / len(cleaned_texts), 3)

            results: list[EncodedTextResult] = []
            for idx, orig_tokens in enumerate(token_counts):
                norm_val = (
                    float(raw_norms[idx]) if isinstance(raw_norms, np.ndarray) else float(raw_norms)
                )
                used_tokens = min(orig_tokens, max_ctx)
                results.append(
                    EncodedTextResult(
                        embedding=np.ascontiguousarray(norm_batch[idx], dtype=np.float32),
                        raw_norm=norm_val,
                        original_token_count=orig_tokens,
                        used_token_count=used_tokens,
                        max_context_tokens=max_ctx,
                        was_truncated=truncated_flags[idx],
                        inference_ms=per_item_ms,
                        device=self._device_selection.selected_device,
                        precision=self._device_selection.selected_precision,
                    )
                )
            return results

    def get_model_info(self) -> EncoderModelInfo:
        """Return runtime model metadata without exposing host absolute paths."""
        status = self._artifact_status or inspect_local_artifacts(
            self.models_dir,
            self.model_identifier,
            self.model_revision,
            storage_root=self.storage_root,
        )
        cfg = status.model_configuration
        vision_cfg = cfg.get("vision_config", {}) if isinstance(cfg, dict) else {}
        text_cfg = cfg.get("text_config", {}) if isinstance(cfg, dict) else {}

        dim = self._embedding_dim or int(cfg.get("projection_dim", 512))
        max_ctx = self._max_context_tokens or int(text_cfg.get("max_position_embeddings", 77))
        img_sz = self._image_input_size or (
            int(vision_cfg["image_size"]) if "image_size" in vision_cfg else None
        )
        patch_sz = self._patch_size or (
            int(vision_cfg["patch_size"]) if "patch_size" in vision_cfg else None
        )

        device = self._device_selection.selected_device if self._device_selection else "unloaded"
        precision = self._device_selection.selected_precision if self._device_selection else "fp32"
        notes = list(self._device_selection.decision_notes) if self._device_selection else []

        return EncoderModelInfo(
            provider=status.provider,
            model_identifier=status.model_identifier,
            model_revision=status.model_revision,
            architecture=status.architecture,
            embedding_dimension=dim,
            max_context_tokens=max_ctx,
            image_input_size=img_sz,
            patch_size=patch_sz,
            preprocessing_fingerprint=status.preprocessing_fingerprint,
            tokenizer_fingerprint=status.tokenizer_fingerprint,
            weight_format=status.weight_format,
            artifact_bytes=status.artifact_bytes,
            relative_artifact_ref=status.relative_artifact_ref,
            loaded=self._model is not None,
            device=device,
            precision=precision,
            model_configuration={
                "architectures": cfg.get("architectures", [status.architecture]),
                "projection_dim": dim,
                "image_size": img_sz,
                "patch_size": patch_sz,
                "max_context_tokens": max_ctx,
            },
            decision_notes=notes,
        )

    def get_embedding_dimension(self) -> int:
        return self.get_model_info().embedding_dimension

    def get_preprocessing_config(self) -> dict[str, Any]:
        status = self._artifact_status or inspect_local_artifacts(
            self.models_dir,
            self.model_identifier,
            self.model_revision,
            storage_root=self.storage_root,
        )
        return dict(status.preprocessing_config)

    def get_device_info(self) -> dict[str, Any]:
        if self._device_selection is None:
            return {
                "loaded": False,
                "requested_device": self.device_preference,
                "requested_precision": self.precision_preference,
            }
        return {
            "loaded": True,
            "requested_device": self._device_selection.requested_device,
            "selected_device": self._device_selection.selected_device,
            "requested_precision": self._device_selection.requested_precision,
            "selected_precision": self._device_selection.selected_precision,
            "physical_gpu_detected": self._device_selection.physical_gpu_detected,
            "torch_cuda_supported": self._device_selection.torch_cuda_supported,
            "torch_cuda_available": self._device_selection.torch_cuda_available,
            "gpu_memory_total_mb": self._device_selection.gpu_memory_total_mb,
            "gpu_memory_free_mb": self._device_selection.gpu_memory_free_mb,
            "decision_notes": list(self._device_selection.decision_notes),
        }
