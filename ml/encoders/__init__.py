"""Multimodal vision-language encoders and local model management."""

from ml.encoders.base import (
    EncodedImageResult,
    EncodedTextResult,
    EncoderModelInfo,
    MultimodalEncoder,
)
from ml.encoders.clip_encoder import CLIPMultimodalEncoder, extract_projected_tensor
from ml.encoders.model_manager import (
    APPROVED_MODELS,
    ApprovedModelSpec,
    LocalModelStatus,
    configure_hf_environment,
    download_approved_model,
    get_approved_model_spec,
    inspect_local_artifacts,
    require_local_artifacts,
    resolve_model_dir,
)
from ml.encoders.registry import EncoderRegistry

__all__ = [
    "APPROVED_MODELS",
    "ApprovedModelSpec",
    "CLIPMultimodalEncoder",
    "EncodedImageResult",
    "EncodedTextResult",
    "EncoderModelInfo",
    "EncoderRegistry",
    "LocalModelStatus",
    "MultimodalEncoder",
    "configure_hf_environment",
    "download_approved_model",
    "extract_projected_tensor",
    "get_approved_model_spec",
    "inspect_local_artifacts",
    "require_local_artifacts",
    "resolve_model_dir",
]
