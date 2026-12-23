"""Frozen-encoder projection heads and pure-PyTorch LoRA adapters."""

from ml.training.adapters.lora import (
    LoRAConfig,
    LoRALinear,
    count_model_parameters,
    inject_lora_adapters,
    inspect_lora_compatibility,
    load_lora_weights,
    save_lora_weights,
)
from ml.training.adapters.projections import (
    AdaptedMultimodalEncoder,
    IdentityProjectionAdapter,
    LinearProjectionAdapter,
    MLPProjectionAdapter,
    MultimodalProjectionHead,
    ResidualProjectionAdapter,
)

__all__ = [
    "AdaptedMultimodalEncoder",
    "IdentityProjectionAdapter",
    "LinearProjectionAdapter",
    "LoRAConfig",
    "LoRALinear",
    "MLPProjectionAdapter",
    "MultimodalProjectionHead",
    "ResidualProjectionAdapter",
    "count_model_parameters",
    "inject_lora_adapters",
    "inspect_lora_compatibility",
    "load_lora_weights",
    "save_lora_weights",
]
