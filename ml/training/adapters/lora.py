"""Parameter-efficient native PyTorch LoRA injection compatible with Transformers & safetensors."""

from __future__ import annotations

import importlib.metadata
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file


@dataclass(frozen=True)
class LoRAConfig:
    """Typed LoRA configuration isolating low-rank deltas onto target linear layers."""

    rank: int = 4
    alpha: float = 8.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper preserving frozen base linear weights."""

    def __init__(self, base_linear: nn.Linear, *, config: LoRAConfig) -> None:
        super().__init__()
        if config.rank < 1:
            raise ValueError("LoRA rank must be >= 1.")
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.rank = int(config.rank)
        self.scaling = float(config.alpha) / float(config.rank)
        self.lora_drop = nn.Dropout(p=float(config.dropout))
        # Initialize A via Kaiming & B to zeros so delta == 0 identically at step 0!
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        delta = F.linear(F.linear(self.lora_drop(x.float()), self.lora_A), self.lora_B)
        return base_out + delta.to(dtype=base_out.dtype) * self.scaling


def _set_submodule(root: nn.Module, qualname: str, replacement: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], replacement)


def count_model_parameters(module: nn.Module) -> dict[str, int]:
    """Return exact unique trainable vs frozen parameter counts."""
    seen: set[int] = set()
    trainable = 0
    frozen = 0
    for p in module.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.requires_grad:
            trainable += int(p.numel())
        else:
            frozen += int(p.numel())
    return {
        "trainable_params": trainable,
        "frozen_params": frozen,
        "total_params": trainable + frozen,
    }


def inject_lora_adapters(
    module: nn.Module,
    *,
    config: LoRAConfig | None = None,
) -> dict[str, Any]:
    """Freeze all base parameters and inject LoRALinear layers onto matching targets."""
    cfg = config or LoRAConfig()
    for p in module.parameters():
        p.requires_grad_(False)

    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear) and any(
            name.endswith(f".{t}") or name == t for t in cfg.target_modules
        ):
            targets.append((name, mod))

    injected_names: list[str] = []
    for name, lin in targets:
        _set_submodule(module, name, LoRALinear(lin, config=cfg))
        injected_names.append(name)

    counts = count_model_parameters(module)
    return {
        "lora_config": {
            "rank": cfg.rank,
            "alpha": cfg.alpha,
            "dropout": cfg.dropout,
            "target_modules": list(cfg.target_modules),
        },
        "injected_layer_count": len(injected_names),
        "injected_layers": injected_names,
        **counts,
    }


def inspect_lora_compatibility(
    module: nn.Module | None = None,
    *,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
) -> dict[str, Any]:
    """Report optional PEFT status and native PyTorch LoRA target coverage."""
    try:
        peft_ver = importlib.metadata.version("peft")
    except importlib.metadata.PackageNotFoundError:
        peft_ver = None

    matching: list[str] = []
    if module is not None:
        for name, mod in module.named_modules():
            if isinstance(mod, nn.Linear) and any(
                name.endswith(f".{t}") or name == t for t in target_modules
            ):
                matching.append(name)

    return {
        "peft_installed": peft_ver is not None,
        "peft_version": peft_ver,
        "native_pytorch_lora_supported": True,
        "target_modules": list(target_modules),
        "matching_linear_layers_count": len(matching),
        "matching_linear_layers_preview": matching[:12],
    }


def save_lora_weights(module: nn.Module, path: Path) -> Path:
    """Save only LoRA adapter parameters (`lora_A`, `lora_B`) safely as Safetensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k, v in module.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }
    if not tensors:
        raise ValueError("No LoRA adapter parameters found in module to save.")
    safetensors_save_file(tensors, str(path))
    return path


def load_lora_weights(module: nn.Module, path: Path) -> int:
    """Load saved Safetensors LoRA adapter parameters into injected LoRALinear layers."""
    tensors = safetensors_load_file(str(path), device="cpu")
    missing_or_unexpected = module.load_state_dict(tensors, strict=False)
    if missing_or_unexpected.unexpected_keys:
        raise ValueError(
            f"Unexpected LoRA keys in checkpoint: {missing_or_unexpected.unexpected_keys}"
        )
    return len(tensors)
