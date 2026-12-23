"""Lightweight frozen-encoder projection heads and MultimodalEncoder adapter wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from ml.encoders.base import (
    EncodedImageResult,
    EncodedTextResult,
    EncoderModelInfo,
    MultimodalEncoder,
)

AdapterType = Literal["identity", "linear", "residual", "mlp"]


class IdentityProjectionAdapter(nn.Module):
    """Parameter-free baseline normalizing inputs to unit sphere."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), p=2, dim=-1, eps=1e-8)


class LinearProjectionAdapter(nn.Module):
    """Single linear transformation W*x + b initialized near identity when square."""

    def __init__(self, input_dim: int, output_dim: int | None = None) -> None:
        super().__init__()
        in_d = int(input_dim)
        out_d = int(output_dim or input_dim)
        self.linear = nn.Linear(in_d, out_d, bias=True)
        if in_d == out_d:
            nn.init.eye_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.linear(x.float()), p=2, dim=-1, eps=1e-8)


class ResidualProjectionAdapter(nn.Module):
    """Identity-preserving residual head: normalize(x + alpha * MLP_delta(x))."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        hidden_dim: int | None = None,
        alpha_init: float = 0.25,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        d = int(embedding_dim)
        h = int(hidden_dim or d)
        self.fc1 = nn.Linear(d, h)
        self.drop = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(h, d)
        # Near-zero second layer starts smoothly close to frozen CLIP baseline
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = F.normalize(x.float(), p=2, dim=-1, eps=1e-8)
        delta = self.fc2(self.drop(F.gelu(self.fc1(xf))))
        return F.normalize(xf + self.alpha * delta, p=2, dim=-1, eps=1e-8)


class MLPProjectionAdapter(nn.Module):
    """Compact two-layer bottleneck MLP projection head with LayerNorm."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        *,
        hidden_dim: int | None = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        in_d = int(input_dim)
        out_d = int(output_dim or input_dim)
        h = int(hidden_dim or max(in_d, out_d))
        self.net = nn.Sequential(
            nn.Linear(in_d, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(h, out_d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x.float()), p=2, dim=-1, eps=1e-8)


def _make_branch(
    adapter_type: AdapterType,
    input_dim: int,
    output_dim: int,
    *,
    hidden_dim: int | None = None,
    alpha_init: float = 0.25,
    dropout: float = 0.05,
) -> nn.Module:
    if adapter_type == "identity":
        return IdentityProjectionAdapter(input_dim)
    if adapter_type == "linear":
        return LinearProjectionAdapter(input_dim, output_dim)
    if adapter_type == "residual":
        return ResidualProjectionAdapter(
            input_dim, hidden_dim=hidden_dim, alpha_init=alpha_init, dropout=dropout
        )
    if adapter_type == "mlp":
        return MLPProjectionAdapter(input_dim, output_dim, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unsupported adapter_type '{adapter_type}'.")


class MultimodalProjectionHead(nn.Module):
    """Shared or modality-specific projection head keeping image & text aligned."""

    def __init__(
        self,
        *,
        adapter_type: AdapterType = "residual",
        input_dim: int = 512,
        output_dim: int = 512,
        shared_weights: bool = True,
        hidden_dim: int | None = None,
        alpha_init: float = 0.25,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.adapter_type = adapter_type
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.shared_weights = bool(shared_weights)
        self.image_proj = _make_branch(
            adapter_type,
            input_dim,
            output_dim,
            hidden_dim=hidden_dim,
            alpha_init=alpha_init,
            dropout=dropout,
        )
        self.text_proj = (
            self.image_proj
            if self.shared_weights
            else _make_branch(
                adapter_type,
                input_dim,
                output_dim,
                hidden_dim=hidden_dim,
                alpha_init=alpha_init,
                dropout=dropout,
            )
        )

    def encode_image_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.image_proj(x)

    def encode_text_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.text_proj(x)

    def trainable_parameter_count(self) -> int:
        # Deduplicate shared module parameters
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                total += int(p.numel())
        return total

    def save_safetensors(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure contiguous CPU Float32 tensors and avoid shared-tensor save failure
        state = {
            k: v.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            for k, v in self.state_dict().items()
            if (self.shared_weights and not k.startswith("text_proj.")) or not self.shared_weights
        }
        safetensors_save_file(state, str(path))

    def load_safetensors(self, path: Path) -> None:
        loaded = safetensors_load_file(str(path), device="cpu")
        if self.shared_weights:
            full_state = {}
            for k, v in loaded.items():
                full_state[k] = v
                if k.startswith("image_proj."):
                    full_state[k.replace("image_proj.", "text_proj.", 1)] = v
            self.load_state_dict(full_state, strict=False)
        else:
            self.load_state_dict(loaded, strict=True)


class AdaptedMultimodalEncoder(MultimodalEncoder):
    """Wraps a frozen base MultimodalEncoder with a validated Safetensors projection head."""

    def __init__(
        self,
        *,
        base_encoder: MultimodalEncoder,
        head: MultimodalProjectionHead,
        adapted_model_identifier: str,
        adapted_model_revision: str,
        adapter_checksum: str,
    ) -> None:
        self.base_encoder = base_encoder
        self.head = head
        self.adapted_model_identifier = adapted_model_identifier
        self.adapted_model_revision = adapted_model_revision
        self.adapter_checksum = adapter_checksum
        self.head.eval()

    def load(self) -> None:
        self.base_encoder.load()
        self.head.eval()

    def unload(self) -> None:
        self.base_encoder.unload()

    def _apply_np(self, vec: np.ndarray, *, modality: Literal["image", "text"]) -> np.ndarray:
        t = torch.from_numpy(np.asarray(vec, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            out = (
                self.head.encode_image_embeddings(t)
                if modality == "image"
                else self.head.encode_text_embeddings(t)
            )
        return np.ascontiguousarray(out.squeeze(0).cpu().numpy(), dtype=np.float32)

    def encode_image(self, source: Path | Image.Image) -> EncodedImageResult:
        base_res = self.base_encoder.encode_image(source)
        adapted_vec = self._apply_np(base_res.embedding, modality="image")
        return EncodedImageResult(
            embedding=adapted_vec,
            raw_norm=base_res.raw_norm,
            inference_ms=base_res.inference_ms,
            device="cpu",
            precision="fp32",
        )

    def encode_images(self, sources: Sequence[Path | Image.Image]) -> list[EncodedImageResult]:
        base_list = self.base_encoder.encode_images(sources)
        mat = torch.from_numpy(np.stack([r.embedding for r in base_list], axis=0))
        with torch.inference_mode():
            out = self.head.encode_image_embeddings(mat).cpu().numpy()
        results: list[EncodedImageResult] = []
        for idx, base_res in enumerate(base_list):
            results.append(
                EncodedImageResult(
                    embedding=np.ascontiguousarray(out[idx], dtype=np.float32),
                    raw_norm=base_res.raw_norm,
                    inference_ms=base_res.inference_ms,
                    device="cpu",
                    precision="fp32",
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
        base_res = self.base_encoder.encode_text(
            text, truncate=truncate, max_characters=max_characters
        )
        adapted_vec = self._apply_np(base_res.embedding, modality="text")
        return EncodedTextResult(
            embedding=adapted_vec,
            raw_norm=base_res.raw_norm,
            original_token_count=base_res.original_token_count,
            used_token_count=base_res.used_token_count,
            max_context_tokens=base_res.max_context_tokens,
            was_truncated=base_res.was_truncated,
            inference_ms=base_res.inference_ms,
            device="cpu",
            precision="fp32",
        )

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> list[EncodedTextResult]:
        base_list = self.base_encoder.encode_texts(
            texts, truncate=truncate, max_characters=max_characters
        )
        mat = torch.from_numpy(np.stack([r.embedding for r in base_list], axis=0))
        with torch.inference_mode():
            out = self.head.encode_text_embeddings(mat).cpu().numpy()
        return [
            EncodedTextResult(
                embedding=np.ascontiguousarray(out[idx], dtype=np.float32),
                raw_norm=r.raw_norm,
                original_token_count=r.original_token_count,
                used_token_count=r.used_token_count,
                max_context_tokens=r.max_context_tokens,
                was_truncated=r.was_truncated,
                inference_ms=r.inference_ms,
                device="cpu",
                precision="fp32",
            )
            for idx, r in enumerate(base_list)
        ]

    def get_embedding_dimension(self) -> int:
        return self.head.output_dim

    def get_preprocessing_config(self) -> dict[str, Any]:
        return self.base_encoder.get_preprocessing_config()

    def get_device_info(self) -> dict[str, Any]:
        return self.base_encoder.get_device_info()

    def get_model_info(self) -> EncoderModelInfo:
        binfo = self.base_encoder.get_model_info()
        return EncoderModelInfo(
            provider="local_adapter",
            model_identifier=self.adapted_model_identifier,
            model_revision=self.adapted_model_revision,
            architecture=f"{binfo.architecture}+{self.head.adapter_type}",
            embedding_dimension=self.head.output_dim,
            max_context_tokens=binfo.max_context_tokens,
            image_input_size=binfo.image_input_size,
            patch_size=binfo.patch_size,
            preprocessing_fingerprint=binfo.preprocessing_fingerprint,
            tokenizer_fingerprint=binfo.tokenizer_fingerprint,
            weight_format="safetensors",
            artifact_bytes=binfo.artifact_bytes,
            relative_artifact_ref=binfo.relative_artifact_ref,
            loaded=binfo.loaded,
            device=binfo.device,
            precision="fp32",
            model_configuration={
                **binfo.model_configuration,
                "parent_model": binfo.model_identifier,
                "parent_revision": binfo.model_revision,
                "adapter_type": self.head.adapter_type,
                "adapter_checksum": self.adapter_checksum,
            },
            decision_notes=[
                f"Adapted via Phase 10 {self.head.adapter_type} head over frozen base encoder."
            ],
        )
