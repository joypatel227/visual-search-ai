"""Tests for model management, offline policy, hardware selection, and CLIP output adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend.app.core.exceptions import ModelArtifactMissingError, ValidationAppError
from backend.app.core.hardware import resolve_inference_execution
from ml.encoders.clip_encoder import CLIPMultimodalEncoder, extract_projected_tensor
from ml.encoders.model_manager import (
    configure_hf_environment,
    download_approved_model,
    get_approved_model_spec,
    inspect_local_artifacts,
    require_local_artifacts,
    resolve_model_dir,
)


def test_approved_model_registry_and_rejection() -> None:
    """Approved CLIP baseline exists and unapproved identifiers are rejected."""
    spec = get_approved_model_spec("openai/clip-vit-base-patch32")
    assert spec.expected_embedding_dim == 512
    assert len(spec.default_revision) == 40

    with pytest.raises(ValidationAppError):
        get_approved_model_spec("unapproved/arbitrary-repo")


def test_missing_artifacts_and_offline_download_blocking(tmp_path: Path) -> None:
    """Missing model artifacts raise ModelArtifactMissingError; offline mode blocks downloads."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    status = inspect_local_artifacts(
        models_dir,
        "openai/clip-vit-base-patch32",
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        storage_root=tmp_path,
    )
    assert status.available is False

    with pytest.raises(ModelArtifactMissingError):
        require_local_artifacts(
            models_dir,
            "openai/clip-vit-base-patch32",
            "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
            storage_root=tmp_path,
        )

    with pytest.raises(ModelArtifactMissingError):
        download_approved_model(
            models_dir,
            "openai/clip-vit-base-patch32",
            offline_mode=True,
            storage_root=tmp_path,
        )


def test_configure_hf_environment_isolates_caches_and_offline_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HF caches redirect into storage/models/.hf_cache rather than user home."""
    for env_key in (
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_XET_CACHE",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
    ):
        monkeypatch.delenv(env_key, raising=False)

    models_dir = tmp_path / "models"
    cache_root = configure_hf_environment(models_dir, offline_mode=True)
    assert cache_root.is_dir()
    assert os.environ["HF_HOME"] == str(cache_root)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"

    configure_hf_environment(models_dir, offline_mode=False)
    assert "HF_HUB_OFFLINE" not in os.environ


def test_local_artifact_validation_and_fingerprints(tmp_path: Path) -> None:
    """Local artifact inspector reads configs, detects weights, and computes fingerprints."""
    models_dir = tmp_path / "models"
    rev = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    model_dir = resolve_model_dir(models_dir, "openai/clip-vit-base-patch32", rev)
    model_dir.mkdir(parents=True)

    (model_dir / "config.json").write_text(
        json.dumps({"projection_dim": 512, "vision_config": {"image_size": 224, "patch_size": 32}}),
        encoding="utf-8",
    )
    (model_dir / "preprocessor_config.json").write_text(
        json.dumps({"size": {"shortest_edge": 224}, "image_mean": [0.48, 0.45, 0.40]}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 77}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors").write_bytes(b"stub-safetensors")

    status = require_local_artifacts(
        models_dir,
        "openai/clip-vit-base-patch32",
        rev,
        storage_root=tmp_path,
    )
    assert status.available is True
    assert status.weight_format == "safetensors"
    assert len(status.preprocessing_fingerprint) == 64
    assert len(status.tokenizer_fingerprint) == 64
    assert status.artifact_bytes > 0


def test_inference_device_and_precision_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU baseline, unavailable CUDA checks, and unsupported FP16 on CPU are handled."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    sel_auto = resolve_inference_execution("auto", "auto")
    assert sel_auto.selected_device == "cpu"
    assert sel_auto.selected_precision == "fp32"
    assert sel_auto.torch_cuda_available is False

    with pytest.raises(ValueError, match=r"torch\.cuda\.is_available"):
        resolve_inference_execution("cuda", "fp32", strict_device=True)

    with pytest.raises(ValueError, match="FP16 precision is unsupported"):
        resolve_inference_execution("cpu", "fp16", strict_precision=True)

    fallback = resolve_inference_execution(
        "cuda", "fp16", strict_device=False, strict_precision=False
    )
    assert fallback.selected_device == "cpu"
    assert fallback.selected_precision == "fp32"
    assert len(fallback.decision_notes) >= 2


def test_extract_projected_tensor_handles_transformers_v4_and_v5_outputs() -> None:
    """Feature extractor handles raw Tensor, BaseModelOutputWithPooling, and tuple formats."""
    tensor = torch.ones((2, 512), dtype=torch.float32)
    assert torch.equal(extract_projected_tensor(tensor, torch_module=torch), tensor)

    v5_output = SimpleNamespace(
        last_hidden_state=torch.zeros((2, 50, 768)),
        pooler_output=tensor * 2.0,
    )
    extracted = extract_projected_tensor(v5_output, torch_module=torch)
    assert extracted.shape == (2, 512)
    assert torch.equal(extracted, tensor * 2.0)

    tuple_output = (torch.zeros((2, 50, 768)), tensor * 3.0)
    assert torch.equal(extract_projected_tensor(tuple_output, torch_module=torch), tensor * 3.0)


def test_clip_encoder_rejects_trust_remote_code_and_missing_artifacts(tmp_path: Path) -> None:
    """CLIP encoder refuses trust_remote_code=True and missing local artifacts."""
    with pytest.raises(ValidationAppError):
        CLIPMultimodalEncoder(
            models_dir=tmp_path / "models",
            allow_trust_remote_code=True,
        )

    encoder = CLIPMultimodalEncoder(models_dir=tmp_path / "models")
    with pytest.raises(ModelArtifactMissingError):
        encoder.load()
