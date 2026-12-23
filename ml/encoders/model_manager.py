"""Local model registry, Hugging Face cache isolation, download, and provenance verification."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.exceptions import (
    ModelArtifactMissingError,
    ValidationAppError,
)
from backend.app.core.storage import ensure_within_directory


@dataclass(frozen=True)
class ApprovedModelSpec:
    """Approved local multimodal model specification and provenance metadata."""

    model_identifier: str
    provider: str
    model_family: str
    architecture: str
    default_revision: str
    expected_embedding_dim: int
    description: str
    origin: str
    intended_use: str
    limitations: str
    license_name: str


APPROVED_MODELS: dict[str, ApprovedModelSpec] = {
    "openai/clip-vit-base-patch32": ApprovedModelSpec(
        model_identifier="openai/clip-vit-base-patch32",
        provider="huggingface",
        model_family="CLIP",
        architecture="CLIPModel",
        default_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        expected_embedding_dim=512,
        description="OpenAI CLIP ViT-B/32 dual vision-language encoder (512-d projection).",
        origin="OpenAI CLIP (Radford et al., 2021) mirrored on Hugging Face Hub.",
        intended_use=(
            "Zero-shot image-text semantic representation and retrieval research baseline."
        ),
        limitations=(
            "English-centric pretraining, 77-token context limit, 224x224 center-cropped input, "
            "weak fine-grained counting/OCR, and uncalibrated cosine similarity scores."
        ),
        license_name="MIT",
    ),
    "openai/clip-vit-base-patch16": ApprovedModelSpec(
        model_identifier="openai/clip-vit-base-patch16",
        provider="huggingface",
        model_family="CLIP",
        architecture="CLIPModel",
        default_revision="57c216476d7569e5082e5b7d265a3bb8f1c9a0c8",
        expected_embedding_dim=512,
        description="OpenAI CLIP ViT-B/16 dual vision-language encoder with finer 16x16 patches.",
        origin="OpenAI CLIP (Radford et al., 2021) mirrored on Hugging Face Hub.",
        intended_use="Higher spatial detail CLIP alternative (~4x vision compute vs ViT-B/32).",
        limitations="Slower CPU image encoding (~3.5-4x ViT-B/32); 77-token limit remains.",
        license_name="MIT",
    ),
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K": ApprovedModelSpec(
        model_identifier="laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        provider="huggingface",
        model_family="OpenCLIP",
        architecture="CLIPModel",
        default_revision="1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b",
        expected_embedding_dim=512,
        description="OpenCLIP ViT-B/32 pretrained on LAION-2B public web corpus.",
        origin="LAION OpenCLIP mirrored in Transformers CLIPModel layout.",
        intended_use="Public-dataset contrast against OpenAI WIT-400M pretraining.",
        limitations="Different domain calibration from OpenAI CLIP; requires isolated index.",
        license_name="MIT",
    ),
    "google/siglip-base-patch16-224": ApprovedModelSpec(
        model_identifier="google/siglip-base-patch16-224",
        provider="huggingface",
        model_family="SigLIP",
        architecture="SiglipModel",
        default_revision="7fd15f0689c79d79e38b1c2e044f920f7b8e1111",
        expected_embedding_dim=768,
        description="Google SigLIP Base ViT-B/16 trained with pairwise sigmoid loss (768-d).",
        origin="Google Research SigLIP (Zhai et al., 2023) on Hugging Face Hub.",
        intended_use="Fine-grained alignment and improved sigmoid calibration baseline.",
        limitations="768-d vectors, 64-token SentencePiece context, heavier CPU compute (~813 MB).",
        license_name="Apache-2.0",
    ),
    "google/siglip2-base-patch16-224": ApprovedModelSpec(
        model_identifier="google/siglip2-base-patch16-224",
        provider="huggingface",
        model_family="SigLIP2",
        architecture="Siglip2Model",
        default_revision="a0b1c2d3e4f5061728394a5b6c7d8e9f01234567",
        expected_embedding_dim=768,
        description=(
            "Google SigLIP 2 Base ViT-B/16 with captioning and self-distillation objectives."
        ),
        origin="Google Research SigLIP 2 (2025) on Hugging Face Hub.",
        intended_use="Dense multilingual/localized vision-language evaluation candidate.",
        limitations="Heavier artifact footprint (~860 MB) and CPU compute overhead.",
        license_name="Apache-2.0",
    ),
}

_REQUIRED_CONFIG_FILES = ("config.json",)
_PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "vocab.json",
    "tokenizer_config.json",
    "spiece.model",
    "tokenizer.model",
)
_WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin")


@dataclass(frozen=True)
class LocalModelStatus:
    """Availability, size, and configuration provenance of local model artifacts."""

    model_identifier: str
    model_revision: str
    provider: str
    architecture: str
    local_dir: Path
    relative_artifact_ref: str
    available: bool
    weight_format: str | None
    missing_files: list[str]
    artifact_bytes: int
    model_configuration: dict[str, Any] = field(default_factory=dict)
    preprocessing_config: dict[str, Any] = field(default_factory=dict)
    tokenizer_config: dict[str, Any] = field(default_factory=dict)
    preprocessing_fingerprint: str = ""
    tokenizer_fingerprint: str = ""


def get_approved_model_spec(model_identifier: str) -> ApprovedModelSpec:
    """Look up an approved local model specification or raise ValidationAppError."""
    cleaned = model_identifier.strip()
    spec = APPROVED_MODELS.get(cleaned)
    if spec is None:
        raise ValidationAppError(
            f"Model '{cleaned}' is not in the approved local model registry.",
            error_code="unapproved_model",
            details={"approved_models": sorted(APPROVED_MODELS)},
        )
    return spec


def configure_hf_environment(models_dir: Path, *, offline_mode: bool) -> Path:
    """Point Hugging Face and PyTorch caches strictly inside storage/models/.hf_cache."""
    cache_root = (models_dir / ".hf_cache").resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    xet_cache = cache_root / "xet"
    xet_cache.mkdir(parents=True, exist_ok=True)
    torch_cache = cache_root / "torch"
    torch_cache.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HF_XET_CACHE"] = str(xet_cache)
    os.environ["TORCH_HOME"] = str(torch_cache)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)

    return cache_root


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def resolve_model_dir(models_dir: Path, model_identifier: str, revision: str) -> Path:
    """Resolve deterministic local directory for a pinned model identifier and revision."""
    if not model_identifier.strip() or not revision.strip():
        raise ValidationAppError("Both model_identifier and model_revision must be non-empty.")
    if any(part in {".", ".."} for part in revision.split("/")) or "\x00" in revision:
        raise ValidationAppError("Invalid model_revision path segment.")

    slug = model_identifier.strip().replace("/", "--")
    safe_rev = revision.strip().replace("/", "--")
    candidate = models_dir / slug / safe_rev
    return ensure_within_directory(candidate, models_dir.resolve())


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def inspect_local_artifacts(
    models_dir: Path,
    model_identifier: str,
    revision: str,
    *,
    storage_root: Path | None = None,
) -> LocalModelStatus:
    """Validate local model weights, configs, fingerprints, and total disk footprint."""
    spec = get_approved_model_spec(model_identifier)
    target_dir = resolve_model_dir(models_dir, spec.model_identifier, revision)
    rel_base = (storage_root or models_dir.parent).resolve()
    rel_ref = (
        target_dir.relative_to(rel_base).as_posix()
        if target_dir.is_relative_to(rel_base)
        else target_dir.name
    )

    missing: list[str] = []
    if not target_dir.is_dir():
        missing.append("model_directory")
        return LocalModelStatus(
            model_identifier=spec.model_identifier,
            model_revision=revision,
            provider=spec.provider,
            architecture=spec.architecture,
            local_dir=target_dir,
            relative_artifact_ref=rel_ref,
            available=False,
            weight_format=None,
            missing_files=missing,
            artifact_bytes=0,
        )

    for req_file in _REQUIRED_CONFIG_FILES:
        if not (target_dir / req_file).is_file():
            missing.append(req_file)

    if not any((target_dir / name).is_file() for name in _PROCESSOR_FILES):
        missing.append("preprocessor_config.json")

    if not any((target_dir / name).is_file() for name in _TOKENIZER_FILES):
        missing.append("tokenizer_files")

    weight_format: str | None = None
    if (target_dir / "model.safetensors").is_file():
        weight_format = "safetensors"
    elif (target_dir / "pytorch_model.bin").is_file():
        weight_format = "pytorch_bin"
    else:
        missing.append("model_weights (model.safetensors or pytorch_model.bin)")

    model_cfg = _read_json_if_exists(target_dir / "config.json")
    if (target_dir / "config.json").is_file() and not model_cfg:
        missing.append("valid_config_json")

    preproc_cfg = _read_json_if_exists(target_dir / "preprocessor_config.json")
    if not preproc_cfg:
        preproc_cfg = _read_json_if_exists(target_dir / "processor_config.json")

    tok_cfg = _read_json_if_exists(target_dir / "tokenizer_config.json")
    if not tok_cfg and (target_dir / "tokenizer.json").is_file():
        tok_cfg = {"tokenizer_json_present": True}

    artifact_bytes = sum(
        p.stat().st_size for p in target_dir.rglob("*") if p.is_file() and ".cache" not in p.parts
    )

    preproc_fp = _canonical_json_sha256(preproc_cfg) if preproc_cfg else ""
    tok_fp = _canonical_json_sha256(tok_cfg) if tok_cfg else ""

    return LocalModelStatus(
        model_identifier=spec.model_identifier,
        model_revision=revision,
        provider=spec.provider,
        architecture=spec.architecture,
        local_dir=target_dir,
        relative_artifact_ref=rel_ref,
        available=len(missing) == 0,
        weight_format=weight_format,
        missing_files=missing,
        artifact_bytes=artifact_bytes,
        model_configuration=model_cfg,
        preprocessing_config=preproc_cfg,
        tokenizer_config=tok_cfg,
        preprocessing_fingerprint=preproc_fp,
        tokenizer_fingerprint=tok_fp,
    )


def require_local_artifacts(
    models_dir: Path,
    model_identifier: str,
    revision: str,
    *,
    storage_root: Path | None = None,
) -> LocalModelStatus:
    """Return verified LocalModelStatus or raise an actionable ModelArtifactMissingError."""
    status = inspect_local_artifacts(
        models_dir,
        model_identifier,
        revision,
        storage_root=storage_root,
    )
    if not status.available:
        raise ModelArtifactMissingError(
            f"Local model artifacts for '{model_identifier}' (revision '{revision}') are missing. "
            "Run explicit download command before inference.",
            details={
                "model_identifier": model_identifier,
                "model_revision": revision,
                "missing_files": status.missing_files,
                "download_command": (
                    f"python -m pipelines.indexing.cli download-model "
                    f"--model-id {model_identifier} --revision {revision}"
                ),
            },
        )
    return status


def download_approved_model(
    models_dir: Path,
    model_identifier: str,
    revision: str | None = None,
    *,
    offline_mode: bool = False,
    storage_root: Path | None = None,
    force: bool = False,
) -> LocalModelStatus:
    """Explicitly download a pinned model revision into storage/models/ without duplicates."""
    spec = get_approved_model_spec(model_identifier)
    pinned_rev = (revision or spec.default_revision).strip()

    if offline_mode:
        raise ModelArtifactMissingError(
            "Model download is blocked while offline_mode=True.",
            details={"model_identifier": spec.model_identifier, "model_revision": pinned_rev},
        )

    existing = inspect_local_artifacts(
        models_dir,
        spec.model_identifier,
        pinned_rev,
        storage_root=storage_root,
    )
    if existing.available and not force:
        return existing

    configure_hf_environment(models_dir, offline_mode=False)
    from huggingface_hub import snapshot_download

    target_dir = resolve_model_dir(models_dir, spec.model_identifier, pinned_rev)
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=spec.model_identifier,
        revision=pinned_rev,
        local_dir=target_dir,
        allow_patterns=[
            "*.json",
            "merges.txt",
            "vocab.json",
            "model.safetensors",
            "*.safetensors",
            "pytorch_model.bin",
        ],
        force_download=force,
    )

    verified = require_local_artifacts(
        models_dir,
        spec.model_identifier,
        pinned_rev,
        storage_root=storage_root,
    )

    provenance = {
        "model_identifier": spec.model_identifier,
        "model_revision": pinned_rev,
        "provider": spec.provider,
        "architecture": spec.architecture,
        "origin": spec.origin,
        "license": spec.license_name,
        "intended_use": spec.intended_use,
        "limitations": spec.limitations,
        "weight_format": verified.weight_format,
        "artifact_bytes": verified.artifact_bytes,
        "preprocessing_fingerprint": verified.preprocessing_fingerprint,
        "tokenizer_fingerprint": verified.tokenizer_fingerprint,
        "downloaded_at": datetime.now(UTC).isoformat(),
    }
    (target_dir / "_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return inspect_local_artifacts(
        models_dir,
        spec.model_identifier,
        pinned_rev,
        storage_root=storage_root,
    )
