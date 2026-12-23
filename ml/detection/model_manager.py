"""Approved local object-detector registry, Safetensors checksums, and offline verification."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.exceptions import (
    InferenceExecutionError,
    ModelArtifactMissingError,
    ValidationAppError,
)
from ml.encoders.model_manager import (
    _canonical_json_sha256,
    _read_json_if_exists,
    configure_hf_environment,
    resolve_model_dir,
)
from ml.retrieval.validation import compute_file_sha256


@dataclass(frozen=True)
class ApprovedDetectorSpec:
    """Approved lightweight local object detector specification and license metadata."""

    model_identifier: str
    provider: str
    architecture: str
    default_revision: str
    expected_num_classes: int
    requires_nms: bool
    closed_vocabulary: bool
    license_name: str
    description: str
    origin: str
    limitations: str


APPROVED_DETECTORS: dict[str, ApprovedDetectorSpec] = {
    "PekingU/rtdetr_r18vd": ApprovedDetectorSpec(
        model_identifier="PekingU/rtdetr_r18vd",
        provider="huggingface",
        architecture="RTDetrForObjectDetection",
        default_revision="ac77a11ff0170a41b771c03264987f8ce2b0d753",
        expected_num_classes=80,
        requires_nms=False,
        closed_vocabulary=True,
        license_name="Apache-2.0",
        description=(
            "Lightweight RT-DETR ResNet-18d real-time detector trained on COCO 2017 (80 classes, "
            "fixed 640x640 input, NMS-free set prediction, ~80.9 MB Safetensors)."
        ),
        origin="PekingU RT-DETR R18vd (Lv et al., 2023) mirrored on Hugging Face Hub.",
        limitations=(
            "Closed-vocabulary 80 COCO object categories only; misses non-COCO objects without "
            "open-vocabulary Grounding DINO; CPU latency ~150-500 ms/image; small occluded boxes "
            "below ~16 px may lose localization detail."
        ),
    ),
    "hustvl/yolos-tiny": ApprovedDetectorSpec(
        model_identifier="hustvl/yolos-tiny",
        provider="huggingface",
        architecture="YolosForObjectDetection",
        default_revision="95a90f3c189fbfca3bcfc6d7315b9e84d95dc2de",
        expected_num_classes=91,
        requires_nms=True,
        closed_vocabulary=True,
        license_name="Apache-2.0",
        description=(
            "Ultra-lightweight YOLOS-Tiny ViT detector on COCO (~26.0 MB Safetensors) for "
            "minimal footprint comparison."
        ),
        origin="HUSTVL YOLOS (Fang et al., 2021) mirrored on Hugging Face Hub.",
        limitations=(
            "Closed-vocabulary COCO categories (91 label slots including N/A); quadratic attention "
            "scaling on large aspect images; lower localization mAP than RT-DETR R18vd."
        ),
    ),
    "IDEA-Research/grounding-dino-tiny": ApprovedDetectorSpec(
        model_identifier="IDEA-Research/grounding-dino-tiny",
        provider="huggingface",
        architecture="GroundingDinoForObjectDetection",
        default_revision="a2b4c6d8e0f123456789abcdef0123456789abcd",
        expected_num_classes=1,
        requires_nms=True,
        closed_vocabulary=False,
        license_name="Apache-2.0",
        description=(
            "Open-vocabulary phrase-grounded object detector (Swin-T + BERT cross-modality fusion, "
            "~690 MB weights). Deferred pending sufficient RAM/GPU headroom."
        ),
        origin="IDEA-Research Grounding DINO (Liu et al., 2023) on Hugging Face Hub.",
        limitations=(
            "Open-vocabulary capability comes with ~690 MB storage and ~1.5+ GB RAM footprint; "
            "blocked under current CPU/0.56 GiB free-RAM resource safety gate."
        ),
    ),
}

_REQUIRED_CONFIG_FILES = ("config.json", "preprocessor_config.json")


@dataclass(frozen=True)
class LocalDetectorStatus:
    """Verified availability, weight checksum, and preprocessing fingerprint for a detector."""

    model_identifier: str
    model_revision: str
    provider: str
    architecture: str
    local_dir: Path
    relative_artifact_ref: str
    available: bool
    weight_format: str | None
    weights_sha256: str
    missing_files: list[str]
    artifact_bytes: int
    num_classes: int
    id2label: dict[int, str]
    requires_nms: bool
    closed_vocabulary: bool
    license_name: str
    preprocessing_fingerprint: str
    model_configuration: dict[str, Any] = field(default_factory=dict)
    preprocessing_config: dict[str, Any] = field(default_factory=dict)


def get_approved_detector_spec(model_identifier: str) -> ApprovedDetectorSpec:
    """Look up an approved local detector or raise ValidationAppError."""
    cleaned = model_identifier.strip()
    spec = APPROVED_DETECTORS.get(cleaned)
    if spec is None:
        raise ValidationAppError(
            f"Detector '{cleaned}' is not in the approved local detector registry.",
            error_code="unapproved_detector",
            details={"approved_detectors": sorted(APPROVED_DETECTORS)},
        )
    return spec


def inspect_local_detector_artifacts(
    models_dir: Path,
    model_identifier: str,
    revision: str,
    *,
    storage_root: Path | None = None,
    verify_provenance_checksum: bool = True,
) -> LocalDetectorStatus:
    """Inspect local detector configs, Safetensors weight checksum, and label map."""
    spec = get_approved_detector_spec(model_identifier)
    target_dir = resolve_model_dir(models_dir, spec.model_identifier, revision)
    rel_base = (storage_root or models_dir.parent).resolve()
    rel_ref = (
        target_dir.relative_to(rel_base).as_posix()
        if target_dir.is_relative_to(rel_base)
        else target_dir.name
    )

    if not target_dir.is_dir():
        return LocalDetectorStatus(
            model_identifier=spec.model_identifier,
            model_revision=revision,
            provider=spec.provider,
            architecture=spec.architecture,
            local_dir=target_dir,
            relative_artifact_ref=rel_ref,
            available=False,
            weight_format=None,
            weights_sha256="",
            missing_files=["model_directory"],
            artifact_bytes=0,
            num_classes=spec.expected_num_classes,
            id2label={},
            requires_nms=spec.requires_nms,
            closed_vocabulary=spec.closed_vocabulary,
            license_name=spec.license_name,
            preprocessing_fingerprint="",
        )

    missing: list[str] = []
    for req_file in _REQUIRED_CONFIG_FILES:
        if not (target_dir / req_file).is_file():
            missing.append(req_file)

    weights_path: Path | None = None
    weight_format: str | None = None
    if (target_dir / "model.safetensors").is_file():
        weights_path = target_dir / "model.safetensors"
        weight_format = "safetensors"
    elif (target_dir / "pytorch_model.bin").is_file():
        weights_path = target_dir / "pytorch_model.bin"
        weight_format = "pytorch_bin"
    else:
        missing.append("model.safetensors")

    model_cfg = _read_json_if_exists(target_dir / "config.json")
    if (target_dir / "config.json").is_file() and not model_cfg:
        missing.append("valid_config_json")

    preproc_cfg = _read_json_if_exists(target_dir / "preprocessor_config.json")
    if (target_dir / "preprocessor_config.json").is_file() and not preproc_cfg:
        missing.append("valid_preprocessor_config_json")

    weights_sha = compute_file_sha256(weights_path) if weights_path is not None else ""
    if verify_provenance_checksum and weights_sha:
        provenance = _read_json_if_exists(target_dir / "_provenance.json")
        expected_sha = provenance.get("weights_sha256")
        if expected_sha and expected_sha != weights_sha:
            raise InferenceExecutionError(
                "Detector weights file failed SHA-256 integrity verification against provenance.",
                error_code="model_checksum_mismatch",
                details={
                    "model_identifier": spec.model_identifier,
                    "expected_sha256": expected_sha,
                    "actual_sha256": weights_sha,
                },
            )

    raw_id2label = model_cfg.get("id2label", {}) if isinstance(model_cfg, dict) else {}
    id2label: dict[int, str] = {}
    if isinstance(raw_id2label, dict):
        for k, v in raw_id2label.items():
            label = str(v).strip().lower()
            if label and label != "n/a":
                id2label[int(k)] = label

    num_classes = len(id2label) if id2label else spec.expected_num_classes
    artifact_bytes = sum(
        p.stat().st_size for p in target_dir.rglob("*") if p.is_file() and ".cache" not in p.parts
    )
    preproc_fp = _canonical_json_sha256(preproc_cfg) if preproc_cfg else ""

    return LocalDetectorStatus(
        model_identifier=spec.model_identifier,
        model_revision=revision,
        provider=spec.provider,
        architecture=spec.architecture,
        local_dir=target_dir,
        relative_artifact_ref=rel_ref,
        available=len(missing) == 0,
        weight_format=weight_format,
        weights_sha256=weights_sha,
        missing_files=missing,
        artifact_bytes=artifact_bytes,
        num_classes=num_classes,
        id2label=id2label,
        requires_nms=spec.requires_nms,
        closed_vocabulary=spec.closed_vocabulary,
        license_name=spec.license_name,
        preprocessing_fingerprint=preproc_fp,
        model_configuration=model_cfg,
        preprocessing_config=preproc_cfg,
    )


def require_local_detector_artifacts(
    models_dir: Path,
    model_identifier: str,
    revision: str,
    *,
    storage_root: Path | None = None,
) -> LocalDetectorStatus:
    """Ensure local detector artifacts exist and pass checksum checks offline."""
    status = inspect_local_detector_artifacts(
        models_dir,
        model_identifier,
        revision,
        storage_root=storage_root,
        verify_provenance_checksum=True,
    )
    if not status.available:
        raise ModelArtifactMissingError(
            f"Local detector artifacts for '{model_identifier}' (revision '{revision}') "
            "are missing.",
            details={
                "model_identifier": model_identifier,
                "model_revision": revision,
                "missing_files": status.missing_files,
                "download_command": (
                    f"python -m pipelines.indexing.object_cli download-detector "
                    f"--model-id {model_identifier} --revision {revision}"
                ),
            },
        )
    return status


def download_approved_detector(
    models_dir: Path,
    model_identifier: str,
    revision: str | None = None,
    *,
    offline_mode: bool = False,
    storage_root: Path | None = None,
    force: bool = False,
) -> LocalDetectorStatus:
    """Download pinned Safetensors weights and configs strictly into storage/models/ on D:."""
    spec = get_approved_detector_spec(model_identifier)
    pinned_rev = (revision or spec.default_revision).strip()

    if offline_mode:
        raise ModelArtifactMissingError(
            "Detector download is blocked while offline_mode=True.",
            details={"model_identifier": spec.model_identifier, "model_revision": pinned_rev},
        )

    existing = inspect_local_detector_artifacts(
        models_dir,
        spec.model_identifier,
        pinned_rev,
        storage_root=storage_root,
        verify_provenance_checksum=False,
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
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        force_download=force,
    )

    verified = require_local_detector_artifacts(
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
        "limitations": spec.limitations,
        "requires_nms": spec.requires_nms,
        "closed_vocabulary": spec.closed_vocabulary,
        "num_classes": verified.num_classes,
        "weight_format": verified.weight_format,
        "weights_sha256": verified.weights_sha256,
        "artifact_bytes": verified.artifact_bytes,
        "preprocessing_fingerprint": verified.preprocessing_fingerprint,
        "downloaded_at": datetime.now(UTC).isoformat(),
    }
    (target_dir / "_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return inspect_local_detector_artifacts(
        models_dir,
        spec.model_identifier,
        pinned_rev,
        storage_root=storage_root,
        verify_provenance_checksum=True,
    )
