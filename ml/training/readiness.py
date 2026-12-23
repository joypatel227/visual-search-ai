"""Hardware resource estimation and mandatory Phase 10 Training Readiness Gate."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psutil

from ml.encoders.model_manager import APPROVED_MODELS, inspect_local_artifacts

ReadinessStatusType = Literal[
    "ready_for_training",
    "ready_for_smoke_test_only",
    "blocked_insufficient_data",
    "blocked_insufficient_memory",
    "blocked_insufficient_storage",
    "blocked_incompatible_runtime",
    "blocked_missing_annotations",
]

AdaptationLevelType = Literal[
    "baseline_frozen",
    "projection",
    "lora",
    "partial_finetune",
    "full_finetune",
]


def _read_windows_commit_gib() -> tuple[float | None, float | None]:
    try:

        class _MEM(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEM()
        ms.dwLength = ctypes.sizeof(_MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return (
            round(ms.ullTotalPageFile / (1024**3), 3),
            round(ms.ullAvailPageFile / (1024**3), 3),
        )
    except Exception:
        return None, None


def inspect_training_host_resources(
    *,
    models_dir: Path,
    storage_root: Path,
    base_model_identifier: str = "openai/clip-vit-base-patch32",
    base_model_revision: str | None = None,
) -> dict[str, Any]:
    """Measure host disk, RAM, commit headroom, GPU, Torch CUDA, and optional PEFT state."""
    du_c = shutil.disk_usage("C:\\") if Path("C:\\").exists() else shutil.disk_usage("/")
    du_d = shutil.disk_usage("D:\\") if Path("D:\\").exists() else shutil.disk_usage(storage_root)
    vm = psutil.virtual_memory()
    c_tot, c_avail = _read_windows_commit_gib()

    cuda_avail = False
    torch_ver = "NOT_INSTALLED"
    try:
        import torch

        torch_ver = str(torch.__version__)
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        pass

    pkg_versions: dict[str, str] = {}
    for pkg in ("torch", "transformers", "safetensors", "peft", "accelerate", "bitsandbytes"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "NOT_INSTALLED"

    spec = APPROVED_MODELS.get(base_model_identifier)
    rev = base_model_revision or (spec.default_revision if spec else "unknown")
    art = inspect_local_artifacts(models_dir, base_model_identifier, rev, storage_root=storage_root)

    return {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_logical_cores": os.cpu_count(),
        "disk_c_free_gib": round(du_c.free / (1024**3), 3),
        "disk_d_free_gib": round(du_d.free / (1024**3), 3),
        "ram_total_gib": round(vm.total / (1024**3), 3),
        "ram_available_gib": round(vm.available / (1024**3), 3),
        "commit_total_gib": c_tot,
        "commit_available_gib": c_avail,
        "torch_version": torch_ver,
        "torch_cuda_available": cuda_avail,
        "peft_installed": pkg_versions.get("peft") != "NOT_INSTALLED",
        "packages": pkg_versions,
        "base_model_available_offline": art.available,
        "base_model_artifact_bytes": art.artifact_bytes,
    }


def estimate_training_resources(
    *,
    adaptation_level: AdaptationLevelType,
    num_samples: int = 200,
    batch_size: int = 16,
    embedding_dim: int = 512,
    lora_rank: int = 4,
    num_checkpoints_retained: int = 3,
) -> dict[str, Any]:
    """Compute transparent RAM, temporary staging, and checkpoint storage estimates."""
    if adaptation_level in {"baseline_frozen", "projection"}:
        # Cached float32 embedding tensors only (~1.0-2.0 MB for projection MLP + AdamW moments)
        param_count = embedding_dim * embedding_dim * 2 if adaptation_level == "projection" else 0
        ckpt_mb = round((param_count * 4 * 3) / (1024**2) + 0.5, 2)
        emb_cache_mb = round((max(1, num_samples) * embedding_dim * 4 * 2) / (1024**2), 2)
        est_peak_ram_gb = 0.65 if adaptation_level == "projection" else 0.45
        temp_storage_mb = round(ckpt_mb * num_checkpoints_retained + emb_cache_mb + 20.0, 2)
        min_free_ram_gb = 0.40
    elif adaptation_level == "lora":
        # Requires CLIP model forward/backward activations + LoRA weights
        # Estimate ~1.3M trainable params if q/v across 24 layers (512/768 widths)
        param_count = max(100_000, lora_rank * 512 * 4 * 24)
        ckpt_mb = round((param_count * 4 * 3) / (1024**2) + 2.0, 2)
        # Model + activations on batch_size
        est_peak_ram_gb = round(1.35 + batch_size * 0.14, 2)
        temp_storage_mb = round(ckpt_mb * num_checkpoints_retained + 100.0, 2)
        min_free_ram_gb = 2.00
    else:
        # Partial or full ViT-B/32 (~151M params) forward + backward + AdamW states (~1.8 GB states)
        param_count = 151_000_000 if adaptation_level == "full_finetune" else 35_000_000
        ckpt_mb = round((param_count * 4 * 3) / (1024**2), 2)
        est_peak_ram_gb = round(2.60 + batch_size * 0.25, 2)
        temp_storage_mb = round(ckpt_mb * num_checkpoints_retained + 250.0, 2)
        min_free_ram_gb = 4.00

    return {
        "adaptation_level": adaptation_level,
        "estimated_trainable_params": param_count,
        "estimated_peak_ram_gib": est_peak_ram_gb,
        "recommended_min_free_ram_gib": min_free_ram_gb,
        "estimated_single_checkpoint_mb": ckpt_mb,
        "estimated_total_storage_with_temp_mb": temp_storage_mb,
        "cpu_practical": adaptation_level in {"baseline_frozen", "projection"},
        "gpu_recommended_or_required": adaptation_level
        in {"lora", "partial_finetune", "full_finetune"},
    }


@dataclass(frozen=True)
class TrainingReadinessReport:
    """Explicit multi-factor verdict gating Phase 10 model adaptation."""

    evaluated_at_utc: str
    mode: Literal["real_training", "smoke_test"]
    adaptation_level: AdaptationLevelType
    status: ReadinessStatusType
    real_training_eligible: bool
    smoke_test_eligible: bool
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    checks: dict[str, dict[str, Any]]
    host_resources: dict[str, Any]
    resource_estimate: dict[str, Any]
    dataset_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_training_readiness(
    *,
    dataset_stats: dict[str, Any],
    models_dir: Path,
    storage_root: Path,
    adaptation_level: AdaptationLevelType = "projection",
    mode: Literal["real_training", "smoke_test"] = "real_training",
    min_images: int = 100,
    min_queries: int = 100,
    min_val_queries: int = 20,
    min_test_queries: int = 20,
    min_hard_negatives: int = 20,
    require_unseen_media_split: bool = True,
    require_human_verified: bool = True,
    min_ram_avail_gib: float | None = None,
    min_disk_d_avail_gib: float = 1.0,
    min_disk_c_avail_gib: float = 0.5,
    base_model_identifier: str = "openai/clip-vit-base-patch32",
    base_model_revision: str | None = None,
    host_resources_override: dict[str, Any] | None = None,
) -> TrainingReadinessReport:
    """Evaluate all 13 readiness criteria and assign an explicit non-bypassable status."""
    host = host_resources_override or inspect_training_host_resources(
        models_dir=models_dir,
        storage_root=storage_root,
        base_model_identifier=base_model_identifier,
        base_model_revision=base_model_revision,
    )
    img_count = int(dataset_stats.get("unique_images", 0))
    est = estimate_training_resources(
        adaptation_level=adaptation_level,
        num_samples=max(8, img_count),
    )
    req_ram = (
        float(min_ram_avail_gib)
        if min_ram_avail_gib is not None
        else float(est["recommended_min_free_ram_gib"])
    )

    ram_ok = float(host["ram_available_gib"]) >= req_ram
    disk_d_ok = float(host["disk_d_free_gib"]) >= min_disk_d_avail_gib
    disk_c_ok = float(host["disk_c_free_gib"]) >= min_disk_c_avail_gib
    model_ok = bool(host.get("base_model_available_offline", False))

    # Runtime check: full finetuning forbidden on current CPU-constrained host
    runtime_ok = True
    runtime_note = "CPU FP32 available for lightweight adaptation and smoke checks."
    if adaptation_level in {"partial_finetune", "full_finetune"} and not host.get(
        "torch_cuda_available"
    ):
        runtime_ok = False
        runtime_note = f"{adaptation_level} requires GPU CUDA runtime; PyTorch CUDA is unavailable."
    elif (
        adaptation_level == "lora"
        and mode == "real_training"
        and not host.get("torch_cuda_available")
    ):
        runtime_ok = False
        runtime_note = (
            "Real backbone LoRA training is blocked on CPU-only PyTorch under low memory "
            "(smoke_test uses pure-PyTorch LoRALinear cleanly when memory permits)."
        )

    human_verified_samples = int(dataset_stats.get("human_verified_samples", 0))
    total_samples = int(dataset_stats.get("total_samples", 0))
    val_count = int(dataset_stats.get("val_samples", 0))
    test_count = int(dataset_stats.get("test_samples", 0))
    hn_links = int(dataset_stats.get("hard_negative_links", 0))
    leak_ok = bool(dataset_stats.get("leakage_audit_passed", False))
    split_protocol = str(dataset_stats.get("split_protocol", "unknown"))
    unseen_ok = (split_protocol == "unseen_media_split") if require_unseen_media_split else True
    license_ok = bool(dataset_stats.get("license_compatible", True))
    pos_diversity_ok = int(dataset_stats.get("semantic_group_count", 0)) >= min(15, min_images // 5)
    neg_diversity_ok = hn_links >= min_hard_negatives or total_samples >= min_queries

    checks: dict[str, dict[str, Any]] = {
        "dataset_size": {
            "passed": img_count >= min_images and total_samples >= min_queries,
            "unique_images": img_count,
            "min_images": min_images,
            "total_samples": total_samples,
            "min_queries": min_queries,
        },
        "annotation_quality": {
            "passed": (human_verified_samples >= min_queries) if require_human_verified else True,
            "human_verified_samples": human_verified_samples,
            "required_human_verified": min_queries if require_human_verified else 0,
        },
        "positive_pair_diversity": {
            "passed": pos_diversity_ok,
            "semantic_group_count": int(dataset_stats.get("semantic_group_count", 0)),
        },
        "negative_pair_diversity": {
            "passed": neg_diversity_ok,
            "hard_negative_links": hn_links,
        },
        "hard_negative_availability": {
            "passed": hn_links >= min_hard_negatives,
            "hard_negative_links": hn_links,
            "min_required": min_hard_negatives,
        },
        "duplicate_leakage": {"passed": leak_ok},
        "train_val_test_separation": {
            "passed": val_count >= min_val_queries and test_count >= min_test_queries and leak_ok,
            "val_samples": val_count,
            "test_samples": test_count,
            "min_val": min_val_queries,
            "min_test": min_test_queries,
        },
        "unseen_media_evaluation": {
            "passed": unseen_ok,
            "split_protocol": split_protocol,
        },
        "model_compatibility": {
            "passed": model_ok,
            "base_model": base_model_identifier,
            "peft_installed": bool(host.get("peft_installed", False)),
            "native_lora_available": True,
        },
        "license_compatibility": {"passed": license_ok},
        "hardware_availability": {
            "passed": runtime_ok,
            "cuda_available": bool(host.get("torch_cuda_available", False)),
            "note": runtime_note,
        },
        "memory_headroom": {
            "passed": ram_ok,
            "ram_available_gib": host["ram_available_gib"],
            "required_min_ram_gib": req_ram,
        },
        "storage_headroom": {
            "passed": disk_d_ok and disk_c_ok,
            "disk_d_free_gib": host["disk_d_free_gib"],
            "disk_c_free_gib": host["disk_c_free_gib"],
        },
    }

    blocking_reasons: list[str] = []
    warnings: list[str] = []

    if not model_ok or not runtime_ok:
        status: ReadinessStatusType = "blocked_incompatible_runtime"
        if not model_ok:
            blocking_reasons.append(f"Base model '{base_model_identifier}' missing offline cache.")
        if not runtime_ok:
            blocking_reasons.append(runtime_note)
    elif not ram_ok:
        status = "blocked_insufficient_memory"
        blocking_reasons.append(
            f"Available physical RAM ({host['ram_available_gib']} GiB) < required "
            f"({req_ram} GiB) for '{adaptation_level}'."
        )
    elif not (disk_d_ok and disk_c_ok):
        status = "blocked_insufficient_storage"
        blocking_reasons.append(
            f"Free disk D={host['disk_d_free_gib']} GiB / C={host['disk_c_free_gib']} GiB "
            "below required safety minimum."
        )
    elif mode == "smoke_test":
        status = "ready_for_smoke_test_only"
        warnings.append(
            "Smoke-test verification verifies forward/loss/backward/checkpoint pipeline mechanics "
            "only; real domain fine-tuning remains governed by dataset and annotation readiness."
        )
    elif require_human_verified and human_verified_samples < min_queries and total_samples > 0:
        if img_count < min_images:
            status = "blocked_insufficient_data"
            blocking_reasons.append(
                f"Authorized unique images ({img_count}) < minimum pilot target ({min_images}); "
                f"human-verified samples ({human_verified_samples}) < {min_queries}."
            )
        else:
            status = "blocked_missing_annotations"
            blocking_reasons.append(
                f"Human-verified training samples ({human_verified_samples}) < {min_queries}."
            )
    elif not checks["dataset_size"]["passed"] or not checks["train_val_test_separation"]["passed"]:
        status = "blocked_insufficient_data"
        blocking_reasons.append(
            f"Insufficient dataset/split size: unique_images={img_count}, "
            f"total_samples={total_samples}, val={val_count}, test={test_count}."
        )
    elif not unseen_ok or not leak_ok:
        status = "blocked_insufficient_data"
        blocking_reasons.append(
            f"Unseen-media leakage gate failed (protocol={split_protocol}, leakage_ok={leak_ok})."
        )
    else:
        status = "ready_for_training"

    if not host.get("torch_cuda_available"):
        warnings.append("PyTorch is CPU-only (cuda_available=False); RTX 4050 GPU is unused.")
    if not host.get("peft_installed"):
        warnings.append("Optional 'peft' library not installed; using native PyTorch LoRALinear.")

    smoke_ok = model_ok and disk_d_ok and disk_c_ok and float(host["ram_available_gib"]) >= 0.35
    real_ok = status == "ready_for_training"

    return TrainingReadinessReport(
        evaluated_at_utc=datetime.now(UTC).isoformat(),
        mode=mode,
        adaptation_level=adaptation_level,
        status=status,
        real_training_eligible=real_ok,
        smoke_test_eligible=smoke_ok,
        blocking_reasons=tuple(blocking_reasons),
        warnings=tuple(warnings),
        checks=checks,
        host_resources=host,
        resource_estimate=est,
        dataset_summary=dict(dataset_stats),
    )
