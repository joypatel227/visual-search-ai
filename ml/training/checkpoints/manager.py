"""Atomic Safetensors checkpoint management, SHA-256 verification, pruning, & resume."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from backend.app.core.exceptions import StorageError, ValidationAppError


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class CheckpointMetadata:
    """Complete provenance and checksum manifest for one local adapter checkpoint."""

    run_id: str
    checkpoint_name: str
    base_model_identifier: str
    base_model_revision: str
    base_model_artifact_checksum: str
    adapter_architecture: str
    adapter_parameter_count: int
    dataset_fingerprint: str
    training_config: dict[str, Any]
    epoch: int
    step: int
    validation_metrics: dict[str, float | None]
    random_seed: int
    weights_sha256: str
    checkpoint_checksum: str
    status: str  # "checkpoint" | "best" | "interrupted" | "completed"
    created_at_utc: str
    has_optimizer_state: bool = False


def save_training_checkpoint(
    *,
    checkpoints_root: Path,
    run_id: str,
    checkpoint_name: str,
    adapter_state_dict: dict[str, torch.Tensor],
    base_model_identifier: str,
    base_model_revision: str,
    base_model_artifact_checksum: str,
    adapter_architecture: str,
    adapter_parameter_count: int,
    dataset_fingerprint: str,
    training_config: dict[str, Any],
    epoch: int,
    step: int,
    validation_metrics: dict[str, float | None],
    random_seed: int,
    status: str = "checkpoint",
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
    retain_last_k: int = 3,
    is_best: bool = False,
) -> tuple[Path, CheckpointMetadata]:
    """Atomically write Safetensors adapter weights, optional trainer state, & metadata."""
    run_dir = (checkpoints_root / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    target_dir = run_dir / checkpoint_name
    tmp_dir = run_dir / f".tmp_{checkpoint_name}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        weights_file = tmp_dir / "adapter_weights.safetensors"
        clean_state = {
            k: v.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            for k, v in adapter_state_dict.items()
        }
        safetensors_save_file(clean_state, str(weights_file))
        w_sha = _sha256_file(weights_file)

        has_opt = optimizer_state is not None
        if has_opt:
            trainer_payload = {
                "optimizer_state_dict": optimizer_state,
                "scheduler_state_dict": scheduler_state,
                "epoch": int(epoch),
                "step": int(step),
            }
            torch.save(trainer_payload, tmp_dir / "trainer_state.pt")

        meta_no_sum = {
            "run_id": run_id,
            "checkpoint_name": checkpoint_name,
            "base_model_identifier": base_model_identifier,
            "base_model_revision": base_model_revision,
            "base_model_artifact_checksum": base_model_artifact_checksum,
            "adapter_architecture": adapter_architecture,
            "adapter_parameter_count": int(adapter_parameter_count),
            "dataset_fingerprint": dataset_fingerprint,
            "training_config": training_config,
            "epoch": int(epoch),
            "step": int(step),
            "validation_metrics": validation_metrics,
            "random_seed": int(random_seed),
            "weights_sha256": w_sha,
            "status": status,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "has_optimizer_state": has_opt,
        }
        canon = json.dumps(meta_no_sum, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        ckpt_sum = hashlib.sha256((canon + w_sha).encode("utf-8")).hexdigest()
        full_meta = CheckpointMetadata(**meta_no_sum, checkpoint_checksum=ckpt_sum)

        (tmp_dir / "checkpoint_metadata.json").write_text(
            json.dumps(asdict(full_meta), indent=2, ensure_ascii=True), encoding="utf-8"
        )
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        os.replace(tmp_dir, target_dir)

        if is_best:
            best_dir = run_dir / "best"
            best_tmp = run_dir / f".tmp_best_{uuid.uuid4().hex[:8]}"
            shutil.copytree(target_dir, best_tmp)
            if best_dir.exists():
                shutil.rmtree(best_dir, ignore_errors=True)
            os.replace(best_tmp, best_dir)

        # Prune older rotating epoch checkpoints while always preserving 'best' & 'interrupted'
        _prune_checkpoints(run_dir, retain_last_k=retain_last_k)
        return target_dir, full_meta
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise StorageError(
            f"Failed to atomically save checkpoint '{checkpoint_name}': {exc}"
        ) from exc


def _prune_checkpoints(run_dir: Path, *, retain_last_k: int) -> None:
    if retain_last_k < 1 or not run_dir.is_dir():
        return
    protected = {"best", "interrupted"}
    candidates = [
        p
        for p in run_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".tmp_") and p.name not in protected
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in candidates[retain_last_k:]:
        shutil.rmtree(stale, ignore_errors=True)


def inspect_training_checkpoint(
    checkpoint_dir: Path,
) -> tuple[CheckpointMetadata, bool, tuple[str, ...]]:
    """Read metadata and audit Safetensors & manifest SHA-256 checksums without loading."""
    meta_file = checkpoint_dir / "checkpoint_metadata.json"
    weights_file = checkpoint_dir / "adapter_weights.safetensors"
    if not meta_file.is_file():
        raise FileNotFoundError(f"Checkpoint metadata missing at: {checkpoint_dir}")
    raw = json.loads(meta_file.read_text(encoding="utf-8"))
    meta = CheckpointMetadata(**raw)
    issues: list[str] = []

    if not weights_file.is_file():
        issues.append("adapter_weights.safetensors is missing from checkpoint directory.")
    else:
        actual_w = _sha256_file(weights_file)
        if actual_w != meta.weights_sha256:
            issues.append(
                f"Safetensors SHA-256 mismatch: expected {meta.weights_sha256}, got {actual_w}."
            )
        meta_copy = dict(raw)
        meta_copy.pop("checkpoint_checksum", None)
        canon = json.dumps(meta_copy, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        expected_ckpt_sum = hashlib.sha256(
            (canon + meta.weights_sha256).encode("utf-8")
        ).hexdigest()
        if expected_ckpt_sum != meta.checkpoint_checksum:
            issues.append(
                "Checkpoint metadata checksum mismatch (manifest or weights were modified)."
            )

    return meta, len(issues) == 0, tuple(issues)


def load_training_checkpoint(
    checkpoint_dir: Path,
    *,
    expected_base_model_identifier: str | None = None,
    expected_base_model_revision: str | None = None,
    expected_adapter_architecture: str | None = None,
    load_trainer_state: bool = False,
) -> dict[str, Any]:
    """Verify checksums & base-model compatibility cleanly before returning weights."""
    meta, integrity_ok, issues = inspect_training_checkpoint(checkpoint_dir)
    if not integrity_ok:
        raise ValidationAppError(
            "Checkpoint integrity verification failed: " + "; ".join(issues),
            error_code="corrupted_checkpoint",
        )
    if (
        expected_base_model_identifier
        and meta.base_model_identifier != expected_base_model_identifier
    ):
        raise ValidationAppError(
            f"Checkpoint base model mismatch: expected '{expected_base_model_identifier}', "
            f"got '{meta.base_model_identifier}'.",
            error_code="incompatible_checkpoint",
        )
    if expected_base_model_revision and meta.base_model_revision != expected_base_model_revision:
        raise ValidationAppError(
            f"Checkpoint revision mismatch: expected '{expected_base_model_revision}', "
            f"got '{meta.base_model_revision}'.",
            error_code="incompatible_checkpoint",
        )
    if expected_adapter_architecture and meta.adapter_architecture != expected_adapter_architecture:
        raise ValidationAppError(
            f"Checkpoint adapter mismatch: expected '{expected_adapter_architecture}', "
            f"got '{meta.adapter_architecture}'.",
            error_code="incompatible_checkpoint",
        )

    weights = safetensors_load_file(
        str(checkpoint_dir / "adapter_weights.safetensors"), device="cpu"
    )
    trainer_state = None
    tfile = checkpoint_dir / "trainer_state.pt"
    if load_trainer_state and tfile.is_file():
        trainer_state = torch.load(str(tfile), map_location="cpu", weights_only=True)

    return {
        "metadata": meta,
        "adapter_state_dict": weights,
        "trainer_state": trainer_state,
    }


def list_training_checkpoints(
    checkpoints_root: Path, *, run_id: str | None = None
) -> list[dict[str, Any]]:
    """List persisted local checkpoints with integrity status."""
    if not checkpoints_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    run_dirs = [checkpoints_root / run_id] if run_id else sorted(checkpoints_root.iterdir())
    for rdir in run_dirs:
        if not rdir.is_dir() or rdir.name.startswith(".tmp_"):
            continue
        for cdir in sorted(rdir.iterdir()):
            if not cdir.is_dir() or cdir.name.startswith(".tmp_"):
                continue
            if not (cdir / "checkpoint_metadata.json").is_file():
                continue
            meta, ok, issues = inspect_training_checkpoint(cdir)
            out.append(
                {
                    "run_id": meta.run_id,
                    "directory_name": cdir.name,
                    "checkpoint_name": meta.checkpoint_name,
                    "path": str(cdir),
                    "epoch": meta.epoch,
                    "step": meta.step,
                    "status": meta.status,
                    "adapter_architecture": meta.adapter_architecture,
                    "base_model_identifier": meta.base_model_identifier,
                    "weights_sha256": meta.weights_sha256,
                    "integrity_ok": ok,
                    "issues": list(issues),
                    "validation_metrics": meta.validation_metrics,
                }
            )
    return out
