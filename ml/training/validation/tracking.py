"""Local reproducible training experiment persistence & labeled learning curves."""

from __future__ import annotations

import csv
import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.evaluation.experiments.tracker import (
    ExperimentMetadata,
    capture_runtime_environment,
    resolve_git_commit,
)


def save_training_experiment(
    *,
    experiments_dir: Path,
    experiment_name: str,
    experiment_type: str,
    dataset_id: str,
    dataset_version: str,
    dataset_checksum: str,
    model_identifier: str,
    model_revision: str,
    model_artifact_checksum: str,
    preprocessing_fingerprint: str,
    training_config: dict[str, Any],
    metrics: dict[str, Any],
    history: Sequence[dict[str, Any]] = (),
    random_seed: int = 42,
    status: str = "completed",
    limitations: Sequence[str] = (),
    experiment_id: str | None = None,
    project_root: Path | None = None,
) -> Path:
    """Persist structured training run artifacts alongside Phase 09 registry.jsonl."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    exp_id = (
        experiment_id or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )
    exp_dir = experiments_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    meta = ExperimentMetadata(
        experiment_id=exp_id,
        experiment_name=experiment_name,
        experiment_type=experiment_type,
        created_at_utc=datetime.now(UTC).isoformat(),
        git_commit=resolve_git_commit(project_root or Path.cwd()),
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        dataset_checksum=dataset_checksum,
        model_identifier=model_identifier,
        model_revision=model_revision,
        model_artifact_checksum=model_artifact_checksum,
        preprocessing_fingerprint=preprocessing_fingerprint,
        retrieval_config=training_config,
        random_seed=random_seed,
        runtime_environment=capture_runtime_environment(),
        metric_definitions={
            "train_batch_loss": (
                "Mean symmetric multi-positive InfoNCE + preservation loss per epoch."
            ),
            "val_loss": (
                "Validation contrastive loss computed strictly over unseen-media val pairs."
            ),
            "val_mrr@5": "Validation Mean Reciprocal Rank@5 over unseen-media pairs.",
            "val_pos_neg_margin": "Mean positive cosine minus negative cosine on val split.",
        },
        status=status,
        limitations=tuple(limitations),
    )

    (exp_dir / "metadata.json").write_text(
        json.dumps(asdict(meta), indent=2, ensure_ascii=True), encoding="utf-8"
    )
    (exp_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    (exp_dir / "history.json").write_text(
        json.dumps(list(history), indent=2, ensure_ascii=True), encoding="utf-8"
    )

    if history:
        fieldnames = sorted({k for row in history for k in row})
        csv_path = exp_dir / "training_history.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in history:
                writer.writerow(row)

    reg_file = experiments_dir / "registry.jsonl"
    reg_entry = {
        "experiment_id": exp_id,
        "experiment_name": experiment_name,
        "experiment_type": experiment_type,
        "created_at_utc": meta.created_at_utc,
        "dataset_id": dataset_id,
        "model_identifier": model_identifier,
        "status": status,
    }
    with reg_file.open("a", encoding="utf-8") as rfh:
        rfh.write(json.dumps(reg_entry, ensure_ascii=True) + "\n")

    return exp_dir


def render_training_curves(
    *,
    charts_dir: Path,
    run_name: str,
    model_identifier: str,
    history: Sequence[dict[str, Any]],
    dataset_label: str,
) -> list[Path]:
    """Plot genuine observed training/validation curves with mandatory provenance labels."""
    if len(history) < 2:
        return []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    epochs = [int(r["epoch"]) for r in history]
    subtitle = f"Run={run_name} | Model={model_identifier} | {dataset_label}"

    tr_losses = [r.get("train_batch_loss") for r in history]
    va_losses = [r.get("val_loss") for r in history]
    if all(v is not None for v in tr_losses):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(epochs, [float(v) for v in tr_losses], marker="o", label="Train Batch Loss")
        if all(v is not None for v in va_losses):
            ax.plot(epochs, [float(v) for v in va_losses], marker="s", label="Val Contrastive Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Contrastive Loss")
        ax.set_xticks(epochs)
        ax.set_title(f"Training & Validation Loss Curve\n{subtitle}", fontsize=8.5)
        ax.legend()
        fig.tight_layout()
        p = charts_dir / "loss_curve.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    va_mrrs = [r.get("val_mrr@5") for r in history]
    va_r1s = [r.get("val_recall@1") for r in history]
    if all(v is not None for v in va_mrrs):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(epochs, [float(v) for v in va_mrrs], marker="o", label="Val MRR@5")
        if all(v is not None for v in va_r1s):
            ax.plot(epochs, [float(v) for v in va_r1s], marker="^", label="Val Recall@1")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Metric Score")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(epochs)
        ax.set_title(f"Validation Retrieval Curve\n{subtitle}", fontsize=8.5)
        ax.legend()
        fig.tight_layout()
        p = charts_dir / "val_metrics_curve.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    return saved
