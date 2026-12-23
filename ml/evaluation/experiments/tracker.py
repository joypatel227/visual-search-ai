"""Reproducible local JSON/JSONL/CSV experiment tracking and Matplotlib chart generation."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.evaluation.statistics.summary import summarize_distribution


@dataclass(frozen=True)
class ExperimentMetadata:
    """Complete provenance snapshot persisted alongside every experiment run."""

    experiment_id: str
    experiment_name: str
    experiment_type: str
    created_at_utc: str
    git_commit: str
    dataset_id: str
    dataset_version: str
    dataset_checksum: str
    model_identifier: str
    model_revision: str
    model_artifact_checksum: str
    preprocessing_fingerprint: str
    retrieval_config: dict[str, Any]
    random_seed: int
    runtime_environment: dict[str, Any]
    metric_definitions: dict[str, str]
    status: str = "completed"
    limitations: tuple[str, ...] = field(default_factory=tuple)


def resolve_git_commit(project_root: Path) -> str:
    """Return short HEAD commit hash if inside a git repository, else 'no_git_repo'."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip() or "no_git_head"
    except Exception:
        return "no_git_repo"


def capture_runtime_environment() -> dict[str, Any]:
    """Capture non-sensitive local Python, PyTorch, SQLite, and host hardware summary."""
    import sqlite3

    import psutil

    torch_ver = "unavailable"
    cuda_avail = False
    try:
        import torch

        torch_ver = str(torch.__version__)
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        pass
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch_ver,
        "cuda_available": cuda_avail,
        "sqlite_version": sqlite3.sqlite_version,
        "ram_total_gib": round(vm.total / (1024**3), 3),
        "ram_available_gib": round(vm.available / (1024**3), 3),
    }


def save_experiment_run(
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
    retrieval_config: dict[str, Any],
    metrics: dict[str, Any],
    per_query: Sequence[dict[str, Any]] = (),
    strategy_summary_rows: Sequence[dict[str, Any]] = (),
    metric_definitions: dict[str, str] | None = None,
    random_seed: int = 42,
    status: str = "completed",
    limitations: Sequence[str] = (),
    experiment_id: str | None = None,
    project_root: Path | None = None,
) -> Path:
    """Persist structured JSON, JSONL index entry, CSV table, and optional PNG plots."""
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
        retrieval_config=retrieval_config,
        random_seed=random_seed,
        runtime_environment=capture_runtime_environment(),
        metric_definitions=metric_definitions
        or {
            "mrr@k": "Mean Reciprocal Rank across positive queries with >=1 relevant item.",
            "ndcg@k": "Normalized Discounted Cumulative Gain (binary or graded gain).",
            "map@k": "Mean Average Precision at cutoff K across positive queries.",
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
    (exp_dir / "per_query.json").write_text(
        json.dumps(list(per_query), indent=2, ensure_ascii=True), encoding="utf-8"
    )

    if strategy_summary_rows:
        fieldnames = sorted({k for row in strategy_summary_rows for k in row})
        csv_path = exp_dir / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in strategy_summary_rows:
                writer.writerow(row)

    # Append index line cleanly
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


def render_evaluation_charts(
    *,
    charts_dir: Path,
    experiment_name: str,
    model_identifier: str,
    dataset_count: int,
    strategy_rows: Sequence[dict[str, Any]] = (),
    threshold_sweep: Sequence[dict[str, Any]] = (),
    positive_sims: Sequence[float] = (),
    negative_sims: Sequence[float] = (),
    latencies_ms: Sequence[float] = (),
) -> list[Path]:
    """Generate labeled Matplotlib charts only when sample counts justify visualization."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    subtitle = f"Model={model_identifier} | Queries/Samples={dataset_count} | {experiment_name}"

    if len(strategy_rows) >= 2:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        names = [str(r["strategy"]) for r in strategy_rows]
        mrrs = [float(r.get("mrr_at_k") or 0.0) for r in strategy_rows]
        ndcgs = [float(r.get("ndcg_at_k") or 0.0) for r in strategy_rows]
        xs = list(range(len(names)))
        width = 0.36
        ax.bar([x - width / 2 for x in xs], mrrs, width=width, label="MRR@K")
        ax.bar([x + width / 2 for x in xs], ndcgs, width=width, label="nDCG@K")
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"Retrieval Strategy Comparison\n{subtitle}", fontsize=9)
        ax.legend()
        fig.tight_layout()
        p = charts_dir / "strategy_comparison.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    if len(threshold_sweep) >= 3:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        thrs = [float(r["threshold"]) for r in threshold_sweep]
        f1s = [float(r["f1"]) for r in threshold_sweep]
        fprs = [float(r["fpr_nomatch_leaked"] or 0.0) for r in threshold_sweep]
        ax.plot(thrs, f1s, marker="o", label="Match F1")
        ax.plot(thrs, fprs, marker="s", label="OOD Leak FPR")
        ax.set_xlabel("Uncalibrated Cosine Similarity Threshold")
        ax.set_ylabel("Rate")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"No-Match Threshold Sweep\n{subtitle}", fontsize=9)
        ax.legend()
        fig.tight_layout()
        p = charts_dir / "nomatch_threshold_sweep.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    if len(positive_sims) >= 5 and len(negative_sims) >= 5:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.hist(positive_sims, bins=12, alpha=0.65, label=f"Positive (n={len(positive_sims)})")
        ax.hist(negative_sims, bins=12, alpha=0.65, label=f"Negative (n={len(negative_sims)})")
        ax.set_xlabel("CLIP Cosine Similarity (Uncalibrated)")
        ax.set_ylabel("Count")
        ax.set_title(f"Positive vs Negative Similarity Distribution\n{subtitle}", fontsize=9)
        ax.legend()
        fig.tight_layout()
        p = charts_dir / "similarity_distributions.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    if len(latencies_ms) >= 5:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        dist = summarize_distribution(latencies_ms)
        ax.hist(latencies_ms, bins=10, alpha=0.8)
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Frequency")
        ax.set_title(
            f"Query Latency Histogram (p50={dist.p50} ms, p95={dist.p95} ms)\n{subtitle}",
            fontsize=9,
        )
        fig.tight_layout()
        p = charts_dir / "latency_distribution.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    return saved


def list_experiments(experiments_dir: Path) -> list[dict[str, Any]]:
    """List saved experiments ordered newest-first."""
    if not experiments_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(experiments_dir.iterdir(), reverse=True):
        meta_path = sub / "metadata.json"
        if sub.is_dir() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            out.append(
                {
                    "experiment_id": meta["experiment_id"],
                    "experiment_name": meta["experiment_name"],
                    "experiment_type": meta["experiment_type"],
                    "created_at_utc": meta["created_at_utc"],
                    "dataset_id": meta["dataset_id"],
                    "model_identifier": meta["model_identifier"],
                    "status": meta["status"],
                }
            )
    return out


def load_experiment(experiments_dir: Path, experiment_id: str) -> dict[str, Any]:
    """Load complete metadata and metrics for a persisted experiment."""
    exp_dir = experiments_dir / experiment_id
    if not (exp_dir / "metadata.json").is_file():
        raise FileNotFoundError(f"Experiment '{experiment_id}' not found in {experiments_dir}.")
    return {
        "metadata": json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8")),
        "metrics": json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8")),
        "per_query": (
            json.loads((exp_dir / "per_query.json").read_text(encoding="utf-8"))
            if (exp_dir / "per_query.json").is_file()
            else []
        ),
    }


def compare_experiments(
    experiments_dir: Path,
    exp_id_a: str,
    exp_id_b: str,
) -> dict[str, Any]:
    """Compare two saved local experiments cleanly including config & dataset differences."""
    a = load_experiment(experiments_dir, exp_id_a)
    b = load_experiment(experiments_dir, exp_id_b)
    return {
        "experiment_a": a["metadata"],
        "experiment_b": b["metadata"],
        "same_dataset_checksum": (
            a["metadata"]["dataset_checksum"] == b["metadata"]["dataset_checksum"]
        ),
        "same_model_revision": (
            a["metadata"]["model_identifier"] == b["metadata"]["model_identifier"]
            and a["metadata"]["model_revision"] == b["metadata"]["model_revision"]
        ),
        "metrics_a": a["metrics"],
        "metrics_b": b["metrics"],
    }
