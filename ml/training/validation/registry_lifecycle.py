"""Adapted model versioning, promotion gate, rollback, and before/after statistical comparison."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import (
    AdaptedModelVersion,
    MLModel,
    TrainingRunRecord,
)
from backend.app.modules.embeddings.repository import EmbeddingRepository
from ml.encoders.base import EncoderModelInfo
from ml.evaluation.statistics import paired_cluster_bootstrap


@dataclass(frozen=True)
class PromotionDecision:
    """Deterministic audit verdict deciding whether an adapted model may become active."""

    eligible: bool
    status: Literal["promoted", "rejected"]
    reasons: tuple[str, ...]
    metrics_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_promotion_eligibility(
    *,
    val_delta_mrr: float | None,
    test_delta_mrr: float | None,
    max_category_regression: float = 0.0,
    nomatch_fpr_delta: float = 0.0,
    latency_multiplier: float = 1.0,
    extra_rss_mb: float = 0.0,
    index_compatible: bool = True,
    reproducible: bool = True,
    is_smoke_test: bool = False,
    policy: dict[str, Any] | None = None,
) -> PromotionDecision:
    """Enforce conservative evidence-based promotion gates keeping pretrained baseline default."""
    cfg = policy or {}
    min_val_delta = float(cfg.get("min_val_mrr_delta", 0.015))
    min_test_delta = float(cfg.get("min_test_mrr_delta", 0.005))
    max_cat_reg = float(cfg.get("max_category_mrr_regression", 0.05))
    max_fpr_inc = float(cfg.get("max_nomatch_fpr_increase", 0.05))
    max_lat_mult = float(cfg.get("max_latency_multiplier", 1.35))
    max_rss = float(cfg.get("max_extra_rss_mb", 250.0))
    req_idx = bool(cfg.get("require_index_compatibility", True))

    reasons: list[str] = []
    if is_smoke_test:
        reasons.append(
            "Smoke-test / synthetic-fixture adapted models are never eligible for promotion."
        )
    if val_delta_mrr is None or val_delta_mrr < min_val_delta:
        reasons.append(
            f"Validation MRR delta ({val_delta_mrr}) < required threshold ({min_val_delta})."
        )
    if test_delta_mrr is None or test_delta_mrr < min_test_delta:
        reasons.append(
            f"Held-out unseen test MRR delta ({test_delta_mrr}) "
            f"< required threshold ({min_test_delta})."
        )
    if max_category_regression > max_cat_reg:
        reasons.append(
            f"Worst category MRR regression ({max_category_regression}) > allowed ({max_cat_reg})."
        )
    if nomatch_fpr_delta > max_fpr_inc:
        reasons.append(f"No-match FPR increase ({nomatch_fpr_delta}) > allowed ({max_fpr_inc}).")
    if latency_multiplier > max_lat_mult:
        reasons.append(
            f"Latency multiplier ({latency_multiplier:.3f}x) > allowed ({max_lat_mult:.3f}x)."
        )
    if extra_rss_mb > max_rss:
        reasons.append(
            f"Additional memory overhead ({extra_rss_mb:.1f} MB) > limit ({max_rss} MB)."
        )
    if req_idx and not index_compatible:
        reasons.append("Adapted model lacks isolated verified vector index compatibility.")
    if not reproducible:
        reasons.append("Run failed deterministic reproducibility verification.")

    eligible = len(reasons) == 0
    if eligible:
        reasons.append(
            "Adapted model passed validation, unseen-media test, regression, no-match, "
            "latency, memory, index-isolation, and reproducibility gates."
        )

    return PromotionDecision(
        eligible=eligible,
        status="promoted" if eligible else "rejected",
        reasons=tuple(reasons),
        metrics_summary={
            "val_delta_mrr": val_delta_mrr,
            "test_delta_mrr": test_delta_mrr,
            "max_category_regression": max_category_regression,
            "nomatch_fpr_delta": nomatch_fpr_delta,
            "latency_multiplier": round(float(latency_multiplier), 4),
            "extra_rss_mb": round(float(extra_rss_mb), 2),
            "index_compatible": index_compatible,
            "reproducible": reproducible,
            "is_smoke_test": is_smoke_test,
        },
    )


def compare_baseline_vs_adapted(
    *,
    baseline_per_query_mrr: Sequence[float],
    adapted_per_query_mrr: Sequence[float],
    cluster_ids: Sequence[str] | None = None,
    baseline_latency_ms: float | None = None,
    adapted_latency_ms: float | None = None,
    bootstrap_resamples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare frozen baseline and adapted models with paired cluster bootstrap CIs."""
    comp = paired_cluster_bootstrap(
        baseline_per_query_mrr,
        adapted_per_query_mrr,
        cluster_ids=cluster_ids,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    lat_mult = (
        round(float(adapted_latency_ms) / max(float(baseline_latency_ms), 1e-6), 4)
        if (baseline_latency_ms is not None and adapted_latency_ms is not None)
        else None
    )
    return {
        "n_queries": comp.n_queries,
        "n_clusters": comp.n_clusters,
        "baseline_mean_mrr": comp.baseline_mean,
        "adapted_mean_mrr": comp.candidate_mean,
        "mean_delta_mrr": comp.mean_delta,
        "median_delta_mrr": comp.median_delta,
        "ci_95_lower": comp.ci_95_lower,
        "ci_95_upper": comp.ci_95_upper,
        "bootstrap_resamples": comp.bootstrap_resamples,
        "small_sample_warning": comp.small_sample_warning,
        "baseline_latency_ms": baseline_latency_ms,
        "adapted_latency_ms": adapted_latency_ms,
        "latency_multiplier": lat_mult,
    }


class ModelAdaptationLifecycleService:
    """Manages SQLite training runs, isolated adapted MLModel records, promotion, & rollback."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.emb_repo = EmbeddingRepository(session)

    def _to_storage_relative_path(self, path: Path) -> str:
        resolved = path.resolve()
        root = self.storage_paths.storage_dir.resolve()
        if resolved.is_relative_to(root):
            return resolved.relative_to(root).as_posix()
        return resolved.as_posix()

    def record_training_run(
        self,
        *,
        run_id: str | None = None,
        run_name: str,
        adaptation_level: str,
        adapter_type: str,
        base_model_id: str | None,
        base_model_identifier: str,
        base_model_revision: str,
        dataset_id: str,
        dataset_version: str,
        dataset_checksum: str,
        status: str,
        readiness_status: str,
        trainable_params: int = 0,
        frozen_params: int = 0,
        best_epoch: int | None = None,
        best_step: int | None = None,
        best_val_metric: float | None = None,
        best_checkpoint_path: Path | None = None,
        checkpoint_checksum: str | None = None,
        config: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        random_seed: int = 42,
        error_summary: str | None = None,
    ) -> TrainingRunRecord:
        now = datetime.now(UTC)
        rid = run_id or str(uuid.uuid4())
        existing = self.session.get(TrainingRunRecord, rid)
        ckpt_rel = (
            self._to_storage_relative_path(best_checkpoint_path)
            if best_checkpoint_path is not None
            else None
        )
        if existing is None:
            row = TrainingRunRecord(
                id=rid,
                run_name=run_name,
                adaptation_level=adaptation_level,
                adapter_type=adapter_type,
                base_model_id=base_model_id,
                base_model_identifier=base_model_identifier,
                base_model_revision=base_model_revision,
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                dataset_checksum=dataset_checksum,
                status=status,
                readiness_status=readiness_status,
                trainable_params=int(trainable_params),
                frozen_params=int(frozen_params),
                best_epoch=best_epoch,
                best_step=best_step,
                best_val_metric=best_val_metric,
                best_checkpoint_path=ckpt_rel,
                checkpoint_checksum=checkpoint_checksum,
                config_json=json.dumps(config or {}, ensure_ascii=True),
                metrics_json=json.dumps(metrics or {}, ensure_ascii=True),
                random_seed=int(random_seed),
                error_summary=error_summary,
                started_at=now,
                completed_at=now if status in {"completed", "blocked", "failed"} else None,
            )
            self.session.add(row)
        else:
            row = existing
            row.status = status
            row.readiness_status = readiness_status
            row.trainable_params = int(trainable_params)
            row.frozen_params = int(frozen_params)
            row.best_epoch = best_epoch
            row.best_step = best_step
            row.best_val_metric = best_val_metric
            row.best_checkpoint_path = ckpt_rel
            row.checkpoint_checksum = checkpoint_checksum
            row.config_json = json.dumps(config or {}, ensure_ascii=True)
            row.metrics_json = json.dumps(metrics or {}, ensure_ascii=True)
            row.error_summary = error_summary
            if status in {"completed", "blocked", "failed"}:
                row.completed_at = now

        self.session.commit()
        self.session.refresh(row)
        return row

    def register_adapted_model(
        self,
        *,
        info: EncoderModelInfo,
        parent_ml_model_id: str | None,
        training_run_id: str | None,
        adaptation_level: str,
        adapter_type: str,
        adapter_checksum: str,
        checkpoint_path: Path,
        dataset_version: str,
        validation_metrics: dict[str, Any] | None = None,
        resource_requirements: dict[str, Any] | None = None,
        lifecycle_status: str = "experimental",
    ) -> AdaptedModelVersion:
        """Register an adapted MLModel strictly separate from baseline CLIP embeddings/indexes."""
        if (
            info.model_identifier == self.settings.default_model_id
            and info.model_revision == self.settings.default_model_revision
        ):
            raise ValidationAppError(
                "Adapted model must use a distinct model_identifier/revision so baseline "
                "pretrained CLIP artifacts and indexes remain completely isolated."
            )

        adapted_ml = self.emb_repo.get_or_create_model(info)
        existing_ver = self.session.execute(
            select(AdaptedModelVersion).where(AdaptedModelVersion.ml_model_id == adapted_ml.id)
        ).scalar_one_or_none()

        ckpt_rel = self._to_storage_relative_path(checkpoint_path)
        if existing_ver is None:
            ver = AdaptedModelVersion(
                id=str(uuid.uuid4()),
                ml_model_id=adapted_ml.id,
                parent_ml_model_id=parent_ml_model_id,
                training_run_id=training_run_id,
                adaptation_level=adaptation_level,
                adapter_type=adapter_type,
                lifecycle_status=lifecycle_status,
                adapter_checksum=adapter_checksum,
                checkpoint_relative_path=ckpt_rel,
                dataset_version=dataset_version,
                validation_metrics_json=json.dumps(validation_metrics or {}, ensure_ascii=True),
                resource_requirements_json=json.dumps(
                    resource_requirements or {}, ensure_ascii=True
                ),
                is_active_promoted=False,
            )
            self.session.add(ver)
        else:
            ver = existing_ver
            ver.lifecycle_status = lifecycle_status
            ver.adapter_checksum = adapter_checksum
            ver.checkpoint_relative_path = ckpt_rel
            ver.validation_metrics_json = json.dumps(validation_metrics or {}, ensure_ascii=True)
            ver.resource_requirements_json = json.dumps(
                resource_requirements or {}, ensure_ascii=True
            )

        self.session.commit()
        self.session.refresh(ver)
        return ver

    def promote_version(
        self,
        version_id: str,
        decision: PromotionDecision,
        *,
        allow_override: bool = False,
    ) -> AdaptedModelVersion:
        """Promote an eligible adapted model transactionally or record explicit rejection."""
        target = self.session.get(AdaptedModelVersion, version_id)
        if target is None:
            raise NotFoundError(f"AdaptedModelVersion '{version_id}' not found.")

        if not decision.eligible and not allow_override:
            target.lifecycle_status = "rejected"
            target.is_active_promoted = False
            self.session.commit()
            self.session.refresh(target)
            return target

        currently_promoted = list(
            self.session.execute(
                select(AdaptedModelVersion).where(AdaptedModelVersion.is_active_promoted.is_(True))
            )
            .scalars()
            .all()
        )
        for prev in currently_promoted:
            if prev.id != target.id:
                prev.is_active_promoted = False
                if prev.lifecycle_status == "promoted":
                    prev.lifecycle_status = "validated"
        self.session.flush()

        target.is_active_promoted = True
        target.lifecycle_status = "promoted"
        target.promoted_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(target)
        return target

    def rollback_to_parent(self) -> dict[str, Any]:
        """Deactivate any active adapted model cleanly and revert default resolution to baseline."""
        promoted = list(
            self.session.execute(
                select(AdaptedModelVersion).where(AdaptedModelVersion.is_active_promoted.is_(True))
            )
            .scalars()
            .all()
        )
        rolled_ids: list[str] = []
        for row in promoted:
            row.is_active_promoted = False
            row.lifecycle_status = "rolled_back"
            rolled_ids.append(row.id)
        self.session.commit()
        return {
            "rolled_back_version_ids": rolled_ids,
            "active_model": self.resolve_active_model(),
        }

    def resolve_active_model(self) -> dict[str, Any]:
        """Resolve currently active promoted adapted model or pretrained baseline CLIP."""
        active = self.session.execute(
            select(AdaptedModelVersion).where(AdaptedModelVersion.is_active_promoted.is_(True))
        ).scalar_one_or_none()
        if active is None:
            base = self.session.execute(
                select(MLModel).where(
                    MLModel.model_identifier == self.settings.default_model_id,
                    MLModel.model_revision == self.settings.default_model_revision,
                )
            ).scalar_one_or_none()
            return {
                "source": "pretrained_baseline",
                "adapted_version_id": None,
                "ml_model_id": base.id if base else None,
                "model_identifier": self.settings.default_model_id,
                "model_revision": self.settings.default_model_revision,
            }

        ml = active.ml_model
        return {
            "source": "adapted_promoted",
            "adapted_version_id": active.id,
            "ml_model_id": ml.id,
            "model_identifier": ml.model_identifier,
            "model_revision": ml.model_revision,
            "adaptation_level": active.adaptation_level,
            "adapter_type": active.adapter_type,
            "adapter_checksum": active.adapter_checksum,
        }

    def list_adapted_versions(self) -> list[dict[str, Any]]:
        rows = list(
            self.session.execute(
                select(AdaptedModelVersion).order_by(AdaptedModelVersion.created_at.desc())
            )
            .scalars()
            .all()
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            ml = r.ml_model
            out.append(
                {
                    "id": r.id,
                    "ml_model_id": r.ml_model_id,
                    "model_identifier": ml.model_identifier,
                    "model_revision": ml.model_revision,
                    "parent_ml_model_id": r.parent_ml_model_id,
                    "training_run_id": r.training_run_id,
                    "adaptation_level": r.adaptation_level,
                    "adapter_type": r.adapter_type,
                    "lifecycle_status": r.lifecycle_status,
                    "adapter_checksum": r.adapter_checksum,
                    "checkpoint_relative_path": r.checkpoint_relative_path,
                    "dataset_version": r.dataset_version,
                    "is_active_promoted": bool(r.is_active_promoted),
                    "created_at": r.created_at.isoformat(),
                }
            )
        return out

    def list_training_runs(self) -> list[dict[str, Any]]:
        rows = list(
            self.session.execute(
                select(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc())
            )
            .scalars()
            .all()
        )
        return [
            {
                "id": r.id,
                "run_name": r.run_name,
                "adaptation_level": r.adaptation_level,
                "adapter_type": r.adapter_type,
                "base_model_identifier": r.base_model_identifier,
                "base_model_revision": r.base_model_revision,
                "dataset_id": r.dataset_id,
                "dataset_version": r.dataset_version,
                "status": r.status,
                "readiness_status": r.readiness_status,
                "trainable_params": r.trainable_params,
                "frozen_params": r.frozen_params,
                "best_epoch": r.best_epoch,
                "best_val_metric": r.best_val_metric,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
