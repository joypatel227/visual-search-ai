"""Phase 10 training pipelines, readiness gate, smoke verification, and vsa-train CLI."""

from pipelines.training.runner import (
    evaluate_workspace_readiness,
    execute_guarded_training,
    prepare_training_annotation_template,
    run_phase10_smoke_test,
)

__all__ = [
    "evaluate_workspace_readiness",
    "execute_guarded_training",
    "prepare_training_annotation_template",
    "run_phase10_smoke_test",
]
