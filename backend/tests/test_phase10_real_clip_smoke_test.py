"""Offline CLIP ViT-B/32 Phase 10 integration smoke-test verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.config import get_settings
from ml.encoders.model_manager import inspect_local_artifacts
from pipelines.training.runner import run_phase10_smoke_test


def test_phase10_real_clip_smoke_test_and_isolation(tmp_path: Path) -> None:
    """Verify full local Phase 10 pipeline over frozen offline CLIP ViT-B/32 cleanly."""
    st = get_settings()
    art = inspect_local_artifacts(
        st.models_dir,
        st.default_model_id,
        st.default_model_revision,
        storage_root=st.storage_dir,
    )
    if not art.available:
        pytest.skip("Offline CLIP ViT-B/32 weights unavailable locally.")

    report_path = tmp_path / "phase10_smoke_test_report.json"
    work_root = tmp_path / "smoke_work"
    exp_dir = tmp_path / "experiments"

    res = run_phase10_smoke_test(
        work_root=work_root,
        output_report_path=report_path,
        experiments_dir=exp_dir,
        models_dir=st.models_dir,
        keep_artifacts=False,
    )

    assert res["real_domain_training_executed"] is False
    assert res["real_training_readiness_status"] == "blocked_insufficient_data"
    assert res["smoke_readiness_status"] == "ready_for_smoke_test_only"

    run_info = res["projection_smoke_run"]
    assert run_info["status"] == "completed"
    assert run_info["epochs_completed"] == 4
    assert run_info["grad_nonzero_observed"] is True
    assert run_info["base_clip_weights_unchanged"] is True
    assert run_info["reproducible_exact_match"] is True
    assert run_info["interrupt_resume_verified"] is True
    assert run_info["corrupt_checkpoint_rejected"] is True
    assert run_info["train_only_mining_verified"] is True
    assert run_info["isolated_adapted_index_verified"] is True
    assert run_info["promotion_and_rollback_verified"] is True

    lora = res["lora_probe"]
    assert lora["full_clip_matching_layers_count"] >= 24
    assert lora["probe_nonzero_finite_grad"] is True
    assert lora["safetensors_roundtrip_tensor_count"] == 4

    assert res["promotion_decision"]["status"] == "rejected"
    assert report_path.is_file()
    assert len(res["chart_files"]) == 2
    for cp in res["chart_files"]:
        assert Path(cp).is_file()
    # Temporary workspace was cleanly removed
    assert not work_root.exists()
