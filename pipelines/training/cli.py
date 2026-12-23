"""Local CLI entrypoint (`vsa-train`) for Phase 10 adaptation, readiness, & checkpoints."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from ml.encoders.clip_encoder import CLIPMultimodalEncoder
from ml.encoders.model_manager import inspect_local_artifacts
from ml.training.adapters import inspect_lora_compatibility
from ml.training.checkpoints import inspect_training_checkpoint, list_training_checkpoints
from ml.training.datasets import (
    compute_training_dataset_stats,
    load_training_manifest,
    prepare_training_pairs,
    validate_training_manifest,
    validate_training_split_leakage,
)
from ml.training.readiness import estimate_training_resources, inspect_training_host_resources
from ml.training.validation import ModelAdaptationLifecycleService, evaluate_promotion_eligibility
from pipelines.training.runner import (
    evaluate_workspace_readiness,
    execute_guarded_training,
    prepare_training_annotation_template,
    run_phase10_smoke_test,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vsa-train",
        description="Local Phase 10 model adaptation, readiness gate, training, & checkpoint CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rd = sub.add_parser("check-readiness", help="Evaluate the 13-point Training Readiness Gate")
    p_rd.add_argument("--manifest", type=Path, default=None)
    p_rd.add_argument(
        "--level",
        choices=["baseline_frozen", "projection", "lora", "partial_finetune", "full_finetune"],
        default="projection",
    )
    p_rd.add_argument("--mode", choices=["real_training", "smoke_test"], default="real_training")
    p_rd.add_argument("--config", type=Path, default=None)

    p_ds = sub.add_parser(
        "inspect-dataset", help="Inspect training manifest or build blank template"
    )
    p_ds.add_argument("--manifest", type=Path, default=None)
    p_ds.add_argument("--generate-template", action="store_true")
    p_ds.add_argument("--source-dir", type=Path, default=Path("datasets/processed/phase09_staging"))
    p_ds.add_argument(
        "--output", type=Path, default=Path("datasets/processed/phase10_training_template.json")
    )

    p_val = sub.add_parser("validate-dataset", help="Validate manifest schema, paths, & leakage")
    p_val.add_argument("manifest_path", type=Path)
    p_val.add_argument("--media-root", type=Path, default=None)
    p_val.add_argument("--verify-files", action="store_true")
    p_val.add_argument("--verify-checksums", action="store_true")

    p_pp = sub.add_parser("prepare-pairs", help="Normalize & expand multi-positive pairs cleanly")
    p_pp.add_argument("manifest_path", type=Path)
    p_pp.add_argument("--split", default=None)
    p_pp.add_argument("--output", type=Path, default=None)

    p_mn = sub.add_parser("mine-negatives", help="Explain offline train-only hard-negative policy")
    p_mn.add_argument("manifest_path", type=Path)
    p_mn.add_argument(
        "--strategy", choices=["semi_hard_band", "top_k_similarity"], default="semi_hard_band"
    )

    p_im = sub.add_parser("inspect-model", help="Inspect base CLIP artifacts & native LoRA targets")
    p_im.add_argument("--load-weights", action="store_true")

    p_est = sub.add_parser("estimate-resources", help="Estimate RAM, disk, and VRAM requirements")
    p_est.add_argument(
        "--level",
        choices=["baseline_frozen", "projection", "lora", "partial_finetune", "full_finetune"],
        default="projection",
    )
    p_est.add_argument("--num-samples", type=int, default=200)
    p_est.add_argument("--batch-size", type=int, default=16)
    p_est.add_argument("--lora-rank", type=int, default=4)

    p_sm = sub.add_parser("smoke-test", help="Run bounded offline CLIP Phase 10 smoke test")
    p_sm.add_argument("--config", type=Path, default=None)
    p_sm.add_argument(
        "--output", type=Path, default=Path("datasets/benchmarks/phase10_smoke_and_readiness.json")
    )
    p_sm.add_argument("--work-root", type=Path, default=None)
    p_sm.add_argument("--keep-artifacts", action="store_true")

    p_tp = sub.add_parser("train-projection", help="Run readiness-gated projection head training")
    p_tp.add_argument(
        "--manifest", type=Path, default=Path("datasets/processed/phase09_workspace_manifest.json")
    )
    p_tp.add_argument("--adapter-type", choices=["residual", "linear", "mlp"], default="residual")
    p_tp.add_argument("--config", type=Path, default=None)

    p_tl = sub.add_parser("train-lora", help="Run readiness-gated LoRA adaptation")
    p_tl.add_argument(
        "--manifest", type=Path, default=Path("datasets/processed/phase09_workspace_manifest.json")
    )
    p_tl.add_argument("--config", type=Path, default=None)

    p_res = sub.add_parser("resume", help="Resume training from a verified checkpoint")
    p_res.add_argument("checkpoint_dir", type=Path)
    p_res.add_argument(
        "--manifest", type=Path, default=Path("datasets/processed/phase09_workspace_manifest.json")
    )
    p_res.add_argument("--level", choices=["projection", "lora"], default="projection")

    p_lc = sub.add_parser("list-checkpoints", help="List persisted Safetensors checkpoints")
    p_lc.add_argument("--run-id", default=None)
    p_lc.add_argument("--checkpoints-dir", type=Path, default=None)

    p_ic = sub.add_parser("inspect-checkpoint", help="Audit checkpoint SHA-256 & provenance")
    p_ic.add_argument("checkpoint_dir", type=Path)

    p_ev = sub.add_parser("evaluate", help="Audit saved Phase 10 smoke/eval benchmark metrics")
    p_ev.add_argument(
        "--report", type=Path, default=Path("datasets/benchmarks/phase10_smoke_and_readiness.json")
    )

    p_cmp = sub.add_parser("compare", help="Inspect adapted version vs baseline parent in DB")
    p_cmp.add_argument("--database-path", type=Path, default=None)

    p_reg = sub.add_parser("register-model", help="List registered adapted versions in SQLite")
    p_reg.add_argument("--database-path", type=Path, default=None)

    p_pm = sub.add_parser(
        "promote-model", help="Evaluate promotion policy for adapted model version"
    )
    p_pm.add_argument("--version-id", required=True)
    p_pm.add_argument("--val-delta", type=float, required=True)
    p_pm.add_argument("--test-delta", type=float, required=True)
    p_pm.add_argument("--smoke-test", action="store_true")
    p_pm.add_argument("--database-path", type=Path, default=None)

    p_rb = sub.add_parser("rollback-model", help="Rollback promoted model to pretrained baseline")
    p_rb.add_argument("--database-path", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    st = get_settings()
    payload: Any

    if args.command == "check-readiness":
        rep = evaluate_workspace_readiness(
            settings=st,
            manifest_path=args.manifest,
            config_path=args.config,
            adaptation_level=args.level,
            mode=args.mode,
        )
        payload = rep.to_dict()
    elif args.command == "inspect-dataset":
        if args.generate_template:
            payload = prepare_training_annotation_template(
                source_dir=args.source_dir,
                output_path=args.output,
            )
        elif args.manifest is not None:
            tm = load_training_manifest(args.manifest)
            payload = compute_training_dataset_stats(tm)
        else:
            rep = evaluate_workspace_readiness(settings=st)
            payload = rep.dataset_summary
    elif args.command == "validate-dataset":
        tm = load_training_manifest(args.manifest_path)
        vrep = validate_training_manifest(
            tm,
            media_root=args.media_root,
            verify_files_exist=args.verify_files,
            verify_checksums=args.verify_checksums,
        )
        leak_ok, leak_issues = validate_training_split_leakage(tm, media_root=args.media_root)
        payload = {
            "valid": vrep.valid and leak_ok,
            "sample_count": vrep.sample_count,
            "unique_image_count": vrep.unique_image_count,
            "errors": list(vrep.errors),
            "warnings": list(vrep.warnings),
            "leakage_audit_passed": leak_ok,
            "leakage_issues": leak_issues,
            "dataset_fingerprint": vrep.dataset_fingerprint,
        }
    elif args.command == "prepare-pairs":
        tm = load_training_manifest(args.manifest_path)
        splits = {args.split} if args.split else None
        pairs = prepare_training_pairs(tm, splits=splits)
        payload = {
            "pair_count": len(pairs),
            "splits": sorted({p.split for p in pairs}),
            "pairs_preview": [
                {
                    "pair_id": p.pair_id,
                    "image_id": p.image_id,
                    "caption": p.caption,
                    "split": p.split,
                }
                for p in pairs[:10]
            ],
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
            )
    elif args.command == "mine-negatives":
        tm = load_training_manifest(args.manifest_path)
        train_only = [s for s in tm.samples if s.split == "train"]
        payload = {
            "strategy": args.strategy,
            "train_candidate_pool_size": len(train_only),
            "status": "requires_embeddings_and_manual_review",
            "policy": (
                "Hard negatives are mined strictly within split=='train' with duplicate/semantic "
                "false-negative filtering and emitted as annotation_status='auto_candidate'."
            ),
        }
    elif args.command == "inspect-model":
        host = inspect_training_host_resources(
            models_dir=st.models_dir,
            storage_root=st.storage_dir,
            base_model_identifier=st.default_model_id,
            base_model_revision=st.default_model_revision,
        )
        art = inspect_local_artifacts(
            st.models_dir,
            st.default_model_id,
            st.default_model_revision,
            storage_root=st.storage_dir,
        )
        lora_info = inspect_lora_compatibility(None)
        if args.load_weights:
            enc = CLIPMultimodalEncoder(
                models_dir=st.models_dir,
                storage_root=st.storage_dir,
                model_identifier=st.default_model_id,
                model_revision=st.default_model_revision,
                device_preference="cpu",
                precision_preference="fp32",
            )
            enc.load()
            lora_info = inspect_lora_compatibility(enc._model)
            enc.unload()
        payload = {
            "host": host,
            "artifacts": {"available": art.available, "bytes": art.artifact_bytes},
            "lora": lora_info,
        }
    elif args.command == "estimate-resources":
        payload = estimate_training_resources(
            adaptation_level=args.level,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            lora_rank=args.lora_rank,
        )
    elif args.command == "smoke-test":
        payload = run_phase10_smoke_test(
            config_path=args.config,
            work_root=args.work_root,
            output_report_path=args.output,
            keep_artifacts=args.keep_artifacts,
        )
    elif args.command == "train-projection":
        payload = execute_guarded_training(
            manifest_path=args.manifest,
            adaptation_level="projection",
            adapter_type=args.adapter_type,
            config_path=args.config,
            settings=st,
        )
    elif args.command == "train-lora":
        payload = execute_guarded_training(
            manifest_path=args.manifest,
            adaptation_level="lora",
            config_path=args.config,
            settings=st,
        )
    elif args.command == "resume":
        payload = execute_guarded_training(
            manifest_path=args.manifest,
            adaptation_level=args.level,
            resume_checkpoint=args.checkpoint_dir,
            settings=st,
        )
    elif args.command == "list-checkpoints":
        cdir = args.checkpoints_dir or st.checkpoints_dir
        payload = {"checkpoints": list_training_checkpoints(cdir, run_id=args.run_id)}
    elif args.command == "inspect-checkpoint":
        meta, ok, issues = inspect_training_checkpoint(args.checkpoint_dir)
        payload = {"integrity_ok": ok, "issues": list(issues), "metadata": meta.__dict__}
    elif args.command == "evaluate":
        if args.report.is_file():
            payload = json.loads(args.report.read_text(encoding="utf-8"))
        else:
            payload = {"status": "missing_report", "path": str(args.report)}
    elif args.command in {"compare", "register-model", "promote-model", "rollback-model"}:
        db_path = args.database_path or st.database_path
        paths = initialize_storage(st)
        db = DatabaseManager(db_path)
        try:
            with db.session_scope() as session:
                svc = ModelAdaptationLifecycleService(session, st, paths)
                if args.command == "register-model":
                    payload = {
                        "versions": svc.list_adapted_versions(),
                        "active": svc.resolve_active_model(),
                    }
                elif args.command == "compare":
                    payload = {
                        "runs": svc.list_training_runs(),
                        "versions": svc.list_adapted_versions(),
                    }
                elif args.command == "promote-model":
                    dec = evaluate_promotion_eligibility(
                        val_delta_mrr=args.val_delta,
                        test_delta_mrr=args.test_delta,
                        is_smoke_test=args.smoke_test,
                    )
                    ver = svc.promote_version(args.version_id, dec)
                    payload = {
                        "decision": dec.to_dict(),
                        "lifecycle_status": ver.lifecycle_status,
                        "active": svc.resolve_active_model(),
                    }
                else:
                    payload = svc.rollback_to_parent()
        finally:
            db.dispose()
    else:  # pragma: no cover
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
