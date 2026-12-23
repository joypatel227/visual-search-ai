"""Local CLI entrypoint (`vsa-eval`) for Phase 09 evaluation, splits, tuning, & benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from ml.evaluation.datasets.manifest import (
    generate_annotation_template,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from ml.evaluation.datasets.splits import create_reproducible_splits, validate_split_leakage
from ml.evaluation.experiments.model_comparison import build_model_inventory_matrix
from ml.evaluation.experiments.tracker import compare_experiments, list_experiments
from pipelines.evaluation.benchmarks import run_phase09_comprehensive_benchmarks
from pipelines.evaluation.runner import (
    build_workspace_evaluation_manifest,
    inventory_authorized_local_media,
    run_phase09_full_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vsa-eval",
        description="Local ML evaluation, dataset audit, model matrix, tuning, & benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inventory-datasets", help="Audit authorized non-sensitive local media assets")

    p_tpl = sub.add_parser("generate-template", help="Create human annotation manifest template")
    p_tpl.add_argument("--source-dir", type=Path, default=Path(r"D:\Shriyu\website\dist\assets"))
    p_tpl.add_argument(
        "--output", type=Path, default=Path("datasets/processed/annotation_template_sample.json")
    )
    p_tpl.add_argument("--dataset-id", default="workspace_annotation_template_v1")

    p_bm = sub.add_parser("build-manifest", help="Build reproducible versioned workspace manifest")
    p_bm.add_argument(
        "--staging-root", type=Path, default=Path("datasets/processed/phase09_staging")
    )
    p_bm.add_argument(
        "--output", type=Path, default=Path("datasets/processed/phase09_workspace_manifest.json")
    )
    p_bm.add_argument("--seed", type=int, default=42)

    p_val = sub.add_parser("validate-manifest", help="Validate manifest JSON/JSONL & check leakage")
    p_val.add_argument("manifest_path", type=Path)
    p_val.add_argument("--media-root", type=Path, default=None)
    p_val.add_argument("--verify-files", action="store_true")
    p_val.add_argument("--verify-checksums", action="store_true")

    p_sp = sub.add_parser(
        "split-manifest", help="Apply reproducible leakage-safe dev/val/test split"
    )
    p_sp.add_argument("manifest_path", type=Path)
    p_sp.add_argument("--output", type=Path, required=True)
    p_sp.add_argument(
        "--protocol",
        choices=["fixed_corpus_query_split", "unseen_media_split"],
        default="fixed_corpus_query_split",
    )
    p_sp.add_argument("--seed", type=int, default=42)

    sub.add_parser("model-inventory", help="Audit cached offline models vs blocked alternatives")

    p_eval = sub.add_parser(
        "run-eval", help="Run complete Phase 09 evaluation, regression forensics, & tuning"
    )
    p_eval.add_argument(
        "--config", type=Path, default=Path("configs/evaluation/phase09_baseline.json")
    )
    p_eval.add_argument(
        "--manifest", type=Path, default=Path("datasets/processed/phase09_workspace_manifest.json")
    )
    p_eval.add_argument(
        "--staging-root", type=Path, default=Path("datasets/processed/phase09_staging")
    )
    p_eval.add_argument("--work-dir", type=Path, default=Path("storage/tmp_phase09_work"))
    p_eval.add_argument("--experiments-dir", type=Path, default=Path("storage/experiments"))
    p_eval.add_argument(
        "--output", type=Path, default=Path("datasets/benchmarks/phase09_eval_report.json")
    )

    p_bmk = sub.add_parser(
        "benchmark", help="Run real CPU model/index/hybrid latency & memory benchmarks (+scaling)"
    )
    p_bmk.add_argument("--work-dir", type=Path, default=Path("storage/tmp_phase09_benchmark"))
    p_bmk.add_argument(
        "--output", type=Path, default=Path("datasets/benchmarks/phase09_benchmarks.json")
    )
    p_bmk.add_argument("--no-synthetic-scaling", action="store_true")

    p_lst = sub.add_parser("list-experiments", help="List persisted local evaluation runs")
    p_lst.add_argument("--experiments-dir", type=Path, default=Path("storage/experiments"))

    p_cmp = sub.add_parser("compare-experiments", help="Compare two saved local experiments")
    p_cmp.add_argument("exp_a")
    p_cmp.add_argument("exp_b")
    p_cmp.add_argument("--experiments-dir", type=Path, default=Path("storage/experiments"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    payload: dict[str, Any]
    if args.command == "inventory-datasets":
        payload = inventory_authorized_local_media()
    elif args.command == "generate-template":
        tpl = generate_annotation_template(source_dir=args.source_dir, dataset_id=args.dataset_id)
        save_manifest(tpl, args.output)
        payload = {
            "output": str(args.output),
            "media_count": len(tpl.media),
            "template_queries": len(tpl.queries),
        }
    elif args.command == "build-manifest":
        manifest, summary = build_workspace_evaluation_manifest(
            staging_root=args.staging_root,
            manifest_output_path=args.output,
            seed=args.seed,
        )
        payload = {"manifest_id": manifest.dataset_id, **summary}
    elif args.command == "validate-manifest":
        m = load_manifest(args.manifest_path)
        rep = validate_manifest(
            m,
            media_root=args.media_root,
            verify_files_exist=args.verify_files,
            verify_checksums=args.verify_checksums,
        )
        leak_ok, leak_issues = validate_split_leakage(m, media_root=args.media_root)
        payload = {
            "valid": rep.valid,
            "media_count": rep.media_count,
            "query_count": rep.query_count,
            "no_match_query_count": rep.no_match_query_count,
            "manifest_checksum": rep.manifest_checksum,
            "errors": list(rep.errors),
            "warnings": list(rep.warnings),
            "leakage_audit_passed": leak_ok,
            "leakage_issues": leak_issues,
        }
    elif args.command == "split-manifest":
        m = load_manifest(args.manifest_path)
        sp = create_reproducible_splits(m, protocol=args.protocol, seed=args.seed)
        save_manifest(sp, args.output)
        payload = {
            "output": str(args.output),
            "protocol": sp.split_protocol,
            "split_counts": {
                name: sum(1 for q in sp.queries if q.split == name)
                for name in ("dev", "val", "test")
            },
        }
    elif args.command == "model-inventory":
        payload = build_model_inventory_matrix(
            models_dir=settings.models_dir, storage_root=settings.storage_dir
        )
    elif args.command == "run-eval":
        payload = run_phase09_full_evaluation(
            config_path=args.config,
            manifest_path=args.manifest,
            staging_root=args.staging_root,
            work_dir=args.work_dir,
            experiments_dir=args.experiments_dir,
            output_json=args.output,
        )
    elif args.command == "benchmark":
        payload = run_phase09_comprehensive_benchmarks(
            work_dir=args.work_dir,
            output_json=args.output,
            synthetic_scaling=not args.no_synthetic_scaling,
        )
    elif args.command == "list-experiments":
        payload = {"experiments": list_experiments(args.experiments_dir)}
    elif args.command == "compare-experiments":
        payload = compare_experiments(args.experiments_dir, args.exp_a, args.exp_b)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
