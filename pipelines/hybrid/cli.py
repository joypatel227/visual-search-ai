"""Local CLI entrypoint (`vsa-hybrid`) for hybrid search, FTS5 lifecycle, eval & benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from backend.app.modules.search.hybrid_service import (
    HybridCommonOptions,
    HybridSearchBundle,
    HybridSearchFilters,
    HybridSearchService,
)
from backend.app.modules.search.lexical_service import LexicalIndexService
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.hybrid.hybrid_benchmark import run_hybrid_benchmark
from pipelines.hybrid.hybrid_eval import run_workspace_hybrid_evaluation_and_ablation


def _bundle_to_dict(bundle: HybridSearchBundle) -> dict[str, Any]:
    return {
        "query_mode": bundle.query_mode,
        "strategy_name": bundle.strategy_name,
        "fusion_method": bundle.fusion_method,
        "profile_applied": bundle.profile_applied,
        "lexical_backend": bundle.lexical_backend,
        "reranking_enabled": bundle.reranking_enabled,
        "diversity_enabled": bundle.diversity_enabled,
        "candidate_pool_stats": bundle.candidate_pool_stats,
        "stage_latencies_ms": bundle.stage_latencies_ms,
        "confidence": {
            "max_semantic_similarity": bundle.confidence_signals.max_semantic_similarity,
            "top1_top2_margin": bundle.confidence_signals.top1_top2_margin,
            "max_channel_agreement": bundle.confidence_signals.max_channel_agreement,
            "no_match_triggered": bundle.confidence_signals.no_match_triggered,
            "no_match_reason": bundle.confidence_signals.no_match_reason,
        },
        "hits": [
            {
                "rank": h.rank,
                "media_id": h.asset.id,
                "media_type": h.asset.media_type,
                "original_filename": h.asset.original_filename,
                "final_score": h.final_score,
                "initial_rank": h.initial_rank,
                "rank_delta": h.rank_delta,
                "matched_channels": h.matched_channels,
                "best_region_id": h.best_region_id,
                "best_timestamp_ms": h.best_timestamp_ms,
                "localized_intervals": h.localized_intervals,
                "explanation": h.explanation,
            }
            for h in bundle.hits
        ],
        "limitations": bundle.limitations,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vsa-hybrid",
        description="Local hybrid retrieval, SQLite FTS5 lifecycle, evaluation, & benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("lexical-status", help="Inspect SQLite FTS5 index status & field weights")

    p_reb = sub.add_parser("lexical-rebuild", help="Build or incrementally sync sparse index")
    p_reb.add_argument("--force", action="store_true")

    sub.add_parser("lexical-verify", help="Verify lexical index integrity")
    sub.add_parser("profiles", help="List query-aware retrieval profiles")

    p_txt = sub.add_parser("text", help="Run hybrid dense+sparse text search")
    p_txt.add_argument("query")
    p_txt.add_argument("--profile", default=None)
    p_txt.add_argument("--fusion", choices=["rrf", "weighted_rrf", "weighted_score"], default=None)
    p_txt.add_argument("--mmr", action="store_true")
    p_txt.add_argument("--no-rerank", action="store_true")
    p_txt.add_argument("--media-type", choices=["image", "video"], default=None)
    p_txt.add_argument("--top-k", type=int, default=10)

    p_cmp = sub.add_parser("compare", help="Compare strategies side-by-side")
    p_cmp.add_argument("query")
    p_cmp.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "dense_only",
            "sparse_only",
            "weighted_score",
            "rrf",
            "weighted_rrf",
            "hybrid_rerank",
            "hybrid_rerank_mmr",
        ],
    )
    p_cmp.add_argument("--top-k", type=int, default=5)

    p_vid = sub.add_parser("video", help="Run hybrid video retrieval with localization")
    p_vid.add_argument("query")
    p_vid.add_argument("--top-k", type=int, default=5)
    p_vid.add_argument("--min-ts", type=int, default=None)
    p_vid.add_argument("--max-ts", type=int, default=None)

    p_ev = sub.add_parser("eval", help="Run workspace multi-strategy evaluation & ablation")
    p_ev.add_argument(
        "--work-dir",
        type=Path,
        default=Path("storage/experiments/phase08_eval_tmp"),
    )
    p_ev.add_argument(
        "--output-json",
        type=Path,
        default=Path("datasets/benchmarks/phase08_hybrid_eval.json"),
    )
    p_ev.add_argument("--k", type=int, default=5)

    p_bn = sub.add_parser("benchmark", help="Run stage-latency & memory benchmark")
    p_bn.add_argument(
        "--work-dir",
        type=Path,
        default=Path("storage/experiments/phase08_bench_tmp"),
    )
    p_bn.add_argument(
        "--output-json",
        type=Path,
        default=Path("datasets/benchmarks/phase08_hybrid_benchmark.json"),
    )
    p_bn.add_argument("--iterations", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None, *, settings_override: Settings | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = settings_override or get_settings()

    if args.command == "eval":
        res = run_workspace_hybrid_evaluation_and_ablation(
            work_dir=args.work_dir,
            output_json=args.output_json,
            k=args.k,
        )
        print(
            json.dumps(
                {
                    "output_json": str(args.output_json),
                    "query_count": res["query_count"],
                    "strategies": list(res["strategies"].keys()),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "benchmark":
        res = run_hybrid_benchmark(
            work_dir=args.work_dir,
            output_json=args.output_json,
            warm_iterations=args.iterations,
        )
        print(json.dumps(res, indent=2))
        return 0

    storage_paths = initialize_storage(settings)
    db = DatabaseManager(storage_paths.database_file)
    enc_reg = EncoderRegistry(settings, storage_paths.models_dir, storage_paths.storage_dir)
    det_reg = DetectorRegistry(settings, storage_paths.models_dir, storage_paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=settings.max_loaded_indexes)

    try:
        with db.session_factory() as session:
            lex_svc = LexicalIndexService(session, settings)
            if args.command == "lexical-status":
                st = lex_svc.get_status()
                print(json.dumps(st.__dict__, default=str, indent=2))
                return 0
            if args.command == "lexical-rebuild":
                res = lex_svc.rebuild_or_sync(force_rebuild=args.force)
                print(json.dumps(res.__dict__, default=str, indent=2))
                return 0
            if args.command == "lexical-verify":
                res = lex_svc.verify_integrity()
                print(json.dumps(res.__dict__, default=str, indent=2))
                return 0

            hybrid_svc = HybridSearchService(
                session, settings, storage_paths, enc_reg, idx_reg, det_reg
            )
            if args.command == "profiles":
                profs = [
                    {
                        "name": p.name,
                        "fusion_method": p.fusion_method,
                        "enabled_channels": list(p.enabled_channels),
                        "enable_rerank": p.enable_rerank,
                    }
                    for p in hybrid_svc.list_profiles()
                ]
                print(json.dumps(profs, indent=2))
                return 0

            if args.command == "text":
                bundle = hybrid_svc.search_text(
                    args.query,
                    options=HybridCommonOptions(
                        profile=args.profile,
                        fusion_method=args.fusion,
                        enable_diversity=True if args.mmr else None,
                        enable_reranking=False if args.no_rerank else None,
                        top_k=args.top_k,
                        filters=HybridSearchFilters(media_type=args.media_type),
                    ),
                )
                print(json.dumps(_bundle_to_dict(bundle), indent=2))
                return 0

            if args.command == "compare":
                cmp_res = hybrid_svc.compare_strategies(
                    query=args.query,
                    strategies=args.strategies,
                    options=HybridCommonOptions(top_k=args.top_k),
                )
                print(
                    json.dumps(
                        {
                            "query": cmp_res.query,
                            "strategies": [
                                {
                                    "strategy_name": s.strategy_name,
                                    "total_ms": s.total_ms,
                                    "top_hits": [
                                        {
                                            "rank": h.rank,
                                            "filename": h.asset.original_filename,
                                            "score": h.final_score,
                                        }
                                        for h in s.bundle.hits
                                    ],
                                }
                                for s in cmp_res.strategies
                            ],
                        },
                        indent=2,
                    )
                )
                return 0

            if args.command == "video":
                bundle = hybrid_svc.search_video(
                    query=args.query,
                    options=HybridCommonOptions(
                        top_k=args.top_k,
                        filters=HybridSearchFilters(
                            min_timestamp_ms=args.min_ts,
                            max_timestamp_ms=args.max_ts,
                        ),
                    ),
                )
                print(json.dumps(_bundle_to_dict(bundle), indent=2))
                return 0
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
