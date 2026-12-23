"""Local CLI utilities for vector indexes, semantic visual search, evaluation, and benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.models import MediaAsset, VectorIndex, VectorIndexEntry
from backend.app.database.session import DatabaseManager
from backend.app.modules.search.index_service import IndexOperationSummary, VectorIndexService
from backend.app.modules.search.search_service import (
    SearchFilterParams,
    SearchResultBundle,
    SemanticSearchService,
)
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.index_pipeline import VectorIndexPipeline
from pipelines.indexing.retrieval_benchmark import (
    run_live_search_benchmark,
    run_synthetic_vector_benchmark,
)
from pipelines.indexing.retrieval_eval import EvaluationQuery, run_preliminary_evaluation


def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-id", default=None, help="Filter by Dataset UUID")
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "unspecified"],
        default=None,
        help="Filter by dataset split",
    )
    parser.add_argument("--media-type", default=None, help="Filter by media_type (e.g. image)")
    parser.add_argument(
        "--image-format", default=None, help="Filter by decoded format (jpeg/png/webp)"
    )
    parser.add_argument("--source-type", default=None, help="Filter by ingestion source_type")
    parser.add_argument("--min-width", type=int, default=None, help="Minimum image width")
    parser.add_argument("--max-width", type=int, default=None, help="Maximum image width")
    parser.add_argument("--min-height", type=int, default=None, help="Minimum image height")
    parser.add_argument("--max-height", type=int, default=None, help="Maximum image height")


def _build_filters(args: argparse.Namespace) -> SearchFilterParams | None:
    params = SearchFilterParams(
        dataset_id=args.dataset_id,
        split=args.split,
        media_type=args.media_type,
        image_format=args.image_format,
        source_type=args.source_type,
        min_width=args.min_width,
        max_width=args.max_width,
        min_height=args.min_height,
        max_height=args.max_height,
    )
    return params if params.has_any() else None


def _index_dict(row: VectorIndex) -> dict[str, Any]:
    return {
        "id": row.id,
        "index_name": row.index_name,
        "model_id": row.model_id,
        "model_identifier": row.model.model_identifier if row.model else None,
        "model_revision": row.model.model_revision if row.model else None,
        "scope_type": row.scope_type,
        "dataset_id": row.dataset_id,
        "backend_type": row.backend_type,
        "index_type": row.index_type,
        "similarity_metric": row.similarity_metric,
        "embedding_dimension": row.embedding_dimension,
        "index_version": row.index_version,
        "active_generation": row.active_generation,
        "vector_count": row.vector_count,
        "relative_index_path": row.relative_index_path,
        "index_checksum": row.index_checksum,
        "manifest_checksum": row.manifest_checksum,
        "status": row.status,
        "last_built_at": row.last_built_at.isoformat() if row.last_built_at else None,
        "last_verified_at": row.last_verified_at.isoformat() if row.last_verified_at else None,
        "error_summary": row.error_summary,
    }


def _op_dict(summary: IndexOperationSummary) -> dict[str, Any]:
    return {
        "index": _index_dict(summary.index),
        "job_id": summary.job.id if summary.job else None,
        "job_status": summary.job.status if summary.job else None,
        "added_count": summary.added_count,
        "updated_count": summary.updated_count,
        "removed_count": summary.removed_count,
        "skipped_invalid_count": summary.skipped_invalid_count,
        "errors": summary.errors,
        "estimated_memory_bytes": summary.estimated_memory_bytes,
        "artifact_size_bytes": summary.artifact_size_bytes,
        "integrity_ok": summary.integrity_ok,
    }


def _search_dict(bundle: SearchResultBundle) -> dict[str, Any]:
    idx = bundle.index
    return {
        "query_type": bundle.query_type,
        "model_id": idx.model_id,
        "model_identifier": idx.model.model_identifier if idx.model else None,
        "model_revision": idx.model.model_revision if idx.model else None,
        "index_id": idx.id,
        "index_name": idx.index_name,
        "index_generation": idx.active_generation,
        "backend_type": idx.backend_type,
        "similarity_metric": idx.similarity_metric,
        "indexed_vector_count": idx.vector_count,
        "requested_top_k": bundle.requested_top_k,
        "returned_count": len(bundle.hits),
        "applied_filters": bundle.applied_filters,
        "exact_filtering": bundle.exact_filtering,
        "index_stale": bundle.index_stale,
        "truncation_info": bundle.truncation_info,
        "query_encode_ms": bundle.query_encode_ms,
        "vector_search_ms": bundle.vector_search_ms,
        "metadata_resolve_ms": bundle.metadata_resolve_ms,
        "total_ms": bundle.total_ms,
        "results": [
            {
                "rank": h.rank,
                "vector_id": h.vector_id,
                "media_id": h.media_id,
                "embedding_id": h.embedding_id,
                "similarity_score": h.similarity_score,
                "width": h.width,
                "height": h.height,
                "mime_type": h.mime_type,
                "original_filename": h.original_filename,
                "dataset_memberships": h.dataset_memberships,
            }
            for h in bundle.hits
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 04 vector indexing and semantic search."""
    parser = argparse.ArgumentParser(
        prog="vsa-search",
        description="Local vector indexing, semantic search, benchmarking, and evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    lst = sub.add_parser("list-indexes", help="List registered local vector indexes.")
    lst.add_argument("--model-id", default=None)
    lst.add_argument("--domain", choices=["image", "region"], default=None)
    lst.add_argument("--dataset-id", default=None)
    lst.add_argument("--status", default=None)

    crt = sub.add_parser("create-index", help="Register a new local vector index.")
    crt.add_argument("--name", required=True, help="Unique index name")
    crt.add_argument("--model-id", default=None, help="Optional MLModel UUID")
    crt.add_argument("--domain", choices=["image", "region"], default="image")
    crt.add_argument("--scope-type", choices=["global", "dataset"], default="global")
    crt.add_argument("--dataset-id", default=None, help="Dataset UUID for dataset-scoped index")
    crt.add_argument(
        "--backend",
        choices=["auto", "faiss", "numpy"],
        default=None,
        help="Vector index backend preference",
    )

    bld = sub.add_parser("build-index", help="Build an index from ready embeddings.")
    bld.add_argument("--index", required=True, help="Index UUID or index_name")
    bld.add_argument("--limit", type=int, default=None, help="Optional sample cap")

    snc = sub.add_parser("sync-index", help="Incrementally synchronize a vector index.")
    snc.add_argument("--index", required=True, help="Index UUID or index_name")

    rbl = sub.add_parser("rebuild-index", help="Rebuild an index cleanly from scratch.")
    rbl.add_argument("--index", required=True, help="Index UUID or index_name")
    rbl.add_argument("--limit", type=int, default=None, help="Optional sample cap")

    vrf = sub.add_parser("verify-index", help="Verify index artifacts, checksums, and DB mapping.")
    vrf.add_argument("--index", required=True, help="Index UUID or index_name")

    ins = sub.add_parser("inspect-index", help="Inspect vector index metadata.")
    ins.add_argument("--index", required=True, help="Index UUID or index_name")

    dlt = sub.add_parser("delete-index", help="Delete an index record and persisted artifacts.")
    dlt.add_argument("--index", required=True, help="Index UUID or index_name")

    stxt = sub.add_parser("search-text", help="Run natural language text-to-image search.")
    stxt.add_argument("--query", required=True, help="Natural language search prompt")
    stxt.add_argument("--index", default=None, help="Index UUID or index_name")
    stxt.add_argument("--top-k", type=int, default=None)
    stxt.add_argument("--min-score", type=float, default=None)
    stxt.add_argument("--truncate", action="store_true")
    stxt.add_argument("--allow-stale", action="store_true")
    _add_filter_args(stxt)

    simg = sub.add_parser("search-image", help="Run image-to-image search by MediaAsset UUID.")
    simg.add_argument("--media-id", required=True, help="Query MediaAsset UUID")
    simg.add_argument("--index", default=None, help="Index UUID or index_name")
    simg.add_argument("--top-k", type=int, default=None)
    simg.add_argument("--min-score", type=float, default=None)
    simg.add_argument("--include-query-media", action="store_true")
    simg.add_argument("--allow-stale", action="store_true")
    _add_filter_args(simg)

    sup = sub.add_parser("search-upload", help="Search using a local query image without storing.")
    sup.add_argument("--image-path", required=True, type=Path, help="Local query image path")
    sup.add_argument("--index", default=None, help="Index UUID or index_name")
    sup.add_argument("--top-k", type=int, default=None)
    sup.add_argument("--min-score", type=float, default=None)
    sup.add_argument("--allow-stale", action="store_true")
    _add_filter_args(sup)

    bnch = sub.add_parser("benchmark", help="Benchmark synthetic and optional live retrieval.")
    bnch.add_argument("--sizes", default="100,1000,10000", help="Comma-separated vector counts")
    bnch.add_argument("--top-k", type=int, default=10)
    bnch.add_argument("--warmup", type=int, default=10)
    bnch.add_argument("--iterations", type=int, default=50)
    bnch.add_argument("--backends", default="numpy,faiss", help="Comma-separated backends")
    bnch.add_argument("--seed", type=int, default=42)
    bnch.add_argument("--live-index", default=None, help="Optional live index for E2E timing")
    bnch.add_argument("--live-query", action="append", default=[], help="Optional live text query")
    bnch.add_argument("--live-iterations", type=int, default=5)

    evl = sub.add_parser("evaluate", help="Compute preliminary retrieval metrics from JSON.")
    evl.add_argument("--manifest", required=True, type=Path, help="Evaluation JSON path")
    evl.add_argument("--index", default=None, help="Index UUID or index_name")
    evl.add_argument("--top-k", type=int, default=5)
    evl.add_argument("--allow-stale", action="store_true")

    return parser


def _resolve_eval_queries(
    session: Any,
    index_id: str,
    raw_items: list[dict[str, Any]],
) -> list[EvaluationQuery]:
    rows = session.execute(
        select(MediaAsset.id, MediaAsset.original_filename)
        .join(VectorIndexEntry, VectorIndexEntry.media_asset_id == MediaAsset.id)
        .where(VectorIndexEntry.index_id == index_id, VectorIndexEntry.sync_state == "synced")
    ).all()
    by_filename: dict[str, list[str]] = {}
    for media_id, fname in rows:
        by_filename.setdefault(fname, []).append(media_id)

    resolved: list[EvaluationQuery] = []
    for idx, item in enumerate(raw_items):
        rel_ids = list(item.get("relevant_media_ids", []))
        for fname in item.get("relevant_filenames", []):
            matches = by_filename.get(str(fname), [])
            if not matches:
                raise ValueError(
                    f"Evaluation manifest references filename '{fname}' not found in index."
                )
            rel_ids.extend(matches)
        resolved.append(
            EvaluationQuery(
                query_id=str(item.get("query_id", f"q_{idx + 1:03d}")),
                query=str(item["query"]),
                category=str(item.get("category", "general")),
                relevant_media_ids=tuple(dict.fromkeys(rel_ids)),
            )
        )
    return resolved


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a v1 retrieval CLI subcommand and return JSON-serializable output."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = settings or get_settings()
    if args.command == "benchmark":
        sizes = [int(part.strip()) for part in args.sizes.split(",") if part.strip()]
        backends = [part.strip() for part in args.backends.split(",") if part.strip()]
        output: dict[str, Any] = run_synthetic_vector_benchmark(
            sizes=sizes,
            top_k=args.top_k,
            warmup_iterations=args.warmup,
            timed_iterations=args.iterations,
            backends=backends,
            seed=args.seed,
        )
        if not args.live_index and not args.live_query:
            return output
    else:
        output = {}

    storage_paths = initialize_storage(cfg)
    db = DatabaseManager(storage_paths.database_file)
    encoder_registry = EncoderRegistry(cfg, storage_paths.models_dir, storage_paths.storage_dir)
    index_registry = LoadedIndexRegistry(max_loaded=cfg.max_loaded_indexes)

    try:
        with db.session_scope() as session:
            idx_service = VectorIndexService(session, cfg, storage_paths, index_registry)
            pipeline = VectorIndexPipeline(session, cfg, storage_paths, index_registry)
            search_service = SemanticSearchService(
                session,
                cfg,
                storage_paths,
                encoder_registry,
                index_registry,
            )

            if args.command == "benchmark":
                live_idx = pipeline.get_by_name_or_id(args.live_index) if args.live_index else None
                live_queries = args.live_query or ["a photo of an architectural building"]
                output["live_benchmark"] = run_live_search_benchmark(
                    search_service,
                    queries=live_queries,
                    index_id=live_idx.id if live_idx else None,
                    top_k=args.top_k,
                    iterations=args.live_iterations,
                )
                return output

            if args.command == "list-indexes":
                rows = idx_service.list_indexes(
                    model_id=args.model_id,
                    index_domain=args.domain,
                    dataset_id=args.dataset_id,
                    status=args.status,
                )
                return {"items": [_index_dict(r) for r in rows], "total": len(rows)}

            if args.command == "create-index":
                created = idx_service.create_index(
                    index_name=args.name,
                    model_id=args.model_id,
                    index_domain=args.domain,
                    scope_type=args.scope_type,
                    dataset_id=args.dataset_id,
                    backend_preference=args.backend,
                )
                return _index_dict(created)

            if args.command == "inspect-index":
                row = pipeline.get_by_name_or_id(args.index)
                return _index_dict(row)

            if args.command == "build-index":
                row = pipeline.get_by_name_or_id(args.index)
                return _op_dict(pipeline.build(row.id, limit=args.limit))

            if args.command == "sync-index":
                row = pipeline.get_by_name_or_id(args.index)
                return _op_dict(pipeline.sync(row.id))

            if args.command == "rebuild-index":
                row = pipeline.get_by_name_or_id(args.index)
                return _op_dict(pipeline.rebuild(row.id, limit=args.limit))

            if args.command == "verify-index":
                row = pipeline.get_by_name_or_id(args.index)
                return _op_dict(pipeline.verify(row.id))

            if args.command == "delete-index":
                row = pipeline.get_by_name_or_id(args.index)
                deleted = idx_service.delete_index(row.id)
                return {"deleted_index_id": deleted}

            if args.command == "search-text":
                idx_id = pipeline.get_by_name_or_id(args.index).id if args.index else None
                bundle = search_service.search_by_text(
                    query=args.query,
                    index_id=idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    truncate=args.truncate,
                    filters=_build_filters(args),
                    allow_stale=args.allow_stale,
                )
                return _search_dict(bundle)

            if args.command == "search-image":
                idx_id = pipeline.get_by_name_or_id(args.index).id if args.index else None
                bundle = search_service.search_by_media_id(
                    media_id=args.media_id,
                    index_id=idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    exclude_query_media=not args.include_query_media,
                    filters=_build_filters(args),
                    allow_stale=args.allow_stale,
                )
                return _search_dict(bundle)

            if args.command == "search-upload":
                idx_id = pipeline.get_by_name_or_id(args.index).id if args.index else None
                resolved_img = args.image_path.resolve()
                bundle = search_service.search_by_local_query_image(
                    image_path=resolved_img,
                    original_filename=resolved_img.name,
                    index_id=idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    filters=_build_filters(args),
                    allow_stale=args.allow_stale,
                )
                return _search_dict(bundle)

            if args.command == "evaluate":
                raw = json.loads(args.manifest.read_text(encoding="utf-8"))
                target_row = (
                    pipeline.get_by_name_or_id(args.index)
                    if args.index
                    else search_service._resolve_target_index(allow_stale=args.allow_stale)
                )
                eval_queries = _resolve_eval_queries(session, target_row.id, raw)
                return run_preliminary_evaluation(
                    search_service,
                    eval_queries,
                    index_id=target_row.id,
                    k=args.top_k,
                    allow_stale=args.allow_stale,
                )

            raise ValueError(f"Unsupported command: {args.command}")
    finally:
        index_registry.clear()
        encoder_registry.unload_all()
        db.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint outputting formatted JSON."""
    result = run_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
