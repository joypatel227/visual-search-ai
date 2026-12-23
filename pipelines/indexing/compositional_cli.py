"""Local CLI utilities for Phase 06 compositional, concept, and spatial search."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.models import MediaAsset, MediaRegion
from backend.app.database.session import DatabaseManager
from backend.app.modules.search.compositional_service import (
    CompositionalSearchBundle,
    CompositionalSearchService,
    SpatialConstraintSpec,
)
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.compositional_benchmark import run_compositional_benchmark
from pipelines.indexing.compositional_eval import (
    CompositionalEvalQuery,
    evaluate_compositional_strategies,
)
from pipelines.indexing.index_pipeline import VectorIndexPipeline


def _add_common_comp_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--image-index", default=None, help="Optional image VectorIndex name/UUID")
    parser.add_argument(
        "--region-index", default=None, help="Optional region VectorIndex name/UUID"
    )
    parser.add_argument(
        "--domain",
        choices=["image", "region", "context"],
        default="context",
        help="Target retrieval domain",
    )
    parser.add_argument("--global-weight", type=float, default=None)
    parser.add_argument("--region-weight", type=float, default=None)
    parser.add_argument("--pos", action="append", default=[], help="Positive concept (repeatable)")
    parser.add_argument("--neg", action="append", default=[], help="Negative concept (repeatable)")
    parser.add_argument("--neg-weight", type=float, default=None)
    parser.add_argument(
        "--exclude-class",
        action="append",
        default=[],
        help="Exclude images containing verified detector COCO class",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--truncate", action="store_true")
    parser.add_argument("--allow-stale", action="store_true")
    parser.add_argument("--exact-scan", action="store_true")
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "unspecified"],
        default=None,
    )
    parser.add_argument("--class-label", default=None)


def _filters_from_args(args: argparse.Namespace) -> ObjectSearchFilterParams | None:
    flt = ObjectSearchFilterParams(
        dataset_id=args.dataset_id,
        split=args.split,
        class_label=args.class_label,
    )
    return flt if flt.has_any() else None


def _bundle_dict(bundle: CompositionalSearchBundle) -> dict[str, Any]:
    return {
        "search_strategy": bundle.search_strategy,
        "model_identifier": bundle.model_identifier,
        "model_revision": bundle.model_revision,
        "retrieval_domain": bundle.retrieval_domain,
        "applied_weights": bundle.applied_weights,
        "formula": bundle.formula,
        "raw_composed_norm": bundle.raw_composed_norm,
        "score_fusion_scaling_factor": bundle.score_fusion_scaling_factor,
        "delta_norm": bundle.delta_norm,
        "parsed_spatial_query": bundle.parsed_spatial_query,
        "parse_limitations": bundle.parse_limitations,
        "candidate_pool_evaluated": bundle.candidate_pool_evaluated,
        "exact_candidate_scan": bundle.exact_candidate_scan,
        "total_ms": bundle.total_ms,
        "limitations": bundle.limitations,
        "results": [
            {
                "rank": h.rank,
                "parent_media_id": h.parent_media_id,
                "region_id": h.region_id,
                "filename": h.asset.original_filename,
                "scores": {
                    "image_similarity": h.image_similarity,
                    "text_similarity": h.text_similarity,
                    "global_similarity": h.global_similarity,
                    "region_similarity": h.region_similarity,
                    "positive_concept_score": h.positive_concept_score,
                    "negative_concept_penalty": h.negative_concept_penalty,
                    "spatial_bonus": h.spatial_bonus,
                    "final_score": h.final_score,
                },
                "all_spatial_satisfied": h.all_spatial_satisfied,
                "spatial_evidence": [
                    {
                        "relationship": sp.relationship,
                        "subject": sp.subject_query,
                        "object": sp.object_query,
                        "satisfied": sp.satisfied,
                        "pair_score": sp.pair_score,
                        "subject_class": sp.subject_class_label,
                        "object_class": sp.object_class_label,
                        "edge_distance": sp.geometry.edge_distance if sp.geometry else None,
                    }
                    for sp in h.spatial_evidence
                ],
                "matched_regions": h.matched_regions[:3],
            }
            for h in bundle.hits
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 06 compositional, concept, and spatial commands."""
    parser = argparse.ArgumentParser(
        prog="vsa-compose",
        description="Local compositional multimodal search, spatial reasoning, and evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    it = sub.add_parser("search-image-text", help="Compose library MediaAsset + target text.")
    it.add_argument("--media-id", required=True)
    it.add_argument("--target-text", default=None)
    it.add_argument("--source-description", default=None)
    it.add_argument(
        "--strategy",
        choices=["weighted_embedding", "score_fusion", "text_difference"],
        default="weighted_embedding",
    )
    it.add_argument("--image-weight", type=float, default=None)
    it.add_argument("--text-weight", type=float, default=None)
    it.add_argument("--diff-lambda", type=float, default=None)
    it.add_argument("--include-ref", action="store_true")
    _add_common_comp_args(it)

    rt = sub.add_parser("search-region-text", help="Compose stored MediaRegion + target text.")
    rt.add_argument("--region-id", required=True)
    rt.add_argument("--target-text", default=None)
    rt.add_argument("--source-description", default=None)
    rt.add_argument(
        "--strategy",
        choices=["weighted_embedding", "score_fusion", "text_difference"],
        default="weighted_embedding",
    )
    rt.add_argument("--image-weight", type=float, default=None)
    rt.add_argument("--text-weight", type=float, default=None)
    rt.add_argument("--diff-lambda", type=float, default=None)
    rt.add_argument("--include-query-region", action="store_true")
    rt.add_argument("--exclude-parent-media", action="store_true")
    _add_common_comp_args(rt)

    ut = sub.add_parser("search-upload-text", help="Compose local image file (or crop) + text.")
    ut.add_argument("--image-path", required=True, type=Path)
    ut.add_argument("--target-text", default=None)
    ut.add_argument("--source-description", default=None)
    ut.add_argument("--crop", nargs=4, type=float, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    ut.add_argument(
        "--strategy",
        choices=["weighted_embedding", "score_fusion", "text_difference"],
        default="weighted_embedding",
    )
    ut.add_argument("--image-weight", type=float, default=None)
    ut.add_argument("--text-weight", type=float, default=None)
    ut.add_argument("--diff-lambda", type=float, default=None)
    _add_common_comp_args(ut)

    sc = sub.add_parser(
        "search-concepts",
        help="Context-aware global+region search with positive/negative concepts.",
    )
    sc.add_argument("--query", default=None)
    _add_common_comp_args(sc)

    ss = sub.add_parser(
        "search-spatial", help="Structured or deterministic parsed 2D spatial relationship search."
    )
    ss.add_argument("--query", default=None)
    ss.add_argument("--subject", default=None)
    ss.add_argument(
        "--relationship",
        choices=["left_of", "right_of", "above", "below", "near", "overlapping", "inside"],
        default=None,
    )
    ss.add_argument("--object", dest="object_phrase", default=None)
    ss.add_argument("--subject-class", default=None)
    ss.add_argument("--object-class", default=None)
    ss.add_argument("--spatial-weight", type=float, default=None)
    ss.add_argument("--require-satisfied", action="store_true")
    ss.add_argument("--no-auto-parse", action="store_true")
    _add_common_comp_args(ss)

    ev = sub.add_parser("evaluate", help="Compare 6 compositional/baseline retrieval strategies.")
    ev.add_argument("--manifest", required=True, type=Path)
    ev.add_argument("--image-index", default=None)
    ev.add_argument("--region-index", default=None)
    ev.add_argument("--top-k", type=int, default=5)
    ev.add_argument("--allow-stale", action="store_true")

    bn = sub.add_parser("benchmark", help="Benchmark Phase 06 compositional latencies and RSS.")
    bn.add_argument("--image", action="append", required=True, type=Path)
    bn.add_argument("--query", default="an open silver laptop displaying code")
    bn.add_argument("--warmup", type=int, default=1)
    bn.add_argument("--iterations", type=int, default=3)
    bn.add_argument("--top-k", type=int, default=5)

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a Phase 06 compositional CLI subcommand and return JSON-serializable output."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cfg = settings or get_settings()

    if args.command == "benchmark":
        return run_compositional_benchmark(
            settings=cfg,
            image_paths=[p.resolve() for p in args.image],
            text_query=args.query,
            warmup_iterations=args.warmup,
            timed_iterations=args.iterations,
            top_k=args.top_k,
        )

    storage_paths = initialize_storage(cfg)
    db = DatabaseManager(storage_paths.database_file)
    det_reg = DetectorRegistry(cfg, storage_paths.models_dir, storage_paths.storage_dir)
    enc_reg = EncoderRegistry(cfg, storage_paths.models_dir, storage_paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=max(4, cfg.max_loaded_indexes))

    try:
        with db.session_scope() as session:
            idx_pipe = VectorIndexPipeline(session, cfg, storage_paths, idx_reg)
            search_svc = SemanticSearchService(
                session,
                cfg,
                storage_paths,
                enc_reg,
                idx_reg,
                detector_registry=det_reg,
            )
            comp_svc = CompositionalSearchService(
                session,
                cfg,
                storage_paths,
                enc_reg,
                idx_reg,
                detector_registry=det_reg,
            )

            img_idx_id = (
                idx_pipe.get_by_name_or_id(args.image_index).id if args.image_index else None
            )
            reg_idx_id = (
                idx_pipe.get_by_name_or_id(args.region_index).id if args.region_index else None
            )

            if args.command == "search-image-text":
                bundle = comp_svc.search_image_plus_text(
                    media_id=args.media_id,
                    target_text=args.target_text,
                    source_description=args.source_description,
                    strategy=args.strategy,
                    retrieval_domain=args.domain,
                    image_weight=args.image_weight,
                    text_weight=args.text_weight,
                    text_diff_lambda=args.diff_lambda,
                    global_weight=args.global_weight,
                    region_weight=args.region_weight,
                    positive_concepts=args.pos,
                    negative_concepts=args.neg,
                    negative_weight=args.neg_weight,
                    exclude_class_labels=args.exclude_class,
                    image_index_id=img_idx_id,
                    region_index_id=reg_idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    exclude_reference_media=not args.include_ref,
                    truncate=args.truncate,
                    allow_stale=args.allow_stale,
                    exact_candidate_scan=args.exact_scan,
                    filters=_filters_from_args(args),
                )
                return _bundle_dict(bundle)

            if args.command == "search-region-text":
                bundle = comp_svc.search_region_plus_text(
                    region_id=args.region_id,
                    target_text=args.target_text,
                    source_description=args.source_description,
                    strategy=args.strategy,
                    retrieval_domain=args.domain,
                    image_weight=args.image_weight,
                    text_weight=args.text_weight,
                    text_diff_lambda=args.diff_lambda,
                    global_weight=args.global_weight,
                    region_weight=args.region_weight,
                    positive_concepts=args.pos,
                    negative_concepts=args.neg,
                    negative_weight=args.neg_weight,
                    exclude_class_labels=args.exclude_class,
                    image_index_id=img_idx_id,
                    region_index_id=reg_idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    exclude_query_region=not args.include_query_region,
                    exclude_parent_media=args.exclude_parent_media,
                    truncate=args.truncate,
                    allow_stale=args.allow_stale,
                    exact_candidate_scan=args.exact_scan,
                    filters=_filters_from_args(args),
                )
                return _bundle_dict(bundle)

            if args.command == "search-upload-text":
                resolved = args.image_path.resolve()
                crop_box = tuple(args.crop) if args.crop else None
                bundle = comp_svc.search_uploaded_image_plus_text(
                    image_path=resolved,
                    original_filename=resolved.name,
                    crop_box=crop_box,  # type: ignore[arg-type]
                    target_text=args.target_text,
                    source_description=args.source_description,
                    strategy=args.strategy,
                    retrieval_domain=args.domain,
                    image_weight=args.image_weight,
                    text_weight=args.text_weight,
                    text_diff_lambda=args.diff_lambda,
                    global_weight=args.global_weight,
                    region_weight=args.region_weight,
                    positive_concepts=args.pos,
                    negative_concepts=args.neg,
                    negative_weight=args.neg_weight,
                    exclude_class_labels=args.exclude_class,
                    image_index_id=img_idx_id,
                    region_index_id=reg_idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    truncate=args.truncate,
                    allow_stale=args.allow_stale,
                    exact_candidate_scan=args.exact_scan,
                    filters=_filters_from_args(args),
                )
                return _bundle_dict(bundle)

            if args.command == "search-concepts":
                bundle = comp_svc.search_concepts(
                    query=args.query,
                    positive_concepts=args.pos,
                    negative_concepts=args.neg,
                    negative_weight=args.neg_weight,
                    exclude_class_labels=args.exclude_class,
                    retrieval_domain=args.domain,
                    global_weight=args.global_weight,
                    region_weight=args.region_weight,
                    image_index_id=img_idx_id,
                    region_index_id=reg_idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    truncate=args.truncate,
                    allow_stale=args.allow_stale,
                    exact_candidate_scan=args.exact_scan,
                    filters=_filters_from_args(args),
                )
                return _bundle_dict(bundle)

            if args.command == "search-spatial":
                constraints: list[SpatialConstraintSpec] = []
                if args.subject and args.relationship and args.object_phrase:
                    constraints.append(
                        SpatialConstraintSpec(
                            subject=args.subject,
                            relationship=args.relationship,
                            object=args.object_phrase,
                            subject_class_label=args.subject_class,
                            object_class_label=args.object_class,
                        )
                    )
                bundle = comp_svc.search_spatial(
                    query=args.query,
                    constraints=constraints,
                    auto_parse_query=not args.no_auto_parse,
                    retrieval_domain=args.domain,
                    positive_concepts=args.pos,
                    negative_concepts=args.neg,
                    negative_weight=args.neg_weight,
                    exclude_class_labels=args.exclude_class,
                    global_weight=args.global_weight,
                    region_weight=args.region_weight,
                    spatial_bonus_weight=args.spatial_weight,
                    require_spatial_satisfaction=args.require_satisfied,
                    image_index_id=img_idx_id,
                    region_index_id=reg_idx_id,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    truncate=args.truncate,
                    allow_stale=args.allow_stale,
                    exact_candidate_scan=args.exact_scan,
                    filters=_filters_from_args(args),
                )
                return _bundle_dict(bundle)

            if args.command == "evaluate":
                raw = json.loads(args.manifest.read_text(encoding="utf-8"))
                media_rows = session.query(MediaAsset.id, MediaAsset.original_filename).all()
                by_name: dict[str, str] = {fn: mid for mid, fn in media_rows}
                queries: list[CompositionalEvalQuery] = []
                for idx_i, item in enumerate(raw):
                    rel_ids = list(item.get("relevant_media_ids", []))
                    for fn in item.get("relevant_filenames", []):
                        if fn in by_name:
                            rel_ids.append(by_name[fn])
                    hn_ids = list(item.get("hard_negative_media_ids", []))
                    for fn in item.get("hard_negative_filenames", []):
                        if fn in by_name:
                            hn_ids.append(by_name[fn])
                    ref_mid = item.get("reference_media_id") or by_name.get(
                        item.get("reference_filename", "")
                    )
                    sp_specs = tuple(
                        SpatialConstraintSpec(
                            subject=c["subject"],
                            relationship=c["relationship"],
                            object=c["object"],
                            subject_class_label=c.get("subject_class_label"),
                            object_class_label=c.get("object_class_label"),
                        )
                        for c in item.get("spatial_constraints", [])
                    )
                    queries.append(
                        CompositionalEvalQuery(
                            query_id=str(item.get("query_id", f"cq_{idx_i + 1:03d}")),
                            query=str(item["query"]),
                            category=str(item.get("category", "general")),
                            reference_media_id=ref_mid,
                            reference_region_id=item.get("reference_region_id"),
                            target_text=item.get("target_text"),
                            source_description=item.get("source_description"),
                            positive_concepts=tuple(item.get("positive_concepts", [])),
                            negative_concepts=tuple(item.get("negative_concepts", [])),
                            spatial_constraints=sp_specs,
                            relevant_media_ids=tuple(dict.fromkeys(rel_ids)),
                            hard_negative_media_ids=tuple(dict.fromkeys(hn_ids)),
                            exclude_reference_media=bool(item.get("exclude_reference_media", True)),
                        )
                    )
                return evaluate_compositional_strategies(
                    search_svc,
                    comp_svc,
                    queries,
                    image_index_id=img_idx_id,
                    region_index_id=reg_idx_id,
                    k=args.top_k,
                    allow_stale=args.allow_stale,
                )

            raise ValueError(f"Unsupported command: {args.command}")
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint outputting formatted JSON."""
    _ = MediaRegion  # ensure ORM registration
    result = run_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
