"""Local CLI utilities for object detection, region embeddings, search, eval, and benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.models import MediaRegion
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from ml.detection.model_manager import download_approved_detector
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.index_pipeline import VectorIndexPipeline
from pipelines.indexing.object_benchmark import run_object_pipeline_benchmark
from pipelines.indexing.object_eval import (
    GroundTruthBox,
    ObjectEvaluationQuery,
    PredictedBox,
    evaluate_object_detection,
    evaluate_region_and_global_retrieval,
)


def _region_dict(reg: MediaRegion) -> dict[str, Any]:
    return {
        "id": reg.id,
        "parent_media_asset_id": reg.parent_media_asset_id,
        "detection_run_id": reg.detection_run_id,
        "region_type": reg.region_type,
        "class_id": reg.class_id,
        "class_label": reg.class_label,
        "confidence": reg.confidence,
        "bbox_xyxy": [reg.x1, reg.y1, reg.x2, reg.y2],
        "normalized_bbox_xyxy": [
            reg.normalized_x1,
            reg.normalized_y1,
            reg.normalized_x2,
            reg.normalized_y2,
        ],
        "area_pixels": reg.area_pixels,
        "source_width": reg.source_width,
        "source_height": reg.source_height,
        "region_fingerprint": reg.region_fingerprint,
    }


def _add_object_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--class-label", default=None, help="Filter by detected COCO class label")
    parser.add_argument(
        "--min-confidence", type=float, default=None, help="Min detector confidence"
    )
    parser.add_argument("--min-area", type=float, default=None, help="Min region pixel area")
    parser.add_argument("--dataset-id", default=None, help="Filter by Dataset UUID")
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "unspecified"],
        default=None,
    )
    parser.add_argument("--image-format", default=None)


def _build_object_filters(args: argparse.Namespace) -> ObjectSearchFilterParams | None:
    params = ObjectSearchFilterParams(
        class_label=args.class_label,
        min_confidence=args.min_confidence,
        min_area_pixels=args.min_area,
        dataset_id=args.dataset_id,
        split=args.split,
        image_format=args.image_format,
    )
    return params if params.has_any() else None


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 05 object detection and region search commands."""
    parser = argparse.ArgumentParser(
        prog="vsa-objects",
        description="Local object detection, region embedding, and object-level retrieval CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "check-detectors", help="Inspect approved local detector artifacts & provenance."
    )

    dl = sub.add_parser(
        "download-detector", help="Download pinned approved detector weights to D:."
    )
    dl.add_argument("--model-id", default=None)
    dl.add_argument("--revision", default=None)
    dl.add_argument("--force", action="store_true")

    dm = sub.add_parser("detect-media", help="Detect objects inside a single MediaAsset.")
    dm.add_argument("--media-id", required=True)
    dm.add_argument("--confidence", type=float, default=None)
    dm.add_argument("--iou", type=float, default=None)
    dm.add_argument("--max-detections", type=int, default=None)
    dm.add_argument("--force", action="store_true")

    db_cmd = sub.add_parser("detect-batch", help="Run object detection across a dataset or limit.")
    db_cmd.add_argument("--dataset-id", default=None)
    db_cmd.add_argument("--limit", type=int, default=None)
    db_cmd.add_argument("--confidence", type=float, default=None)
    db_cmd.add_argument("--force", action="store_true")

    lr = sub.add_parser("list-regions", help="List detected regions for a MediaAsset.")
    lr.add_argument("--media-id", required=True)
    lr.add_argument("--class-label", default=None)
    lr.add_argument("--min-confidence", type=float, default=None)

    er = sub.add_parser("embed-region", help="Generate CLIP embedding for one MediaRegion.")
    er.add_argument("--region-id", required=True)
    er.add_argument("--force", action="store_true")
    er.add_argument("--include-vector", action="store_true")

    eb = sub.add_parser("embed-regions-batch", help="Generate CLIP embeddings for stored regions.")
    eb.add_argument("--dataset-id", default=None)
    eb.add_argument("--limit", type=int, default=None)
    eb.add_argument("--batch-size", type=int, default=None)
    eb.add_argument("--regenerate", action="store_true")

    bi = sub.add_parser(
        "build-region-index", help="Create and build a domain='region' vector index."
    )
    bi.add_argument("--name", default=None, help="Unique index name")
    bi.add_argument("--dataset-id", default=None)
    bi.add_argument("--backend", choices=["auto", "faiss", "numpy"], default=None)
    bi.add_argument("--limit", type=int, default=None)

    si = sub.add_parser(
        "sync-region-index", help="Incrementally synchronize a region vector index."
    )
    si.add_argument("--index", required=True, help="Region index UUID or index_name")

    so = sub.add_parser("search-objects", help="Natural-language object retrieval over regions.")
    so.add_argument("--query", required=True)
    so.add_argument("--index", default=None)
    so.add_argument("--top-k", type=int, default=None)
    so.add_argument("--min-score", type=float, default=None)
    so.add_argument("--group-by-parent", action="store_true")
    so.add_argument("--truncate", action="store_true")
    so.add_argument("--allow-stale", action="store_true")
    _add_object_filter_args(so)

    sr = sub.add_parser("search-region", help="Region-to-region similarity search.")
    sr.add_argument("--region-id", required=True)
    sr.add_argument("--index", default=None)
    sr.add_argument("--top-k", type=int, default=None)
    sr.add_argument("--group-by-parent", action="store_true")
    sr.add_argument("--include-query-region", action="store_true")
    sr.add_argument("--exclude-parent-media", action="store_true")
    sr.add_argument("--allow-stale", action="store_true")
    _add_object_filter_args(sr)

    ed = sub.add_parser("evaluate-detection", help="Evaluate detector boxes against GT JSON.")
    ed.add_argument("--manifest", required=True, type=Path)
    ed.add_argument("--confidence", type=float, default=None)

    ev = sub.add_parser(
        "evaluate-retrieval",
        help="Compare Global Image vs Region Grouped retrieval on labeled JSON manifest.",
    )
    ev.add_argument("--manifest", required=True, type=Path)
    ev.add_argument("--region-index", required=True)
    ev.add_argument("--image-index", default=None)
    ev.add_argument("--top-k", type=int, default=5)
    ev.add_argument("--allow-stale", action="store_true")

    bn = sub.add_parser(
        "benchmark", help="Benchmark detection, region encoding, indexing & search."
    )
    bn.add_argument("--image", action="append", required=True, type=Path)
    bn.add_argument("--query", action="append", default=["a person near a laptop"])
    bn.add_argument("--warmup", type=int, default=1)
    bn.add_argument("--iterations", type=int, default=3)
    bn.add_argument("--top-k", type=int, default=5)

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a Phase 05 CLI subcommand and return JSON-serializable output."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cfg = settings or get_settings()
    storage_paths = initialize_storage(cfg)

    if args.command == "download-detector":
        st = download_approved_detector(
            storage_paths.models_dir,
            args.model_id or cfg.default_detector_id,
            args.revision or cfg.default_detector_revision,
            offline_mode=cfg.offline_mode,
            storage_root=storage_paths.storage_dir,
            force=args.force,
        )
        return {
            "model_identifier": st.model_identifier,
            "model_revision": st.model_revision,
            "available": st.available,
            "weight_format": st.weight_format,
            "weights_sha256": st.weights_sha256,
            "artifact_bytes": st.artifact_bytes,
            "num_classes": st.num_classes,
            "license": st.license_name,
        }

    if args.command == "benchmark":
        return run_object_pipeline_benchmark(
            settings=cfg,
            image_paths=[p.resolve() for p in args.image],
            text_queries=args.query,
            warmup_iterations=args.warmup,
            timed_iterations=args.iterations,
            top_k=args.top_k,
        )

    db = DatabaseManager(storage_paths.database_file)
    det_reg = DetectorRegistry(cfg, storage_paths.models_dir, storage_paths.storage_dir)
    enc_reg = EncoderRegistry(cfg, storage_paths.models_dir, storage_paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=cfg.max_loaded_indexes)

    try:
        with db.session_scope() as session:
            det_svc = DetectionAndRegionService(session, cfg, storage_paths, det_reg, enc_reg)
            idx_pipe = VectorIndexPipeline(session, cfg, storage_paths, idx_reg)
            search_svc = SemanticSearchService(
                session,
                cfg,
                storage_paths,
                enc_reg,
                idx_reg,
                detector_registry=det_reg,
            )

            if args.command == "check-detectors":
                items = det_svc.list_registered_and_approved_detectors()
                for item in items:
                    if item.get("created_at") is not None:
                        item["created_at"] = item["created_at"].isoformat()
                return {"items": items, "total": len(items)}

            if args.command == "detect-media":
                res = det_svc.detect_media_asset(
                    args.media_id,
                    confidence_threshold=args.confidence,
                    iou_threshold=args.iou,
                    max_detections=args.max_detections,
                    force=args.force,
                )
                return {
                    "run_id": res.run.id,
                    "media_asset_id": args.media_id,
                    "detector_model_id": res.detector_model.id,
                    "reused": res.reused,
                    "detection_count": res.run.detection_count,
                    "duration_ms": res.duration_ms,
                    "regions": [_region_dict(r) for r in res.regions],
                }

            if args.command == "detect-batch":
                summary = det_svc.detect_dataset_or_media(
                    dataset_id=args.dataset_id,
                    limit=args.limit,
                    confidence_threshold=args.confidence,
                    force=args.force,
                )
                return {
                    "job_id": summary.job.id,
                    "job_status": summary.job.status,
                    "total_items": summary.job.total_items,
                    "newly_detected": summary.newly_detected,
                    "reused_existing": summary.reused_existing,
                    "total_regions": summary.total_regions,
                    "failed_items": summary.failed_items,
                    "errors": summary.errors,
                }

            if args.command == "list-regions":
                rows = det_svc.list_media_regions(
                    args.media_id,
                    class_label=args.class_label,
                    min_confidence=args.min_confidence,
                )
                return {
                    "media_asset_id": args.media_id,
                    "total": len(rows),
                    "items": [_region_dict(r) for r in rows],
                }

            if args.command == "embed-region":
                res = det_svc.encode_region(
                    args.region_id,
                    force=args.force,
                    return_vector=args.include_vector,
                )
                return {
                    "region_id": args.region_id,
                    "embedding_id": res.embedding.id,
                    "reused": res.reused,
                    "inference_ms": res.inference_ms,
                    "relative_embedding_path": res.embedding.relative_embedding_path,
                    "embedding_checksum": res.embedding.embedding_checksum,
                    "vector": res.vector.tolist() if res.vector is not None else None,
                }

            if args.command == "embed-regions-batch":
                summary = det_svc.encode_regions_batch(
                    dataset_id=args.dataset_id,
                    limit=args.limit,
                    batch_size=args.batch_size,
                    regenerate=args.regenerate,
                )
                return {
                    "job_id": summary.job.id,
                    "job_status": summary.job.status,
                    "total_items": summary.job.total_items,
                    "newly_generated": summary.newly_generated,
                    "skipped_existing": summary.skipped_existing,
                    "failed_items": summary.failed_items,
                    "errors": summary.errors,
                }

            if args.command == "build-region-index":
                idx_name = args.name or cfg.default_region_index_name
                scope = "dataset" if args.dataset_id else "global"
                existing = idx_pipe.service.repo.get_index_by_name(idx_name)
                if existing is None:
                    op = idx_pipe.create_and_build(
                        index_name=idx_name,
                        index_domain="region",
                        scope_type=scope,
                        dataset_id=args.dataset_id,
                        backend_preference=args.backend,
                        limit=args.limit,
                    )
                else:
                    op = idx_pipe.build(existing.id, limit=args.limit)
                return {
                    "index_id": op.index.id,
                    "index_name": op.index.index_name,
                    "index_domain": op.index.index_domain,
                    "backend_type": op.index.backend_type,
                    "vector_count": op.index.vector_count,
                    "status": op.index.status,
                }

            if args.command == "sync-region-index":
                row = idx_pipe.get_by_name_or_id(args.index)
                op = idx_pipe.sync(row.id)
                return {
                    "index_id": op.index.id,
                    "added_count": op.added_count,
                    "updated_count": op.updated_count,
                    "removed_count": op.removed_count,
                    "vector_count": op.index.vector_count,
                    "status": op.index.status,
                }

            if args.command in {"search-objects", "search-region"}:
                idx_id = idx_pipe.get_by_name_or_id(args.index).id if args.index else None
                flt = _build_object_filters(args)
                if args.command == "search-objects":
                    bundle = search_svc.search_objects_by_text(
                        query=args.query,
                        index_id=idx_id,
                        top_k=args.top_k,
                        min_score=args.min_score,
                        truncate=args.truncate,
                        group_by_parent_image=args.group_by_parent,
                        filters=flt,
                        allow_stale=args.allow_stale,
                    )
                else:
                    bundle = search_svc.search_objects_by_region_id(
                        region_id=args.region_id,
                        index_id=idx_id,
                        top_k=args.top_k,
                        group_by_parent_image=args.group_by_parent,
                        exclude_query_region=not args.include_query_region,
                        exclude_parent_media=args.exclude_parent_media,
                        filters=flt,
                        allow_stale=args.allow_stale,
                    )
                return {
                    "query_type": bundle.query_type,
                    "index_id": bundle.index.id,
                    "index_domain": bundle.index.index_domain,
                    "grouping_mode": bundle.grouping_mode,
                    "top_k_target": bundle.top_k_target,
                    "total_ms": bundle.total_ms,
                    "results": [
                        {
                            "rank": h.rank,
                            "region_id": h.region_id,
                            "parent_media_id": h.parent_media_id,
                            "filename": h.original_filename,
                            "class_label": h.class_label,
                            "confidence": h.detector_confidence,
                            "bbox_xyxy": list(h.bbox_xyxy),
                            "similarity_score": h.similarity_score,
                        }
                        for h in bundle.region_hits
                    ],
                    "grouped_results": [
                        {
                            "rank": g.rank,
                            "parent_media_id": g.parent_media_id,
                            "filename": g.original_filename,
                            "max_similarity_score": g.max_similarity_score,
                            "matched_region_count": g.matched_region_count,
                            "matched_regions": [
                                {
                                    "region_id": m.region_id,
                                    "class_label": m.class_label,
                                    "bbox_xyxy": list(m.bbox_xyxy),
                                    "similarity_score": m.similarity_score,
                                }
                                for m in g.matched_regions
                            ],
                        }
                        for g in bundle.grouped_hits
                    ],
                }

            if args.command == "evaluate-detection":
                raw = json.loads(args.manifest.read_text(encoding="utf-8"))
                base_dir = args.manifest.resolve().parent
                detector, _ = det_svc.get_or_load_detector()
                gts: list[GroundTruthBox] = []
                preds: list[PredictedBox] = []
                for idx, item in enumerate(raw):
                    img_id = str(item.get("image_id", f"img_{idx + 1:03d}"))
                    img_path = (base_dir / item["image_path"]).resolve()
                    for g in item.get("ground_truth", []):
                        b = g["bbox_xyxy"]
                        gts.append(
                            GroundTruthBox(
                                image_id=img_id,
                                class_label=str(g["class_label"]).strip().lower(),
                                bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                            )
                        )
                    det_out = detector.detect_image(img_path, confidence_threshold=args.confidence)
                    for d in det_out.detections:
                        preds.append(
                            PredictedBox(
                                image_id=img_id,
                                class_label=d.class_label,
                                confidence=d.confidence,
                                bbox_xyxy=d.bbox.as_xyxy(),
                            )
                        )
                return evaluate_object_detection(gts, preds)

            if args.command == "evaluate-retrieval":
                raw = json.loads(args.manifest.read_text(encoding="utf-8"))
                reg_idx = idx_pipe.get_by_name_or_id(args.region_index)
                img_idx = idx_pipe.get_by_name_or_id(args.image_index) if args.image_index else None
                media_repo = MediaRepository(session)
                all_media, _ = media_repo.list_media(limit=2000)
                by_name: dict[str, list[str]] = {}
                for asset in all_media:
                    by_name.setdefault(asset.original_filename, []).append(asset.id)
                queries: list[ObjectEvaluationQuery] = []
                for idx, q in enumerate(raw):
                    rel_m = list(q.get("relevant_media_ids", []))
                    for fn in q.get("relevant_filenames", []):
                        rel_m.extend(by_name.get(str(fn), []))
                    queries.append(
                        ObjectEvaluationQuery(
                            query_id=str(q.get("query_id", f"oq_{idx + 1:03d}")),
                            query=str(q["query"]),
                            category=str(q.get("category", "general")),
                            relevant_media_ids=tuple(dict.fromkeys(rel_m)),
                            relevant_region_ids=tuple(q.get("relevant_region_ids", [])),
                            class_label=q.get("class_label"),
                        )
                    )
                return evaluate_region_and_global_retrieval(
                    search_svc,
                    queries,
                    region_index_id=reg_idx.id,
                    image_index_id=img_idx.id if img_idx else None,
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
    result = run_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
