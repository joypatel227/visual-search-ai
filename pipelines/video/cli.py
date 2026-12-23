"""Local CLI entrypoint (`vsa-video`) for video ingestion, processing, indexing, and search."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.service import MediaService
from backend.app.modules.video.search_service import VideoSearchBundle, VideoSearchService
from backend.app.modules.video.service import VideoIntelligenceService
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from ml.video.ffmpeg import ALLOWED_VIDEO_EXTENSION_TO_CONTAINER
from pipelines.indexing.index_pipeline import VectorIndexPipeline
from pipelines.video.video_benchmark import run_video_benchmark


def _bundle_dict(bundle: VideoSearchBundle) -> dict[str, Any]:
    return {
        "query_mode": bundle.query_mode,
        "query_text": bundle.query_text,
        "search_domain": bundle.search_domain,
        "score_aggregation": bundle.score_aggregation,
        "model_identifier": bundle.model_identifier,
        "model_revision": bundle.model_revision,
        "eligible_frame_vectors": bundle.eligible_frame_vectors,
        "eligible_segment_vectors": bundle.eligible_segment_vectors,
        "encode_ms": round(bundle.encode_ms, 2),
        "search_ms": round(bundle.search_ms, 2),
        "grouping_ms": round(bundle.grouping_ms, 2),
        "total_ms": round(bundle.total_ms, 2),
        "video_hits": [
            {
                "rank": vh.rank,
                "media_id": vh.asset.id,
                "original_filename": vh.asset.original_filename,
                "similarity_score": round(vh.similarity_score, 6),
                "best_timestamp_ms": vh.best_frame.timestamp_ms if vh.best_frame else None,
                "matching_frame_count": vh.matching_frame_count,
                "localized_intervals": [
                    {
                        "start_timestamp_ms": iv.start_timestamp_ms,
                        "end_timestamp_ms": iv.end_timestamp_ms,
                        "peak_timestamp_ms": iv.peak_timestamp_ms,
                        "frame_count": iv.frame_count,
                        "max_similarity": round(iv.max_similarity, 6),
                    }
                    for iv in vh.localized_intervals
                ],
            }
            for vh in bundle.video_hits
        ],
        "frame_hits": [
            {
                "rank": fh.rank,
                "frame_id": fh.frame.id,
                "media_id": fh.asset.id,
                "timestamp_ms": fh.frame.timestamp_ms,
                "similarity_score": round(fh.similarity_score, 6),
            }
            for fh in bundle.frame_hits
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vsa-video",
        description=(
            "Local video ingestion, frame sampling, indexing, and semantic video search CLI."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a local video file or directory of videos")
    p_ingest.add_argument("path", type=Path)
    p_ingest.add_argument("--dataset-id", default=None)
    p_ingest.add_argument(
        "--split", choices=["train", "validation", "test", "unspecified"], default="unspecified"
    )
    p_ingest.add_argument("--limit", type=int, default=None)

    p_proc = sub.add_parser("process", help="Sample frames, thumbnails, segments, and embeddings")
    p_proc.add_argument("media_id")
    p_proc.add_argument("--strategy", choices=["uniform", "scene_change"], default=None)
    p_proc.add_argument("--interval-ms", type=int, default=None)
    p_proc.add_argument("--max-frames", type=int, default=None)
    p_proc.add_argument("--scene-threshold", type=float, default=None)
    p_proc.add_argument("--segment-window-ms", type=int, default=None)
    p_proc.add_argument("--segment-stride-ms", type=int, default=None)
    p_proc.add_argument("--no-embeddings", action="store_true")
    p_proc.add_argument("--no-segments", action="store_true")
    p_proc.add_argument("--force", action="store_true")

    p_emb = sub.add_parser("embed-frames", help="Batch encode sampled frames and segments")
    p_emb.add_argument("--dataset-id", default=None)
    p_emb.add_argument("--media-id", action="append", default=None)
    p_emb.add_argument("--limit", type=int, default=None)
    p_emb.add_argument("--batch-size", type=int, default=None)
    p_emb.add_argument("--regenerate", action="store_true")
    p_emb.add_argument("--no-segments", action="store_true")

    p_idx = sub.add_parser("build-index", help="Create/build a video_frame or video_segment index")
    p_idx.add_argument("--domain", choices=["video_frame", "video_segment"], default="video_frame")
    p_idx.add_argument("--index-name", required=True)
    p_idx.add_argument("--dataset-id", default=None)
    p_idx.add_argument("--rebuild", action="store_true")

    p_st = sub.add_parser("search-text", help="Natural-language text-to-video search")
    p_st.add_argument("query")
    p_st.add_argument(
        "--domain", choices=["video_frame", "video_segment", "combined"], default="video_frame"
    )
    p_st.add_argument(
        "--agg",
        choices=["max_frame", "top_k_mean", "mean_frame", "segment", "combined"],
        default=None,
    )
    p_st.add_argument("--top-k", type=int, default=None)
    p_st.add_argument("--max-gap-ms", type=int, default=None)
    p_st.add_argument("--min-frames", type=int, default=None)

    p_si = sub.add_parser("search-image", help="Indexed image-to-video semantic search")
    p_si.add_argument("media_id")
    p_si.add_argument(
        "--domain", choices=["video_frame", "video_segment", "combined"], default="video_frame"
    )
    p_si.add_argument("--top-k", type=int, default=None)

    p_sf = sub.add_parser("search-frame", help="Video-frame-to-video-frame semantic search")
    p_sf.add_argument("frame_id")
    p_sf.add_argument("--exclude-same-video", action="store_true")
    p_sf.add_argument("--top-k", type=int, default=None)

    p_sc = sub.add_parser("search-compose", help="Weighted image/frame + text video search")
    p_sc.add_argument("--media-id", default=None)
    p_sc.add_argument("--frame-id", default=None)
    p_sc.add_argument("--query", default=None)
    p_sc.add_argument("--image-weight", type=float, default=None)
    p_sc.add_argument("--text-weight", type=float, default=None)
    p_sc.add_argument("--top-k", type=int, default=None)

    p_bench = sub.add_parser("benchmark", help="Run local video FFmpeg + CLIP offline benchmark")
    p_bench.add_argument("--duration-s", type=int, default=12)
    p_bench.add_argument("--interval-ms", type=int, default=2000)
    p_bench.add_argument("--output", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "benchmark":
        payload = run_video_benchmark(
            duration_seconds=args.duration_s,
            sampling_interval_ms=args.interval_ms,
            output_json_path=args.output,
        )
        print(json.dumps(payload, indent=2))
        return 0

    cfg = settings or get_settings()
    storage_paths = initialize_storage(cfg)
    db = DatabaseManager(storage_paths.database_file)
    encoder_registry = EncoderRegistry(cfg, storage_paths.models_dir, storage_paths.storage_dir)
    index_registry = LoadedIndexRegistry(max_loaded=cfg.max_loaded_indexes)

    try:
        with db.session_factory() as session:
            media_svc = MediaService(session, cfg, storage_paths)
            vid_svc = VideoIntelligenceService(session, cfg, storage_paths, encoder_registry)
            idx_pipe = VectorIndexPipeline(session, cfg, storage_paths, index_registry)
            search_svc = VideoSearchService(
                session, cfg, storage_paths, encoder_registry, index_registry
            )

            if args.command == "ingest":
                target: Path = args.path.expanduser().resolve()
                files = (
                    [target]
                    if target.is_file()
                    else sorted(
                        p
                        for p in target.rglob("*")
                        if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSION_TO_CONTAINER
                    )
                )
                if args.limit is not None:
                    files = files[: args.limit]
                results = []
                for vf in files:
                    res = media_svc.ingest_local_video(
                        vf,
                        source_type="local_folder",
                        dataset_id=args.dataset_id,
                        split=args.split,
                    )
                    results.append(
                        {
                            "media_id": res.asset.id,
                            "filename": res.asset.original_filename,
                            "duration_ms": res.asset.duration_ms,
                            "is_duplicate": res.is_duplicate,
                        }
                    )
                print(json.dumps({"ingested": results, "count": len(results)}, indent=2))
                return 0

            if args.command == "process":
                proc = vid_svc.process_video(
                    args.media_id,
                    strategy=args.strategy,
                    interval_ms=args.interval_ms,
                    max_frames=args.max_frames,
                    scene_threshold=args.scene_threshold,
                    segment_window_ms=args.segment_window_ms,
                    segment_stride_ms=args.segment_stride_ms,
                    generate_embeddings=not args.no_embeddings,
                    generate_segment_embeddings=not args.no_segments,
                    force_reprocess=args.force,
                )
                print(
                    json.dumps(
                        {
                            "run_id": proc.run.id,
                            "reused": proc.reused,
                            "frames_extracted": proc.frames_extracted,
                            "segments_created": proc.segments_created,
                            "frame_embeddings_generated": proc.frame_embeddings_generated,
                            "segment_embeddings_generated": proc.segment_embeddings_generated,
                            "elapsed_ms": round(proc.elapsed_ms, 2),
                        },
                        indent=2,
                    )
                )
                return 0

            if args.command == "embed-frames":
                summary = vid_svc.generate_frame_embeddings_batch(
                    dataset_id=args.dataset_id,
                    media_ids=args.media_id,
                    limit=args.limit,
                    batch_size=args.batch_size,
                    regenerate=args.regenerate,
                    generate_segment_embeddings=not args.no_segments,
                )
                print(
                    json.dumps(
                        {
                            "job_id": summary.job.id,
                            "status": summary.job.status,
                            "newly_generated_frames": summary.newly_generated_frames,
                            "skipped_existing_frames": summary.skipped_existing_frames,
                            "segment_embeddings_generated": summary.segment_embeddings_generated,
                            "failed_frames": summary.failed_frames,
                        },
                        indent=2,
                    )
                )
                return 0

            if args.command == "build-index":
                existing_row = idx_pipe.service.repo.get_index_by_name(args.index_name)
                if existing_row is None:
                    op_res = idx_pipe.create_and_build(
                        index_name=args.index_name,
                        index_domain=args.domain,
                        scope_type="dataset" if args.dataset_id else "global",
                        dataset_id=args.dataset_id,
                    )
                elif args.rebuild:
                    op_res = idx_pipe.rebuild(existing_row.id)
                else:
                    op_res = idx_pipe.sync(existing_row.id)
                print(
                    json.dumps(
                        {
                            "index_id": op_res.index.id,
                            "index_name": op_res.index.index_name,
                            "index_domain": op_res.index.index_domain,
                            "vector_count": op_res.index.vector_count,
                            "status": op_res.index.status,
                        },
                        indent=2,
                    )
                )
                return 0

            if args.command == "search-text":
                bundle = search_svc.search_by_text(
                    args.query,
                    search_domain=args.domain,
                    score_aggregation=args.agg,
                    top_k=args.top_k,
                    max_gap_ms=args.max_gap_ms,
                    min_interval_frames=args.min_frames,
                )
                print(json.dumps(_bundle_dict(bundle), indent=2))
                return 0

            if args.command == "search-image":
                bundle = search_svc.search_by_image(
                    args.media_id,
                    search_domain=args.domain,
                    top_k=args.top_k,
                )
                print(json.dumps(_bundle_dict(bundle), indent=2))
                return 0

            if args.command == "search-frame":
                bundle = search_svc.search_by_frame(
                    args.frame_id,
                    exclude_same_video=args.exclude_same_video,
                    top_k=args.top_k,
                )
                print(json.dumps(_bundle_dict(bundle), indent=2))
                return 0

            if args.command == "search-compose":
                bundle = search_svc.search_compositional(
                    reference_media_id=args.media_id,
                    reference_frame_id=args.frame_id,
                    query_text=args.query,
                    image_weight=args.image_weight,
                    text_weight=args.text_weight,
                    top_k=args.top_k,
                )
                print(json.dumps(_bundle_dict(bundle), indent=2))
                return 0

        return 1
    finally:
        index_registry.clear()
        encoder_registry.unload_all()
        db.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
