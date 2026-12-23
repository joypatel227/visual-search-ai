"""Phase 08 multi-strategy hybrid evaluation and 9-configuration ablation study.

Explicitly distinguishes verified real workspace images/videos from synthetic FFmpeg
multi-scene video fixtures constructed for repeatable temporal scene testing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import AppError
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.hybrid_service import (
    HybridCommonOptions,
    HybridSearchBundle,
    HybridSearchFilters,
    HybridSearchService,
    HybridSpatialConstraintSpec,
)
from backend.app.modules.search.lexical_service import LexicalIndexService
from backend.app.modules.video.service import VideoIntelligenceService
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from ml.video.ffmpeg import resolve_ffmpeg_toolchain
from pipelines.indexing.index_pipeline import VectorIndexPipeline
from pipelines.indexing.retrieval_eval import (
    QueryEvaluationOutcome,
    aggregate_evaluation_outcomes,
    compute_query_metrics,
)
from pipelines.ingestion.dataset_service import DatasetIngestionService
from pipelines.video.video_eval import (
    TemporalGroundTruthSpan,
    evaluate_temporal_localization,
)


@dataclass(frozen=True)
class HybridEvalQuery:
    """Labeled hybrid retrieval query across single-domain, compositional, & video modes."""

    query_id: str
    query: str
    category: str
    data_origin: str
    relevant_media_ids: tuple[str, ...] = field(default_factory=tuple)
    hard_negative_media_ids: tuple[str, ...] = field(default_factory=tuple)
    relevant_spans: tuple[TemporalGroundTruthSpan, ...] = field(default_factory=tuple)
    reference_media_id: str | None = None
    positive_concepts: tuple[str, ...] = field(default_factory=tuple)
    negative_concepts: tuple[str, ...] = field(default_factory=tuple)
    spatial_constraints: tuple[HybridSpatialConstraintSpec, ...] = field(default_factory=tuple)
    require_spatial_satisfaction: bool = False
    exclude_class_labels: tuple[str, ...] = field(default_factory=tuple)
    media_type_filter: str | None = None
    is_no_match_query: bool = False
    expected_excluded_media_ids: tuple[str, ...] = field(default_factory=tuple)


def _compute_average_precision(
    ranked_ids: Sequence[str], rel_set: set[str], k: int
) -> float | None:
    if not rel_set:
        return None
    hits = 0
    sum_prec = 0.0
    for idx, mid in enumerate(ranked_ids[:k], start=1):
        if mid in rel_set:
            hits += 1
            sum_prec += hits / float(idx)
    denom = min(len(rel_set), k)
    return round(sum_prec / float(denom), 6) if denom > 0 else 0.0


def _score_bundle(
    item: HybridEvalQuery,
    bundle: HybridSearchBundle,
    *,
    k: int,
) -> tuple[QueryEvaluationOutcome, dict[str, Any]]:
    ranked_ids = [h.asset.id for h in bundle.hits[:k]]
    scores = [h.final_score for h in bundle.hits[:k]]
    rel_set = set(item.relevant_media_ids)
    metrics = compute_query_metrics(ranked_ids, rel_set, k=k)
    ap_k = _compute_average_precision(ranked_ids, rel_set, k=k)

    first_rel = metrics["first_relevant_rank"]
    top_hits = [
        {
            "rank": h.rank,
            "media_id": h.asset.id,
            "media_type": h.asset.media_type,
            "filename": h.asset.original_filename,
            "final_score": h.final_score,
            "rank_delta": h.rank_delta,
            "matched_channels": h.matched_channels,
            "relevant": h.asset.id in rel_set,
        }
        for h in bundle.hits[:k]
    ]

    outcome = QueryEvaluationOutcome(
        query_id=item.query_id,
        query=item.query,
        category=item.category,
        has_relevant_targets=metrics["has_relevant_targets"],
        relevant_count=metrics["relevant_count"],
        returned_count=len(bundle.hits),
        hits_in_top_k=metrics["hits_in_top_k"],
        hit_rate_at_k=metrics["hit_rate_at_k"],
        precision_at_k=metrics["precision_at_k"],
        recall_at_k=metrics["recall_at_k"],
        reciprocal_rank_at_k=metrics["reciprocal_rank_at_k"],
        ndcg_at_k=metrics["ndcg_at_k"],
        first_relevant_rank=first_rel,
        top1_similarity=round(scores[0], 6) if scores else None,
        mean_similarity=round(sum(scores) / len(scores), 6) if scores else None,
        total_ms=round(bundle.stage_latencies_ms["total_ms"], 3),
        top_hits=top_hits,
    )

    hn_set = set(item.hard_negative_media_ids)
    excl_set = set(item.expected_excluded_media_ids)
    shas = [h.asset.sha256_hash for h in bundle.hits[:k] if h.asset.sha256_hash]
    dup_pair_count = max(0, len(shas) - len(set(shas)))

    # Candidate recall before stage-2 re-ranking cannot reliably be observed without pool ids,
    # so we inspect candidate_pool_stats plus post-rerank inclusion clearly:
    max_tiou: float | None = None
    hit_tiou_05: float | None = None
    if item.relevant_spans:
        pred_spans: list[tuple[str, int, int]] = []
        for h in bundle.hits[:k]:
            for iv in h.localized_intervals:
                pred_spans.append(
                    (h.asset.id, int(iv["start_timestamp_ms"]), int(iv["end_timestamp_ms"]))
                )
        tv = evaluate_temporal_localization(
            pred_spans, item.relevant_spans, query_id=item.query_id, k=k
        )
        max_tiou = tv.max_tiou
        hit_tiou_05 = tv.hit_tiou_0_5

    constraint_violated = bool(excl_set & set(ranked_ids))
    if item.require_spatial_satisfaction and item.spatial_constraints:
        for h in bundle.hits[:k]:
            exp_list = (h.explanation or {}).get("spatial_evidence", [])
            if not exp_list or not all(sp.get("satisfied") for sp in exp_list):
                constraint_violated = True
                break

    extra: dict[str, Any] = {
        "ap_at_k": ap_k,
        "candidate_pool_count": bundle.candidate_pool_stats.get(
            "post_constraint_unique_candidates", 0
        ),
        "hard_neg_top1": bool(ranked_ids and ranked_ids[0] in hn_set),
        "hard_neg_any_topk": bool(set(ranked_ids) & hn_set),
        "duplicate_fraction_topk": (dup_pair_count / len(shas)) if shas else 0.0,
        "no_match_false_positive": bool(item.is_no_match_query and len(ranked_ids) > 0),
        "has_constraint": bool(
            item.expected_excluded_media_ids
            or (item.require_spatial_satisfaction and item.spatial_constraints)
        ),
        "constraint_satisfied": not constraint_violated,
        "max_tiou": max_tiou,
        "hit_tiou_05": hit_tiou_05,
        "first_relevant_rank": first_rel,
    }
    return outcome, extra


def _execute_query_with_overrides(
    hybrid_svc: HybridSearchService,
    item: HybridEvalQuery,
    *,
    profile: str | None = None,
    fusion_method: str | None = None,
    enable_reranking: bool | None = None,
    enable_diversity: bool | None = None,
    mmr_lambda: float | None = None,
    channel_weights: dict[str, float] | None = None,
    domains: tuple[str, ...] | None = None,
    use_spatial: bool = True,
    use_concepts: bool = True,
    k: int = 5,
    enable_no_match_threshold: bool | None = None,
) -> HybridSearchBundle:
    filters = HybridSearchFilters(media_type=item.media_type_filter)
    use_no_match = (
        item.is_no_match_query if enable_no_match_threshold is None else enable_no_match_threshold
    )
    opts = HybridCommonOptions(
        domains=domains,
        profile=profile,
        fusion_method=fusion_method,
        channel_weights=channel_weights,
        enable_reranking=enable_reranking,
        enable_diversity=enable_diversity,
        mmr_lambda=mmr_lambda,
        enable_no_match_threshold=use_no_match,
        exclude_class_labels=item.exclude_class_labels,
        top_k=k,
        explain=True,
        filters=filters,
    )

    pos = item.positive_concepts if use_concepts else ()
    neg = item.negative_concepts if use_concepts else ()
    sp = item.spatial_constraints if use_spatial else ()

    if item.media_type_filter == "video" and not sp and not pos and not neg:
        return hybrid_svc.search_video(query=item.query, options=opts)
    if item.reference_media_id is not None or pos or neg or sp:
        return hybrid_svc.search_compositional(
            reference_media_id=item.reference_media_id,
            query_text=item.query,
            positive_concepts=pos,
            negative_concepts=neg,
            spatial_constraints=sp,
            require_spatial_satisfaction=(
                item.require_spatial_satisfaction if use_spatial else False
            ),
            options=opts,
        )
    return hybrid_svc.search_text(item.query, options=opts)


def _summarize_runs(
    name: str,
    outcomes: list[QueryEvaluationOutcome],
    extras: list[dict[str, Any]],
    *,
    k: int,
) -> dict[str, Any]:
    summary = aggregate_evaluation_outcomes(outcomes, k=k, metadata={"strategy": name})
    pos_extras = [ex for oc, ex in zip(outcomes, extras, strict=True) if oc.has_relevant_targets]
    ap_vals = [ex["ap_at_k"] for ex in pos_extras if ex["ap_at_k"] is not None]
    hn_extras = [ex for ex in extras if ex["hard_neg_top1"] or ex["hard_neg_any_topk"]]
    hn_queries = [ex for oc, ex in zip(outcomes, extras, strict=True) if oc.has_relevant_targets]
    nomatch_extras = [
        ex for oc, ex in zip(outcomes, extras, strict=True) if not oc.has_relevant_targets
    ]
    const_extras = [ex for ex in extras if ex["has_constraint"]]
    tiou_vals = [ex["max_tiou"] for ex in extras if ex["max_tiou"] is not None]
    tiou05_vals = [ex["hit_tiou_05"] for ex in extras if ex["hit_tiou_05"] is not None]

    # Per-category Hit@K and MRR@K
    by_cat: dict[str, list[QueryEvaluationOutcome]] = defaultdict(list)
    for oc in outcomes:
        by_cat[oc.category].append(oc)

    category_breakdown: dict[str, dict[str, Any]] = {}
    for cat, cat_ocs in sorted(by_cat.items()):
        pos_cat = [o for o in cat_ocs if o.has_relevant_targets]
        category_breakdown[cat] = {
            "query_count": len(cat_ocs),
            "hit_rate_at_k": (
                round(sum(o.hit_rate_at_k or 0.0 for o in pos_cat) / len(pos_cat), 6)
                if pos_cat
                else None
            ),
            "mrr_at_k": (
                round(sum(o.reciprocal_rank_at_k or 0.0 for o in pos_cat) / len(pos_cat), 6)
                if pos_cat
                else None
            ),
            "ndcg_at_k": (
                round(sum(o.ndcg_at_k or 0.0 for o in pos_cat) / len(pos_cat), 6)
                if pos_cat
                else None
            ),
            "mean_latency_ms": round(sum(o.total_ms for o in cat_ocs) / len(cat_ocs), 2),
        }

    summary["metrics_positive_queries"][f"map@{k}"] = (
        round(sum(ap_vals) / len(ap_vals), 6) if ap_vals else None
    )
    summary["diagnostics"] = {
        "mean_candidate_pool_count": round(
            sum(ex["candidate_pool_count"] for ex in extras) / max(1, len(extras)),
            2,
        ),
        "hard_negative_top1_intrusion_rate": (
            round(
                sum(1 for ex in extras if ex["hard_neg_top1"]) / max(1, len(hn_queries)),
                6,
            )
            if hn_queries
            else None
        ),
        "hard_negative_any_topk_count": len(hn_extras),
        "duplicate_rate_topk": round(
            sum(ex["duplicate_fraction_topk"] for ex in extras) / max(1, len(extras)),
            6,
        ),
        "no_match_false_positive_rate": (
            round(
                sum(1 for ex in nomatch_extras if ex["no_match_false_positive"])
                / len(nomatch_extras),
                6,
            )
            if nomatch_extras
            else None
        ),
        "constraint_satisfaction_rate": (
            round(
                sum(1 for ex in const_extras if ex["constraint_satisfied"]) / len(const_extras),
                6,
            )
            if const_extras
            else None
        ),
        "temporal_mean_max_tiou": (
            round(sum(tiou_vals) / len(tiou_vals), 6) if tiou_vals else None
        ),
        "temporal_hit_tiou_0_5_rate": (
            round(sum(tiou05_vals) / len(tiou05_vals), 6) if tiou05_vals else None
        ),
    }
    summary["category_breakdown"] = category_breakdown
    return summary


def evaluate_hybrid_strategies_and_ablation(
    hybrid_svc: HybridSearchService,
    queries: Sequence[HybridEvalQuery],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Run 7 retrieval strategies + 9-configuration ablation study over identical queries."""
    strategy_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "dense_only",
            {
                "channel_weights": {"sparse_lexical": 0.0},
                "enable_reranking": False,
                "enable_diversity": False,
            },
        ),
        (
            "sparse_only",
            {
                "profile": "exact_keyword",
                "fusion_method": "weighted_score",
                "channel_weights": {
                    "dense_image": 0.0,
                    "dense_region": 0.0,
                    "dense_video_frame": 0.0,
                    "dense_video_segment": 0.0,
                    "sparse_lexical": 1.0,
                },
                "enable_reranking": False,
                "enable_diversity": False,
            },
        ),
        (
            "weighted_score",
            {
                "fusion_method": "weighted_score",
                "enable_reranking": False,
                "enable_diversity": False,
            },
        ),
        ("rrf", {"fusion_method": "rrf", "enable_reranking": False, "enable_diversity": False}),
        (
            "weighted_rrf",
            {"fusion_method": "weighted_rrf", "enable_reranking": False, "enable_diversity": False},
        ),
        (
            "hybrid_rerank",
            {"fusion_method": "weighted_rrf", "enable_reranking": True, "enable_diversity": False},
        ),
        (
            "hybrid_rerank_mmr",
            {
                "fusion_method": "weighted_rrf",
                "enable_reranking": True,
                "enable_diversity": True,
                "mmr_lambda": 0.70,
            },
        ),
    ]

    strategies_out: dict[str, Any] = {}
    per_query_map: dict[str, dict[str, Any]] = {}

    for strat_name, kwargs in strategy_specs:
        outcomes: list[QueryEvaluationOutcome] = []
        extras: list[dict[str, Any]] = []
        for item in queries:
            bundle = _execute_query_with_overrides(hybrid_svc, item, k=k, **kwargs)
            oc, ex = _score_bundle(item, bundle, k=k)
            outcomes.append(oc)
            extras.append(ex)
            q_rec = per_query_map.setdefault(
                item.query_id,
                {
                    "query_id": item.query_id,
                    "query": item.query,
                    "category": item.category,
                    "data_origin": item.data_origin,
                    "strategies": {},
                },
            )
            q_rec["strategies"][strat_name] = {
                "hit_rate_at_k": oc.hit_rate_at_k,
                "mrr_at_k": oc.reciprocal_rank_at_k,
                "ndcg_at_k": oc.ndcg_at_k,
                "first_relevant_rank": oc.first_relevant_rank,
                "returned_count": oc.returned_count,
                "no_match_fp": ex["no_match_false_positive"],
                "latency_ms": oc.total_ms,
                "top_3_filenames": [h["filename"] for h in oc.top_hits[:3]],
            }
        strategies_out[strat_name] = _summarize_runs(strat_name, outcomes, extras, k=k)

    # Explicit win / regression comparison: hybrid_rerank vs dense_only
    wins: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    for qid, qinfo in per_query_map.items():
        d_mrr = qinfo["strategies"]["dense_only"]["mrr_at_k"]
        h_mrr = qinfo["strategies"]["hybrid_rerank"]["mrr_at_k"]
        if d_mrr is None or h_mrr is None:
            continue
        delta = round(h_mrr - d_mrr, 6)
        entry = {
            "query_id": qid,
            "query": qinfo["query"],
            "category": qinfo["category"],
            "dense_only_mrr": d_mrr,
            "hybrid_rerank_mrr": h_mrr,
            "mrr_delta": delta,
        }
        if delta > 0.0:
            wins.append(entry)
        elif delta < 0.0:
            regressions.append(entry)

    # 9-configuration systematic ablation study
    ablation_specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "full_hybrid_rerank",
            "Baseline full hybrid pipeline",
            {"fusion_method": "weighted_rrf", "enable_reranking": True, "enable_diversity": False},
        ),
        (
            "ablate_no_global_dense",
            "Remove dense_image channel",
            {
                "fusion_method": "weighted_rrf",
                "channel_weights": {"dense_image": 0.0},
                "domains": ("region", "video_frame", "video_segment"),
                "enable_reranking": True,
            },
        ),
        (
            "ablate_no_region_dense",
            "Remove dense_region channel",
            {
                "fusion_method": "weighted_rrf",
                "channel_weights": {"dense_region": 0.0},
                "enable_reranking": True,
            },
        ),
        (
            "ablate_no_sparse_lexical",
            "Remove sparse_lexical SQLite FTS5 channel",
            {
                "fusion_method": "weighted_rrf",
                "channel_weights": {"sparse_lexical": 0.0},
                "enable_reranking": True,
            },
        ),
        (
            "ablate_no_reranking",
            "Disable second-stage FeatureBasedReranker",
            {"fusion_method": "weighted_rrf", "enable_reranking": False},
        ),
        (
            "ablate_no_spatial",
            "Disable explicit spatial geometry evaluation",
            {"fusion_method": "weighted_rrf", "enable_reranking": True, "use_spatial": False},
        ),
        (
            "ablate_no_concepts",
            "Disable positive/negative concept scoring",
            {"fusion_method": "weighted_rrf", "enable_reranking": True, "use_concepts": False},
        ),
        (
            "ablate_no_video_segments",
            "Remove pooled dense_video_segment channel",
            {
                "fusion_method": "weighted_rrf",
                "channel_weights": {"dense_video_segment": 0.0},
                "enable_reranking": True,
            },
        ),
        (
            "ablate_with_mmr_diversity",
            "Enable MMR diversification (lambda=0.70)",
            {
                "fusion_method": "weighted_rrf",
                "enable_reranking": True,
                "enable_diversity": True,
                "mmr_lambda": 0.70,
            },
        ),
    ]

    ablation_out: dict[str, Any] = {}
    for ab_name, ab_desc, ab_kwargs in ablation_specs:
        ab_outcomes: list[QueryEvaluationOutcome] = []
        ab_extras: list[dict[str, Any]] = []
        for item in queries:
            kw = dict(ab_kwargs)
            # Keep video queries targeting video domains cleanly when ablating global image dense
            if item.media_type_filter == "video" and ab_name == "ablate_no_global_dense":
                kw["domains"] = ("video_frame", "video_segment")
            elif ab_name == "ablate_no_region_dense" and item.media_type_filter != "video":
                kw["domains"] = ("image",)
            elif ab_name == "ablate_no_video_segments" and item.media_type_filter == "video":
                kw["domains"] = ("video_frame",)
            bundle = _execute_query_with_overrides(hybrid_svc, item, k=k, **kw)
            oc, ex = _score_bundle(item, bundle, k=k)
            ab_outcomes.append(oc)
            ab_extras.append(ex)
        ab_summary = _summarize_runs(ab_name, ab_outcomes, ab_extras, k=k)
        ab_summary["description"] = ab_desc
        ablation_out[ab_name] = ab_summary

    return {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "cutoff_k": k,
        "query_count": len(queries),
        "origin_counts": {
            orig: sum(1 for q in queries if q.data_origin == orig)
            for orig in sorted({q.data_origin for q in queries})
        },
        "strategies": strategies_out,
        "ablation_study": ablation_out,
        "win_and_regression_analysis": {
            "wins_vs_dense_only": wins,
            "regressions_vs_dense_only": regressions,
        },
        "per_query": list(per_query_map.values()),
    }


def _create_synthetic_scene_video(target_path: Path, *, ffmpeg_exe: str) -> None:
    """Create a 6-second deterministic 3-scene video clip with FFmpeg for temporal eval."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=#1d4ed8:s=320x240:r=2:d=2",
        "-f",
        "lavfi",
        "-i",
        "color=c=#dc2626:s=320x240:r=2:d=2",
        "-f",
        "lavfi",
        "-i",
        "color=c=#16a34a:s=320x240:r=2:d=2",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        str(target_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)


def run_workspace_hybrid_evaluation_and_ablation(
    *,
    work_dir: Path,
    source_assets_dir: Path = Path(r"D:\Shriyu\website\dist\assets"),
    real_video_path: Path | None = Path(
        r"D:\Shriyu\website\dist\assets\hero\hero-tablet-video.mp4"
    ),
    output_json: Path | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """Run offline evaluation & ablation using real workspace images + isolated DB on D:."""
    shutil.rmtree(work_dir, ignore_errors=True)
    from backend.app.core.config import get_settings

    default_models_dir = get_settings().models_dir.resolve()
    settings = Settings(
        _env_file=None,
        storage_dir=work_dir / "storage",
        datasets_dir=work_dir / "datasets",
        models_dir=default_models_dir,
    )
    storage_paths = initialize_storage(settings)
    db = DatabaseManager(storage_paths.database_file)
    from backend.app.database.base import Base

    Base.metadata.create_all(db.engine)
    enc_reg = EncoderRegistry(settings, storage_paths.models_dir, storage_paths.storage_dir)
    det_reg = DetectorRegistry(settings, storage_paths.models_dir, storage_paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=8)

    try:
        with db.session_factory() as session:
            media_svc = MediaService(session, settings, storage_paths)
            ds_svc = DatasetIngestionService(session, settings, storage_paths)
            ds = ds_svc.create_dataset(
                name="hybrid_eval_real_images",
                description="Real workspace web assets + labeled video fixtures for Phase 08 eval.",
                source="local_workspace_verified",
                dataset_type="custom",
            )
            session.commit()

            # Discover curated real workspace images
            real_imgs: list[Path] = []
            if source_assets_dir.is_dir():
                for ext in ("*.webp", "*.jpg", "*.jpeg", "*.png"):
                    real_imgs.extend(sorted(source_assets_dir.rglob(ext)))
            real_imgs = real_imgs[:32]

            by_stem: dict[str, str] = {}
            skipped_images: list[str] = []
            for img_path in real_imgs:
                cap_txt = f"workspace web asset {img_path.stem.replace('-', ' ').replace('_', ' ')}"
                try:
                    res = media_svc.ingest_local_file(
                        img_path,
                        source_type="local_folder",
                        source_reference="workspace_assets",
                        dataset_id=ds.id,
                        split="test",
                        captions=[(cap_txt, "en", "filename_derived")],
                    )
                    by_stem[img_path.stem.lower()] = res.asset.id
                except AppError:
                    session.rollback()
                    skipped_images.append(img_path.name)

            # Ingest single real workspace video (if present) + 1 synthetic FFmpeg fixture
            real_video_id: str | None = None
            if real_video_path is not None and real_video_path.is_file():
                vres = media_svc.ingest_local_video(
                    real_video_path,
                    source_type="local_folder",
                    source_reference="workspace_assets",
                    dataset_id=ds.id,
                    split="test",
                    captions=[("hero tablet showcase video demo", "en", "workspace_curated")],
                )
                real_video_id = vres.asset.id

            toolchain = resolve_ffmpeg_toolchain()
            syn_vid_path = work_dir / "synthetic_rgb_scenes.mp4"
            _create_synthetic_scene_video(syn_vid_path, ffmpeg_exe=toolchain.ffmpeg_path)
            sres = media_svc.ingest_local_video(
                syn_vid_path,
                source_type="local_folder",
                source_reference="synthetic_ffmpeg_fixture",
                dataset_id=ds.id,
                split="test",
                captions=[("synthetic blue red green solid color frames", "en", "synthetic")],
            )
            syn_video_id = sres.asset.id

            # Generate CLIP image embeddings, RT-DETR detections/regions, video frames, & indexes
            emb_svc = EmbeddingService(session, settings, storage_paths, enc_reg)
            det_svc = DetectionAndRegionService(session, settings, storage_paths, det_reg, enc_reg)
            vid_svc = VideoIntelligenceService(session, settings, storage_paths, enc_reg)

            for mid in by_stem.values():
                emb_svc.encode_media_asset(mid)
                det_res = det_svc.detect_media_asset(mid)
                for reg in det_res.regions:
                    det_svc.encode_region(reg.id)

            # Check which real images have COCO detections (e.g., person, mouse, keyboard, laptop)
            from sqlalchemy import select as sa_select

            from backend.app.database.models import MediaRegion, MLModel

            person_mids = {
                str(r)
                for r in session.execute(
                    sa_select(MediaRegion.parent_media_asset_id).where(
                        MediaRegion.class_label == "person"
                    )
                )
                .scalars()
                .all()
            }
            keyboard_mids = {
                str(r)
                for r in session.execute(
                    sa_select(MediaRegion.parent_media_asset_id).where(
                        MediaRegion.class_label.in_(["keyboard", "mouse", "laptop"])
                    )
                )
                .scalars()
                .all()
            }

            for vid_mid in [m for m in (real_video_id, syn_video_id) if m is not None]:
                vid_svc.process_video(
                    vid_mid,
                    interval_ms=1000,
                    max_frames=8,
                    segment_window_ms=2500,
                    segment_stride_ms=1500,
                    generate_embeddings=True,
                    generate_segment_embeddings=True,
                )

            # Build all 4 dense vector indexes + FTS5 lexical index

            idx_pipe = VectorIndexPipeline(session, settings, storage_paths, idx_reg)
            model_row = session.execute(sa_select(MLModel)).scalars().first()
            assert model_row is not None
            for dom, idx_name in (
                ("image", "eval_image_idx"),
                ("region", "eval_region_idx"),
                ("video_frame", "eval_vf_idx"),
                ("video_segment", "eval_vs_idx"),
            ):
                idx_pipe.create_and_build(
                    index_name=idx_name,
                    model_id=model_row.id,
                    index_domain=dom,
                    backend_preference="numpy",
                )

            lex_svc = LexicalIndexService(session, settings)
            lex_svc.rebuild_or_sync(force_rebuild=True)

            # Assemble grounded evaluation queries from actual ingested stems
            queries: list[HybridEvalQuery] = []
            # 1. Exact keyword queries (filename / derived tokens)
            for idx_i, (stem, mid) in enumerate(sorted(by_stem.items())[:4], start=1):
                queries.append(
                    HybridEvalQuery(
                        query_id=f"kw_{idx_i}",
                        query=stem,
                        category="exact_keyword",
                        data_origin="real_workspace_images",
                        relevant_media_ids=(mid,),
                    )
                )

            # 2. Semantic + attribute queries matched against known workspace filenames
            semantic_candidates = [
                (
                    "sem_laptop",
                    "laptop computer screen",
                    ("laptop", "dashboard", "tablet", "hero", "macbook"),
                ),
                (
                    "sem_people",
                    "person smiling engineer portrait",
                    ("team", "avatar", "founder", "person", "testimonial"),
                ),
                (
                    "sem_office",
                    "modern office workspace",
                    ("office", "workspace", "about", "desk", "interior"),
                ),
            ]
            for qid, qtxt, keys in semantic_candidates:
                matched = tuple(mid for st, mid in by_stem.items() if any(kw in st for kw in keys))
                if matched:
                    queries.append(
                        HybridEvalQuery(
                            query_id=qid,
                            query=qtxt,
                            category="semantic_general",
                            data_origin="real_workspace_images",
                            relevant_media_ids=matched,
                        )
                    )

            # 3. Object-centric & compositional with negative concept / exclusion
            if person_mids:
                non_person_targets = tuple(
                    mid for mid in sorted(by_stem.values()) if mid not in person_mids
                )[:4]
                if non_person_targets:
                    queries.append(
                        HybridEvalQuery(
                            query_id="excl_person_1",
                            query="modern digital screen laptop interface",
                            category="object_centric",
                            data_origin="real_workspace_images",
                            exclude_class_labels=("person",),
                            expected_excluded_media_ids=tuple(sorted(person_mids)),
                            relevant_media_ids=non_person_targets,
                            media_type_filter="image",
                        )
                    )
            if keyboard_mids:
                queries.append(
                    HybridEvalQuery(
                        query_id="sp_desk_1",
                        query="a computer mouse next to a keyboard",
                        category="spatial",
                        data_origin="real_workspace_images",
                        spatial_constraints=(
                            HybridSpatialConstraintSpec(
                                subject="mouse",
                                relationship="near",
                                object="keyboard",
                            ),
                        ),
                        relevant_media_ids=tuple(sorted(keyboard_mids)),
                        media_type_filter="image",
                    )
                )
            if len(by_stem) >= 4:
                ordered_stems = sorted(by_stem.items())
                anchor_st, anchor_id = ordered_stems[0]
                other_id = ordered_stems[-1][1]
                queries.append(
                    HybridEvalQuery(
                        query_id="comp_1",
                        query=f"{anchor_st} modern dark theme",
                        category="compositional",
                        data_origin="real_workspace_images",
                        reference_media_id=other_id,
                        positive_concepts=(anchor_st.replace("-", " "),),
                        relevant_media_ids=(anchor_id,),
                    )
                )

            # 4. Real workspace video query (single real video caveat recorded explicitly!)
            if real_video_id is not None:
                queries.append(
                    HybridEvalQuery(
                        query_id="vid_real_1",
                        query="hero tablet showcase video",
                        category="video_scene",
                        data_origin="real_workspace_video",
                        relevant_media_ids=(real_video_id,),
                        media_type_filter="video",
                    )
                )

            # 5. Synthetic FFmpeg red-scene temporal localization query
            queries.append(
                HybridEvalQuery(
                    query_id="vid_syn_red",
                    query="bright red solid color screen",
                    category="video_scene",
                    data_origin="synthetic_ffmpeg_fixture",
                    relevant_media_ids=(syn_video_id,),
                    relevant_spans=(
                        TemporalGroundTruthSpan(
                            media_asset_id=syn_video_id,
                            start_timestamp_ms=2000,
                            end_timestamp_ms=4000,
                        ),
                    ),
                    media_type_filter="video",
                )
            )

            # 6. No-match OOD negative query
            queries.append(
                HybridEvalQuery(
                    query_id="ood_1",
                    query="underwater bioluminescent deep sea jellyfish colony",
                    category="no_match_ood",
                    data_origin="real_workspace_images",
                    relevant_media_ids=(),
                    is_no_match_query=True,
                )
            )

            hybrid_svc = HybridSearchService(
                session, settings, storage_paths, enc_reg, idx_reg, det_reg
            )
            report = evaluate_hybrid_strategies_and_ablation(hybrid_svc, queries, k=k)
            report["corpus_summary"] = {
                "real_images_count": len(by_stem),
                "skipped_invalid_extension_images": skipped_images,
                "real_videos_count": 1 if real_video_id else 0,
                "synthetic_videos_count": 1,
                "curated_multi_video_benchmark_status": (
                    "Only 1 real video found in workspace assets; synthetic_rgb_scenes.mp4 "
                    "generated via FFmpeg specifically for controlled temporal localization. "
                    "Curated multi-video real-world evaluation remains incomplete until additional "
                    "labeled local videos are provided."
                ),
            }

        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
