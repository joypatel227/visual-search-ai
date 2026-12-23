"""CPU performance benchmarking for Phase 06 compositional, concept, and spatial search."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from backend.app.core.config import Settings
from backend.app.core.hardware import detect_hardware
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.compositional_service import (
    CompositionalSearchService,
    SpatialConstraintSpec,
)
from backend.app.modules.search.index_service import VectorIndexService
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_stage_timings(bundles: list[Any]) -> dict[str, Any]:
    def _stats(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        return {
            "median_ms": round(_percentile(s, 50.0), 3),
            "p95_ms": round(_percentile(s, 95.0), 3),
            "mean_ms": round(float(np.mean(s)) if s else 0.0, 3),
        }

    return {
        "iterations": len(bundles),
        "reference_lookup_ms": _stats([b.reference_lookup_ms for b in bundles]),
        "text_encode_ms": _stats([b.text_encode_ms for b in bundles]),
        "image_encode_ms": _stats([b.image_encode_ms for b in bundles]),
        "composition_ms": _stats([b.composition_ms for b in bundles]),
        "global_search_ms": _stats([b.global_search_ms for b in bundles]),
        "region_search_ms": _stats([b.region_search_ms for b in bundles]),
        "spatial_eval_ms": _stats([b.spatial_eval_ms for b in bundles]),
        "metadata_resolve_ms": _stats([b.metadata_resolve_ms for b in bundles]),
        "total_ms": _stats([b.total_ms for b in bundles]),
    }


def run_compositional_benchmark(
    *,
    settings: Settings,
    image_paths: Sequence[Path],
    text_query: str = "an open silver laptop displaying analytics code",
    positive_concepts: Sequence[str] = ("a silver laptop", "a wooden desk"),
    negative_concepts: Sequence[str] = ("outdoor bicycle",),
    warmup_iterations: int = 1,
    timed_iterations: int = 5,
    top_k: int = 5,
) -> dict[str, Any]:
    """Measure cold vs warm compositional, uploaded-image, concept, and spatial latencies."""
    if not image_paths:
        raise ValueError("At least one image path is required for compositional benchmarking.")

    process = psutil.Process(os.getpid())
    hardware = detect_hardware(settings.device_preference)
    rss_start = process.memory_info().rss

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        bench_settings = Settings(
            _env_file=None,
            storage_dir=tmp_dir / "storage",
            datasets_dir=tmp_dir / "datasets",
            models_dir=settings.models_dir.resolve(),
            device_preference=settings.device_preference,
            inference_precision=settings.inference_precision,
            default_detector_id=settings.default_detector_id,
            default_detector_revision=settings.default_detector_revision,
            default_model_id=settings.default_model_id,
            default_model_revision=settings.default_model_revision,
            default_vector_backend=settings.default_vector_backend,
            offline_mode=True,
            log_level="WARNING",
        )
        paths = initialize_storage(bench_settings)
        db = DatabaseManager(paths.database_file)
        Base.metadata.create_all(db.engine)
        det_reg = DetectorRegistry(bench_settings, paths.models_dir, paths.storage_dir)
        enc_reg = EncoderRegistry(bench_settings, paths.models_dir, paths.storage_dir)
        idx_reg = LoadedIndexRegistry(max_loaded=4)

        try:
            with db.session_scope() as session:
                media_svc = MediaService(session, bench_settings, paths)
                emb_pipe = BatchEmbeddingPipeline(session, bench_settings, paths, enc_reg)
                det_svc = DetectionAndRegionService(
                    session, bench_settings, paths, det_reg, enc_reg
                )
                idx_svc = VectorIndexService(session, bench_settings, paths, idx_reg)
                comp_svc = CompositionalSearchService(
                    session,
                    bench_settings,
                    paths,
                    enc_reg,
                    idx_reg,
                    detector_registry=det_reg,
                )

                media_ids: list[str] = []
                for p in image_paths:
                    media_ids.append(
                        media_svc.ingest_local_file(p, source_type="local_folder").asset.id
                    )

                emb_batch = emb_pipe.run(media_ids=media_ids)
                det_svc.detect_dataset_or_media(media_ids=media_ids)
                det_svc.encode_regions_batch(media_ids=media_ids)

                img_idx = idx_svc.create_index(
                    index_name="bench_comp_img",
                    model_id=emb_batch.model.id,
                    index_domain="image",
                )
                idx_svc.build_or_rebuild_index(img_idx.id)
                reg_idx = idx_svc.create_index(
                    index_name="bench_comp_reg",
                    model_id=emb_batch.model.id,
                    index_domain="region",
                )
                idx_svc.build_or_rebuild_index(reg_idx.id)

                # Unload detector so measurement captures pure compositional search memory footprint
                det_reg.unload_all()
                rss_after_index = process.memory_info().rss

                ref_id = media_ids[0]
                upload_img = image_paths[0]
                sp_constraints = [
                    SpatialConstraintSpec(
                        subject="a computer mouse",
                        relationship="near",
                        object="a computer keyboard",
                    )
                ]

                # Cold run (first warm-model query + index load)
                t_cold = time.perf_counter()
                cold_res = comp_svc.search_image_plus_text(
                    media_id=ref_id,
                    target_text=text_query,
                    strategy="weighted_embedding",
                    retrieval_domain="context",
                    top_k=top_k,
                    exact_candidate_scan=True,
                )
                cold_wall_ms = (time.perf_counter() - t_cold) * 1000.0

                for _ in range(warmup_iterations):
                    comp_svc.search_image_plus_text(
                        media_id=ref_id,
                        target_text=text_query,
                        strategy="weighted_embedding",
                        retrieval_domain="context",
                        top_k=top_k,
                    )

                wf_bundles: list[Any] = []
                sf_bundles: list[Any] = []
                up_bundles: list[Any] = []
                cc_bundles: list[Any] = []
                sp_bundles: list[Any] = []

                for _ in range(timed_iterations):
                    wf_bundles.append(
                        comp_svc.search_image_plus_text(
                            media_id=ref_id,
                            target_text=text_query,
                            strategy="weighted_embedding",
                            retrieval_domain="context",
                            top_k=top_k,
                            exact_candidate_scan=True,
                        )
                    )
                    sf_bundles.append(
                        comp_svc.search_image_plus_text(
                            media_id=ref_id,
                            target_text=text_query,
                            strategy="score_fusion",
                            retrieval_domain="image",
                            top_k=top_k,
                            exact_candidate_scan=True,
                        )
                    )
                    up_bundles.append(
                        comp_svc.search_uploaded_image_plus_text(
                            image_path=upload_img,
                            original_filename=upload_img.name,
                            target_text=text_query,
                            strategy="weighted_embedding",
                            retrieval_domain="image",
                            top_k=top_k,
                            exact_candidate_scan=True,
                        )
                    )
                    cc_bundles.append(
                        comp_svc.search_concepts(
                            query=text_query,
                            positive_concepts=positive_concepts,
                            negative_concepts=negative_concepts,
                            retrieval_domain="context",
                            top_k=top_k,
                            exact_candidate_scan=True,
                        )
                    )
                    sp_bundles.append(
                        comp_svc.search_spatial(
                            query="a computer mouse next to a keyboard",
                            constraints=sp_constraints,
                            retrieval_domain="context",
                            top_k=top_k,
                            exact_candidate_scan=True,
                        )
                    )

                rss_peak = process.memory_info().rss

            return {
                "benchmark_type": "compositional_search_cpu",
                "environment": {
                    "cpu_model": hardware.cpu_model,
                    "logical_cores": hardware.cpu_logical_cores,
                    "device": hardware.selected_device,
                    "precision": "fp32",
                },
                "collection": {
                    "images": img_idx.vector_count,
                    "regions": reg_idx.vector_count,
                    "exact_candidate_scan": True,
                },
                "cold_start": {
                    "first_context_query_wall_ms": round(cold_wall_ms, 2),
                    "reported_total_ms": cold_res.total_ms,
                },
                "warm_latencies_ms": {
                    "weighted_fusion_context": _summarize_stage_timings(wf_bundles),
                    "score_fusion_image": _summarize_stage_timings(sf_bundles),
                    "uploaded_image_plus_text": _summarize_stage_timings(up_bundles),
                    "concepts_context": _summarize_stage_timings(cc_bundles),
                    "spatial_constraints": _summarize_stage_timings(sp_bundles),
                },
                "memory_mb": {
                    "rss_baseline_mb": round(rss_start / 1048576.0, 2),
                    "rss_after_indexing_mb": round(rss_after_index / 1048576.0, 2),
                    "rss_peak_mb": round(rss_peak / 1048576.0, 2),
                },
            }
        finally:
            idx_reg.clear()
            det_reg.unload_all()
            enc_reg.unload_all()
            db.dispose()
