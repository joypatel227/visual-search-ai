"""Performance benchmarking for object detection, region extraction, CLIP encoding, and search."""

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
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.search_service import SemanticSearchService
from ml.detection.boxes import BoundingBoxValidationError
from ml.detection.regions import extract_region_from_image
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import decode_and_verify_image
from ml.retrieval.factory import LoadedIndexRegistry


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


def run_object_pipeline_benchmark(
    *,
    settings: Settings,
    image_paths: Sequence[Path],
    text_queries: Sequence[str] = ("a person sitting near a laptop", "a wooden chair"),
    warmup_iterations: int = 1,
    timed_iterations: int = 3,
    top_k: int = 5,
) -> dict[str, Any]:
    """Measure end-to-end object detection, region crop/CLIP encoding, indexing, and search."""
    if not image_paths:
        raise ValueError("At least one sample image path is required for object benchmark.")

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
        idx_reg = LoadedIndexRegistry(max_loaded=2)

        try:
            detector = det_reg.get_detector(load_immediately=False)
            t_load_det = time.perf_counter()
            detector.load()
            detector_load_ms = (time.perf_counter() - t_load_det) * 1000.0
            det_info = detector.get_model_info()
            rss_after_detector = process.memory_info().rss

            # Cold first detection latency
            t_cold_det = time.perf_counter()
            cold_det = detector.detect_image(image_paths[0])
            cold_detect_ms = (time.perf_counter() - t_cold_det) * 1000.0

            # Warm detections across sample images (repeated up to timed_iterations passes)
            for _ in range(warmup_iterations):
                detector.detect_image(image_paths[0])

            warm_det_lats: list[float] = []
            region_counts: list[int] = []
            extract_lats: list[float] = []
            for idx_pass in range(timed_iterations):
                img_path = image_paths[idx_pass % len(image_paths)]
                t_d = time.perf_counter()
                det_res = detector.detect_image(img_path)
                warm_det_lats.append((time.perf_counter() - t_d) * 1000.0)
                region_counts.append(len(det_res.detections))

                if det_res.detections:
                    dec, _m = decode_and_verify_image(img_path, apply_exif_transpose=True)
                    try:
                        for box_det in det_res.detections:
                            t_ex = time.perf_counter()
                            try:
                                ext = extract_region_from_image(
                                    dec,
                                    box_det.bbox,
                                    padding_ratio=bench_settings.region_context_padding_ratio,
                                    min_width=bench_settings.min_region_width,
                                    min_height=bench_settings.min_region_height,
                                )
                                ext.image.close()
                                extract_lats.append((time.perf_counter() - t_ex) * 1000.0)
                            except BoundingBoxValidationError:
                                pass
                    finally:
                        dec.close()

            with db.session_scope() as session:
                media_svc = MediaService(session, bench_settings, paths)
                reg_svc = DetectionAndRegionService(
                    session, bench_settings, paths, det_reg, enc_reg
                )
                idx_svc = VectorIndexService(session, bench_settings, paths, idx_reg)
                search_svc = SemanticSearchService(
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

                det_batch = reg_svc.detect_dataset_or_media(media_ids=media_ids)

                t_enc_start = time.perf_counter()
                emb_summary = reg_svc.encode_regions_batch(media_ids=media_ids)
                batch_region_embed_ms = (time.perf_counter() - t_enc_start) * 1000.0
                rss_after_both_models = process.memory_info().rss

                region_emb_files = list((paths.embeddings_dir / "regions").rglob("*.npy"))
                region_emb_bytes = sum(f.stat().st_size for f in region_emb_files if f.is_file())

                t_build = time.perf_counter()
                reg_index = idx_svc.create_index(
                    index_name="bench_regions",
                    model_id=emb_summary.model.id,
                    index_domain="region",
                )
                built_op = idx_svc.build_or_rebuild_index(reg_index.id)
                index_build_ms = (time.perf_counter() - t_build) * 1000.0

                search_region_lats: list[float] = []
                search_grouped_lats: list[float] = []
                for i in range(max(3, timed_iterations)):
                    q = text_queries[i % len(text_queries)]
                    sr = search_svc.search_objects_by_text(
                        query=q,
                        index_id=reg_index.id,
                        top_k=top_k,
                        group_by_parent_image=False,
                    )
                    sg = search_svc.search_objects_by_text(
                        query=q,
                        index_id=reg_index.id,
                        top_k=top_k,
                        group_by_parent_image=True,
                    )
                    search_region_lats.append(sr.total_ms)
                    search_grouped_lats.append(sg.total_ms)

                rss_peak = process.memory_info().rss

            return {
                "benchmark_type": "real_object_pipeline_cpu",
                "environment": {
                    "cpu_model": hardware.cpu_model,
                    "logical_cores": hardware.cpu_logical_cores,
                    "device": det_info.device,
                    "precision": det_info.precision,
                },
                "detector": {
                    "model_identifier": det_info.model_identifier,
                    "model_revision": det_info.model_revision,
                    "artifact_bytes": det_info.artifact_bytes,
                    "weights_sha256": det_info.weights_sha256,
                    "load_ms": round(detector_load_ms, 2),
                    "cold_detect_ms": round(cold_detect_ms, 2),
                    "cold_detections": len(cold_det.detections),
                    "warm_detect_median_ms": round(_percentile(sorted(warm_det_lats), 50.0), 2),
                    "warm_detect_p95_ms": round(_percentile(sorted(warm_det_lats), 95.0), 2),
                    "mean_regions_per_image": round(sum(region_counts) / len(region_counts), 2)
                    if region_counts
                    else 0.0,
                    "batch_images": len(media_ids),
                    "batch_total_regions": det_batch.total_regions,
                },
                "regions_and_embeddings": {
                    "extract_per_region_median_ms": round(
                        _percentile(sorted(extract_lats), 50.0), 3
                    )
                    if extract_lats
                    else 0.0,
                    "embedded_regions": emb_summary.newly_generated,
                    "total_region_encode_ms": round(batch_region_embed_ms, 2),
                    "per_region_encode_ms": round(
                        batch_region_embed_ms / max(1, emb_summary.newly_generated), 2
                    ),
                    "region_embeddings_disk_bytes": region_emb_bytes,
                },
                "region_index_and_search": {
                    "backend_type": built_op.index.backend_type,
                    "indexed_regions": built_op.index.vector_count,
                    "index_build_ms": round(index_build_ms, 2),
                    "index_artifact_bytes": built_op.artifact_size_bytes,
                    "search_region_median_ms": round(float(np.median(search_region_lats)), 3),
                    "search_grouped_median_ms": round(float(np.median(search_grouped_lats)), 3),
                },
                "memory_mb": {
                    "rss_baseline_mb": round(rss_start / 1048576.0, 2),
                    "rss_after_detector_mb": round(rss_after_detector / 1048576.0, 2),
                    "rss_after_detector_and_clip_mb": round(rss_after_both_models / 1048576.0, 2),
                    "rss_peak_mb": round(rss_peak / 1048576.0, 2),
                },
            }
        finally:
            idx_reg.clear()
            det_reg.unload_all()
            enc_reg.unload_all()
            db.dispose()
