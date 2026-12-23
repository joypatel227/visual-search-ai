"""Phase 09 real-model hardware benchmarks and explicitly separated synthetic scaling suite."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import AppError
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.models import MLModel
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.hybrid_service import HybridCommonOptions, HybridSearchService
from backend.app.modules.search.lexical_service import LexicalIndexService
from backend.app.modules.video.service import VideoIntelligenceService
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.evaluation.experiments.model_comparison import build_model_inventory_matrix
from ml.evaluation.statistics import distribution_to_dict, summarize_distribution
from ml.retrieval.factory import LoadedIndexRegistry
from ml.retrieval.numpy_backend import NumpyExactIndex
from ml.video.ffmpeg import resolve_ffmpeg_toolchain
from pipelines.indexing.index_pipeline import VectorIndexPipeline


def _read_windows_commit_mib() -> tuple[float | None, float | None]:
    try:

        class _MEM(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEM()
        ms.dwLength = ctypes.sizeof(_MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return (
            round(ms.ullTotalPageFile / (1024 * 1024), 2),
            round(ms.ullAvailPageFile / (1024 * 1024), 2),
        )
    except Exception:
        return None, None


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def run_synthetic_scaling_benchmark(
    *,
    corpus_sizes: tuple[int, ...] = (100, 1000, 5000),
    pool_sizes: tuple[int, ...] = (20, 80, 200),
    dimension: int = 512,
    iterations: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark NumPy exact inner-product scaling cleanly using normalized synthetic vectors.

    Strictly measures algorithmic retrieval latency scaling only; never extrapolated into
    real CLIP model throughput.
    """
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {}

    for n_docs in corpus_sizes:
        raw = rng.standard_normal((n_docs, dimension), dtype=np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        mat = np.ascontiguousarray((raw / np.maximum(norms, 1e-8)).astype(np.float32))
        ids = np.arange(1, n_docs + 1, dtype=np.int64)

        idx = NumpyExactIndex()
        t_b0 = time.perf_counter()
        idx.create(dimension)
        idx.add(ids, mat)
        build_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)

        q_raw = rng.standard_normal((iterations, dimension), dtype=np.float32)
        q_norms = np.linalg.norm(q_raw, axis=1, keepdims=True)
        q_mat = (q_raw / np.maximum(q_norms, 1e-8)).astype(np.float32)

        per_pool: dict[str, Any] = {}
        for k in pool_sizes:
            k_eff = min(k, n_docs)
            lats: list[float] = []
            for it in range(iterations):
                t0 = time.perf_counter()
                idx.search(q_mat[it], top_k=k_eff)
                lats.append((time.perf_counter() - t0) * 1000.0)
            per_pool[str(k)] = distribution_to_dict(summarize_distribution(lats))

        results[str(n_docs)] = {
            "corpus_size": n_docs,
            "vector_memory_bytes": int(mat.nbytes),
            "index_add_ms": build_ms,
            "pool_search_ms": per_pool,
        }

    return {
        "origin": "synthetic_random_unit_vectors_only",
        "disclaimer": (
            "Synthetic random Float32 vector scaling benchmark for exact NumPy retrieval only; "
            "not representative of real CLIP image/text inference latency."
        ),
        "dimension": dimension,
        "iterations": iterations,
        "scaling_matrix": results,
    }


def _create_bench_clip(dest: Path) -> None:
    tc = resolve_ffmpeg_toolchain()
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(tc.ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=224x224:d=2.0:r=4",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=224x224:d=2.0:r=4",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    subprocess.run(cmd, check=True, timeout=60)


def run_phase09_comprehensive_benchmarks(
    *,
    work_dir: Path,
    source_assets_dir: Path = Path(r"D:\Shriyu\website\dist\assets"),
    output_json: Path | None = None,
    warm_text_iterations: int = 12,
    synthetic_scaling: bool = True,
) -> dict[str, Any]:
    """Run full local offline CPU benchmark suite sequentially to respect 0.56 GiB free RAM."""
    import shutil

    shutil.rmtree(work_dir, ignore_errors=True)
    proc = psutil.Process(os.getpid())
    rss_start = round(proc.memory_info().rss / (1024 * 1024), 2)
    commit_tot_start, commit_avail_start = _read_windows_commit_mib()

    default_cfg = get_settings()
    models_dir = default_cfg.models_dir.resolve()
    settings = Settings(
        _env_file=None,
        storage_dir=work_dir / "storage",
        datasets_dir=work_dir / "datasets",
        models_dir=models_dir,
        offline_mode=True,
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)

    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    det_reg = DetectorRegistry(settings, paths.models_dir, paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=8)

    try:
        with db.session_factory() as session:
            media_svc = MediaService(session, settings, paths)
            imgs: list[Path] = []
            if source_assets_dir.is_dir():
                for ext in ("*.webp", "*.jpg", "*.png"):
                    imgs.extend(sorted(source_assets_dir.rglob(ext)))
            imgs = imgs[:12]

            img_paths_on_disk: list[Path] = []
            mids: list[str] = []
            for img in imgs:
                try:
                    res = media_svc.ingest_local_file(
                        img,
                        source_type="local_folder",
                        source_reference="phase09_bench",
                        captions=[(f"bench {img.stem}", "en", "filename")],
                    )
                    mids.append(res.asset.id)
                    img_paths_on_disk.append(paths.storage_dir / res.asset.relative_storage_path)
                except AppError:
                    session.rollback()

            # Add synthetic video for local FFmpeg + video embedding timing
            vid_path = work_dir / "bench_video.mp4"
            _create_bench_clip(vid_path)
            vres = media_svc.ingest_local_video(
                vid_path,
                source_type="local_folder",
                source_reference="synthetic_ffmpeg_fixture",
                captions=[("synthetic red blue benchmark video", "en", "synthetic")],
            )
            vid_id = vres.asset.id

            # 1. Cold CLIP model load + warm text & warm image encoding
            encoder = enc_reg.get_encoder()
            t_cold0 = time.perf_counter()
            encoder.load()
            cold_clip_load_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
            rss_after_clip = round(proc.memory_info().rss / (1024 * 1024), 2)

            _ = encoder.encode_text("warmup text query")
            warm_text_lats: list[float] = []
            for i in range(warm_text_iterations):
                tr = encoder.encode_text(f"laptop screen dashboard architecture sample {i}")
                warm_text_lats.append(tr.inference_ms)

            emb_svc = EmbeddingService(session, settings, paths, enc_reg)
            img_enc_lats: list[float] = []
            for mid in mids:
                er = emb_svc.encode_media_asset(mid)
                img_enc_lats.append(er.inference_ms)

            # 2. FFmpeg frame extraction + video CLIP processing
            t_vid0 = time.perf_counter()
            vp_res = VideoIntelligenceService(session, settings, paths, enc_reg).process_video(
                vid_id,
                interval_ms=1000,
                max_frames=8,
                segment_window_ms=2000,
                segment_stride_ms=1000,
                generate_embeddings=True,
                generate_segment_embeddings=True,
            )
            video_total_ms = round((time.perf_counter() - t_vid0) * 1000.0, 2)

            # Unload CLIP briefly? No, check peak RSS when RT-DETR also loads for detection timing
            det_svc = DetectionAndRegionService(session, settings, paths, det_reg, enc_reg)
            detector = det_reg.get_detector()
            t_dcold0 = time.perf_counter()
            detector.load()
            cold_rtdetr_load_ms = round((time.perf_counter() - t_dcold0) * 1000.0, 2)
            rss_after_both = round(proc.memory_info().rss / (1024 * 1024), 2)

            det_lats: list[float] = []
            for mid in mids[:6]:
                dr = det_svc.detect_media_asset(mid)
                if dr.duration_ms is not None:
                    det_lats.append(dr.duration_ms)
                for reg in dr.regions:
                    det_svc.encode_region(reg.id)
            # Release RT-DETR before retrieval benchmarks to mirror interactive search RSS cleanly
            det_reg.unload_all()

            # 3. Vector Index & FTS5 Index Build Timings
            from sqlalchemy import select as sa_select

            model_row = session.execute(sa_select(MLModel)).scalars().first()
            assert model_row is not None
            idx_pipe = VectorIndexPipeline(session, settings, paths, idx_reg)
            index_build_ms: dict[str, float] = {}
            for dom, nm in (
                ("image", "b9_img"),
                ("region", "b9_reg"),
                ("video_frame", "b9_vf"),
                ("video_segment", "b9_vs"),
            ):
                t_ib0 = time.perf_counter()
                try:
                    idx_pipe.create_and_build(
                        index_name=nm,
                        model_id=model_row.id,
                        index_domain=dom,
                        backend_preference="numpy",
                    )
                    index_build_ms[dom] = round((time.perf_counter() - t_ib0) * 1000.0, 3)
                except Exception:
                    index_build_ms[dom] = 0.0

            lex_svc = LexicalIndexService(session, settings)
            t_lb0 = time.perf_counter()
            lex_res = lex_svc.rebuild_or_sync(force_rebuild=True)
            fts_build_ms = round((time.perf_counter() - t_lb0) * 1000.0, 3)

            # 4. Warm End-to-End Hybrid Stage Breakdown (n = warm_text_iterations)
            hybrid_svc = HybridSearchService(session, settings, paths, enc_reg, idx_reg, det_reg)
            stage_samples: dict[str, list[float]] = {}
            for i in range(warm_text_iterations):
                hb = hybrid_svc.search_text(
                    f"fintech dashboard laptop workspace {i % 3}",
                    options=HybridCommonOptions(top_k=5),
                )
                for sk, sv in hb.stage_latencies_ms.items():
                    stage_samples.setdefault(sk, []).append(sv)

            stage_summaries = {
                sk: distribution_to_dict(summarize_distribution(vals))
                for sk, vals in sorted(stage_samples.items())
            }

            commit_tot_end, commit_avail_end = _read_windows_commit_mib()
            rss_end = round(proc.memory_info().rss / (1024 * 1024), 2)

            inv = build_model_inventory_matrix(
                models_dir=paths.models_dir, storage_root=paths.storage_dir
            )
            artifact_sizes = {
                m["model_identifier"]: m["measured_artifact_bytes"]
                for m in inv["available_offline_models"]
            }

            mean_e2e_ms = stage_summaries.get("total_ms", {}).get("mean") or 1.0
            report: dict[str, Any] = {
                "benchmarked_at_utc": datetime.now(UTC).isoformat(),
                "corpus_stats": {
                    "real_images_count": len(mids),
                    "video_count": 1,
                    "video_frames_extracted": vp_res.frames_extracted,
                    "lexical_documents": lex_res.total_documents,
                    "lexical_backend": lex_res.backend_type,
                },
                "model_loading_and_inference_ms": {
                    "cold_clip_load_ms": cold_clip_load_ms,
                    "cold_rtdetr_load_ms": cold_rtdetr_load_ms,
                    "warm_clip_text_ms": distribution_to_dict(
                        summarize_distribution(warm_text_lats)
                    ),
                    "clip_image_encode_ms": distribution_to_dict(
                        summarize_distribution(img_enc_lats)
                    ),
                    "image_throughput_ips": round(
                        len(img_enc_lats) / max(1e-6, sum(img_enc_lats) / 1000.0), 2
                    ),
                    "rtdetr_detect_ms": distribution_to_dict(summarize_distribution(det_lats)),
                    "video_ffmpeg_and_clip_ms": video_total_ms,
                },
                "indexing_build_ms": {
                    **index_build_ms,
                    "sqlite_fts5_ms": fts_build_ms,
                },
                "hybrid_search_stage_ms": stage_summaries,
                "estimated_warm_qps": round(1000.0 / max(1.0, float(mean_e2e_ms)), 2),
                "memory_and_storage": {
                    "rss_start_mb": rss_start,
                    "rss_after_clip_mb": rss_after_clip,
                    "rss_peak_with_clip_and_rtdetr_mb": rss_after_both,
                    "rss_after_detector_unload_mb": rss_end,
                    "windows_commit_total_mib": commit_tot_end or commit_tot_start,
                    "windows_commit_avail_start_mib": commit_avail_start,
                    "windows_commit_avail_end_mib": commit_avail_end,
                    "model_artifact_bytes": artifact_sizes,
                    "sqlite_db_bytes": paths.database_file.stat().st_size,
                    "embeddings_dir_bytes": _dir_bytes(paths.embeddings_dir),
                    "indexes_dir_bytes": _dir_bytes(paths.indexes_dir),
                },
            }

        if synthetic_scaling:
            report["synthetic_vector_scaling"] = run_synthetic_scaling_benchmark()

        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
        shutil.rmtree(work_dir, ignore_errors=True)
