"""Phase 08 offline stage-latency, candidate-pool scaling, FTS5 vs fallback, and RAM benchmark."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from backend.app.core.config import Settings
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
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.index_pipeline import VectorIndexPipeline


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def run_hybrid_benchmark(
    *,
    work_dir: Path,
    source_assets_dir: Path = Path(r"D:\Shriyu\website\dist\assets"),
    output_json: Path | None = None,
    warm_iterations: int = 5,
) -> dict[str, Any]:
    """Benchmark stage latencies, FTS5 vs Python BM25 fallback, pool scaling, & RSS."""
    shutil.rmtree(work_dir, ignore_errors=True)
    process = psutil.Process(os.getpid())
    rss_start_mb = round(process.memory_info().rss / (1024 * 1024), 2)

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
    Base.metadata.create_all(db.engine)

    enc_reg = EncoderRegistry(settings, storage_paths.models_dir, storage_paths.storage_dir)
    det_reg = DetectorRegistry(settings, storage_paths.models_dir, storage_paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=8)

    try:
        with db.session_factory() as session:
            media_svc = MediaService(session, settings, storage_paths)
            imgs: list[Path] = []
            if source_assets_dir.is_dir():
                for ext in ("*.webp", "*.jpg", "*.png"):
                    imgs.extend(sorted(source_assets_dir.rglob(ext)))
            imgs = imgs[:12]

            mids: list[str] = []
            for img in imgs:
                try:
                    res = media_svc.ingest_local_file(
                        img,
                        source_type="local_folder",
                        source_reference="bench",
                        captions=[(f"benchmark image {img.stem}", "en", "filename")],
                    )
                    mids.append(res.asset.id)
                except AppError:
                    session.rollback()
                    continue

            emb_svc = EmbeddingService(session, settings, storage_paths, enc_reg)
            det_svc = DetectionAndRegionService(session, settings, storage_paths, det_reg, enc_reg)
            for mid in mids:
                emb_svc.encode_media_asset(mid)
                dr = det_svc.detect_media_asset(mid)
                for reg in dr.regions:
                    det_svc.encode_region(reg.id)

            from sqlalchemy import select as sa_select

            idx_pipe = VectorIndexPipeline(session, settings, storage_paths, idx_reg)
            model_row = session.execute(sa_select(MLModel)).scalars().first()
            assert model_row is not None
            for dom, nm in (("image", "b_img"), ("region", "b_reg")):
                idx_pipe.create_and_build(
                    index_name=nm,
                    model_id=model_row.id,
                    index_domain=dom,
                    backend_preference="numpy",
                )

            db_before_fts_bytes = storage_paths.database_file.stat().st_size
            t_lex0 = time.perf_counter()
            lex_svc = LexicalIndexService(session, settings)
            lex_res = lex_svc.rebuild_or_sync(force_rebuild=True)
            lex_build_ms = round((time.perf_counter() - t_lex0) * 1000.0, 3)
            db_after_fts_bytes = storage_paths.database_file.stat().st_size

            hybrid_svc = HybridSearchService(
                session, settings, storage_paths, enc_reg, idx_reg, det_reg
            )

            # Cold hybrid query (triggers CLIP + indexes load into RAM)
            cold_bundle = hybrid_svc.search_text(
                "laptop dashboard interface", options=HybridCommonOptions(top_k=5)
            )
            rss_after_models_mb = round(process.memory_info().rss / (1024 * 1024), 2)

            # Warm stage timings across pool sizes
            pool_scaling: dict[str, Any] = {}
            for pool_budget in (20, 80, 200):
                totals: list[float] = []
                stages_acc: dict[str, list[float]] = {}
                for _ in range(warm_iterations):
                    b = hybrid_svc.search_text(
                        "modern office laptop workspace",
                        options=HybridCommonOptions(
                            dense_candidate_limit=pool_budget,
                            sparse_candidate_limit=pool_budget,
                            fused_pool_limit=pool_budget,
                            rerank_candidate_limit=min(pool_budget, 100),
                            top_k=5,
                        ),
                    )
                    totals.append(b.stage_latencies_ms["total_ms"])
                    for sk, sv in b.stage_latencies_ms.items():
                        stages_acc.setdefault(sk, []).append(sv)
                pool_scaling[str(pool_budget)] = {
                    "p50_total_ms": _percentile(totals, 50),
                    "p95_total_ms": _percentile(totals, 95),
                    "mean_stage_ms": {
                        sk: round(statistics.mean(vals), 3) for sk, vals in stages_acc.items()
                    },
                }

            # FTS5 vs pure-Python BM25 fallback latency comparison
            fts_lat: list[float] = []
            for _ in range(warm_iterations):
                res_fts = lex_svc.search_lexical("laptop dashboard office", limit=50)
                fts_lat.append(res_fts.search_ms)

            py_settings = Settings(
                _env_file=None,
                storage_dir=work_dir / "storage",
                datasets_dir=work_dir / "datasets",
                models_dir=default_models_dir,
                lexical_force_python_fallback=True,
            )
            py_lex = LexicalIndexService(session, py_settings)
            py_lat: list[float] = []
            for _ in range(warm_iterations):
                res_py = py_lex.search_lexical("laptop dashboard office", limit=50)
                py_lat.append(res_py.search_ms)

            report = {
                "benchmarked_at_utc": datetime.now(UTC).isoformat(),
                "corpus_stats": {
                    "image_count": len(mids),
                    "lexical_documents": lex_res.total_documents,
                    "lexical_backend": lex_res.backend_type,
                    "lexical_build_ms": lex_build_ms,
                    "sqlite_db_before_fts_bytes": db_before_fts_bytes,
                    "sqlite_db_after_fts_bytes": db_after_fts_bytes,
                    "sqlite_fts_storage_delta_bytes": db_after_fts_bytes - db_before_fts_bytes,
                },
                "memory_mb": {
                    "rss_start_mb": rss_start_mb,
                    "rss_after_clip_rtdetr_and_indexes_mb": rss_after_models_mb,
                    "delta_mb": round(rss_after_models_mb - rss_start_mb, 2),
                },
                "cold_query": {
                    "stage_latencies_ms": cold_bundle.stage_latencies_ms,
                    "model_identifier": cold_bundle.model_identifier,
                },
                "warm_pool_scaling": pool_scaling,
                "lexical_backend_comparison_ms": {
                    "sqlite_fts5_p50_ms": _percentile(fts_lat, 50),
                    "sqlite_fts5_p95_ms": _percentile(fts_lat, 95),
                    "python_bm25_fallback_p50_ms": _percentile(py_lat, 50),
                    "python_bm25_fallback_p95_ms": _percentile(py_lat, 95),
                },
                "notes": (
                    "Timings reflect single-user local CPU PyTorch inference plus SQLite FTS5 / "
                    "NumPy exact retrieval over local workspace assets on D:."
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
