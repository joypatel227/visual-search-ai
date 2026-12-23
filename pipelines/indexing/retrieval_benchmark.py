"""Local vector indexing and semantic search performance benchmarking utilities."""

from __future__ import annotations

import os
import platform
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from backend.app.core.hardware import detect_hardware
from backend.app.modules.search.search_service import SemanticSearchService
from ml.retrieval.factory import create_vector_backend
from ml.retrieval.faiss_backend import is_faiss_available


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def _generate_normalized_vectors(
    count: int,
    dimension: int,
    rng: np.random.Generator,
) -> np.ndarray:
    raw = rng.standard_normal((count, dimension), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    normalized = raw / norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


def run_synthetic_vector_benchmark(
    *,
    sizes: Sequence[int] = (100, 1000, 10000),
    dimension: int = 512,
    top_k: int = 10,
    warmup_iterations: int = 10,
    timed_iterations: int = 50,
    backends: Sequence[str] = ("numpy", "faiss"),
    seed: int = 42,
    temp_dir: Path | None = None,
) -> dict[str, Any]:
    """Measure construct, serialize, load, footprint, and search latency across vector counts."""
    hardware = detect_hardware("auto")
    process = psutil.Process(os.getpid())
    rng = np.random.default_rng(seed)

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        for vector_count in sizes:
            if vector_count < 1:
                continue
            est_matrix_bytes = vector_count * dimension * 4 * 3
            avail_bytes = psutil.virtual_memory().available
            if est_matrix_bytes > int(avail_bytes * 0.6):
                results.append(
                    {
                        "vector_count": vector_count,
                        "skipped_reason": (
                            f"Insufficient free RAM for size {vector_count} "
                            f"(estimated {est_matrix_bytes} bytes needed, {avail_bytes} available)."
                        ),
                    }
                )
                continue

            corpus = _generate_normalized_vectors(vector_count, dimension, rng)
            vector_ids = np.arange(1, vector_count + 1, dtype=np.int64)
            query_pool = _generate_normalized_vectors(
                max(timed_iterations + warmup_iterations + 1, 16),
                dimension,
                rng,
            )
            effective_k = min(top_k, vector_count)

            for backend_name in backends:
                backend_key = backend_name.strip().lower()
                if backend_key == "faiss" and not is_faiss_available():
                    results.append(
                        {
                            "vector_count": vector_count,
                            "backend": "faiss",
                            "available": False,
                            "skipped_reason": "faiss-cpu is not installed in this environment.",
                        }
                    )
                    continue

                backend = create_vector_backend(backend_key, dimension=dimension)
                rss_before = process.memory_info().rss

                t0 = time.perf_counter()
                backend.create(dimension)
                backend.add(vector_ids, corpus)
                build_ms = (time.perf_counter() - t0) * 1000.0

                ext = "faiss" if backend_key == "faiss" else "npz"
                artifact_path = tmp_root / f"bench_{backend_key}_{vector_count}.{ext}"

                t_save = time.perf_counter()
                checksum = backend.save(artifact_path)
                serialize_ms = (time.perf_counter() - t_save) * 1000.0
                disk_bytes = artifact_path.stat().st_size

                reloaded = create_vector_backend(backend_key)
                t_load = time.perf_counter()
                reloaded.load(
                    artifact_path,
                    expected_checksum=checksum,
                    expected_dimension=dimension,
                    expected_count=vector_count,
                )
                load_ms = (time.perf_counter() - t_load) * 1000.0
                rss_after = process.memory_info().rss

                # Cold search latency on newly loaded backend
                t_cold = time.perf_counter()
                reloaded.search(query_pool[0], effective_k)
                cold_search_ms = (time.perf_counter() - t_cold) * 1000.0

                # Warmup iterations
                for w in range(warmup_iterations):
                    reloaded.search(query_pool[(w + 1) % len(query_pool)], effective_k)

                # Timed iterations
                latencies_ms: list[float] = []
                t_batch_start = time.perf_counter()
                for it in range(timed_iterations):
                    q = query_pool[(it + warmup_iterations + 1) % len(query_pool)]
                    ts = time.perf_counter()
                    reloaded.search(q, effective_k)
                    latencies_ms.append((time.perf_counter() - ts) * 1000.0)
                total_timed_sec = time.perf_counter() - t_batch_start

                sorted_lats = sorted(latencies_ms)
                mean_ms = sum(sorted_lats) / len(sorted_lats)
                median_ms = _percentile(sorted_lats, 50.0)
                p95_ms = _percentile(sorted_lats, 95.0)
                qps = timed_iterations / total_timed_sec if total_timed_sec > 0 else 0.0

                info = reloaded.get_index_info()
                reloaded.reset()
                backend.reset()

                results.append(
                    {
                        "vector_count": vector_count,
                        "dimension": dimension,
                        "top_k": effective_k,
                        "backend": backend_key,
                        "backend_version": info.backend_version,
                        "available": True,
                        "synthetic": True,
                        "build_ms": round(build_ms, 3),
                        "serialize_ms": round(serialize_ms, 3),
                        "load_ms": round(load_ms, 3),
                        "disk_bytes": disk_bytes,
                        "estimated_index_ram_bytes": vector_count * (dimension * 4 + 16),
                        "process_rss_delta_bytes": max(0, rss_after - rss_before),
                        "cold_search_ms": round(cold_search_ms, 3),
                        "median_search_ms": round(median_ms, 3),
                        "p95_search_ms": round(p95_ms, 3),
                        "mean_search_ms": round(mean_ms, 3),
                        "queries_per_sec": round(qps, 2),
                    }
                )

    return {
        "benchmark_type": "synthetic_vector_retrieval",
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cpu_model": hardware.cpu_model,
            "logical_cores": hardware.cpu_logical_cores,
            "physical_cores": hardware.cpu_physical_cores,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "faiss_available": is_faiss_available(),
        },
        "config": {
            "sizes": list(sizes),
            "dimension": dimension,
            "top_k": top_k,
            "warmup_iterations": warmup_iterations,
            "timed_iterations": timed_iterations,
            "seed": seed,
            "note": (
                "Synthetic normalized Float32 unit vectors measure retrieval throughput and "
                "memory scaling independently of CLIP encoding or image semantics."
            ),
        },
        "results": results,
    }


def run_live_search_benchmark(
    search_service: SemanticSearchService,
    *,
    queries: Sequence[str],
    index_id: str | None = None,
    top_k: int = 10,
    iterations: int = 5,
    allow_stale: bool = False,
) -> dict[str, Any]:
    """Measure cold and warm end-to-end CLIP + vector retrieval + SQLite resolution latency."""
    if not queries:
        raise ValueError("At least one text query is required for live search benchmark.")

    process = psutil.Process(os.getpid())
    rss_start = process.memory_info().rss

    cold = search_service.search_by_text(
        query=queries[0],
        index_id=index_id,
        top_k=top_k,
        allow_stale=allow_stale,
    )

    encode_lats: list[float] = []
    vector_lats: list[float] = []
    meta_lats: list[float] = []
    total_lats: list[float] = []

    for i in range(iterations):
        q = queries[i % len(queries)]
        res = search_service.search_by_text(
            query=q,
            index_id=index_id,
            top_k=top_k,
            allow_stale=allow_stale,
        )
        encode_lats.append(res.query_encode_ms)
        vector_lats.append(res.vector_search_ms)
        meta_lats.append(res.metadata_resolve_ms)
        total_lats.append(res.total_ms)

    rss_end = process.memory_info().rss
    idx = cold.index
    return {
        "benchmark_type": "live_end_to_end_semantic_search",
        "index": {
            "index_id": idx.id,
            "index_name": idx.index_name,
            "backend_type": idx.backend_type,
            "vector_count": idx.vector_count,
            "model_identifier": idx.model.model_identifier if idx.model else None,
            "model_revision": idx.model.model_revision if idx.model else None,
        },
        "top_k": top_k,
        "warm_iterations": iterations,
        "cold_first_query": {
            "query": queries[0],
            "query_encode_ms": cold.query_encode_ms,
            "vector_search_ms": cold.vector_search_ms,
            "metadata_resolve_ms": cold.metadata_resolve_ms,
            "total_ms": cold.total_ms,
            "returned_count": len(cold.hits),
        },
        "warm_summary": {
            "median_query_encode_ms": round(_percentile(sorted(encode_lats), 50.0), 3),
            "median_vector_search_ms": round(_percentile(sorted(vector_lats), 50.0), 3),
            "median_metadata_resolve_ms": round(_percentile(sorted(meta_lats), 50.0), 3),
            "median_total_ms": round(_percentile(sorted(total_lats), 50.0), 3),
            "p95_total_ms": round(_percentile(sorted(total_lats), 95.0), 3),
        },
        "process_rss_mb": round(rss_end / (1024 * 1024), 2),
        "process_rss_delta_mb": round((rss_end - rss_start) / (1024 * 1024), 2),
    }
