"""Phase 11 Backend Performance & Concurrency Benchmark (offline, isolated workspace)."""

from __future__ import annotations

import io
import json
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import get_project_root, initialize_storage
from backend.app.main import create_app
from backend.app.modules.search.search_service import SemanticSearchService
from ml.encoders.model_manager import inspect_local_artifacts


def _stats(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, round(0.95 * (n - 1))))
    return {
        "n": float(n),
        "mean_ms": round(statistics.mean(ordered), 3),
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[p95_idx], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _make_sample_png(seed: int) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    root = get_project_root()
    base = get_settings()
    clip_art = inspect_local_artifacts(
        base.models_dir,
        base.default_model_id,
        base.default_model_revision,
        storage_root=base.storage_dir,
    )
    if not clip_art.available:
        raise RuntimeError("Offline CLIP ViT-B/32 model artifacts unavailable for benchmark.")

    proc = psutil.Process()
    rss_before_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory(prefix="vsa_phase11_bench_") as tmp:
        tmp_dir = Path(tmp)
        settings = Settings(
            _env_file=None,
            environment="test",
            datasets_dir=tmp_dir / "datasets",
            storage_dir=tmp_dir / "storage",
            models_dir=base.models_dir.resolve(),
            log_level="WARNING",
            device_preference="cpu",
            offline_mode=True,
            default_vector_backend="numpy",
        )
        paths = initialize_storage(settings)
        cfg = Config(str(root / "alembic.ini"))
        cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
        cfg.set_main_option("sqlalchemy.url", f"sqlite:///{paths.database_file.as_posix()}")
        command.upgrade(cfg, "head")

        t0 = time.perf_counter()
        app = create_app(settings)
        with TestClient(app) as client:
            startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            idle_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

            # 1. Dashboard summary latency (verify zero neural loading)
            dash_samples: list[float] = []
            for _ in range(10):
                d0 = time.perf_counter()
                dr = client.get("/v1/dashboard/summary")
                assert dr.status_code == 200
                dash_samples.append((time.perf_counter() - d0) * 1000.0)
            assert dr.json()["data"]["models"]["clip_loaded_in_memory"] is False

            # 2. Upload 4 sample images (2 staged workspace WebP + 2 synthetic PNG)
            staged_dir = root / "datasets" / "processed" / "phase09_staging" / "images"
            sample_files: list[tuple[str, bytes, str]] = []
            for name in ("about-hero-team.webp", "hero-dashboard.webp"):
                fp = staged_dir / name
                if fp.is_file():
                    sample_files.append((name, fp.read_bytes(), "image/webp"))
            for idx in range(2):
                sample_files.append((f"synth_{idx}.png", _make_sample_png(100 + idx), "image/png"))

            upload_ms: list[float] = []
            media_ids: list[str] = []
            for fname, fbytes, mime in sample_files:
                u0 = time.perf_counter()
                ur = client.post("/v1/media/upload", files={"file": (fname, fbytes, mime)})
                assert ur.status_code == 201
                upload_ms.append((time.perf_counter() - u0) * 1000.0)
                media_ids.append(ur.json()["data"]["asset"]["id"])

            # Add distinct caption + build lexical FTS5 later
            assert (
                client.post(
                    f"/v1/media/{media_ids[0]}/captions",
                    json={"caption": "team engineers dashboard collaboration", "language": "en"},
                ).status_code
                == 201
            )

            # 3. First image processing triggers cold CLIP ViT-B/32 load + index build
            p0 = time.perf_counter()
            pr0 = client.post(
                f"/v1/media/{media_ids[0]}/process",
                json={
                    "run_in_background": False,
                    "generate_embedding": True,
                    "create_missing_indexes": True,
                },
            )
            assert pr0.status_code == 200
            cold_process_plus_clip_ms = round((time.perf_counter() - p0) * 1000.0, 2)
            post_clip_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

            warm_process_ms: list[float] = []
            for mid in media_ids[1:]:
                w0 = time.perf_counter()
                wr = client.post(
                    f"/v1/media/{mid}/process",
                    json={"run_in_background": False, "generate_embedding": True},
                )
                assert wr.status_code == 200
                warm_process_ms.append((time.perf_counter() - w0) * 1000.0)

            assert (
                client.post("/v1/search/lexical/rebuild", json={"force_rebuild": True}).status_code
                == 200
            )

            # 4. Warm unified search vs direct SemanticSearchService comparison
            queries = [
                "team collaboration dashboard",
                "software interface screen",
                "colorful texture swatch",
                "office meeting people",
                "abstract pattern graphic",
            ] * 2

            unified_sem_ms: list[float] = []
            unified_lex_ms: list[float] = []
            unified_hyb_ms: list[float] = []
            direct_sem_ms: list[float] = []

            # Warm up once
            assert (
                client.post(
                    "/v1/search",
                    json={"mode": "semantic", "target": "image", "query": "warmup"},
                ).status_code
                == 200
            )

            for q in queries:
                s0 = time.perf_counter()
                assert (
                    client.post(
                        "/v1/search",
                        json={"mode": "semantic", "target": "image", "query": q},
                    ).status_code
                    == 200
                )
                unified_sem_ms.append((time.perf_counter() - s0) * 1000.0)

                l0 = time.perf_counter()
                assert (
                    client.post(
                        "/v1/search",
                        json={"mode": "lexical", "target": "image", "query": q},
                    ).status_code
                    == 200
                )
                unified_lex_ms.append((time.perf_counter() - l0) * 1000.0)

                h0 = time.perf_counter()
                assert (
                    client.post(
                        "/v1/search",
                        json={"mode": "hybrid", "target": "all", "query": q},
                    ).status_code
                    == 200
                )
                unified_hyb_ms.append((time.perf_counter() - h0) * 1000.0)

                with app.state.db.session_scope() as session:
                    direct_svc = SemanticSearchService(
                        session,
                        app.state.settings,
                        app.state.storage_paths,
                        app.state.encoder_registry,
                        app.state.index_registry,
                    )
                    d_t0 = time.perf_counter()
                    direct_svc.search_by_text(query=q)
                    direct_sem_ms.append((time.perf_counter() - d_t0) * 1000.0)

            # 5. Sequential vs bounded 2-worker concurrent search requests
            seq0 = time.perf_counter()
            for q in queries[:6]:
                assert (
                    client.post(
                        "/v1/search",
                        json={"mode": "semantic", "target": "image", "query": q},
                    ).status_code
                    == 200
                )
            seq6_ms = round((time.perf_counter() - seq0) * 1000.0, 2)

            conc_errors: list[str] = []
            err_lock = threading.Lock()

            def _run_one(query_str: str) -> None:
                res = client.post(
                    "/v1/search",
                    json={"mode": "semantic", "target": "image", "query": query_str},
                )
                if res.status_code != 200:
                    with err_lock:
                        conc_errors.append(f"{res.status_code}: {res.text}")

            conc0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(_run_one, queries[:6]))
            conc6_ms = round((time.perf_counter() - conc0) * 1000.0, 2)

            # 6. Background job submission & status polling latency
            bg_res = client.post(
                f"/v1/media/{media_ids[0]}/process",
                json={"run_in_background": True, "force": True, "generate_embedding": True},
            )
            assert bg_res.status_code == 202
            job_id = bg_res.json()["data"]["job_id"]
            poll_ms: list[float] = []
            bg_done = False
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                pt0 = time.perf_counter()
                jr = client.get(f"/v1/jobs/{job_id}")
                poll_ms.append((time.perf_counter() - pt0) * 1000.0)
                assert jr.status_code == 200
                if jr.json()["data"]["status"] in {"completed", "completed_with_errors"}:
                    bg_done = True
                    break
                time.sleep(0.05)

            peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
            db_size_bytes = int(paths.database_file.stat().st_size)

        unified_stats = _stats(unified_sem_ms)
        direct_stats = _stats(direct_sem_ms)
        report: dict[str, Any] = {
            "benchmarked_at_utc": datetime.now(UTC).isoformat(),
            "provenance_classification": "local_benchmark",
            "environment": {
                "device_selected": app.state.hardware.selected_device,
                "vector_backend_active": "numpy",
                "faiss_available": False,
                "corpus_images_benchmarked": len(media_ids),
            },
            "memory_and_storage": {
                "rss_before_mb": rss_before_mb,
                "idle_after_app_boot_mb": idle_rss_mb,
                "rss_after_clip_load_mb": post_clip_rss_mb,
                "peak_rss_mb": peak_rss_mb,
                "sqlite_database_bytes": db_size_bytes,
            },
            "latency_ms": {
                "app_startup_ms": startup_ms,
                "dashboard_summary": _stats(dash_samples),
                "media_upload": _stats(upload_ms),
                "cold_process_with_clip_load_ms": cold_process_plus_clip_ms,
                "warm_image_process": _stats(warm_process_ms),
                "unified_semantic_search": unified_stats,
                "direct_semantic_service": direct_stats,
                "unified_orchestration_overhead_p50_ms": round(
                    unified_stats["p50_ms"] - direct_stats["p50_ms"], 3
                ),
                "unified_lexical_search": _stats(unified_lex_ms),
                "unified_hybrid_search": _stats(unified_hyb_ms),
                "job_status_poll": _stats(poll_ms),
            },
            "concurrency_check": {
                "sequential_6_queries_ms": seq6_ms,
                "concurrent_2workers_6_queries_ms": conc6_ms,
                "concurrent_errors": conc_errors,
                "background_job_completed": bg_done,
            },
        }

        out_path = root / "datasets" / "benchmarks" / "phase11_backend_benchmark.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
