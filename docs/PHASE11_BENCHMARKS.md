# Phase 11 Backend Performance & Concurrency Benchmarks

All measurements were collected offline by [`scripts/benchmark_phase11_backend.py`](../scripts/benchmark_phase11_backend.py) (`provenance_classification = "local_benchmark"`) and persisted in [`datasets/benchmarks/phase11_backend_benchmark.json`](../datasets/benchmarks/phase11_backend_benchmark.json) over a 4-image isolated corpus (2 staged workspace WebPs + 2 synthetic PNGs) on CPU (`PyTorch 2.13.0+cpu`, `NumpyExactIndex`, `faiss_available = false`).

## 1. Latency Measurements (`ms`)

| Operation | Sample Size | Mean (ms) | P50 (ms) | P95 (ms) | Min–Max (ms) |
|---|---:|---:|---:|---:|---:|
| FastAPI App Startup (`create_app` + lifespan) | 1 | 1,674.92 | — | — | — |
| `GET /v1/dashboard/summary` (zero ML load) | 10 | 89.320 | 84.689 | 135.876 | 82.860–135.876 |
| `POST /v1/media/upload` | 4 | 63.367 | 42.182 | 146.778 | 22.325–146.778 |
| Cold Image Process + CLIP Load + Index Init | 1 | 5,078.08 | — | — | — |
| Warm Image Process (`POST /media/{id}/process`) | 3 | 99.591 | 97.093 | 119.770 | 81.909–119.770 |
| `POST /v1/search` (`semantic`, `image`, warm) | 10 | 17.006 | 17.217 | 18.692 | 12.497–18.692 |
| Direct `SemanticSearchService.search_by_text` | 10 | 18.507 | 18.353 | 20.086 | 16.535–20.086 |
| Unified Orchestration Overhead vs Direct | 10 | — | -1.136 | — | *(Within noise)* |
| `POST /v1/search` (`lexical`, `image`) | 10 | 3.418 | 3.137 | 4.686 | 2.970–4.686 |
| `POST /v1/search` (`hybrid`, `all`, warm) | 10 | 20.506 | 20.477 | 20.934 | 19.970–20.934 |
| `GET /v1/jobs/{job_id}` Status Polling | 4 | 3.789 | 3.812 | 4.518 | 3.013–4.518 |

## 2. Memory, Storage & Concurrency Measurements

| Metric | Measured Value | Notes |
|---|---|---|
| Process RSS Before App Boot | `269.66 MB` | Python baseline |
| Process RSS Idle After App Boot | `278.80 MB` | `+9.14 MB`; zero neural models loaded |
| Process RSS After Lazy CLIP Load | `842.21 MB` | Triggered only on first embedding/search call |
| Peak Process RSS Across Full Run | `1,012.41 MB` | Well within host headroom |
| SQLite Database File Size | `786,432` bytes (`768 KB`) | After Alembic `0008` + 4 assets + FTS5 + job run |
| Sequential 6 Semantic Queries | `98.58 ms` | Baseline single-thread HTTP throughput |
| Concurrent 2-Worker 6 Queries (`ml_inference_lock`) | `107.05 ms` | Zero SQLite lock or race errors (`concurrent_errors = []`) |
| Background Job Completion Verified | `true` | SQLite-backed worker completed cleanly |

## 3. Observations

- **Lazy Loading Verified**: `GET /v1/dashboard/summary` consistently ran in `~85 ms` P50 while `clip_loaded_in_memory == false`.
- **Unified Search Overhead**: Delegating through `UnifiedSearchService` introduces zero practical latency penalty (`17.217 ms` P50 unified vs `18.353 ms` P50 direct service).
- **Concurrency Safety**: Bound `ml_inference_lock` and isolated `db.session_scope()` cleanly serialized 2 concurrent search workers without SQLite lock errors or noticeable contention (`107.05 ms` vs `98.58 ms`).

