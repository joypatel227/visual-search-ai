# Final Verified Performance & Evaluation Benchmarks

All measurements below reflect **actual executed commands** recorded on the project workstation (`Intel Core i5-13420H`, `15.701 GiB` RAM, CPU-only `PyTorch 2.13.0+cpu`, exact `NumpyExactIndex`, SQLite WAL + FTS5) — never fabricated projections or production-scale claims.

## 1. End-to-End Inference, Indexing & Backend Latencies

| Operation | Context / Sample Size | Measured Latency / Throughput | Peak RSS / Notes |
|---|---|---|---|
| **FastAPI Idle Boot** | `uvicorn` cold app startup (`0` ML loaded) | **`1,674.92 ms`** (`scripts/benchmark_phase11_backend.py`) | `278.80 MB` RSS (`clip_loaded_in_memory=False`) |
| **CLIP ViT-B/32 Cold Load** | First local inference load (`608.86 MB` cache) | **`5,078.08 ms – 11,871.43 ms`** | RSS jumps cleanly to `~465.8–842.2 MB` |
| **CLIP Warm Text Encoding** | `n=12` queries (Phase 09 benchmark) | **`11.06 ms` p50** (`mean 10.72 ms`) | Batch-independent sub-15ms CPU text path |
| **CLIP Warm Image Encoding** | `n=12` real images (Phase 09) / `n=3` (Phase 11) | **`55.00 ms – 97.09 ms` p50** (`14.82 img/s` warm) | EXIF RGB normalized + `224x224` crop |
| **RT-DETR R18vd Detection** | `n=6` real images (CPU, `77.2 MB` Safetensors) | **`362.42 ms` p50** (`mean 360.60 ms`, cold load `431.36 ms`) | `962.41–1,012.41 MB` combined CLIP+detector RSS |
| **FFmpeg + CLIP Video Indexing** | 12s synthetic clip, `6` frames (`2s` interval) | **`481.52 ms`** (`sampling + thumbs + frames + segments`) | Safe subprocess `shell=False` |
| **Dashboard Summary (`GET`)** | `n=10` calls (`backend=uvicorn/TestClient`) | **`84.69 ms` p50** | Zero model weight loading guaranteed |
| **Unified Semantic Search** | `n=10` warm queries (`mode=semantic`) | **`17.22 ms` p50** (vs `18.35 ms` direct service) | Orchestration overhead negligible (`< 0 ms` diff) |
| **Unified Lexical Search** | `n=10` warm FTS5 queries (`sqlite_fts5`) | **`3.14 ms` p50** (`0.75–1.21 ms` raw FTS5 core) | Exact token escaping + column weighting |
| **Unified Hybrid Search** | `n=10` warm queries (`phase09_validated_hybrid`) | **`20.48 ms` p50** (`27.13 ms` p50 on 12-img bench) | Dense + region + FTS5 + weighted RRF + re-rank |
| **Concurrent Query Burst** | `2` worker threads x `6` queries under `ml_inference_lock` | **`107.05 ms` total** (`0` SQLite lock errors) | Sequential `6` queries: `98.58 ms` |
| **Synthetic Vector Scaling (`512d`)** | Pure-NumPy random unit vectors (`100` / `1,000` / `5,000`) | **`0.19 ms` / `0.75 ms` / `3.17 ms` p50** (`top=80`) | Disclaimer: random vectors only, excluding CLIP inference |
| **Next.js Production Build** | `12` App Router pages (`next build`, Turbopack `workerThreads`) | **`~0.55 s` compile + `~2.1 s` TS + `~0.53 s` static prerender** | `.next/static` bundle **`2.84 MB`** (`70.57 MB` total `.next`) |
| **Next.js Startup (`next start`)** | Local loopback `127.0.0.1:3000` | **`338–390 ms` Ready** | Bundled offline `@fontsource` fonts only |

## 2. Scientific Retrieval Quality (Phase 09 Real Workspace + Held-Out Split)

Corpus: `32` unique clean workspace images + `3` local videos (`hero-tablet-video.mp4` + `2` synthetic FFmpeg test clips), `31` leakage-audited queries (`13` dev, `9` val, `9` held-out test; `8` no-match queries isolated).

| Strategy | All Positive Hit@5 | All MRR@5 | All nDCG@5 | Held-Out Test Hit@5 | Held-Out Test MRR@5 | Hard-Neg Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **`dense_only`** (CLIP baseline) | `0.5217` | `0.4174` | `0.3346` | `0.5714` | `0.4571` | `0.0625` |
| **`sparse_only`** (SQLite FTS5) | `0.5217` | `0.5217` | `0.5042` | `0.4286` | `0.4286` | **`0.0000`** |
| **`weighted_score`** | `0.9130` | `0.7710` | `0.7349` | `1.0000` | `0.9286` | `0.0000` |
| **`rrf`** | `0.9130` | `0.6739` | `0.6760` | `1.0000` | `0.6667` | `0.1875` |
| **`weighted_rrf`** | `0.9130` | `0.6645` | `0.6732` | `1.0000` | `0.6429` | `0.1875` |
| **`hybrid_rerank`** | **`1.0000`** | `0.8949` | `0.8488` | **`1.0000`** | **`0.9286`** | `0.0000` |
| **`hybrid_rerank_mmr`** | **`1.0000`** | `0.9058` | `0.8471` | **`1.0000`** | **`0.9286`** | `0.0000` |
| **`phase09_tuned`** (`detector_label_weight=0.0`) | **`1.0000`** | **`0.8986`** | **`0.8496`** | **`1.0000`** | **`0.9286`** | `0.0000` |

- **Embedding Separation Diagnostic**: Positive mean cosine `0.2383` (`n=45`) vs. negative `0.1893` (`n=787`, margin `+0.0490`, overlap `65.50%`), hard-negative mean `0.2195` (`n=48`) — explaining why `dense_only` lags on fine-grained UI/domain assets and why probability calibration remains blocked.
- **Rejected Synthetic Fine-Tuning Smoke Experiment (`phase10_smoke_test_residual_projection`)**: `4` epochs over `12` synthetic geometric PNG fixtures (`train=6`, `val=3`, `test=3`); validation contrastive loss dropped (`1.3551 -> 1.2835`), yet validation `MRR@5` dropped (`1.0000 -> 0.9167`) and held-out unseen `MRR@5` stayed `0.7500 -> 0.7500`. `evaluate_promotion_eligibility()` rejected promotion automatically.

