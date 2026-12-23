# Hybrid Retrieval Performance Benchmarks

## 1. Test Environment & Artifact Provenance

Measured locally on CPU (`13th Gen Intel(R) Core(TM) i5-13420H`, Python `3.13.7`, `torch 2.13.0+cpu`, `sqlite3 3.50.4` with `ENABLE_FTS5=True`, offline cached `openai/clip-vit-base-patch32` and `PekingU/rtdetr_r18vd`) via [`hybrid_benchmark.py`](file:///D:/Shriyu/visual-search-ai/pipelines/hybrid/hybrid_benchmark.py) ([`phase08_hybrid_benchmark.json`](file:///D:/Shriyu/visual-search-ai/datasets/benchmarks/phase08_hybrid_benchmark.json)):
- Corpus: `12` real workspace images + `12` FTS5 lexical documents + `image` & `region` NumPy exact indexes.
- Iterations: `1` cold query + `5` warm queries per pool budget (`20`, `80`, `200`) + `5` warm lexical-only queries comparing SQLite FTS5 against pure-Python BM25 fallback.

## 2. Storage & Process Memory

| Metric | Observed Measurement |
| ------ | -------------------- |
| FTS5 Initial Rebuild (`12` docs) | `16.676 ms` |
| SQLite DB File Before FTS5 Populate | `692,224` bytes |
| SQLite DB File After FTS5 Populate | `692,224` bytes (`0` byte page growth on 12 docs) |
| Process RSS at Startup | `84.37 MB` |
| Process RSS After CLIP + RT-DETR + Indexes | `1,116.38 MB` (`+1,032.01 MB`) |

## 3. Cold vs. Warm Per-Stage Latencies (ms)

| Stage | Cold Query | Warm Mean (Budget `80`) |
| ----- | ---------- | ----------------------- |
| Query Analysis | `0.876 ms` | `0.181 ms` |
| CLIP Text Encoding | `48.981 ms` | `11.340 ms` |
| Multi-Domain Dense Search (`image` + `region`) | `168.961 ms` | `6.724 ms` |
| Sparse SQLite FTS5 Search | `1.940 ms` | `1.099 ms` |
| Hard Constraint Filter + Feature Context | `6.759 ms` | `2.888 ms` |
| Rank Fusion (`weighted_rrf`) | `0.147 ms` | `0.120 ms` |
| Stage-2 Re-Ranking (`FeatureBasedReranker`) | `0.323 ms` | `0.264 ms` |
| Deduplication / Diversity | `0.033 ms` | `0.028 ms` |
| **Total End-to-End Hybrid Latency** | **`228.189 ms`** | **`22.773 ms`** (`p50=23.338 ms`, `p95=24.614 ms`) |

## 4. Candidate Pool Scaling & Lexical Backend Comparison

| Candidate Pool Budget | Warm `p50` (ms) | Warm `p95` (ms) |
| --------------------- | --------------- | --------------- |
| `20` | `25.072 ms` | `25.809 ms` |
| `80` | `23.338 ms` | `24.614 ms` |
| `200` | `23.391 ms` | `24.476 ms` |

| Sparse Lexical Backend (`5` warm runs) | `p50` (ms) | `p95` (ms) |
| -------------------------------------- | ---------- | ---------- |
| `sqlite_fts5` (`bm25()`) | `0.747 ms` | `0.907 ms` |
| `python_bm25_fallback` | `1.406 ms` | `2.320 ms` |

All Stage-1 fusion (`<0.15 ms`), Stage-2 heuristic re-ranking (`~0.26–0.32 ms`), and FTS5 sparse lookup (`~0.75–1.94 ms`) add `< 2 ms` overhead atop existing CLIP CPU text encoding (`~11.3 ms`).

