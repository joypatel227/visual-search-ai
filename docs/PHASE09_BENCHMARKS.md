# Phase 09 Real & Synthetic Hardware Benchmarks

All measurements below were recorded sequentially on `D:\Shriyu\visual-search-ai` via `vsa-eval benchmark` (saved in `datasets/benchmarks/phase09_benchmarks.json`) under global Python `3.13.7`, CPU PyTorch `2.13.0+cpu`, Intel Core i5-13420H (`12` logical cores), and `15.701 GiB` physical RAM.

## 1. Real Sequential Model, Indexing & Search Timings (`12` Images, `1` Video `4` Frames, `13` FTS5 Docs)

| Stage / Operation | Count | Mean (ms) | p50 (ms) | p95 (ms) | Throughput / Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Cold CLIP ViT-B/32 load | 1 | 10,850.28 | 10,850.28 | — | Offline `openai/clip-vit-base-patch32` |
| Cold RT-DETR R18vd load | 1 | 431.36 | 431.36 | — | Offline `PekingU/rtdetr_r18vd` |
| Warm CLIP text encoding | 12 | 10.72 | 11.06 | 12.30 | Min `8.52 ms`, Max `12.38 ms` |
| CLIP image encoding | 12 | 67.50 | 55.00 | 100.93 | **`14.82 images/s`** |
| RT-DETR detection (batch sample) | 6 | 360.60 | 362.42 | 366.61 | Unloaded right after indexing |
| Video FFmpeg + CLIP extraction | 1 clip | 481.52 | 481.52 | — | `4` sampled frames + segment pooling |
| Vector index build (image/region/vf/vs) | 4 | — | — | — | `76.34` / `187.57` / `51.04` / `103.26 ms` |
| SQLite FTS5 index rebuild (`13` docs) | 1 | 20.34 | 20.34 | — | `sqlite_fts5` backend |

### Warm Hybrid End-to-End Stage Breakdown (`n = 12` Queries, `Estimated QPS = 34.94`)

| Hybrid Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Query analysis | 0.273 | 0.224 | 0.564 | 0.958 |
| Text encoding | 12.476 | 11.728 | 18.942 | 23.824 |
| Dense channel search | 10.453 | 9.674 | 16.958 | 20.353 |
| Sparse FTS5 search | 1.201 | 1.207 | 1.623 | 1.899 |
| Constraint filtering | 3.422 | 3.338 | 4.951 | 6.384 |
| Fusion | 0.132 | 0.140 | 0.168 | 0.170 |
| Heuristic re-ranking | 0.434 | 0.434 | 0.521 | 0.522 |
| Dedup + MMR | 0.036 | 0.035 | 0.051 | 0.061 |
| **End-to-End Total** | **28.621** | **27.135** | **40.491** | **41.654** |

## 2. Host Process Memory & Disk Footprints

- **Process RSS progression**: Baseline `85.59 MB` -> after CLIP load `465.79 MB` -> peak with CLIP + RT-DETR `962.41 MB` -> end of run `986.47 MB`.
- **Windows Commit Headroom**: Total `30,067.43 MiB`, start available `4,882.38 MiB` -> end available `3,391.52 MiB`.
- **Local Artifact Storage**: `openai/clip-vit-base-patch32` `608,864,465 B` (`~580.66 MiB`), `PekingU/rtdetr_r18vd` `80,911,185 B` (`~77.16 MiB`); benchmark SQLite DB `684,032 B`, embeddings `143,616 B`, vector indexes `142,187 B`.

## 3. Separated Synthetic Vector Scaling Benchmark (`synthetic_random_unit_vectors_only`)

*Strictly measures algorithmic `NumpyExactIndex` exact inner-product search scaling over `512`-d normalized Float32 random vectors (`iterations = 5`); never extrapolated into real CLIP inference latency:*

| Corpus Size ($N$) | Memory (bytes) | Index Add (ms) | Mean Search `pool=20` (ms) | Mean Search `pool=80` (ms) | Mean Search `pool=200` (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `100` | 204,800 | 0.250 | 0.144 | 0.190 | 0.108 |
| `1,000` | 2,048,000 | 1.833 | 0.838 | 0.725 | 0.830 |
| `5,000` | 10,240,000 | 8.715 | 2.759 | 3.241 | 3.131 |

