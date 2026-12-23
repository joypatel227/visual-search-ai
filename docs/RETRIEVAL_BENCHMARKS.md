# Vector Indexing & Semantic Search Benchmarks

All measurements below were recorded locally on the target workstation using real code execution. No numbers are extrapolated or simulated as FAISS results.

## 1. Measurement Environment

- **OS / Architecture**: Windows 11 (`AMD64`)
- **CPU**: 13th Gen Intel Core i5-13420H (`8` physical / `12` logical cores)
- **System Memory**: `15.70 GB` total (`0.97 GB` available during synthetic run; `0.33 GB` free during live Uvicorn test; `2.77 GB` Windows commit headroom free)
- **Storage**: `C:\` `0.239 GB` free | `D:\` `10.041 GB` free
- **Python / Runtime**: Python `3.13.7`, NumPy `2.2.6`, PyTorch `2.13.0+cpu`, Transformers `5.14.1`
- **FAISS Status**: `faiss-cpu` **not installed** (`C:\` Resource Safety Gate verdict; `"auto"` resolves explicitly to `NumpyExactIndex`)

## 2. Synthetic Scalability Benchmark (`NumpyExactIndex`, 512-d Float32, Top-K=10)

Methodology (`pipelines/indexing/retrieval_benchmark.py`):
- Seed `42`, normalized random Float32 unit vectors (`D=512`), `10` warmup queries + `50` timed queries per scale.
- Synthetic vectors measure pure retrieval speed, build/serialization/load time, and RAM/disk footprint independently of CLIP encoding or real semantic accuracy.

| Vector Count (`N`) | Backend | Build (`ms`) | Save (`ms`) | Load (`ms`) | Artifact Size (`bytes`) | Est. RAM (`bytes`) | RSS Delta (`bytes`) | Cold (`ms`) | Median (`ms`) | P95 (`ms`) | QPS |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | `numpy` | 0.253 | 18.215 | 3.144 | 206,364 | 206,400 | 888,832 | 0.132 | 0.047 | 0.052 | 20,823.79 |
| 1,000 | `numpy` | 1.578 | 27.675 | 7.372 | 2,056,764 | 2,064,000 | 2,252,800 | 0.874 | 0.443 | 0.692 | 2,125.58 |
| 10,000 | `numpy` | 16.337 | 66.904 | 74.997 | 20,560,764 | 20,640,000 | 22,233,088 | 6.908 | 4.917 | 5.531 | 201.35 |
| 100 / 1,000 / 10,000 | `faiss` | — | — | — | — | — | — | — | — | — | *Skipped (`faiss-cpu` not installed)* |

Observations:
- Serialized `.npz` footprint scales linearly at `~2.05 KB` per 512-d vector (`20.56 MB` at `10,000` vectors).
- Pure inner-product matrix scan stays under `~5 ms` P95 through `10,000` vectors on CPU, meaning end-to-end query latency is dominated by CLIP encoding rather than linear exact search at small-to-medium local scales.

## 3. Live End-to-End Offline Semantic Search Breakdown (Real CLIP ViT-B/32 + NumPy Index)

Measured over HTTP against local Uvicorn (`127.0.0.1`, `OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) indexing `11–12` real visual assets under `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`):

| Workload | Query Encode (`ms`) | Vector Search (`ms`) | Metadata Resolve (`ms`) | Total (`ms`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Cold search after Uvicorn restart (`11` vectors) | 34.720 | 0.072 | 3.866 | 8,080.951 | Includes lazy offline CLIP load + index `.npz` load on first request |
| Warm text search iteration 1 (`5` hits) | 11.407 | 0.060 | 1.214 | 17.587 | Warm in-memory CLIP + cached index |
| Warm text search iteration 2 (`5` hits) | 7.412 | 0.067 | 1.193 | 11.334 | Warm in-memory CLIP + cached index |
| Warm text search iteration 3 (`5` hits) | 8.160 | 0.061 | 1.201 | 11.774 | Warm in-memory CLIP + cached index |
| Warm text search iteration 4 (`5` hits) | 8.185 | 0.062 | 1.318 | 11.837 | Warm in-memory CLIP + cached index |
| Warm text search iteration 5 (`5` hits) | 9.507 | 0.060 | 1.216 | 14.488 | Warm in-memory CLIP + cached index |
| Image-to-image (cached `.npy`, exclude self) | — | — | — | 9.539 | Reused stored Float32 embedding |
| Temporary uploaded query image search (`.webp`) | — | — | — | 138.578 | Validation + decode + RGB + CLIP ViT-B/32 forward + cleanup |

- **Uvicorn Server Process RSS After CLIP Load & Search**: `960.62 MB` (`~0.94 GB`).

## 4. Scalability & Optimization Outlook

- Below `~20,000` vectors, CLIP text/image forward pass latency (`8–140 ms`) exceeds NumPy exact matrix multiplication (`< 5 ms`).
- Above `~50,000–100,000` vectors (or dense region-level Phase 05 indexes), installing `faiss-cpu` (SIMD/OpenMP `IndexFlatIP`) and later adding `IndexHNSWFlat` or `IndexIVFFlat` becomes beneficial without changing API or SQLite metadata contracts.

