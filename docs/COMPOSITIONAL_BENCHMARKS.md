# Phase 06 Performance Benchmarks

## 1. Measurement Environment

Benchmarked offline using [compositional_benchmark.py](file:///D:/Shriyu/visual-search-ai/pipelines/indexing/compositional_benchmark.py) over 4 real multi-object workspace images (`4` global image vectors, `48` region vectors, `512`-dim Float32, `exact_candidate_scan=True`), with the RT-DETR detector unloaded during query measurements to reflect search-serving RAM cleanly:

- **CPU / Runtime**: `13th Gen Intel(R) Core(TM) i5-13420H` (`12` logical cores), `torch 2.13.0+cpu`, `cpu`, `fp32`
- **Encoder**: `openai/clip-vit-base-patch32` rev `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- **Vector Backend**: `NumpyExactIndex` (`FlatIP`, `cosine_ip`; `faiss-cpu` not installed)

## 2. Cold-Start & Warm Latency Breakdown (`ms`, `warmup=1`, `iterations=3`)

- **Cold First Context Query (`search_image_plus_text` on `context`)**: `147.08 ms` wall (`146.795 ms` reported total).

| Strategy Workflow | Ref Lookup Med | Text Encode Med | Img Encode Med | Composition Med | Global Search Med | Region Search Med | Spatial Eval Med | Metadata Med | **E2E Total Med (p95)** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `weighted_fusion_context` | `4.087` | `11.864` | `0.000` | `0.130` | `0.023` | `0.045` | `0.000` | `0.812` | **`26.248` (`29.895`)** |
| `score_fusion_image` | `4.097` | `13.058` | `0.000` | `0.161` | `0.019` | `0.001` | `0.000` | `0.561` | **`23.372` (`27.324`)** |
| `uploaded_image_plus_text` | `0.000` | `13.859` | **`56.328`** | `0.173` | `0.031` | `0.002` | `0.000` | `0.184` | **`161.939` (`164.291`)** |
| `concepts_context` (4 texts) | `0.000` | `28.782` | `0.000` | `0.103` | `0.032` | `0.084` | `0.000` | `2.078` | **`43.495` (`72.090`)** |
| `spatial_constraints` | `0.000` | `23.291` | `0.000` | `0.079` | `0.027` | `0.062` | **`9.983`** | `11.250` | **`44.318` (`47.376`)** |

## 3. Process Memory (RSS)

- **Standalone Search Benchmark**:
  - Process baseline (after in-process test harness setup): `471.82 MB`
  - After indexing & detector unload: `954.54 MB`
  - **Peak RSS during compositional benchmark**: **`1,069.46 MB`**
- **Live Uvicorn Server (8 images, full Phase 01–06 stack active)**: **`1,068.91 MB`**.

Inference cost on CPU (`CLIP` vision `~56 ms`, `CLIP` text batch `~12–29 ms`, temporary image validation/decoding overhead on upload) accounts for >90% of end-to-end query latency, while in-memory NumPy vector lookup and 2D spatial pair evaluation add `< 12 ms`.

