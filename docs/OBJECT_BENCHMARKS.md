# Phase 05 Pipeline Performance Benchmarks

## 1. Measurement Environment & Methodology

All benchmarks were executed offline using local weights cached on `D:` without any external inference calls:

- **CPU**: `13th Gen Intel(R) Core(TM) i5-13420H` (`12` logical cores)
- **PyTorch / Device / Precision**: `torch 2.13.0+cpu`, `cpu`, `fp32` (RTX 4050 `6 GB` idle; CUDA unavailable in installed PyTorch build)
- **Object Detector**: `PekingU/rtdetr_r18vd` rev `ac77a11ff0170a41b771c03264987f8ce2b0d753` (`80,911,185 B` Safetensors)
- **Region Encoder**: `openai/clip-vit-base-patch32` rev `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (`512`-dim Float32)
- **Vector Backend**: `NumpyExactIndex` (`FlatIP`, `cosine_ip`; `faiss-cpu` not installed)

## 2. Standalone Benchmark Measurements (`object_benchmark.py`)

Executed via `run_object_pipeline_benchmark` (`warmup=1`, `timed_iterations=3`) over 4 local multi-object images yielding **`47` detected regions** (mean **`11.75` regions/image**):

| Stage | Metric | Observed Value |
| --- | --- | --- |
| **Detector Model Load** | Cold Safetensors load time (`RTDetrForObjectDetection`) | **`9,775.68 ms`** |
| **Object Detection** | Cold first detection (`12` boxes) | `534.69 ms` |
| **Object Detection** | Warm median latency | **`398.61 ms / image`** |
| **Object Detection** | Warm p95 latency | `409.37 ms / image` |
| **Region Extraction** | In-memory EXIF-RGB crop + padding median (`1` region) | `1.163 ms / region` |
| **CLIP Region Encoding** | Total batch encode (`47` regions) | `4,184.94 ms` |
| **CLIP Region Encoding** | Mean latency per region | **`89.04 ms / region`** |
| **Region Embedding Disk** | `47` Float32 `.npy` files total size | `102,272 B` (`~2,176 B / vector`) |
| **Region Index Build** | Build `NumpyExactIndex` (`47` x `512`) | `653.18 ms` |
| **Region Index Artifact** | Serialized `index.npz` size | `97,396 B` |
| **Object Text Search** | Un-grouped region search median (`top_k=5`) | **`19.324 ms`** |
| **Object Text Search** | Parent-grouped search median (`top_k=5`) | **`17.523 ms`** |

### Process Memory (RSS) Progression

| Stage | Process RSS |
| --- | --- |
| Baseline Python process | `81.04 MB` |
| After loading `RT-DETR R18vd` | `436.95 MB` |
| After loading `RT-DETR` + `CLIP ViT-B/32` & encoding `47` regions | `969.39 MB` |
| Peak observed during end-to-end benchmark | **`1,059.86 MB`** |

## 3. Live Uvicorn Server Measurements (`verify_phase05_live_and_eval.py`)

Measured across **8 real multi-object images** producing **`88` detected & CLIP-encoded regions**:

- **Region Index `eval_reg_idx`**: `88` vectors (`512`-dim Float32), estimated in-memory vector array `181,632 B`, serialized `index.npz` `181,692 B` (`gen_0001_62632a1f`).
- **Live Server RSS (with `RT-DETR` + `CLIP` both loaded)**: **`1,123.81 MB`** (`~1.10 GiB`).

> [!TIP]
> Given ~1.4 GiB physical RAM headroom on this machine with Windows commit headroom ~2.66 GiB, keep `detector_registry` and `encoder_registry` lazy and invoke `unload()` when only search queries (requiring CLIP text encoding) are active if RAM pressure increases on larger datasets.

