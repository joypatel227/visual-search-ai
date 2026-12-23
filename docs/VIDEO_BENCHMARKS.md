# Phase 07 Video Benchmarks

## 1. Benchmark Environment & Scope

Measured offline on local development hardware via [video_benchmark.py](file:///D:/Shriyu/visual-search-ai/pipelines/video/video_benchmark.py) (`vsa-video benchmark --duration-s 12 --interval-ms 2000 --output datasets/benchmarks/phase07_video_benchmark.json`) using a deterministic FFmpeg-generated `12s` (`12,000 ms`, `640x360`, `15 fps`, H.264, `418,706 B`) synthetic two-scene clip (`testsrc2` + `smptebars`):

- **Execution Hardware**: `13th Gen Intel(R) Core(TM) i5-13420H` (`12` logical cores), `cpu`, `fp32`, `torch 2.13.0+cpu`
- **Encoder**: Cached `openai/clip-vit-base-patch32` (revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), RT-DETR NOT loaded
- **Vector Backend**: `NumpyExactIndex` (`FlatIP`, `cosine_ip`; `faiss-cpu` not installed)

## 2. Measured Pipeline & Query Latency

| Stage | Samples / Config | Measured Time / Throughput |
| --- | --- | --- |
| FFprobe metadata validation (`ffprobe_ms`) | `12s` H.264 MP4 | **`70.38 ms`** |
| Uniform frame extraction (`ffmpeg_uniform_extract_ms`) | `interval=2000 ms` (`6` frames) | **`104.01 ms`** (**`57.69 fps`** extracted) |
| Scene-change extraction (`ffmpeg_scene_extract_ms`) | `threshold=0.25` (`2` frames) | **`107.54 ms`** |
| Cold CLIP ViT-B/32 model load (`cold_model_load_ms`) | From `D:\...\storage\models` offline | **`11,196.50 ms`** |
| Video ingestion & cover thumbnail (`video_ingest_ms`) | Copy, SHA-256, FFprobe, frame 0 WebP | **`313.36 ms`** |
| End-to-end processing + CLIP frame & segment vectors | `6` frames (`batch=4`), `2` mean segments | **`803.19 ms`** (**`133.87 ms/frame`**) |
| Vector index build (`frame_index_build_ms` / `segment_index_build_ms`) | `6` frame / `2` segment vectors | **`54.46 ms`** / **`100.36 ms`** |
| Text-to-video search (`text_to_frame_search_ms`) | Query + frame lookup + temporal grouping | **`59.56 ms`** |
| Text-to-segment search (`text_to_segment_search_ms`) | Query + pooled segment lookup | **`23.99 ms`** |
| Combined video + localization search (`text_combined_search_ms`) | Query + frame + segment + grouping | **`23.34 ms`** |

## 3. Process Memory & Storage Footprint Breakdown

- **Process RSS after offline indexing & search**: **`959.27 MB`** (saving `>100 MB` vs `~1.07–1.12 GB` when RT-DETR is loaded).
- **Disk Footprint Breakdown (`12s` 640x360 clip, 6 uniform frames, 2 segments)**:
  - Source video (`storage/videos/`): `418,706 bytes` (`408.89 KiB`)
  - Generated thumbnails (`storage/thumbnails/` cover + frames): `26,734 bytes` (`6.38%` of source video)
  - Frame embeddings (`storage/embeddings/video_frames/`): `13,056 bytes` (`6 x 2,176 B` Float32 `.npy`)
  - Segment embeddings (`storage/embeddings/video_segments/`): `4,352 bytes` (`2 x 2,176 B` Float32 `.npy`)
  - Serialized `.npz` index artifacts (`storage/indexes/`): `19,718 bytes`

*Disclaimer: Benchmark runtime, extraction throughput, RSS, and byte totals are directly measured using an offline FFmpeg synthetic clip (`testsrc2`/`smptebars`); they measure local pipeline efficiency rather than real-world visual search accuracy.*

