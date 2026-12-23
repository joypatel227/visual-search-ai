# Phase 07 Video Retrieval & Temporal Localization Evaluation

## 1. Real Local Video Inventory & Data Provenance Verdict

- **Curated / Real Local Videos Under `D:\Shriyu\visual-search-ai\datasets\`**: **None (`0` real video files present)**.
- **Provenance Policy**: Per strict Phase 07 evaluation discipline, synthetic FFmpeg clips generated locally are used strictly to verify software pipelines, indexing isolation, temporal interval grouping, boundary error math, and strategy mechanics — **not** represented as real-world open-domain semantic video retrieval accuracy. Real-world video evaluation (`evaluation_data_origin="curated_local_videos"`) requires supplying 5–12 real `.mp4`/`.webm`/`.mkv`/`.mov` videos under `datasets/raw/` with human-verified timestamp annotations.

## 2. Synthetic FFmpeg Multi-Scene Evaluation (`phase07_video_eval_synthetic.json`)

Evaluated across `5` deterministic two-scene FFmpeg clips (`8s` each, `2s` uniform sampling = `20` frames, `4s` windows / `2s` stride = `15` segments) and `5` targeted moment queries (`cutoff_k = 5`, offline CLIP `openai/clip-vit-base-patch32` rev `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, `evaluation_data_origin = "synthetic_ffmpeg_fixture"`):

| Strategy (`search_domain` / `score_aggregation`) | `Hit@5` | `MRR@5` | `nDCG@5` | `R@5@0.3` | `R@5@0.5` | `R@5@0.7` | Mean `max_tIoU` | Boundary MAE (`ms`) | Latency (`ms`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `frame_max` (`video_frame` / `max_frame`) | `1.00` | `0.85` | `0.8861` | `0.40` | `0.40` | `0.20` | `0.4333` | `2200.0` | `25.16` |
| `frame_top_k_mean` (`video_frame` / `top_k_mean`) | `1.00` | `0.85` | `0.8861` | `0.40` | `0.40` | `0.20` | `0.4333` | `2200.0` | `15.95` |
| `frame_mean` (`video_frame` / `mean_frame`) | `1.00` | `0.85` | `0.8861` | `0.40` | `0.40` | `0.20` | `0.4333` | `2200.0` | `15.60` |
| `segment_mean_pool` (`video_segment` / `segment`) | `1.00` | `0.85` | `0.8861` | **`0.80`** | **`0.80`** | **`0.60`** | **`0.7000`** | **`500.0`** | `15.68` |
| `combined_frame_segment` (`combined` / `combined`) | `1.00` | `0.85` | `0.8861` | `0.40` | `0.40` | `0.20` | `0.4333` | `2200.0` | `17.32` |
| `frame_max_min_score_0_24` (`video_frame` / `min_score=0.24`) | `1.00` | `0.85` | `0.8861` | `0.40` | `0.40` | `0.20` | `0.4333` | `2200.0` | `14.39` |

## 3. Empirical Findings & Diagnostic Takeaways

1. **Temporal Boundary Collapse Without Strict Similarity Cutoff**: On short multi-scene clips, passing unthresholded candidate pools (`min_score=None`) or permissive floors (`min_score=0.24`, below off-scene synthetic color frame scores) into `group_matching_frames_into_intervals()` allows consecutive frames (`gap = 2000 ms <= 3000 ms`) from both halves of the clip to merge into a single full-video span (`[0, 6000 ms]`), yielding `max_tIoU = 0.25` and `MAE = 3000 ms` on second-half targets (`vq02`, `vq03`, `vq04`).
2. **Segment Windows Avoid Unthresholded Grouping Collapse**: Querying `video_segment` directly (`segment_mean_pool`) evaluates bounded overlapping `[0, 4000]`, `[2000, 6000]`, `[4000, 8000]` windows independently rather than merging across scenes, doubling `Recall@5 @ tIoU=0.5` (`0.40 -> 0.80`), tripling `Recall@5 @ tIoU=0.7` (`0.20 -> 0.60`), and lowering boundary MAE from `2200.0 ms` to `500.0 ms`.
3. **Why Early `frame_backend` Short-Circuiting Mattered**: An initial evaluation trace exposed that `_resolve_indexes_for_request()` was still resolving and scoring an explicit `frame_index_id` even when `search_domain='video_segment'`, polluting segment localization with merged frame intervals. Gating index resolution strictly on `need_frame` / `need_segment` immediately resolved that coupling.
4. **CLIP Solid-Color Ambiguity**: Query `vq03` (`"solid pure white background"`) ranked at Rank 4 (`MRR = 0.25`) behind clips containing bright stripes (`smptebars` / `cyan` / `yellow`) in CLIP ViT-B/32 cosine space.

