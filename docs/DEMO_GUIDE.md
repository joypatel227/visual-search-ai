# Project Demonstration & Walkthrough Guide

Use this 2–3 minute structured script to demonstrate **Visual Search AI** cleanly with reproducible local fixtures and transparent scientific reporting.

## 1. Demo Preparation

1. Start FastAPI (`scripts\start_backend.ps1`) and Next.js (`scripts\start_frontend.ps1 -Mode prod`).
2. Prepare demo fixtures if the local library is empty:
   - Run `python scripts\prepare_demo_corpus.py` (`datasets/processed/demo_corpus/` — strictly labeled **`[SYNTHETIC DEMO]`**, zero copyrighted or personal images).
   - Upload generated images + `demo_rgb_scenes.mp4` (and any authorized creative/workspace photography containing clear COCO objects such as people, laptops, desks, or cups) via `/library` -> **Upload Media**.
3. Run **Process Asset** on `/library/[id]` (enable RT-DETR detection + region embeddings on images; frame & segment sampling on videos) so all `4` domain vector indexes and SQLite FTS5 are ready on `/indexes`.

## 2. Two-to-Three Minute Live Walkthrough Script

### Minute 0:00 – 0:45 | Problem & Unified Hybrid Search (`/` -> `02_semantic_search_results.png`)
- Show `/` (**Search beyond words.**) noting the honest header chips: `numpy (FAISS: off)` and `openai/clip-vit-base-patch32`.
- Submit `"engineering team collaborating around laptop"` in **Auto** mode.
- Point out:
  - Deterministic routing resolved `auto -> hybrid -> image` using the Phase 09 validated preset (`phase09_validated_hybrid` mapping to `balanced_hybrid` with noisy `detector_label_weight = 0.0`).
  - Rank `#1` surfaces the relevant workspace scene with **Re-rank score** (`1.4210`) alongside explicit non-probabilistic `score_semantics` notices rather than fabricated `%` confidence badges.

### Minute 0:45 – 1:30 | Object Localization & Visual Reference (`03_object_detection_bboxes.png`, `04_visual_reference_search.png`)
- Open the asset detail view `/library/[id]`: highlight the canonical-orientation SVG bounding-box overlay (`12` COCO detections with confidence scores), manual verified captions, and SHA-256 checksum deduplication.
- Click **Search Similar** (or **Similar** on a result card) to run image-to-image semantic similarity (`dense_numpy`), then switch to **Compositional** or **Spatial** tabs to show positive/negative concept scoring and 2D relational checks (`left_of`, `near`).

### Minute 1:30 – 2:15 | Video Temporal Search & Seeking (`05_video_search_playback.png`)
- Switch to **Video** mode (`Video Segments`) and search `"solid red frame"` over `[SYNTHETIC DEMO]` clip `demo_rgb_scenes.mp4`.
- Click **Inspect**: show the HTML5 video player streaming over HTTP `206` byte-range requests, automatically seeking cleanly once `loadedmetadata` fires (`0:03 / 0:06`, red keyframe active) alongside the explicit disclaimer explaining static keyframe CLIP inference vs. dedicated motion models.

### Minute 2:15 – 3:00 | Scientific Evaluation & Honest Gatekeeping (`06_evaluation_dashboard.png`, `/training`, `/indexes`)
- Open `/evaluation`: show the real-workspace comparison chart (`dense_only` MRR@5 `0.4174` -> `hybrid_rerank` `0.8949` / `phase09_tuned` `0.8986`), hard-negative/no-match audit columns, and explicit `Small-corpus benchmark` notice.
- Open `/training` & `/models`: highlight the 13-point gate blocking real fine-tuning (`blocked_insufficient_data`: `32 < 100` images, `0 < 100` verified captions), show why synthetic smoke checkpoint `phase10_smoke_test_residual_projection` was `rejected`, and confirm pretrained `openai/clip-vit-base-patch32` remains active.
- Briefly show `/system` (`CPU-only build`, lazy zero-model boot RAM vs active inference) and `/indexes` (4 isolated domain vector indexes + SQLite FTS5 BM25).

