# Engineering Case Study: Visual Search AI

## 1. The Problem: Why Traditional Keyword Search Fails Visual Collections

Searching local image and video collections using filenames and basic tags breaks down quickly:
- **Vocabulary Mismatch**: Users search for *"an engineering team collaborating around a laptop"*, while raw filenames are camera codes or slug identifiers (`IMG_4021.jpg`, `about-hero-team.webp`).
- **Scene-Level Compression**: Even when images carry tags, global descriptions miss individual objects (*"a coffee cup"*, *"a red backpack"*), relative layouts (*"a computer mouse next to a keyboard"*), or exact moments inside multi-scene videos.
- **Cloud Dependency Trade-offs**: Hosted vector APIs and cloud vision models introduce recurring costs, latency, privacy exposure of local assets, and internet requirements.

**Objective**: Engineer an end-to-end, local-first multimodal retrieval system operating completely on commodity workstation hardware (`CPU-only PyTorch`, `SQLite`, local `NumPy` exact inner product, local `FFmpeg`, `FastAPI`, and `Next.js`) with measurable scientific evaluation rather than blind wrapper demos.

## 2. Multimodal Architecture & Why CLIP ViT-B/32 Was Selected

To bridge pixels and natural language, we adopted a dual-encoder architecture projecting images and text into a shared **512-dimensional L2-normalized embedding space**.
- **Selection Rationale (`openai/clip-vit-base-patch32`, rev `3d74acf9a28c`)**: At `608.86 MB` on disk (`151.3M` parameters), `CLIPModel` fits safely inside constrained `~1.8–2.4 GiB` free system RAM, runs text encoding in `~11.1 ms` p50 and warm image encoding in `~55–97 ms` on an Intel i5 CPU (`14.82 img/s`), and produces Float32 unit vectors (`||v||_2 = 1`) where cosine similarity equals inner product cleanly.
- **Why Alternative Backbones Stayed Deferred**: Stronger models (`SigLIP`, `SigLIP2`, `OpenCLIP ViT-B/16`) and open-vocabulary detectors (`Grounding DINO`) were inventoried in Phase 09 and intentionally gated offline (`blocked_uncached_resource_gate`) because `C:` headroom (`0.59–2.28 GiB`) and RAM (`< 2.5 GiB` available) forbid unconstrained multi-model downloads and residency.

## 3. From Global Matching to Objects, Spatial Layouts & Video Timestamps

1. **Object-Level Retrieval (`PekingU/rtdetr_r18vd`)**: Global `224x224` center-cropped CLIP embeddings dilute small objects. Adding `RT-DETR R18vd` (`80.91 MB` Safetensors, `~362 ms` CPU/image) extracts canonical EXIF-oriented `XYXY` regions cropped on demand (`5%` context padding) and embedded into an **isolated `region` vector index**, raising localized object recall cleanly.
2. **Spatial Co-Occurrence Failure & Geometric Reasoning**: During Phase 05 evaluation on `"a computer mouse next to a keyboard"`, **global retrieval ranked the target `#1` while region-grouped retrieval dropped it to `#3`** because single-object crops discard neighborhood layout. Phase 06 introduced **context-aware parent scoring** (weighted global + region evidence) plus explicit 2D bounding-box spatial evaluators (`left_of`, `right_of`, `above`, `below`, `near`, `overlapping`, `inside`), separating 2D layout checks honestly from true 3D spatial reasoning.
3. **Training-Free Compositional Queries**: Implemented weighted fusion (`normalize(alpha*v + beta*t)`), independent score fusion, explicit `text_difference`, and positive/negative semantic preferences — explicitly documenting that CLIP vector arithmetic is heuristic and soft negative penalties cannot guarantee concept removal without hard `exclude_class_labels`.
4. **Video Semantic Retrieval & Playback**: Local `FFmpeg`/`FFprobe` pipelines (`shell=False`, `-protocol_whitelist file`) sample uniform keyframes (default `2000 ms`, capped at `300` frames) and aggregate consecutive windows into **isolated `video_frame` and `video_segment` vector indexes**. Query-time grouping stitches adjacent matches (`max_gap_ms=3000`) and streams HTTP `206` byte ranges directly to an HTML5 `<video>` seek player — clearly distinguishing static-frame semantics from motion CNNs/transformers (`X-CLIP`/`VideoCLIP`).

## 4. Why Hybrid Retrieval + Re-Ranking Was Essential (Empirical Proof)

Zero-shot `dense_only` CLIP retrieval struggled on exact filenames, structured software terminology, and fine-grained domain assets:
- **Positive vs. Negative Cosine Overlap**: Across `45` positive and `787` negative pairs in Phase 09, raw CLIP separated positives from negatives by only **`+0.0490`** (`0.2383` vs. `0.1893`, **`65.50%` overlap**), resulting in **`dense_only` `Hit@5 = 0.5217` and `MRR@5 = 0.4174`** (`0.4571` held-out).
- **Adding SQLite FTS5 BM25 + Weighted RRF + Feature Re-Ranking**: Combining dense image/region channels with **SQLite FTS5 (`unicode61`)** over filenames, verified captions, and dataset names boosted `Hit@5` to **`1.0000`** and `MRR@5` to **`0.8949–0.8986`** (`0.9286` held-out `test`), eliminating hard-negative top-1 intrusions (`0.1875 RRF -> 0.0000` after re-ranking).

## 5. Real Failures Discovered & How They Were Fixed

1. **RT-DETR COCO False-Positive Pollution on Lexical BM25**: Phase 08 `sem_laptop` and `sem_office` regressed under sparse fusion. Inspecting `media_regions` forensics proved RT-DETR detected noisy COCO classes (`"laptop"`, `"bird"`, `"stop sign"`) on abstract SaaS UI mockups, polluting FTS5's `detector_labels_text` column (`weight=1.8`). Tuning `detector_label_weight=0.0` strictly on the validation split (`phase09_validated_hybrid`) recovered all regressions (`MRR@5 0.8986`).
2. **FTS5 Column-0 Weight Misalignment**: SQLite's `bm25(media_lexical_fts, ...)` assigns weights starting at column `0` (`media_asset_id UNINDEXED`), shifting custom weights until `0.0` was prepended explicitly.
3. **ORM Session Identity-Map Staleness**: Incremental lexical sync missed newly added captions within the same SQLAlchemy session until `session.expire_all()` and `.execution_options(populate_existing=True)` were enforced.
4. **Live E2E Integration Catches (Phases 11–13)**:
   - FFprobe returns rational frame rate strings (`"4/1"`), causing `average_frame_rate?.toFixed(2)` to crash `/library/[id]` in Chromium; resolved via `formatFrameRate()`.
   - `DatasetCreateRequest.dataset_type` mismatch (`"image"` vs. OpenAPI `custom | local_folder | caption_manifest | mixed`) triggered HTTP `422` on dataset creation; resolved cleanly across schema and UI.
   - `UnifiedSearchService` mapped the default `"phase09_validated_hybrid"` preset to nonexistent `"multimodal_balanced"` instead of `"balanced_hybrid"` — caught live on `/` during Phase 13 and covered by regression testing.

## 6. Hardware Trade-Offs, Evaluation Discipline & Remaining Limits

- **No Fake Scaling Claims or Forced Acceleration**: With `C:` at `~0.59–2.28 GiB` and CPU-only PyTorch (`faiss-cpu` and CUDA uninstalled), we enforced lazy model loading (`278.8 MB` idle API vs. `~1.01 GB` active CLIP+detector), serialized `RLock` (`ml_inference_lock`) + 1-worker SQLite jobs (`0` concurrency lock errors), and exact NumPy inner-product search (`< 3.5 ms` at 5k vectors).
- **Refusing Premature Fine-Tuning & Overconfident Probabilities**: A 13-point `TrainingReadinessReport` blocked domain fine-tuning honestly (`blocked_insufficient_data`: `32 < 100` unique images, `0 < 100` verified captions), while a `4`-epoch synthetic smoke run (`phase10_smoke_test_residual_projection`) demonstrated loss-vs-rank divergence (`val loss 1.3551 -> 1.2835` yet `val MRR 1.0 -> 0.9167`) and was cleanly **`rejected`** from promotion. Similarly, Platt/Isotonic calibration was blocked behind a `>= 15` negative-pair floor (`6 < 15`), preserving uncalibrated decimal score transparency throughout the UI.

