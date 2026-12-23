# Object Detection & Region Retrieval Evaluation (Phase 05)

## 1. Evaluation Framework (`pipelines/indexing/object_eval.py`)

Phase 05 evaluates localization quality and semantic retrieval usefulness separately rather than conflating detector recall with CLIP ranking quality.

- **Object Detection Metrics (`evaluate_object_detection`)**: Uses greedy confidence-descending **1-to-1 matching** per image per class across `[0.50, 0.55, ..., 0.95]` IoU thresholds and exact area-under-interpolated-PR-curve integration (`_compute_continuous_ap`). Computes per-class Precision, Recall, F1, `AP@0.50`, macro `mAP@0.50`, micro P/R/F1 at IoU 0.50, and COCO-style `mAP@0.50:0.95`.
- **Global-vs-Region Retrieval Comparison (`evaluate_region_and_global_retrieval`)**: Runs identical natural-language queries across whole-image search (`index_domain="image"`) and parent-grouped region search (`index_domain="region"`, `group_by_parent_image=True`, `k=5`), computing `Hit Rate@5`, `Precision@5`, `Recall@5`, `MRR@5`, and `nDCG@5` with category breakdowns and per-query deltas. Negative out-of-distribution (OOD) queries with zero relevant images are excluded from ranking denominators and summarized separately via raw top-1 cosine similarity.

## 2. Offline Verification Collection

Verified locally inside `verify_phase05_live_and_eval.py` over **8 real multi-object workspace images** (`D:\Shriyu\website\dist\assets\`: `about-hero-team.webp`, `about-founding-conviction.webp`, `philosophy.webp`, `postguard-mobile-showcase.jpg`, `case-fintech-ledger.webp`, `rakshak-web-showcase.jpg`, `postguard-web.jpg`, `rakshak-squad.webp`), yielding **88 detected regions** via `PekingU/rtdetr_r18vd` (confidence `0.45`, `max_detections=25`, `0` failed items).

> [!IMPORTANT]
> This is a **small local smoke evaluation collection** for offline regression testing and failure inspection, **not** a standard COCO/RefCOCO/Flickr30k population benchmark.

## 3. Observed Object Detection Accuracy (`5` Annotated Images, `32` GT Boxes)

Detector `PekingU/rtdetr_r18vd` (rev `ac77a11ff0170a41b771c03264987f8ce2b0d753`) produced `35` predicted boxes across the 5 manually annotated images (`12` GT classes; `1` extra class `sofa` hallucinated with 0 GT):

- **TP / FP / FN at IoU >= 0.50**: `29 / 6 / 3`
- **Micro Precision@0.50**: `0.828571` | **Micro Recall@0.50**: `0.90625` | **Micro F1@0.50**: `0.865671`
- **Macro `mAP@0.50`**: **`0.833333`** | **Macro `mAP@0.50:0.95`**: **`0.808333`**

| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 | AP@0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `book` | 3 | 5 | 3 | 2 | 0 | 0.600000 | 1.000000 | 0.750000 | 1.000000 |
| `car` | 1 | 0 | 0 | 0 | 1 | 0.000000 | 0.000000 | 0.000000 | **0.000000** |
| `cell phone` | 4 | 4 | 4 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `chair` | 2 | 3 | 2 | 1 | 0 | 0.666667 | 1.000000 | 0.800000 | 1.000000 |
| `cup` | 2 | 1 | 1 | 0 | 1 | 1.000000 | 0.500000 | 0.666667 | **0.500000** |
| `diningtable` | 1 | 1 | 1 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `keyboard` | 1 | 1 | 1 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `laptop` | 2 | 3 | 2 | 1 | 0 | 0.666667 | 1.000000 | 0.800000 | 1.000000 |
| `mouse` | 1 | 1 | 1 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `person` | 12 | 12 | 12 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `pottedplant` | 1 | 2 | 1 | 1 | 0 | 0.500000 | 1.000000 | 0.666667 | 1.000000 |
| `sofa` | 0 | 1 | 0 | 1 | 0 | 0.000000 | 0.000000 | 0.000000 | `null` |
| `tvmonitor` | 2 | 1 | 1 | 0 | 1 | 1.000000 | 0.500000 | 0.666667 | **0.500000** |

**Verified Failure Cases**:
- Missed occluded dark SUV (`car`, `FN=1`, AP `0.0`) behind an oversized phone graphic in `rakshak-web-showcase.jpg`.
- Missed small desk `cup` (`FN=1`, AP `0.5`) and tablet on a stand (`tvmonitor`, `FN=1`, AP `0.5`) in `philosophy.webp`.
- Duplicate/cluttered false positives (`FP=6` across `book`, `chair`, `laptop`, `pottedplant`, `sofa`) in complex office interiors.

## 4. Global Whole-Image vs. Region-Grouped Retrieval (`cutoff_k=5`, `8` Positive + `2` Negative Queries)

| Mode | Hit Rate@5 | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| **Region Grouped (`parent_image`)** | `1.000000` | `0.350000` | `1.000000` | **`0.854167`** | **`0.886738`** |
| **Global Whole-Image** | `1.000000` | `0.350000` | `1.000000` | **`0.729167`** | **`0.814723`** |
| **Delta (Region − Global)** | `0.000000` | `0.000000` | `0.000000` | **`+0.125000`** | **`+0.072015`** |

Outcome summary across positive queries: **`4` improved, `3` tied, `1` regressed**.

| ID | Category | Query | Region Rank | Global Rank | MRR Delta | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| `oq01` | `small_object` | `a small ceramic coffee mug on a desk` | `1` | `2` | `+0.500000` | **Improved** |
| `oq02` | `attribute` | `a woman wearing glasses in an office` | `1` | `2` | `+0.500000` | **Improved** |
| `oq03` | `small_object` | `a black computer keyboard on a desk` | `1` | `2` | `+0.500000` | **Improved** |
| `oq04` | `small_object` | `a computer mouse next to a keyboard` | `3` | `1` | **`-0.666667`** | **Regressed** |
| `oq05` | `multi_object` | `an open laptop displaying programming code` | `2` | `3` | `+0.166667` | **Improved** |
| `oq06` | `cluttered_occluded` | `a woman wearing a gray suit jacket` | `1` | `1` | `0.000000` | Tied |
| `oq07` | `multi_instance` | `smartphones displaying a security app screen` | `1` | `1` | `0.000000` | Tied |
| `oq08` | `multi_object` | `a desktop computer monitor showing analytics` | `1` | `1` | `0.000000` | Tied |

### Regression & OOD Insights
- **Genuine Regression (`oq04`)**: `"a computer mouse next to a keyboard"` queries a spatial/compositional co-occurrence of two objects. Tightly cropped single-object regions strip neighbor context, causing desk/book/diningtable crops (`0.2867` / `0.2848`) to outrank individual mouse/keyboard/laptop boxes (`0.2773`), whereas global scene embeddings retain co-occurrence at rank 1. This empirically motivates Phase 06 Compositional Retrieval.
- **Negative OOD Queries (`oq09`, `oq10`)**: Excluded from ranking metrics cleanly. Region raw top-1 cosine similarity reached `0.213417` (mean `0.209601`) vs Global `0.145168` (mean `0.132215`), confirming that narrow cropped regions exhibit slightly higher raw OOD cosine ceilings and underscoring why cosine scores are never calibrated relevance probabilities.

