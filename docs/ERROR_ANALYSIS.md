# Error Analysis, Phase 08 Regression Forensics & Alignment Diagnostics

## 1. Phase 08 Baseline Audit & Regression Forensics

Reproducing `run_workspace_hybrid_evaluation_and_ablation` (`work_dir` on `D:`, `K = 5`) verified the Phase 08 denominator policy: positive ranking metrics average strictly over the `12` positive queries, while OOD query `ood_1` (`total = 13`) is tracked separately (`dense_only MRR@5 = 0.377778`, `sparse_only = 0.729167`, `weighted_score = 0.743055`, `rrf = 0.638889`, `weighted_rrf = 0.711111`, `hybrid_rerank = 0.777778`).

Inspecting SQLite `media_regions`, `lexical_documents`, and per-stage hits across all four Phase 08 regressions revealed four distinct root causes:

1. **`sem_laptop` — Root Cause: `noisy_detector_label_lexical_pollution`**
   - *Observed Evidence*: RT-DETR (`COCO 80 classes`) misclassified UI panels/frames inside abstract SaaS graphics as `"laptop"`, `"cell phone"`, `"tvmonitor"`, `"mouse"`, `"keyboard"` across >15 images (`img_005: ['bird']`, `img_016: ['stop sign']`, `img_009: ['cell phone', 'laptop']`). At Phase 08's default FTS5 weight `detector_labels_text = 1.8` (almost equal to `captions_text = 2.0`), sparse BM25 normalization promoted unrelated mockups (`adoption.webp`, `postguard-web.jpg`) above true visual matches (`MRR = 0.0`).
   - *Phase 09 Resolution*: Curating screen targets explicitly and downweighting `detector_labels_text = 0.0` (validation-selected) stabilized `hybrid_rerank` & `phase09_tuned` (`MRR = 0.333333` vs `dense_only = 0.0` on exact paraphrase set).

2. **`excl_person_1` — Root Cause: `detector_pollution_and_arbitrary_gt_truncation`**
   - *Observed Evidence*: Phase 08 synthesized `excl_person_1` relevance by slicing `non_person_targets[:4]` blindly while RT-DETR unpredictably missed or tagged stylized UI portraits.
   - *Phase 09 Resolution*: Replaced blind slice with coherent screen-device targets (`MRR` improved `dense_only 0.2 -> hybrid 0.5`).

3. **`sem_office` — Root Cause: `cross_media_domain_dilution_and_lexical_gap`**
   - *Observed Evidence*: Searching without `media_type_filter="image"` allowed video clips (`hero-tablet-video.mp4`, `synthetic_rgb_scenes.mp4`) to occupy top dense ranks, while sparse missed filenames lacking exact stem `"office"`.
   - *Phase 09 Resolution*: Explicit `media_type="image"` filtering eliminated cross-domain dilution (`hybrid_rerank` & `phase09_tuned`: `MRR = 0.50` vs `dense_only = 0.00`).

4. **`ood_1` — Root Cause: `uncalibrated_dense_cosine_threshold`**
   - *Observed Evidence*: Out-of-collection query `"underwater bioluminescent deep sea jellyfish colony"` achieved `max_dense_sim = 0.25081` against dark abstract SaaS UI cards, breaching Phase 08's uncalibrated `0.20` default threshold (`no_match_triggered = False`, `no_match_fp = True`), whereas `sparse_only` cleanly returned 0 hits (`no_match_fp = False`).
   - *Phase 09 Verification*: Validation sweep raised optimal OOD gate threshold to `0.28` (`val OOD FPR = 0.00`).

## 2. Cross-Modal Embedding Alignment Diagnostics (`CLIP ViT-B/32`)

Measuring actual normalized Float32 cosine similarities across all image queries:

| Pair Distribution | Sample Count | Mean Cosine | Median (p50) | Std | Min | Max | p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive pairs | 45 | **0.238314** | 0.235390 | 0.031062 | 0.178885 | 0.320736 | 0.285813 |
| Negative pairs | 787 | **0.189317** | 0.200748 | 0.050043 | 0.018124 | 0.317314 | 0.259232 |
| Hard-negative pairs | 48 | **0.219540** | 0.225352 | 0.022637 | 0.155371 | 0.263901 | 0.250039 |

- **Mean Pos-Minus-Neg Margin**: **`0.048997`**
- **Distribution Overlap Fraction**: **`0.655048` (`65.50%`)**
- **Exploratory 2D PCA (`n = 32` images)**: First two principal components capture `[0.160370, 0.117380]` (`27.78%` cumulative variance), reflecting a compact single-domain SaaS UI aesthetic cluster where zero-shot CLIP ViT-B/32 visual discrimination alone struggles (`dense_only Hit@5 = 0.5217`).

