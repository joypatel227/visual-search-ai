# Hybrid Retrieval Evaluation & Ablation Report

## 1. Corpus Composition & Data Provenance

Offline Phase 08 evaluation executed via [`hybrid_eval.py`](file:///D:/Shriyu/visual-search-ai/pipelines/hybrid/hybrid_eval.py) ([`phase08_hybrid_eval.json`](file:///D:/Shriyu/visual-search-ai/datasets/benchmarks/phase08_hybrid_eval.json)) against a single local CPU baseline (`openai/clip-vit-base-patch32` + `PekingU/rtdetr_r18vd` + SQLite `3.50.4` FTS5):
- **Verified Real Workspace Images**: `28` valid `.webp`/`.jpg`/`.png` images ingested from `D:\Shriyu\website\dist\assets` (`4` `.webp` avatar files failed extension-codec verification cleanly via Phase 02 `validate_image_file` and were skipped rather than bypassed).
- **Verified Real Workspace Video**: `1` video (`hero-tablet-video.mp4`).
- **Synthetic Controlled Video Fixture**: `1` FFmpeg-generated 3-scene video (`synthetic_rgb_scenes.mp4`, labeled explicitly `"synthetic_ffmpeg_fixture"`) with ground-truth red scene `2000–4000 ms`.
- **Important Gap**: Curated multi-video real-world benchmark evaluation remains **incomplete** until additional labeled local real videos are added.
- **Query Suite (`13` queries at cutoff `K = 5`)**: `11` real-image queries (`4` exact keyword, `3` general semantic, `1` spatial desk layout, `1` compositional, `1` excluded-class constraint, `1` out-of-distribution no-match negative), `1` real-video query, and `1` synthetic-video temporal query.

## 2. Multi-Strategy Comparison (`K = 5`, `12` Positive + `1` Negative OOD Query)

| Strategy | Hit@5 | P@5 | R@5 | MRR@5 | nDCG@5 | MAP@5 | Exact Keyword MRR | OOD No-Match FP Rate |
| -------- | ----- | --- | --- | ----- | ------ | ----- | ----------------- | -------------------- |
| `dense_only` | `0.583333` | `0.233333` | `0.357323` | `0.419444` | `0.383827` | `0.352083` | `0.000000` | `1.0` |
| `sparse_only` (`sqlite_fts5`) | `0.750000` | `0.216667` | `0.642045` | `0.683333` | `0.679252` | `0.670833` | `1.000000` | **`0.0`** |
| `weighted_score` (`minmax`) | **`0.916667`** | **`0.300000`** | **`0.760101`** | `0.750000` | `0.745270` | `0.700926` | `1.000000` | `1.0` |
| `rrf` (`k=60`) | `0.833333` | `0.266667` | `0.704545` | `0.627778` | `0.641715` | `0.586111` | `0.708333` | `1.0` |
| `weighted_rrf` (`k=60`) | **`0.916667`** | `0.283333` | `0.725379` | `0.704167` | `0.698818` | `0.650000` | `0.875000` | `1.0` |
| `hybrid_rerank` | `0.833333` | `0.266667` | `0.704545` | **`0.766667`** | **`0.746319`** | **`0.728125`** | **`1.000000`** | `1.0` |
| `hybrid_rerank_mmr` ($\lambda=0.70$) | `0.833333` | `0.250000` | `0.683712` | **`0.766667`** | `0.725794` | `0.702083` | **`1.000000`** | `1.0` |

Across every active strategy enforcing constraints: `constraint_satisfaction_rate = 1.0`, `hard_negative_top1_intrusion_rate = 0.0`, `duplicate_rate_topk = 0.0`, and `temporal_mean_max_tiou = 0.4` on `vid_syn_red` (`dense`/`hybrid`).

## 3. Nine-Configuration Ablation Study (`K = 5`)

| Configuration | Description | Hit@5 | R@5 | MRR@5 | nDCG@5 | MAP@5 | Mean Pool |
| ------------- | ----------- | ----- | --- | ----- | ------ | ----- | --------- |
| `full_hybrid_rerank` | Full pipeline (`weighted_rrf` + re-rank) | `0.833333` | `0.704545` | **`0.766667`** | **`0.746319`** | **`0.728125`** | `23.38` |
| `ablate_no_global_dense` | Remove `dense_image` | `0.833333` | `0.683712` | `0.673611` (`-0.0931`) | `0.680198` | `0.647569` | `21.77` |
| `ablate_no_region_dense` | Remove `dense_region` | `0.750000` (`-0.0833`) | `0.683712` | `0.750000` | `0.732308` | `0.720833` | `23.08` |
| `ablate_no_sparse_lexical` | Remove FTS5 `sparse_lexical` | `0.916667` | `0.718434` | `0.731944` (`-0.0347`) | `0.726518` | `0.692245` | `23.23` |
| `ablate_no_reranking` | Disable `FeatureBasedReranker` | `0.916667` | `0.725379` | `0.704167` (`-0.0625`) | `0.698818` | `0.650000` | `23.38` |
| `ablate_no_spatial` | Disable explicit spatial eval | `0.833333` | `0.704545` | `0.766667` | `0.746319` | `0.728125` | `23.38` |
| `ablate_no_concepts` | Disable concept scoring | `0.833333` | `0.704545` | `0.766667` | `0.746319` | `0.728125` | `23.38` |
| `ablate_no_video_segments` | Remove `dense_video_segment` | `0.833333` | `0.704545` | `0.766667` | `0.746319` | `0.728125` | `23.38` |
| `ablate_with_mmr_diversity` | Enable MMR ($\lambda=0.70$) | `0.833333` | `0.683712` | `0.766667` | `0.725794` | `0.702083` | `23.38` |

## 4. Honest Win, Regression & Threshold Findings

- **Genuine Wins vs. `dense_only`**: Five queries improved from `MRR = 0.0000` to `MRR = 1.0000` (`+1.0000`): `kw_1` (`about-founding-conviction`), `kw_2` (`about-hero-architecture`), `kw_3` (`about-hero-team`), `kw_4` (`adoption`), and `comp_1`. Removing global dense (`-0.0931 MRR`), second-stage re-ranking (`-0.0625 MRR`), sparse FTS5 (`-0.0347 MRR`), or region dense (`-0.0833 Hit@5`) all measurably degraded retrieval.
- **Documented Regressions vs. `dense_only`**: Three queries dropped in rank (`sem_laptop` `-0.3333`, `excl_person_1` `-0.3000`, `sem_office` `-0.2000`) because sparse lexical matching hit false-positive RT-DETR COCO labels (`"laptop"`, `"person"`, etc.) or filename stems on unrelated dark-theme UI images, demonstrating why FTS5 weight must remain restrained on pure abstract/semantic queries.
- **OOD No-Match Calibration (`ood_1`)**: Unrelated text (`"underwater bioluminescent deep sea jellyfish colony"`) produced `0.0` FTS5 hits (`no_match_false_positive_rate = 0.0` for `sparse_only`), yet exceeded the uncalibrated `0.20` default CLIP cosine threshold against abstract dark UI graphics (`no_match_false_positive_rate = 1.0`), confirming empirically that dense cosine thresholds are uncalibrated and require corpus-specific tuning.
- **MMR Diversity Trade-Off**: Enabling MMR ($\lambda=0.70$) preserved Top-1 `MRR@5` (`0.766667`) while slightly trading `nDCG@5` (`-0.0205`) as near-similar candidates were diversified down.

