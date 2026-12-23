# Hybrid Retrieval Architecture

## 1. Overview & Motivation

Single-channel semantic retrieval (CLIP ViT-B/32 inner product over global images, object crops, or video frames) excels at cross-modal visual concepts, yet struggles on:
- Exact identifiers and filenames (e.g., `hero-tablet-video.mp4`, `crimson_banner_hero.png`)
- Exact rare tokens or dataset tags recorded in captions/metadata
- Queries combining multi-domain evidence across images, cropped regions, and video scenes
- Hard constraints (`exclude_class_labels`, `media_type`, `dataset_id`, temporal bounds, or mandatory 2D spatial layout)

Phase 08 adds a unified, strictly local, explainable multi-stage pipeline in [`hybrid_service.py`](file:///D:/Shriyu/visual-search-ai/backend/app/modules/search/hybrid_service.py) orchestrating dense vector search, SQLite FTS5 BM25 sparse search, hard constraint filtering, rank/score fusion, heuristic second-stage re-ranking, duplicate suppression, optional MMR diversification, and uncalibrated confidence diagnostics.

## 2. Pipeline Execution Flow

```text
User Query (text / image / compositional / video)
  │
  ├─► Stage 0: Deterministic Query Analysis (no LLM, rule-based)
  │       └─► intent, lexical terms/phrases, COCO aliases, profile selection
  │
  ├─► Stage 1A: Multi-Domain Dense Retrieval (image, region, video_frame, video_segment)
  │       └─► Exact SQLite subset filtering + max-per-parent aggregation (no count inflation)
  │
  ├─► Stage 1B: Sparse Lexical Retrieval (SQLite FTS5 BM25 or pure-Python BM25 fallback)
  │       └─► Weighted BM25 over verified filename, captions, COCO labels, datasets, video meta
  │
  ├─► Stage 2: Hard Constraint Filtering (BEFORE fusion & BEFORE re-ranking)
  │       └─► media_type, dataset/split, image_format, exclude_class_labels, optional strict spatial
  │
  ├─► Stage 3: Stage-1 Fusion (RRF, Weighted RRF, or Weighted Score Fusion)
  │
  ├─► Stage 4: Second-Stage Explainable Heuristic Re-Ranking (`FeatureBasedReranker`)
  │       └─► Observed-only feature availability masks + weighted linear score + rank deltas
  │
  ├─► Stage 5: Deduplication (SHA-256 + optional cosine near-dup) & Optional MMR Diversity
  │
  └─► Stage 6: Heuristic Confidence & Optional No-Match Threshold Gate
```

## 3. Parent-Level Multi-Domain Aggregation Rules

When fusing evidence across heterogeneous granularities (`MediaRegion`, `VideoFrame`, `VideoSegment`, `MediaAsset`), Phase 08 enforces **no count inflation**:
- An image with 10 detected object regions receives the score and rank of its **best matching region** (plus region ID provenance in `matched_region_ids`), never summing scores across regions.
- A video with 30 matching sampled frames receives its peak frame score alongside merged contiguous temporal intervals (`localized_intervals` via `group_matching_frames_into_intervals`), never multiplying relevance by video length or frame count.

## 4. API & CLI Entry Points

- `GET /v1/search/hybrid/profiles` — Inspect all 8 deterministic ranking profiles
- `POST /v1/search/hybrid/text` — Multi-domain dense + sparse text query
- `POST /v1/search/hybrid/image` — Reference media hybrid search with optional lexical cue
- `POST /v1/search/hybrid/compositional` — Image/region/frame + text + concepts + spatial constraints
- `POST /v1/search/hybrid/video` — Video frames + pooled segments + video metadata sparse search
- `POST /v1/search/hybrid/compare` — Side-by-side 7-strategy comparison
- `GET /v1/search/lexical/status`, `POST /v1/search/lexical/rebuild`, `POST /v1/search/lexical/verify` — FTS5 index lifecycle
- CLI: `vsa-hybrid` (`pipelines.hybrid.cli:main`)

## 5. Honest Scope & Limitations

- Fusion, profile, and re-ranking weights are explicit heuristic configurations, not learned parameters trained on relevance click logs.
- No external neural cross-encoder or reranker LLM was downloaded or installed (`C:\` free space `< 0.5 GiB` safety gate).
- Re-ranking operates strictly on Stage-1 candidates (`hybrid_rerank_candidate_limit = 60` default) and cannot recover items absent from all candidate channels.
- Hard constraints execute before Stage-2 re-ranking so disqualified media can never be reintroduced via score boosts.

