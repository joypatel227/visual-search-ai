# Unified Search API (`POST /v1/search` & `/v1/search/upload`)

## 1. Purpose

The Unified Search API (`backend/app/modules/search/unified_router.py` & `unified_service.py`) gives frontend and CLI callers a single typed facade over all Phase 04–09 retrieval engines (`SemanticSearchService`, `CompositionalSearchService`, `VideoSearchService`, `HybridSearchService`, and `LexicalIndexService`) while preserving all existing specialized endpoints (`/v1/search/text`, `/v1/search/objects/*`, `/v1/search/compositional/*`, `/v1/search/video/*`, `/v1/search/hybrid/*`).

## 2. Mode × Target Compatibility Matrix

| Mode | Valid Targets | Description |
|---|---|---|
| `semantic` | `image`, `region`, `video`, `video_frame`, `video_segment`, `all` | Dense normalized cosine similarity via CLIP ViT-B/32 (`all` delegates to dense-only hybrid channels) |
| `lexical` | `image`, `video`, `all` | SQLite FTS5 BM25 (or pure-Python BM25 fallback) over filenames, captions, dataset names, & video metadata (no visual inputs) |
| `hybrid` | `image`, `region`, `video`, `video_frame`, `video_segment`, `all` | Multi-channel dense + sparse FTS5 rank fusion (`weighted_rrf` default) + explainable feature re-ranking + optional MMR |
| `object` | `image`, `region` | RT-DETR crop region search; accepts query text, `reference_media_id`, `reference_region_id`, or uploaded crop (`group_by_parent_image` optional) |
| `compositional` | `image`, `region`, `video`, `video_frame`, `video_segment`, `all` | Weighted embedding fusion, text-difference vector arithmetic, positive/negative concept scoring, & image+text video retrieval |
| `spatial` | `image`, `region`, `all` | Explicit 2D bounding-box geometry constraints (`left_of`, `right_of`, `above`, `below`, `near`, `overlapping`, `inside`) |
| `video` | `video`, `video_frame`, `video_segment` | Frame-level (`max_frame`, `top_k_mean`, `segment`) or segment-pooled CLIP video retrieval with localized timestamp spans |
| `auto` | `image`, `region`, `video`, `video_frame`, `video_segment`, `all` | Deterministic rule-based router (`ml/retrieval/query_analysis`) resolving concrete mode & recording `fallback_reasons` |

Invalid combinations (such as `mode="lexical"` with `reference_media_id`, or `mode="object"` with `target="video"`) raise HTTP `422` (`invalid_search_combination`). Mismatched `model_id` relative to active vector indexes raises HTTP `422` (`model_index_mismatch`).

## 3. Deterministic `auto` Routing Rules

When `mode="auto"`:

1. `target` in `{"video", "video_frame", "video_segment"}` -> resolves to `mode="video"`.
2. Explicit `spatial_constraints` or `analyze_query().detected_intent == "spatial"` -> resolves to `mode="spatial"`.
3. Combined visual + `query`, or any `positive_concepts` / `negative_concepts` / `source_description` -> resolves to `mode="compositional"`.
4. `target == "region"` or `reference_region_id` set -> resolves to `mode="object"`, `target="region"`.
5. `reference_frame_id` set -> resolves to `mode="video"`, `target="video_frame"`.
6. Visual-only input without `query` -> resolves to `mode="semantic"`.
7. `target == "all"` -> resolves to `mode="hybrid"`.
8. Text query with `lexical_index` populated (`total_documents > 0` and no `min_score`) -> resolves to `mode="hybrid"`; otherwise falls back cleanly to `mode="semantic"`.

No external LLM is invoked; all routing rules and `query_interpretation` fields are deterministic and auditably returned.

## 4. Profiles & Capabilities Endpoints

- `GET /v1/search/capabilities`: Reports `supported_modes`, `supported_targets`, `valid_mode_target_matrix`, active `vector_backend_active` (`"numpy"`), `faiss_available` (`false`), `lexical_backend_active` (`"sqlite_fts5"`), `indexed_vectors_by_domain`, `ready_indexes_by_domain`, `default_model_identifier`, `default_model_revision`, `active_model_source`, and scientific `limitations`.
- `GET /v1/search/profiles`: Lists `phase09_validated_hybrid` (marked `validated_default`: `detector_label_weight=0.0`, `sparse_channel_weight=0.30`, `rrf_k=60`) alongside Phase 08 heuristic profiles.

## 5. Discriminated Response Contract

`UnifiedSearchResponseData` carries:
- `requested_mode`, `resolved_mode`, `requested_target`, `resolved_target`, `applied_strategy`, `profile_applied`, `fallback_reasons`
- `query_interpretation`, `candidate_counts`, `result_count`, `execution_timing_ms`, `warnings`, `applied_filters`
- `score_semantics`: Explicit notice that cosine similarities, BM25 scores, RRF ranks, and re-ranking totals are **uncalibrated ranking signals, not probabilities**
- `results`: Discriminated on `result_type`:
  - `"image"` (`UnifiedImageResultOut`): Common media metadata, `thumbnail_url`, `content_url`, `ranking_score`, `score_type`, `component_scores`, `explanation`
  - `"region"` (`UnifiedObjectResultOut`): Adds `region_id`, `object_class`, `detection_confidence`, `bbox_xyxy` (pixel coords in canonical orientation), `normalized_bbox_xyxy`, `source_width`, `source_height`
  - `"video"` / `"video_frame"` / `"video_segment"` (`UnifiedVideoResultOut`): Adds `video_id`, `frame_id`, `segment_id`, `start_timestamp_ms`, `end_timestamp_ms`, `representative_timestamp_ms`, `frame_thumbnail_url`, `playback_url` (`/v1/media/{id}/content#t=...`), `estimated_temporal_boundaries`

