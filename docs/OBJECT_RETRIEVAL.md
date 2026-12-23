# Object-Level & Region-Based Semantic Retrieval (Phase 05)

## 1. Domain Isolation Between Image & Region Indexes

Phase 05 extends the Phase 04 `VectorIndex` infrastructure (`backend/app/modules/search/`) with strict domain isolation (`index_domain = "image" | "region"`):

- Global scene vectors (`MediaEmbedding`) can **only** be indexed inside `index_domain="image"` indexes.
- Object crop vectors (`RegionEmbedding`) can **only** be indexed inside `index_domain="region"` indexes.
- SQLite `vector_index_entries` enforces mutual exclusivity at the database schema level via `ck_vector_index_entries_valid_entry_target_domain` (`(media_embedding_id) XOR (region_embedding_id, region_id)`) with collision-free `AUTOINCREMENT` signed `int64` `vector_id` keys.
- All Phase 04 lifecycle guarantees apply identically to region indexes: versioned generation directories (`gen_0001_...`), SHA-256 artifact/manifest checksums, corruption detection (`500 IndexCorruptionError`), stale-index gating (`409 IndexNotReadyError` unless `allow_stale=True`), incremental deletion sync, and clean rebuild recovery.
- Backend resolution follows the Phase 04 Resource Safety Gate: `"auto"` resolves cleanly to `"numpy"` (`NumpyExactIndex`, exact FloatIP cosine similarity) because `faiss-cpu` is not installed in the C:-constrained environment; `FaissFlatIPIndex` remains supported when `faiss` is present.

## 2. Supported Object Search Modes

### A. Natural-Language Text-to-Region Search
`POST /v1/search/objects/text` | CLI `python -m pipelines.indexing.object_cli search-objects --query "..."`
1. Rejects empty queries and enforces CLIP `max_position_embeddings` (`77` tokens) truncation policy (errors unless `truncate=True`).
2. Encodes the query via matching CLIP text encoder and validates L2-normalized Float32 query geometry.
3. Evaluates optional SQLite metadata + object filters cleanly (`exact_filtering: true`) and computes exact inner product (`cosine_ip`) over eligible region vectors.

### B. Existing Region-to-Region Similarity Search
`POST /v1/search/objects/region/{region_id}` | CLI `python -m pipelines.indexing.object_cli search-region --region-id ...`
- Reuses an existing `ready` `RegionEmbedding` (or computes one on demand when `generate_embedding_if_missing=True`), excludes the query region by default (`exclude_query_region=True`), and optionally excludes sibling regions from the same parent asset (`exclude_parent_media=True`).

### C. Temporary Uploaded Query Image & Crop Search
`POST /v1/search/objects/image/upload` (`multipart/form-data`)
- Accepts an uploaded image file plus optional **all-or-none** pixel crop box (`crop_x1, crop_y1, crop_x2, crop_y2`). Partial crop fields or out-of-bounds/inverted coordinates raise `422 ValidationAppError`.
- Stages the upload temporarily, cleans up the temporary file in `finally:`, creates zero permanent `MediaAsset`/`MediaRegion` database rows, and encodes the full image or validated crop for object retrieval.

## 3. Grouping Modes & Exact Filtering

- **`group_by_parent_image=False` (`top_k_target="regions"`)**: Ranks individual object regions strictly by descending `(similarity_score, -vector_id)`. Multiple boxes from the same parent image can appear separately.
- **`group_by_parent_image=True` (`top_k_target="parent_images"`)**: Scans all eligible filtered regions, groups hits by `parent_media_id`, scores each parent image using its highest-scoring matching region (`max_similarity_score`), returns up to `top_k` unique parent images deterministically, and attaches every matched child region inside `matched_regions`.
- **Exact Object & Media Filters (`ObjectSearchFiltersIn`)**:
  - `class_label` (case-insensitive COCO class name, e.g., `"cup"`, `"laptop"`)
  - `min_confidence` (`0.0..1.0`), `min_area_pixels` (`> 0`), `region_type` (`"detected" | "manual"`)
  - All Phase 04 parent media filters (`dataset_id`, `split`, `media_type`, `image_format`, `source_type`, `min_width`, `max_width`, `min_height`, `max_height`, `created_after`, `created_before`).

> [!NOTE]
> `detector_confidence` indicates closed-vocabulary detector box confidence, while `similarity_score` is uncalibrated CLIP cosine similarity (`dot(u, v)`). Neither score represents a calibrated probability of relevance.

## 4. Runnable Local CLI Commands (Windows PowerShell)

```powershell
# 1. Inspect local approved detector artifacts
python -m pipelines.indexing.object_cli check-detectors

# 2. Detect objects across a dataset (limit optional)
python -m pipelines.indexing.object_cli detect-batch --limit 50

# 3. Generate CLIP embeddings for stored regions
python -m pipelines.indexing.object_cli embed-regions-batch --batch-size 8

# 4. Build or synchronize the region vector index
python -m pipelines.indexing.object_cli build-region-index --name default_region_clip_vit_b32 --backend auto
python -m pipelines.indexing.object_cli sync-region-index --index default_region_clip_vit_b32

# 5. Search object regions with text (ungrouped or grouped by parent image)
python -m pipelines.indexing.object_cli search-objects --query "a small ceramic cup on a desk" --class-label cup --top-k 5
python -m pipelines.indexing.object_cli search-objects --query "a silver laptop" --group-by-parent --top-k 5

# 6. Region-to-region search
python -m pipelines.indexing.object_cli search-region --region-id <REGION_UUID> --exclude-parent-media --top-k 5
```

