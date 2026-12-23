# Semantic Visual Search Workflows & API Guide

## 1. Supported Retrieval Modalities (Phase 04)

All semantic queries run **strictly offline** once local model weights and vector index generations are prepared:

1. **Text-to-Image Search (`POST /v1/search/text` / `vsa-search search-text`)**
   - Encodes a natural language prompt using the target index's pinned model (`MLModel` tokenizer & CLIP text projection) with explicit context-length validation (`max_context_tokens=77`, optional `truncate=True` reporting truncation counts cleanly — text queries are never persisted by default).
   - Computes exact inner-product similarity against compatible L2-normalized image embeddings.
2. **Image-to-Image Search (`POST /v1/search/image/{media_id}` / `vsa-search search-image`)**
   - Resolves an existing library `MediaAsset`, reuses its valid `.npy` embedding if checksum/hash match (or encodes on demand when `generate_embedding_if_missing=True`), excludes the query asset itself by default (`exclude_query_media=True`, overridable for self-retrieval verification), and retrieves visually/semantically aligned neighbors.
3. **Uploaded Temporary Query Image Search (`POST /v1/search/image/upload` / `vsa-search search-upload`)**
   - Applies Phase 02 decompression-bomb, magic-byte decoded format (`JPEG`/`PNG`/`WebP`), pixel limit, EXIF orientation, and RGB policies to a streamed temporary upload.
   - Encodes the query image in a worker thread without creating any `MediaAsset` / `MediaEmbedding` rows or retaining any permanent image file (`temp_path.unlink(missing_ok=True)` in `finally`).
   - Route registration note: `/v1/search/image/upload` is registered explicitly before `/v1/search/image/{media_id}` so `"upload"` is never parsed as a `{media_id}`.

## 2. Exact Metadata Filtering Strategy

Supported SQLite filters (`SearchFiltersIn`) use strictly parameterized SQLAlchemy queries:
- `dataset_id`, `split` (`train` / `validation` / `test` / `unspecified`)
- `media_type`, `image_format`, `source_type`
- `min_width`, `max_width`, `min_height`, `max_height`
- `created_after`, `created_before`

**How exactness is guaranteed**: Rather than using fixed candidate overfetch followed by post-filtering (which can miss true Top-K matches within small filtered subsets), `SemanticSearchService` queries `vector_index_entries` joined to `media_assets` / `dataset_assets` for the exact eligible `vector_id` set `S` and executes inner-product search **restricted directly to `S`** (`exact_filtering: true`).

## 3. Top-K Ranking & Edge Cases

- Default `top_k = 10`, bounded maximum `max_top_k = 100` (configurable via `.env`).
- Optional `min_score` filter within `[-1.0, 1.0]`.
- Deterministic ranking: descending cosine similarity, then ascending `vector_id` tie-breaker (`(-score, vector_id)`).
- Empty indexes or filters matching zero records cleanly return `returned_count: 0, results: []`.
- Stale indexes reject queries with HTTP `409 Conflict` (`index_not_ready`) unless `allow_stale=True` is supplied, in which case SQLite eligible-ID resolution still guarantees deleted media assets never appear in results.

## 4. Endpoints Reference

### Index Lifecycle (`/v1/indexes`)
- `GET /v1/indexes`: List indexes (`model_id`, `dataset_id`, `status` optional filters).
- `POST /v1/indexes`: Register a new global or dataset-scoped index.
- `GET /v1/indexes/{index_id}`: Inspect generation, checksums, and vector count.
- `POST /v1/indexes/{index_id}/build`: Build active generation from ready embeddings (recorded in `processing_jobs`).
- `POST /v1/indexes/{index_id}/sync`: Incrementally reconcile new, regenerated, and deleted embeddings.
- `POST /v1/indexes/{index_id}/rebuild`: Clean full reconstruction (also recovers interrupted `building` / `corrupted` indexes).
- `POST /v1/indexes/{index_id}/verify`: Verify `manifest.json`, artifact SHA-256, dimension, and DB mapping consistency.
- `DELETE /v1/indexes/{index_id}`: Delete index rows and disk generation directory.

### Search (`/v1/search`)
- `POST /v1/search/text`
- `POST /v1/search/image/upload`
- `POST /v1/search/image/{media_id}`

## 5. CLI Usage (`vsa-search`)

```powershell
python -m pipelines.indexing.search_cli list-indexes
python -m pipelines.indexing.search_cli create-index --name global_clip --scope-type global
python -m pipelines.indexing.search_cli build-index --index global_clip
python -m pipelines.indexing.search_cli verify-index --index global_clip
python -m pipelines.indexing.search_cli search-text --query "modern building surrounded by trees" --top-k 5
python -m pipelines.indexing.search_cli search-image --media-id <UUID> --top-k 5
python -m pipelines.indexing.search_cli search-upload --image-path D:\path\query.jpg --top-k 5
python -m pipelines.indexing.search_cli sync-index --index global_clip
python -m pipelines.indexing.search_cli benchmark --sizes 100,1000,10000 --backends numpy,faiss
python -m pipelines.indexing.search_cli evaluate --manifest D:\path\eval.json --index global_clip --top-k 5
```

