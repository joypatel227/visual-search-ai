# Retrieval Subsystem Architecture

## 1. Layered Design

The Phase 04 retrieval subsystem cleanly separates mathematical array operations, relational metadata orchestration, HTTP schemas, and offline CLI tooling:

```text
  API (backend/app/modules/search/router.py)      CLI (pipelines/indexing/search_cli.py)
                     │                                           │
                     └───────────────────┬───────────────────────┘
                                         ▼
              Orchestration & Pipelines (pipelines/indexing/index_pipeline.py)
                ├── VectorIndexService (backend/app/modules/search/index_service.py)
                ├── SemanticSearchService (backend/app/modules/search/search_service.py)
                └── IndexRepository (backend/app/modules/search/repository.py)
                                         │
                     ┌───────────────────┴───────────────────────┐
                     ▼                                           ▼
      Vector Index Backends (ml/retrieval/)         SQLite State (vector_indexes,
        ├── VectorIndexBackend (base.py)            vector_index_entries, ml_models,
        ├── NumpyExactIndex (numpy_backend.py)      media_embeddings, media_assets)
        ├── FaissFlatIPIndex (faiss_backend.py)
        ├── LoadedIndexRegistry (factory.py)
        └── Vector Validation (validation.py)
```

## 2. Memory & Concurrency Control

- **Lazy Singleton Encoder (`EncoderRegistry`)**: Reuses a single loaded CLIP instance per FastAPI process; upload search and JSON searches run via worker threads (`def` FastAPI handlers or `anyio.to_thread.run_sync`) so CLIP inference never blocks the asyncio event loop.
- **Bounded Loaded Index Cache (`LoadedIndexRegistry`)**: LRU-bounded to `MAX_LOADED_INDEXES = 4` active index backends in RAM and keyed by `(index_id, active_generation)` so generation swaps immediately serve fresh vectors without lock tearing.
- **Per-Index Thread Locks (`get_index_lock(index_id)`)**: Serializes `build`, `sync`, `rebuild`, `verify`, and cold artifact loads while preserving generation directories on failure.
- **In-Memory Footprint Awareness**: `estimate_index_memory_bytes(N, D) = N * (D * 4 + 16)` estimates exact RAM usage before build activation, bounding collection loading via `INDEX_BUILD_BATCH_SIZE = 128` cursor pagination.

## 3. Synchronization & Deletion Guarantees

- Mutations in `MediaService.delete_media()`, `MediaService.ingest_local_file()` (dataset additions), and `EmbeddingService.persist_encoded_vector()` mark impacted `ready` indexes as `stale` (and modified embeddings' `VectorIndexEntry.sync_state` as `stale`) inside the mutating DB transaction.
- During `sync_index()`, the service detects:
  1. **Added embeddings**: Ready embeddings for `(model_id, dataset_id)` with no `VectorIndexEntry`.
  2. **Updated embeddings**: Entries whose `embedding_checksum` no longer matches `MediaEmbedding.embedding_checksum` or are marked `stale`.
  3. **Removed entries**: Entries whose asset/embedding was deleted or left the scoped dataset.
- Synchronization builds the updated vector backend cleanly and activates a new immutable generation (`gen_XXXX_<hex>`), never overwriting the active on-disk generation in place.

## 4. Scalability Roadmap (Future Phases)

- **Exact -> Approximate Transition**: When local image/region collections grow above $50\text{k–}100\text{k}$ vectors, approximate indexes (`IndexIVFFlat`, `IndexHNSWFlat`, `IndexIVFPQ`) can implement the identical `VectorIndexBackend` interface without altering SQLite schemas, `VectorIndexService`, or API contracts.
- **Upcoming Extensions**: Phase 05 introduces object/region embeddings linked via bounding boxes (`object_detections`), Phase 07 adds video segment embeddings, and Phase 08 layers BM25/metadata + cross-encoder/fusion reranking over first-stage dense Top-K candidates.

