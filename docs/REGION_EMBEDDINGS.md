# Region Extraction & Semantic Embeddings (Phase 05)

## 1. On-Demand Canonical Region Cropping (`ml/detection/regions.py`)

To avoid duplicating large numbers of raw image crop JPEGs/PNGs on disk, `visual-search-ai` stores exact geometric coordinates in SQLite (`media_regions`) and extracts crops deterministically in memory from the original asset during encoding:

1. **Asset & Integrity Verification**: Resolves the parent `MediaAsset` relative path cleanly under `storage/images/`, verifies `processing_status == "ready"`, and ensures parent media presence on disk.
2. **EXIF Orientation & RGB Policy**: Decodes the source image via `decode_and_verify_image(..., apply_exif_transpose=True)` with `max_image_pixels` decompression-bomb checks and converts RGBA/grayscale inputs into RGB using `rgba_background_color`.
3. **Configurable Context Padding**: `apply_context_padding()` optionally expands the canonical XYXY box symmetrically by `region_context_padding_ratio` (default `0.05`, bounded within `[0.0, 0.5]`) and clips to `(0, 0, source_width, source_height)`.
4. **Canonical Fingerprint**: `compute_region_fingerprint()` hashes `(media_sha256_hash, region_type, class_id, normalized class_label, rounded x1/y1/x2/y2, image_width, image_height)` into a stable 64-char SHA-256 identity.

## 2. CLIP ViT-B/32 Region Embedding Pipeline

Detected regions are encoded independently of whole-scene embeddings using the cached Phase 03 multimodal encoder:

- **Encoder**: `openai/clip-vit-base-patch32` (revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`).
- **Vector Contract**: `512`-dimensional `Float32`, L2-normalized (`||v||_2 == 1.0`), finite-checked via [ml/embeddings/math.py](file:///D:/Shriyu/visual-search-ai/ml/embeddings/math.py).
- **Storage Isolation**:
  - Whole-image embeddings remain at `storage/embeddings/<model_id>/<media_id>.npy` tracked in `media_embeddings`.
  - Object-region embeddings live at `storage/embeddings/regions/<model_id>/<region_id>.npy` tracked in `region_embeddings`.
- **Integrity & Serialization**: Saved atomically using [ml/embeddings/storage.py](file:///D:/Shriyu/visual-search-ai/ml/embeddings/storage.py) (`np.save` + flush + `allow_pickle=False`), recording `embedding_checksum` (SHA-256 of `.npy` bytes), `source_sha256_hash` (parent image hash), `preprocessing_fingerprint`, `crop_padding_ratio`, `inference_device`, and `inference_precision`.

## 3. Bounded Batch Execution & Cascade Cleanup

- **Bounded Batches**: `POST /v1/regions/embeddings/batch` (`BatchRegionEmbeddingRequest`) restricts `batch_size` to `1..32` (default `region_embedding_batch_size=8`) and records a `ProcessingJob` (`region_embedding_generation`) with `newly_generated`, `skipped_existing`, and `failed_items` counts. Re-running without `regenerate=True` skips existing `ready` vectors whose `source_sha256_hash` and `preprocessing_fingerprint` still match.
- **Deletion Synchronization**: Deleting a parent `MediaAsset` (`DELETE /v1/media/{media_id}`) deletes all associated `MediaEmbedding` and `RegionEmbedding` `.npy` files on disk, cascades `DetectionRun` -> `MediaRegion` -> `RegionEmbedding` -> `VectorIndexEntry` rows in SQLite, and marks both affected `image` and `region` `VectorIndex` rows `stale` so deleted regions can never silently remain searchable.

