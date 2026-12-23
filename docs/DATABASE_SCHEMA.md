# Database Schema & Migrations

## 1. Engine & Integrity Configuration

- **Engine**: Local SQLite (`storage/database/visual_search.db`) managed via SQLAlchemy 2.0.
- **Connection Pragmas** (applied on every connection in `backend/app/database/session.py`):
  - `PRAGMA foreign_keys = ON`
  - `PRAGMA busy_timeout = 5000`
  - `PRAGMA journal_mode = WAL` (file-backed DBs)
  - `PRAGMA synchronous = NORMAL`
- **Migrations**: Explicit schema migrations managed by Alembic (`alembic.ini`, `backend/migrations/`) with `render_as_batch=True` for SQLite compatibility.

## 2. Entity Relationship Diagram

```text
+------------------+       1:N       +-------------------+       N:1       +----------------+
|   media_assets   |◄────────────────|   dataset_assets  |────────────────►|    datasets    |
+------------------+                 +-------------------+                 +----------------+
| id (PK, UUID)    |                 | id (PK, UUID)     |                 | id (PK, UUID)  |
| sha256_hash (UQ) |                 | dataset_id (FK)   |                 | name (UQ)      |
| relative_path(UQ)|                 | media_asset_id(FK)|                 | dataset_type   |
| thumbnail_path   |                 | split             |                 | source_version |
| processing_status|                 | external_sample_id|                 | license_info   |
+--------+---------+                 +---------+---------+                 +----------------+
         │                                     │
         │ 1:N                                 │ 1:N (optional)
         ▼                                     ▼
+-----------------------------------------------+     +-----------------------+
|                media_captions                 |     |    processing_jobs    |
+-----------------------------------------------+     +-----------------------+
| id (PK, UUID)                                 |     | id (PK, UUID)         |
| media_asset_id (FK, CASCADE)                  |     | job_type, status      |
| dataset_asset_id (FK, nullable, CASCADE)      |     | item counters         |
| caption, language, source                     |     | error_summary         |
+-----------------------------------------------+     +-----------------------+

+------------------+       1:N       +-------------------+       N:1       +----------------+
|   media_assets   |◄────────────────|  media_embeddings |────────────────►|   ml_models    |
+------------------+                 +-------------------+                 +----------------+
| id (PK, UUID)    |                 | id (PK, UUID)     |                 | id (PK, UUID)  |
| sha256_hash (UQ) |                 | model_id (FK)     |                 | model_id/rev   |
+--------+---------+                 | relative_emb_path |                 | preproc_fp     |
         │                           | emb_checksum      |                 | tokenizer_fp   |
         │                           | source_sha256     |                 +--------+-------+
         │                           +---------+---------+                          │
         │                                     │                                    │
         │ 1:N                                 │ 1:N                                │ 1:N
         ▼                                     ▼                                    ▼
+-------------------------------------------------------------------+      +----------------+
|                       vector_index_entries                        |◄─────| vector_indexes |
+-------------------------------------------------------------------+ N:1  +----------------+
| vector_id (PK, INTEGER AUTOINCREMENT — collision-safe int64 ID)   |      | id (PK, UUID)  |
| index_id (FK, CASCADE)  | media_embedding_id (FK, CASCADE)        |      | index_name(UQ) |
| media_asset_id (FK)     | embedding_checksum | sync_state         |      | scope/dataset  |
+-------------------------------------------------------------------+      | backend/gen    |
                                                                           +----------------+
```

## 3. Table Definitions

### `media_assets`
Stores canonical deduplicated visual files:
- Identifiers & storage: `id` (UUID PK), `original_filename`, `stored_filename` (unique), `relative_storage_path` (unique), `thumbnail_path` (nullable).
- Format & integrity: `media_type` (`image`, `video`), `mime_type`, `file_extension`, `file_size_bytes` (`> 0`), `sha256_hash` (unique, indexed), `width` (`> 0`), `height` (`> 0`), `duration_ms` (nullable, `>= 0`).
- Provenance & lifecycle: `source_type`, `source_reference`, `processing_status` (`pending`, `processing`, `ready`, `failed`), `processing_error`, `created_at`, `updated_at`, `processed_at`.

### `datasets`
Registered dataset collections with `id`, `name` (unique), `description`, `source`, `source_version`, `license_information`, `dataset_type` (`local_folder`, `caption_manifest`, `mixed`, `custom`), `created_at`, `updated_at`.

### `dataset_assets`
Links `datasets` and `media_assets` with `ON DELETE CASCADE`, `external_sample_id`, `split` (`train`, `validation`, `test`, `unspecified`), and unique constraint `uq_dataset_assets_dataset_media_split (dataset_id, media_asset_id, split)` so identical assets can exist in multiple datasets or distinct splits without duplicating underlying storage.

### `media_captions`
Stores one or more captions per image (`media_asset_id` FK CASCADE, optional `dataset_asset_id` FK CASCADE), enforcing non-empty trimmed captions via check constraint.

### `processing_jobs`
Records bounded folder ingestion, manifest ingestion, integrity verification, and batch embedding jobs (`job_type`, `status`, `total_items`, `processed_items`, `successful_items`, `failed_items`, `skipped_items`, `error_summary`, timestamps).

### `ml_models` (Phase 03, Revision `0002_phase03_models_and_embeddings`)
Registers local model identities (`provider`, `model_identifier`, `model_revision`, `architecture`, `embedding_dimension`, `model_artifact_reference`, `model_configuration`, `preprocessing_fingerprint`, `tokenizer_fingerprint`) with uniqueness across `(provider, model_identifier, model_revision, preprocessing_fingerprint, tokenizer_fingerprint)`.

### `media_embeddings` (Phase 03, Revision `0002_phase03_models_and_embeddings`)
Stores versioned embedding metadata pointing to Float32 `.npy` files under `storage/embeddings/` (`media_asset_id` FK CASCADE, `model_id` FK CASCADE, `embedding_dimension`, `dtype`, `normalized`, `relative_embedding_path`, `source_sha256_hash`, `embedding_checksum`, `preprocessing_fingerprint`, `processing_status`, `processing_error`, `inference_device`, `inference_precision`, `generated_at`) with uniqueness on `(media_asset_id, model_id)`.

### `vector_indexes` (Phase 04–07, Revisions `0003`–`0005`)
Tracks model- and domain-isolated local vector indexes (`id`, `model_id` FK RESTRICT, `index_name` unique, `index_domain` `'image'`/`'region'`/`'video_frame'`/`'video_segment'` CHECK constrained, `scope_type` `global`/`dataset`, nullable `dataset_id` FK CASCADE, `backend_type` `faiss`/`numpy`, `index_type`, `similarity_metric`, `embedding_dimension`, `index_version`, `active_generation`, `vector_count`, `relative_index_path`, `index_checksum`, `manifest_checksum`, `status` `unbuilt`/`building`/`ready`/`stale`/`failed`/`corrupted`, timestamps, `error_summary`), plus partial unique indexes enforcing at most one global index per `(model_id, index_domain, backend_type)` and one dataset index per `(model_id, index_domain, dataset_id, backend_type)`.

### `vector_index_entries` (Phase 04–07, Revisions `0003`–`0005`)
Stores durable collision-free signed `int64` `vector_id` (`INTEGER PRIMARY KEY AUTOINCREMENT`) mappings across four mutually exclusive targets enforced by a 4-way XOR check constraint (`ck_vector_index_entries_valid_entry_target_domain`): image vectors (`media_embedding_id`), object region vectors (`region_embedding_id`, `region_id`), sampled video frame vectors (`video_frame_embedding_id`, `video_frame_id`), or pooled video segment vectors (`video_segment_embedding_id`, `video_segment_id`), each paired with `media_asset_id` (`ON DELETE CASCADE`), `embedding_checksum`, `sync_state` (`synced`/`pending`/`stale`/`removed`), and per-domain partial unique indexes.

### `detector_models` (Phase 05, Revision `0004_phase05_object_regions`)
Stores approved offline object detector provenance (`id`, `provider`, `model_identifier`, `model_revision`, `architecture`, `num_classes > 0`, `model_artifact_reference`, `weights_sha256`, JSON `model_configuration`, `preprocessing_fingerprint`, `license_name`, timestamps) with `UNIQUE (provider, model_identifier, model_revision, preprocessing_fingerprint, weights_sha256)`. Kept separate from `ml_models` because detectors do not declare a vector `embedding_dimension > 0`.

### `detection_runs` (Phase 05, Revision `0004_phase05_object_regions`)
Tracks per-asset object detection executions (`id`, `media_asset_id` FK CASCADE, `detector_model_id` FK RESTRICT, `source_media_checksum`, `detection_config_fingerprint`, `confidence_threshold`, `iou_threshold`, `max_detections`, `processing_status`, `detection_count`, `duration_ms`, `error_message`, `created_at`, `completed_at`), with partial unique index `ix_uq_detection_runs_ready_dedup` preventing duplicate ready detection runs for identical `(media_asset_id, detector_model_id, source_media_checksum, detection_config_fingerprint)`.

### `media_regions` (Phase 05, Revision `0004_phase05_object_regions`)
Stores canonical EXIF-corrected bounding boxes (`id`, `parent_media_asset_id` FK CASCADE, `detection_run_id` nullable FK CASCADE, `region_type` `'detected'`/`'manual'`, `class_id`, `class_label`, `confidence`, pixel `x1, y1, x2, y2`, normalized `[0,1]` `normalized_x1..y2`, `area_pixels > 0`, `source_width`, `source_height`, `region_fingerprint`, `created_at`) guarded by positive geometry & normalized box `CHECK` constraints.

### `region_embeddings` (Phase 05, Revision `0004_phase05_object_regions`)
Stores persisted CLIP embedding metadata for each region (`id`, `region_id` FK CASCADE, `model_id` FK CASCADE, `embedding_dimension > 0`, `dtype`, `normalized`, unique `relative_embedding_path`, `source_sha256_hash`, `embedding_checksum`, `preprocessing_fingerprint`, `crop_padding_ratio`, `processing_status`, `processing_error`, `inference_device`, `inference_precision`, timestamps), enforcing `UNIQUE (region_id, model_id)`.

### `video_metadata` (Phase 07, Revision `0005_phase07_video_search`)
Stores verified FFprobe stream and container attributes for ingested video assets (`id`, unique `media_asset_id` FK CASCADE, `duration_ms > 0`, display `width > 0` / `height > 0`, `video_codec`, `container_format`, `average_frame_rate`, `nominal_frame_rate`, `time_base`, `start_time_ms >= 0`, `has_audio`, `rotation`, `is_variable_frame_rate`, timestamps).

### `video_processing_runs` (Phase 07, Revision `0005_phase07_video_search`)
Tracks idempotent frame sampling and temporal segmentation runs (`id`, `media_asset_id` FK CASCADE, `source_checksum`, `sampling_strategy` `'uniform'`/`'scene_change'`, `sampling_config_fingerprint`, `sampling_interval_ms`, `maximum_frames >= 1`, `scene_threshold`, `segment_window_ms >= 500`, `segment_stride_ms >= 250`, `processing_status`, `total_frames`, `processed_frames`, `failed_frames`, `error_summary`, timestamps), with partial unique index `ix_uq_video_runs_ready_dedup` preventing duplicate ready runs for identical source videos and sampling configs.

### `video_frames` (Phase 07, Revision `0005_phase07_video_search`)
Records sampled frames (`id`, `media_asset_id` FK CASCADE, `processing_run_id` FK CASCADE, `frame_number >= 0`, `timestamp_ms >= 0`, `width > 0`, `height > 0`, `thumbnail_relative_path`, `frame_fingerprint`, `created_at`) enforcing unique `(processing_run_id, frame_number)` and `(processing_run_id, timestamp_ms)`.

### `video_frame_embeddings` (Phase 07, Revision `0005_phase07_video_search`)
Stores versioned Float32 CLIP embeddings (`storage/embeddings/video_frames/`) for sampled `video_frames` (`id`, `video_frame_id` FK CASCADE, `media_asset_id` FK CASCADE, `model_id` FK CASCADE, `embedding_dimension > 0`, `dtype`, `normalized`, unique `relative_embedding_path`, `source_sha256_hash`, `frame_fingerprint`, `embedding_checksum`, `preprocessing_fingerprint`, `processing_status`, `inference_device`, `inference_precision`, timestamps), enforcing `UNIQUE (video_frame_id, model_id)`.

### `video_segments` & `video_segment_embeddings` (Phase 07, Revision `0005_phase07_video_search`)
Stores overlapping sliding temporal windows (`id`, `media_asset_id`, `processing_run_id`, `segment_index`, `start_timestamp_ms`, `end_timestamp_ms >= start_timestamp_ms`, `segment_strategy` `'fixed_window'`, `frame_count >= 1`, `segment_fingerprint`) and their normalized mean-pooled CLIP segment vectors (`storage/embeddings/video_segments/`, `aggregation_strategy='mean_pool'`, `UNIQUE (video_segment_id, model_id, aggregation_strategy)`).

### `lexical_documents`, `lexical_index_state`, & `media_lexical_fts` (Phase 08, Revision `0006_phase08_lexical_fts5`)
- `lexical_documents`: Materialized per-asset metadata document (`id`, unique `media_asset_id` FK CASCADE, `media_type`, `original_filename`, `captions_text`, `detector_labels_text`, `dataset_names_text`, `video_metadata_text`, `user_descriptions_text`, `field_provenance_json`, `document_checksum`, nullable `fts_rowid`, `sync_status` `'synced'`/`'stale'`/`'pending'`, timestamps).
- `lexical_index_state`: Singleton `'default'` row tracking `backend_type` (`sqlite_fts5` / `python_bm25_fallback`), `tokenizer_name`, `status` (`unbuilt`/`ready`/`stale`/`corrupted`), `total_documents`, `field_weights_json`, `index_checksum`, `last_rebuilt_at`, `last_verified_at`, and `error_summary`.
- `media_lexical_fts`: Virtual SQLite FTS5 table (`USING fts5(media_asset_id UNINDEXED, original_filename, captions_text, detector_labels_text, dataset_names_text, video_metadata_text, user_descriptions_text, tokenize='unicode61 remove_diacritics 2')`) paired with trigger `tr_lexical_documents_after_delete` (`AFTER DELETE ON lexical_documents`) to guarantee automatic FTS cleanup on cascaded media deletion.

## 4. Migration Commands

```powershell
# Apply all pending migrations to local SQLite
alembic upgrade head

# Check current migration revision
alembic current

# Roll back last migration (development/testing)
alembic downgrade -1

# Generate a new migration in future phases
alembic revision --autogenerate -m "describe change"
```

