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
```

## 3. Table Definitions

### `media_assets`
Stores canonical deduplicated visual files:
- Identifiers & storage: `id` (UUID PK), `original_filename`, `stored_filename` (unique), `relative_storage_path` (unique), `thumbnail_path` (nullable).
- Format & integrity: `media_type` (`image`, `video` reserved), `mime_type`, `file_extension`, `file_size_bytes` (`> 0`), `sha256_hash` (unique, indexed), `width` (`> 0`), `height` (`> 0`), `duration_ms` (nullable, `>= 0`).
- Provenance & lifecycle: `source_type`, `source_reference`, `processing_status` (`pending`, `processing`, `ready`, `failed`), `processing_error`, `created_at`, `updated_at`, `processed_at`.

### `datasets`
Registered dataset collections with `id`, `name` (unique), `description`, `source`, `source_version`, `license_information`, `dataset_type` (`local_folder`, `caption_manifest`, `mixed`, `custom`), `created_at`, `updated_at`.

### `dataset_assets`
Links `datasets` and `media_assets` with `ON DELETE CASCADE`, `external_sample_id`, `split` (`train`, `validation`, `test`, `unspecified`), and unique constraint `uq_dataset_assets_dataset_media_split (dataset_id, media_asset_id, split)` so identical assets can exist in multiple datasets or distinct splits without duplicating underlying storage.

### `media_captions`
Stores one or more captions per image (`media_asset_id` FK CASCADE, optional `dataset_asset_id` FK CASCADE), enforcing non-empty trimmed captions via check constraint.

### `processing_jobs`
Records bounded folder ingestion, manifest ingestion, and integrity verification jobs (`job_type`, `status`, `total_items`, `processed_items`, `successful_items`, `failed_items`, `skipped_items`, `error_summary`, timestamps).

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

