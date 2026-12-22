# Media Ingestion & Preprocessing Pipeline

## 1. Pipeline Overview

Phase 02 implements a strictly local, bounded-memory pipeline converting uploaded or dataset-sourced image files into validated, deduplicated, standardized, and traceable media assets without modifying original visual sources.

```text
Input (HTTP Multipart Upload OR Local File Path)
  │
  ├─► 1. Pre-checks (filename sanitization, extension allowlist, declared MIME)
  ├─► 2. Bounded Streaming Staging (1 MB chunks -> storage/images/.tmp/ + SHA-256 + byte cap)
  ├─► 3. Deep Content Verification (Pillow header probe -> pixel bomb guard -> full decode -> EXIF)
  ├─► 4. Exact Deduplication (SQLite lookup by sha256_hash + IntegrityError race recovery)
  │      ├─► Duplicate ready asset found -> remove temp file, attach dataset/captions
  │      └─► New or failed asset -> promote atomically to storage/images/<uuid>.<ext>
  ├─► 5. Thumbnail Generation (EXIF transpose, RGBA->RGB composite, aspect-fit <= 384px, no upscale)
  └─► 6. Atomic Persistence (processing_status: pending -> processing -> ready | failed)
```

## 2. File Validation Rules

Implemented in [validation.py](file:///d:/Shriyu/visual-search-ai/backend/app/modules/media/validation.py) and [image.py](file:///d:/Shriyu/visual-search-ai/ml/preprocessing/image.py):
- **Supported Formats**: `JPEG` (`.jpg`, `.jpeg`, `image/jpeg`), `PNG` (`.png`, `image/png`), `WEBP` (`.webp`, `image/webp`).
- **Reserved Formats**: Video extensions (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`) are explicitly rejected with `415 Unsupported Media Type` as reserved for Phase 07.
- **Anti-Spoofing**: Extension, declared MIME type (when provided), and actual Pillow-decoded format must all agree.
- **Safety Limits**:
  - Empty (`0 byte`) files are rejected (`422`).
  - Uploads exceeding `MAX_UPLOAD_SIZE_BYTES` (default `25 MiB`) abort streaming immediately (`413`).
  - Images exceeding `MAX_IMAGE_PIXELS` (default `50,000,000`) or `MAX_IMAGE_DIMENSION` (`16384`) or raising `DecompressionBombWarning` / `DecompressionBombError` are rejected before full pixel materialization (`422`).
  - Truncated or corrupted payloads (`LOAD_TRUNCATED_IMAGES = False`, `verify()` + `load()`) are rejected (`422`).
  - Filename traversal (`../`, `C:\...`, null bytes) is stripped via `sanitize_filename()`.

## 3. Exact Duplicate Detection

- Uses streaming chunked **SHA-256** (`compute_sha256_file` and streaming upload hashing).
- Before promoting a staged file, `MediaService` queries `media_assets.sha256_hash` (unique index).
- Identical bytes reuse the existing `MediaAsset` record and stored image/thumbnail without duplicating disk storage, while creating independent `DatasetAsset` memberships and `MediaCaption` records when applicable.
- Concurrent identical writes hitting SQLite `IntegrityError` roll back, remove temporary files, and return the winning asset cleanly.
- Exact SHA-256 deduplication is intentionally distinct from perceptual similarity hashing (deferred to future phases).

## 4. Image Preprocessing & Thumbnail Strategy

### Model-Agnostic Preprocessing (`ml/preprocessing/image.py`)
- Preserves original files untouched in `storage/images/`.
- Stores upright (EXIF-corrected) original dimensions in `media_assets`.
- Supports `decode_and_verify_image`, `convert_image_to_rgb` (handling grayscale `"L"`, `"P"`, and `"RGBA"`/`"LA"` compositing onto configurable `rgba_background`), `resize_preserve_aspect` (`contain` and `cover`), `center_crop_image`, and `image_to_numpy` (`HWC`/`CHW`, optional `[0,1]` rescaling, optional `mean`/`std`).
- **Future Model Integration (Phases 03–05)**: Global resizing (e.g. `224x224`) and model-specific mean/std normalization (CLIP vs. SigLIP vs. YOLO) are intentionally NOT applied during ingestion; each future encoder will instantiate its own `ImagePreprocessingConfig`.

### Thumbnail Generation (`ml/preprocessing/thumbnail.py`)
- Generates lightweight `WEBP` (or `JPEG`) previews up to `THUMBNAIL_MAX_WIDTH x THUMBNAIL_MAX_HEIGHT` (`384x384` default, quality `85`).
- Applies EXIF orientation correction, flattens alpha onto `RGBA_BACKGROUND_COLOR`, preserves aspect ratio via `LANCZOS`, and never upscales images smaller than the target bounds.
- Persists atomically via `.tmp_` sibling files + `os.replace`.

## 5. Processing Lifecycle & Failure Cleanup

- Valid transitions: `pending -> processing -> ready | failed`, `failed -> processing`.
- An asset is marked `ready` (and `processed_at` populated) only after original storage, thumbnail generation, and database persistence all succeed.
- If thumbnail generation or commit fails, temporary and promoted artifacts are deleted immediately and the transaction rolls back so no orphaned disk files remain.

## 6. API Usage Examples

Start the local server (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`) and ensure migrations are applied (`alembic upgrade head`).

```powershell
# Upload an image
curl.exe -X POST http://127.0.0.1:8000/v1/media/upload -F "file=@sample.jpg;type=image/jpeg"

# List paginated ready images
curl.exe "http://127.0.0.1:8000/v1/media?media_type=image&processing_status=ready&limit=20&offset=0"

# Register a dataset and ingest a subfolder inside datasets/
curl.exe -X POST http://127.0.0.1:8000/v1/datasets -H "Content-Type: application/json" -d "{\"name\":\"dev-samples\",\"dataset_type\":\"local_folder\"}"
curl.exe -X POST http://127.0.0.1:8000/v1/datasets/<dataset_id>/ingest -H "Content-Type: application/json" -d "{\"mode\":\"folder\",\"relative_path\":\"raw/dev_samples\",\"split\":\"train\",\"max_samples\":100}"

# Inspect dataset statistics, assets, and job status
curl.exe http://127.0.0.1:8000/v1/datasets/<dataset_id>
curl.exe "http://127.0.0.1:8000/v1/datasets/<dataset_id>/assets?split=train"
curl.exe http://127.0.0.1:8000/v1/processing/jobs/<job_id>
```

## 7. CLI Usage Examples

Both CLI commands and API endpoints invoke `DatasetIngestionService` (`pipelines/ingestion/dataset_service.py`):

```powershell
# Ingest 50-100 images from a local directory
python -m pipelines.ingestion.cli ingest-folder --dataset-name dev-local --path D:\path\to\images --split train --max-samples 100

# Ingest a JSON or JSONL caption manifest
python -m pipelines.ingestion.cli ingest-manifest --dataset-name dev-captions --manifest datasets\raw\dev\manifest.jsonl

# View computed dataset statistics
python -m pipelines.ingestion.cli stats --dataset-name dev-captions

# Report failed records or errors from a job
python -m pipelines.ingestion.cli failures

# Verify stored media files on disk against SHA-256 and Pillow decoding
python -m pipelines.ingestion.cli verify
```

## 8. Storage Requirements & Data Limitations

- **Current Host Headroom**: `C:\` has `< 1 GB` free and `D:\` has `~10 GB` free. Keep development datasets compact (e.g., 50–100 local images) until additional disk space is freed.
- **Data Limitations**: Phase 02 provides ingestion infrastructure and synthetic unit-test fixtures only; no real-world benchmark datasets are preloaded or fabricated.

