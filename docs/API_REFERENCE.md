# API Reference (OpenAPI `98` Operations)

The machine-readable OpenAPI schema generated directly from `backend.app.main:app` is stored at `docs/openapi.json` (`91` path templates, `98` HTTP operations). Interactive docs run locally at `http://127.0.0.1:8000/docs` and `/redoc`.

## 1. Standard Envelope

Every JSON endpoint (except raw binary/HTTP-range streaming on `/content` and `/thumbnail`) returns:

```json
{
  "success": true,
  "request_id": "string",
  "timestamp": "2026-12-23T06:30:00Z",
  "data": {}
}
```

## 2. Endpoint Inventory by Domain

### System & Dashboard
- `GET /health/live` — Fast process liveness probe.
- `GET /health/ready` — Storage + SQLite connectivity + `foreign_keys_enabled` readiness probe.
- `GET /v1/system/info` — Hardware profile, PyTorch build info, storage readiness, & worker queue config (`SystemInfoData`).
- `GET /v1/dashboard/summary` — Lightweight aggregate counts across media, embeddings, indexes, jobs, models, storage bytes, and training readiness **without loading CLIP or RT-DETR weights**.

### Media Library
- `GET /v1/media` — Paginated media library (`limit`, `offset`, `media_type`, `processing_status`, `source_type`, `dataset_id`, `search`, `sort_by` in `created_at|original_filename|file_size_bytes|width`, `sort_order` in `asc|desc`), returning `items`, `total`, `limit`, `offset`, `has_more`.
- `POST /v1/media/upload` — Single image upload (`201 Created`, SHA-256 deduplicated).
- `POST /v1/media/upload/batch` — Multi-file image/video batch upload (up to `max_upload_batch_files=10`, per-item success/duplicate/failure summary).
- `POST /v1/media/video/upload` — Single video upload (FFprobe container/stream validation).
- `GET /v1/media/{media_id}` — Detailed asset view (`MediaAssetDetailOut`).
- `GET /v1/media/{media_id}/status` — Processing breakdown across embedding, detection, video frames/segments, lexical index, and active vector domains.
- `POST /v1/media/{media_id}/captions` — Attach user/dataset caption (`201 Created`) and mark lexical index stale for sync.
- `POST /v1/media/{media_id}/process` — Execute or enqueue (`run_in_background=true` -> `202 Accepted`, `false` -> `200 OK`) idempotent processing stages (`generate_embedding`, `detect_objects`, `generate_region_embeddings`, `sample_video_frames`, `generate_video_embeddings`, `sync_indexes`, `create_missing_indexes`, `force`).
- `DELETE /v1/media/{media_id}` — Safe delete (`dataset_id` detach or `?force=true` full cascade + stale index marking).
- `GET /v1/media/{media_id}/content` — Media file stream supporting HTTP `Range` (`206 Partial Content` / `416`) for video scrubbing.
- `GET /v1/media/{media_id}/thumbnail` — JPEG preview thumbnail.

### Datasets
- `POST /v1/datasets` (`201`), `GET /v1/datasets`, `GET /v1/datasets/{dataset_id}`
- `PATCH /v1/datasets/{dataset_id}` — Partial metadata update (`name`, `description`, `source`, `source_version`, `license_information`, `dataset_type`).
- `DELETE /v1/datasets/{dataset_id}` — Deletes dataset & membership rows while **preserving** shared `media_assets`.
- `GET /v1/datasets/{dataset_id}/assets` — Dataset assets with split/status info.
- `POST /v1/datasets/{dataset_id}/ingest` — Local folder/manifest dataset ingestion.
- `POST /v1/datasets/{dataset_id}/media/{media_id}` / `DELETE /v1/datasets/{dataset_id}/media/{media_id}` — Attach or detach media asset membership.
- `POST /v1/datasets/{dataset_id}/process` — Run inline (`200`) or enqueue (`run_in_background=true` -> `202`) dataset-wide processing job.

### Processing Jobs
- `GET /v1/jobs` — Paginated job list (`status`, `job_type`, `media_asset_id`, `dataset_id`) plus `worker_max_concurrency` and `active_job_count`.
- `GET /v1/jobs/{job_id}` & `GET /v1/processing/jobs/{job_id}` — Inspect progress, stage, counters, result summary, and error summary.
- `POST /v1/jobs/{job_id}/cancel` — Cancel `queued` immediately or flag `running` for cooperative stage stop (`cancel_requested` -> `cancelled`).
- `POST /v1/jobs/{job_id}/retry` — Spawn linked child retry (`parent_job_id`) from `failed|cancelled|interrupted|completed_with_errors` job.

### Unified & Specialized Search + Indexes
- `POST /v1/search`, `POST /v1/search/upload`, `GET /v1/search/capabilities`, `GET /v1/search/profiles` — Unified discriminated search facade.
- `POST /v1/indexes`, `GET /v1/indexes`, `GET /v1/indexes/{index_id}`, `DELETE /v1/indexes/{index_id}`, `POST /v1/indexes/{index_id}/build|rebuild|sync|verify` — Vector index management across `image`, `region`, `video_frame`, `video_segment`.
- `POST /v1/search/text`, `/v1/search/image/{media_id}`, `/v1/search/image/upload` — Phase 04 semantic image endpoints.
- `GET /v1/detectors`, `POST /v1/media/{media_id}/detect`, `POST /v1/media/detect/batch`, `GET /v1/media/{media_id}/regions`, `GET /v1/regions/{region_id}`, `POST /v1/regions/{region_id}/embed`, `POST /v1/regions/embeddings/batch`, `POST /v1/search/objects/text`, `/v1/search/objects/region/{region_id}`, `/v1/search/objects/image/upload` — Phase 05 detection & object retrieval.
- `POST /v1/search/compositional/{image,region,upload,concepts,spatial}` — Phase 06 compositional & spatial endpoints.
- `POST /v1/media/{media_id}/video/process`, `GET /v1/media/{media_id}/video/{metadata,frames,segments}`, `GET /v1/video/frames/{frame_id}`, `/thumbnail`, `POST /v1/video/frames/embeddings/batch`, `POST /v1/search/video/{text,image,image/upload,frame/{frame_id},compositional,compositional/upload}` — Phase 07 video endpoints.
- `GET /v1/search/hybrid/profiles`, `POST /v1/search/hybrid/{text,image,compositional,video,compare}`, `GET /v1/search/lexical/status`, `POST /v1/search/lexical/{rebuild,verify}` — Phase 08 hybrid & FTS5 endpoints.

### Models, Embeddings, Training Readiness & Evaluation Insights (Read-Only)
- `GET /v1/models`, `GET /v1/models/status`, `GET /v1/models/default`, `GET /v1/models/adaptations`, `GET /v1/models/{model_id}` — Offline model status, default baseline vs promoted model, and adapted versions (including rejection provenance).
- `POST /v1/embeddings/{images/{media_id},text,batch,similarity}`, `GET /v1/embeddings/media/{media_id}` — Low-level CLIP embedding generation & similarity math.
- `GET /v1/training/readiness`, `GET /v1/training/experiments`, `GET /v1/training/experiments/{experiment_id}` — Inspect 13-point Training Readiness Gate and sanitized Phase 10 training/smoke logs (`vsa-train` CLI executes actual training).
- `GET /v1/evaluation/runs`, `GET /v1/evaluation/runs/{run_id}`, `GET /v1/evaluation/benchmarks` — Sanitized evaluation runs and saved benchmark files tagged explicitly with provenance (`real_workspace_and_heldout_evaluation`, `synthetic_training_smoke_test`, `synthetic_algorithm_test`, `local_benchmark`).

