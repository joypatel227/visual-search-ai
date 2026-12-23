# API Error Codes & Troubleshooting Reference

All backend errors return `ErrorResponse` (`success: false`, `request_id`, `timestamp`, `error: {code, message, details}`) without host paths or stack traces.

| HTTP | Error Code (`error.code`) | Trigger & Remediation |
|---|---|---|
| `400` | *(TrustedHostMiddleware HTML/text)* | Untrusted HTTP `Host` header. Ensure requests target `127.0.0.1:8000` or `localhost:8000`. |
| `404` | `not_found` | Missing media, dataset, region, video frame, vector index, job, model, or run ID. |
| `409` | `conflict` | Resource state conflict (e.g., deleting shared media without `?force=true` or dataset_id). |
| `409` | `duplicate_job_conflict` | Equivalent background job with identical `request_fingerprint` is already `queued`/`running`/`cancel_requested`. Poll `details.existing_job_id`. |
| `409` | `job_already_terminal` | `/cancel` called on an already `completed`, `cancelled`, `failed`, or `interrupted` job. |
| `409` | `job_not_retryable` | `/retry` attempted on a job currently `queued`, `running`, or `completed`. |
| `409` | `index_not_ready` | Vector index unbuilt/failed or lexical index unbuilt/stale without `allow_stale=true`. Run sync/build or set `create_missing_indexes=true`. |
| `413` | `payload_too_large` | JSON payload exceeds `max_json_request_bytes` (`2 MiB`) or uploaded image/video exceeds configured upload limit. |
| `415` | `unsupported_media_type` | Extension or decoded bitstream is not a supported image (`JPEG|PNG|WebP`) or video (`MP4|MOV|WebM|MKV`). |
| `416` | `http_416` | Invalid HTTP `Range` byte offset on `/v1/media/{media_id}/content`. |
| `422` | `validation_error` | Pydantic request validation error (invalid query range, empty search input, oversized `top_k`). |
| `422` | `invalid_search_combination` | Incompatible `UnifiedSearchRequest` `(mode, target)` or inputs (e.g. `lexical` + visual reference, `object` + `video`, `spatial` with no query or constraints). |
| `422` | `model_index_mismatch` | Requested `model_id` differs from the active vector index's `model_id`. Create/select matching index. |
| `500` | `index_corrupted` | Saved `.npy`/`.meta` index checksum or vector count mismatch SQLite metadata. Rebuild via `/v1/indexes/{id}/rebuild`. |
| `500` | `inference_error` / `internal_server_error` | Unexpected ML inference failure or unhandled error; inspect `storage/logs/backend.log` by `request_id`. |
| `503` | `model_artifacts_missing` | Offline CLIP/RT-DETR files absent under `storage/models/`. Verify model downloads offline. |
| `503` | `vector_backend_unavailable` | Explicitly requested `faiss` backend when `faiss-cpu` is not installed. Use `numpy` or `auto`. |
| `503` | `resource_exhausted` | Background job queue full (`job_max_queue_size=32`) or worker shutting down. Wait for active jobs to finish. |
| `503` | `database_error` / `service_unavailable` | SQLite connectivity failure during `/health/ready`. |

