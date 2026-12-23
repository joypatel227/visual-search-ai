# Frontend API Client, Types & Error Contracts

## 1. OpenAPI Synchronization (`docs/openapi.json`)

Every TypeScript interface in [`frontend/src/types/api.ts`](../frontend/src/types/api.ts) maps 1:1 to `docs/openapi.json` (`91` path templates, `98` operations):
- `SuccessEnvelope<T>` & `ErrorEnvelope` (`request_id`, `timestamp`, `error.{code,message,details}`)
- Discriminated `UnifiedSearchResultOut` union on `result_type`: `"image" | "region" | "video" | "video_frame" | "video_segment"`
- Dataset enum alignment: `DatasetCreateRequest.dataset_type` accepts strictly `"custom" | "local_folder" | "caption_manifest" | "mixed"` (`DatasetSplitType`: `"train" | "validation" | "test" | "unspecified"`)
- Video metadata alignment: `VideoMetadataOut.average_frame_rate` & `nominal_frame_rate` typed safely as `string | number | null` and parsed by `formatFrameRate()` (`"4/1" -> "4.00"`, `"30000/1001" -> "29.97"`) because FFprobe persists rational strings.

## 2. Fetch Wrapper & Security Guards (`frontend/src/lib/api/client.ts`)

- **Loopback Enforcement**: `isLocalApiBaseUrl()` permits solely `127.0.0.1`, `localhost`, or `::1` over `http:`/`https:`, rejecting remote destinations in Settings (`localStorage` key `vsa_api_base_url`).
- **Credentials Policy**: Requests pass `credentials: "omit"` matching backend CORS configuration (`allow_credentials=False`).
- **Progress-Aware Multipart Uploads**: `uploadFormDataWithProgress()` uses `XMLHttpRequest` (`xhr.upload.onprogress`) plus `AbortSignal` support for cancelable image/video/batch uploads while preserving structured `ErrorEnvelope` parsing on non-2xx responses.
- **Media URL Resolution**: `resolveMediaUrl()` maps backend relative paths (`/v1/media/{id}/thumbnail`, `/content`) onto the active loopback base URL.

## 3. Typed Error Mapping (`frontend/src/lib/errors/apiError.ts`)

`ApiClientError` captures `{ status, code, requestId, details, isNetworkError, isAborted }`. `formatApiErrorMessage()` translates operational codes into clear recovery actions:

| Backend / Client Error Code | Actionable Recovery Guidance |
|---|---|
| `index_not_ready` | Directs user to `/indexes` to sync/build, or toggle `Allow stale` in Search Options |
| `index_corrupted` | Prompts running `Verify` or `Rebuild` on `/indexes` |
| `duplicate_job_conflict` | Explains identical queued/running job is active under `Processing Jobs` |
| `invalid_search_combination` | Prompts choosing a compatible `(mode, target, reference)` tuple |
| `model_artifacts_missing` | Directs checking offline files under `storage/models/` |
| `resource_exhausted` | Notes worker queue cap (`32`) is full and suggests waiting |
| `network_offline` | Reports backend unreachability at `http://127.0.0.1:8000` with `Reconnect` action |

Every rendered `ErrorBanner` prints `request_id` (`X-Request-ID`) when available for direct correlation with `storage/logs/backend.log`.

