# Frontend Integration Guide (Next.js + TypeScript)

This contract documents every REST, upload, pagination, job-polling, coordinate, timestamp, and error rule required to build the Phase 12 Next.js frontend against `http://127.0.0.1:8000` using `docs/openapi.json`.

## 1. Local Connection & OpenAPI Codegen

- **API Base URL**: `http://127.0.0.1:8000` (CORS enabled for `http://localhost:3000` and `http://127.0.0.1:3000`; `credentials: "omit"`).
- **Schema Source**: Generate typed clients directly from [`docs/openapi.json`](openapi.json) (`91` paths, `98` operations) or live `http://127.0.0.1:8000/openapi.json`.
- **Request Correlation**: Every response returns `X-Request-ID` in headers and `request_id` in the JSON body; surface `request_id` in UI error toasts for backend log correlation.

## 2. TypeScript Envelope & Discriminated Result Types

```ts
export interface ApiSuccessEnvelope<T> {
  success: true;
  request_id: string;
  timestamp: string;
  data: T;
}

export interface ApiErrorEnvelope {
  success: false;
  request_id: string;
  timestamp: string;
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

export type UnifiedResultType =
  | "image"
  | "region"
  | "video"
  | "video_frame"
  | "video_segment";

export interface UnifiedBaseHit {
  result_id: string;
  parent_media_id: string;
  rank: number;
  display_title: string;
  media_type: "image" | "video";
  thumbnail_url: string | null;
  content_url: string;
  playback_url: string | null;
  retrieval_strategy: string;
  model_id: string | null;
  model_identifier: string | null;
  model_revision: string | null;
  index_id: string | null;
  index_name: string | null;
  index_generation: string | null;
  ranking_score: number;
  score_type: string;
  component_scores: Record<string, number | null>;
  explanation: Record<string, unknown> | null;
  metadata: Record<string, unknown>;
}

export interface UnifiedImageHit extends UnifiedBaseHit {
  result_type: "image";
}

export interface UnifiedRegionHit extends UnifiedBaseHit {
  result_type: "region";
  region_id: string;
  object_class: string;
  detection_confidence: number | null;
  bbox_xyxy: [number, number, number, number];
  normalized_bbox_xyxy: [number, number, number, number];
  source_width: number;
  source_height: number;
}

export interface UnifiedVideoHit extends UnifiedBaseHit {
  result_type: "video" | "video_frame" | "video_segment";
  video_id: string;
  frame_id: string | null;
  segment_id: string | null;
  start_timestamp_ms: number | null;
  end_timestamp_ms: number | null;
  representative_timestamp_ms: number | null;
  frame_thumbnail_url: string | null;
  estimated_temporal_boundaries: boolean;
}

export type UnifiedSearchHit =
  | UnifiedImageHit
  | UnifiedRegionHit
  | UnifiedVideoHit;
```

## 3. Search Integration Flows

1. **Capabilities Discovery on Load**: Call `GET /v1/search/capabilities` and `GET /v1/search/profiles` once at UI mount (never loads ML weights) to disable unsupported `(mode, target)` pairs and populate dataset/index/profile selectors. Default profile is `phase09_validated_hybrid`.
2. **Text / Reference / Compositional / Spatial / Video Search**: `POST /v1/search` with JSON `UnifiedSearchRequest` (`mode` in `semantic|lexical|hybrid|object|compositional|spatial|video|auto`, `target` in `image|region|video|video_frame|video_segment|all`).
3. **Uploaded Reference Image + Optional Crop**: `POST /v1/search/upload` (`multipart/form-data`) sending `file`, `mode`, `target`, optional `query`, optional `crop_x1,crop_y1,crop_x2,crop_y2`, and JSON-stringified `positive_concepts_json`, `negative_concepts_json`, `exclude_class_labels_json`, `spatial_constraints_json`. Uploaded query images are analyzed transiently and deleted immediately.

## 4. Media Upload, Pagination & Processing Polling

- **Single Upload**: `POST /v1/media/upload` (`201 Created`, field `file`, optional `dataset_id`, `split`, `caption`). Returns `data.asset` + `data.is_duplicate`.
- **Video Upload**: `POST /v1/media/video/upload` (MP4/MOV/WebM/MKV).
- **Batch Upload**: `POST /v1/media/upload/batch` with repeated `files` (max `10` per batch; inspect `items[].status`, `asset`, `error`).
- **Library Pagination**: `GET /v1/media?limit=50&offset=0&search=...&sort_by=created_at&sort_order=desc`. Advance pages while `data.has_more === true`.
- **Async Processing & Polling**: Call `POST /v1/media/{id}/process` or `POST /v1/datasets/{id}/process` with `run_in_background: true`. Expect `202 Accepted` (`media/{id}/process`) or `200 OK` (`datasets/{id}/process`) containing `job_id`/`id`. Poll `GET /v1/jobs/{job_id}` every `1000–1500 ms` until `status` enters terminal set `{completed, completed_with_errors, failed, cancelled, interrupted}`. Offer Cancel (`POST /v1/jobs/{id}/cancel`) for active jobs and Retry (`POST /v1/jobs/{id}/retry`) for retryable terminal jobs.

## 5. Rendering URLs, Bounding Boxes, Video Scrubbing & Scores

- **Asset & Thumbnail URLs**: Prefix relative API URLs (`/v1/media/{id}/thumbnail`, `/v1/media/{id}/content`, `/v1/video/frames/{frame_id}/thumbnail`) directly onto `http://127.0.0.1:8000`. Wait for `<video>` seeking via HTTP `Range` support natively on `content_url` and `playback_url` (`#t=start_sec,end_sec`).
- **Bounding Box Overlay**: Overlay `<svg>` or canvas rectangles over images using `normalized_bbox_xyxy` (`[x1, y1, x2, y2]` in `[0, 1]`) or pixel `bbox_xyxy` relative to `source_width × source_height` (canonical EXIF-corrected orientation).
- **Score Display Rule**: Display `ranking_score` with `score_type` label (`cosine_similarity`, `fts5_bm25_negated`, `weighted_rrf`, `composite_rerank`). **Never render raw scores as `% match` or probabilities.**
- **Provenance Badges**: Always display `provenance_classification` returned by `/v1/evaluation/runs`, `/v1/evaluation/benchmarks`, and `/v1/training/experiments` so real evaluations, synthetic benchmarks, and smoke tests are never conflated.

