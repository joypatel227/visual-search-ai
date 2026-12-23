# Media & Dataset Processing Pipeline

## 1. Stage-Wise Idempotent Orchestrator

`MediaProcessingOrchestrator` (`backend/app/modules/jobs/orchestrator.py`) provides deterministic, resumable stage execution shared by synchronous requests (`run_in_background=false`) and durable background worker jobs (`run_in_background=true` via `LocalJobManager`).

### Image Asset Stages (`media_type == "image"`)
1. **`image_embedding` (progress `20%`)**: Encodes image via lazy offline `CLIPMultimodalEncoder` (`openai/clip-vit-base-patch32`), skips recomputation if matching active embedding exists (`reused=True`) unless `force=true`.
2. **`object_detection` (progress `50%`, optional `detect_objects=true`)**: Runs offline `RT-DETR R18vd` detection, extracting bounded COCO regions inside `media_regions`. Reuses prior detections when unchanged unless `force=true`.
3. **`region_embeddings` (progress `75%`, optional `generate_region_embeddings=true`)**: On-demand EXIF-RGB cropping via canonical XYXY boxes and CLIP encoding saved to `storage/embeddings/regions/`.
4. **`index_synchronization` (progress `90%`, when `sync_indexes=true`)**: Incrementally builds or synchronizes `image` (and `region` when requested) `VectorIndex` generations (`create_missing_indexes=true` auto-initializes default global indexes when none exist) and incrementally updates SQLite FTS5 `media_lexical_fts`.

### Video Asset Stages (`media_type == "video"`)
1. **`video_processing_and_embedding` (progress `45%`)**: Uses local FFprobe/FFmpeg (`ml/video/`) for safe rotation-aware uniform frame sampling, thumbnail creation (`storage/thumbnails/video_frames/`), temporary extracted frame cleanup, frame CLIP encoding, and sliding-window mean-pooled segment embeddings (`video_frame`, `video_segment`).
2. **`video_index_synchronization` (progress `90%`, when `sync_indexes=true`)**: Builds or synchronizes `video_frame` and `video_segment` vector indexes (creating default global indexes if `create_missing_indexes=true`) and updates lexical documents.

## 2. Dataset Batch Processing (`process_dataset`)

When `POST /v1/datasets/{dataset_id}/process` runs:
- Queries ready `MediaAsset` rows attached to the dataset (bounded by `max_assets`, default page size cap).
- Processes assets sequentially under `ml_inference_lock` so RAM spikes stay bounded (~`1.0–1.1 GB` peak RSS).
- Per-asset exceptions are captured (`failed_items += 1`, appended to `errors`), allowing remaining dataset assets to complete cleanly with final job status `completed_with_errors`.
- Synchronizes domain vector indexes and FTS5 lexical index once at stage completion rather than rebuilding after every individual asset.

## 3. Cooperative Cancellation Hooks

Between every stage (`_check_cancel`) and between every asset in `process_dataset`, the orchestrator checks database state (`cancel_requested` / `cancelled`). If cancellation was requested, `JobCancelledError` aborts cleanly at stage boundaries without leaving partial index corruptions.

## 4. Per-Media Status Inspection

`GET /v1/media/{media_id}/status` returns real-time completion booleans and counts without scanning files unnecessarily:
- `file_processing_status`, `embedding_ready`, `embedding_count`
- `detection_ready`, `region_count`
- `video_processed`, `video_frame_count`, `video_segment_count`
- `lexical_indexed`, `indexed_domains` (domains where ready index entries currently include this media asset), `stale_index_count`

