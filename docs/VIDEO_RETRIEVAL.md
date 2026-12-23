# Video Semantic Retrieval Architecture (Phase 07)

## Isolated Retrieval Domains (`vector_indexes`)
Vector search maintains strict separation across four isolated `index_domain` values backed by `NumpyExactIndex` (and optional `FAISSFlatIP` where installed):
- `image`: Global image assets (`media_embeddings`)
- `region`: Detected/manual object crops (`region_embeddings`)
- `video_frame`: Sampled video frames (`video_frame_embeddings`)
- `video_segment`: Mean-pooled temporal video windows (`video_segment_embeddings`)

`VectorIndexEntry` enforces a 4-way XOR SQLite check constraint (`ck_vector_index_entries_valid_entry_target_domain`) ensuring no image or object vector can appear inside video frame or segment queries, and no frame or segment vector can leak into image search.

## Supported Video Search Modalities
All search modes validate model provenance (`video_frame` and `video_segment` indexes must share identical `model_id` during combined search), enforce pre-search exact SQL metadata/timestamp filtering (`IndexRepository.find_eligible_video_frame_vector_ids` & `find_eligible_video_segment_vector_ids`), and emit component scores, playback URLs, and thumbnails:
1. **Text-to-Video (`POST /v1/search/video/text`)**: Encodes natural-language query with CLIP text encoder; supports `video_frame`, `video_segment`, and `combined` domains.
2. **Indexed Image-to-Video (`POST /v1/search/video/image`)**: Uses an existing indexed `MediaAsset` (`image`) embedding to locate matching videos and timestamps.
3. **Uploaded Image-to-Video (`POST /v1/search/video/image/upload`)**: Streams a temporary query image, validates & encodes it, searches video frames/segments, and immediately unlinks the temp file.
4. **Frame-to-Frame (`POST /v1/search/video/frame/{frame_id}`)**: Uses a `VideoFrame` embedding with explicit `exclude_query_frame` and `exclude_same_video` controls.
5. **Compositional Video Search (`POST /v1/search/video/compositional` & `/compositional/upload`)**: Applies weighted multimodal fusion $q = \text{normalize}(\alpha v + \beta t)$ via `compose_weighted_embedding()` from Phase 06 using an image, frame, or uploaded query image combined with text modification.

## Video-Level Score Aggregation Strategies
Matching frames are aggregated per parent video cleanly in `ml/video/temporal.py`:
- `max_frame`: Maximum similarity score across matching frames (high sensitivity to brief key moments).
- `top_k_mean`: Mean similarity over the top-$K$ (`VIDEO_TOP_K_FRAME_AGG=3`) matching frames (reduces single-frame noise).
- `mean_frame`: Mean over all matching frames above `min_score`.
- `segment`: Maximum similarity across pooled temporal window embeddings (`video_segment`).
- `combined`: Equal blend `0.5 * top_k_frame_score + 0.5 * best_segment_score` when both domains are indexed (falling back cleanly to available domain scores while exposing each component transparently).

## Deletion Sync & HTTP Byte-Range Playback
- Deleting a video via `DELETE /v1/media/{media_id}` cascades cleanly across metadata, runs, frames, segments, embeddings, removes stored `.mp4`/`.webm`, cover thumbnail, frame thumbnails, and `.npy` vectors from disk, and marks affected `video_frame`/`video_segment` `vector_indexes` as `status='stale'` so subsequent `sync` cleanly purges deleted entries.
- `GET /v1/media/{media_id}/content` supports single HTTP byte-range headers (`206 Partial Content`, `Content-Range`, `Accept-Ranges: bytes`, `416` on invalid ranges) alongside `#t=<start>,<end>` timestamp fragment hints in search responses.

