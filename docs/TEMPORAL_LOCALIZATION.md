# Temporal Localization & Segment Grouping (Phase 07)

## Frame Grouping Pipeline (`ml/video/temporal.py`)
Given ranked matching frames for a candidate video (passing exact metadata filters and `similarity_score >= min_score`):
1. Observations are sorted chronologically by `(timestamp_ms, frame_number, frame_id)`.
2. Optional centered moving-average smoothing (`smooth_frame_scores(window_size)`) stabilizes localized confidence peaks without mutating raw per-frame cosine similarities.
3. Consecutive matches within `max_gap_ms` (`VIDEO_TEMPORAL_MAX_GAP_MS=3000`) are merged into a contiguous `TemporalIntervalMatch`:
   - `start_timestamp_ms`: first frame timestamp in cluster
   - `end_timestamp_ms`: last frame timestamp in cluster
   - `peak_timestamp_ms`: timestamp of highest raw-similarity frame inside the cluster
   - `frame_count`, `max_similarity`, `mean_similarity`, `smoothed_peak_similarity`
4. Clusters with fewer than `min_interval_frames` (`VIDEO_TEMPORAL_MIN_FRAMES=1`) are discarded.
5. Optional 1D temporal Non-Maximum Suppression (`temporal_nms_iou`, default `0.50`) suppresses overlapping lower-scoring intervals using exact 1D temporal IoU:

$$\text{tIoU}([s_1, e_1], [s_2, e_2]) = \frac{\max(0, \min(e_1, e_2) - \max(s_1, s_2))}{\max(e_1, e_2) - \min(s_1, s_2)}$$

Point intervals ($s_1=e_1$ and $s_2=e_2$) evaluate cleanly to `1.0` when identical and `0.0` otherwise.

## Window-Based vs Dynamic Interval Localization
- **Fixed Overlapping Window Segments (`VideoSegment`)**: Built at processing time (`window=10s, stride=5s`) for fast coarse vector search (`video_segment` index) when collections grow larger. Because boundaries follow fixed time steps, localization granularity equals stride/window width.
- **Frame-Grouped Dynamic Intervals (`group_matching_frames_into_intervals`)**: Formed dynamically at query time from high-scoring sampled frames, adapting cleanly to arbitrary clip start/end times bounded only by the configured sampling interval (`interval_ms`).

## Known Trade-offs
- Wider sampling intervals reduce CPU inference time and `.npy` storage but widen boundary Mean Absolute Error ($\approx \pm \text{interval\_ms}/2$).
- Single-pass `scene_change` sampling snaps intervals tightly to editorial cuts when cuts occur, though smooth continuous panning without sharp scene cuts still relies on `uniform` sampling.

