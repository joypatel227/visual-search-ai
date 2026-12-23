# Video Frame & Segment Embeddings (Phase 07)

## Single-Encoder Local Design
Video indexing reuses the already cached offline `openai/clip-vit-base-patch32` vision-language encoder (`512`-dimensional Float32 L2-normalized embedding space, pinned revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) without installing additional video models and **without** loading `RT-DETR` during video indexing.

## Frame Encoding Pipeline (`backend/app/modules/video/service.py`)
1. Extracted sampled frames are prepared via `convert_image_to_rgb()` (using the shared Phase 02 EXIF/RGBA background policy) and fingerprinted (`compute_frame_fingerprint()` from source video SHA-256, `timestamp_ms`, resolution, and RGB byte digest).
2. CLIP image inference runs in `torch.inference_mode()` with gradients disabled under bounded CPU batch sizes (`VIDEO_FRAME_BATCH_SIZE=4`, keeping peak RAM safely within Windows headroom).
3. Resulting Float32 vectors are L2-normalized, verified finite, checksummed (`SHA-256` over little-endian `<f4` bytes), and atomically written via `save_embedding_npy(..., allow_pickle=False)` to:
   - `storage/embeddings/video_frames/<model_id>/<frame_id>.npy`
4. Batch re-encoding (`POST /v1/video/frames/embeddings/batch`) or single on-demand encoding (`encode_single_frame_on_demand`) recovers frames directly from stored video at `frame.timestamp_ms` via piped PNG decoding if staging frames were already cleaned up.

## Temporal Segment Pooling (`ml/video/temporal.py`)
Frames within a `VideoProcessingRun` are grouped into overlapping sliding windows (`DEFAULT_VIDEO_SEGMENT_WINDOW_MS=10000`, `DEFAULT_VIDEO_SEGMENT_STRIDE_MS=5000`, handling short videos and partial tail segments inclusively). For normalized member frame vectors $v_1, \dots, v_n$ inside a window:

$$\text{segment\_embedding} = \text{normalize}\left(\frac{1}{n}\sum_{i=1}^{n} v_i\right)$$

`pool_frame_embeddings_mean()` verifies non-empty input, matching dimensions, finite values, and non-zero pooled norm (`> 1e-6`), persists `.npy` vectors under:
- `storage/embeddings/video_segments/<model_id>/<segment_id>.npy`

and links each vector to `video_segment_embeddings` (`aggregation_strategy='mean_pool'`).

## Scope & Scientific Boundaries
- Frame-level CLIP embeddings understand static keyframe visual semantics well, while mean-pooled segments provide a compact semantic summary across multi-second windows.
- **Limitation**: Mean pooling discards temporal frame ordering (`[frame A then frame B]` produces the exact same pooled vector as `[frame B then frame A]`) and does not perform motion or temporal action recognition (unlike future extensions such as X-CLIP, VideoCLIP, or InternVideo).

