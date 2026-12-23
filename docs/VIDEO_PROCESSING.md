# Video Processing Architecture (Phase 07)

## Overview
Visual Search AI extends local media ingestion to support local video files (`.mp4`, `.mov`, `.webm`, `.mkv`) without cloud dependencies, hosted video processors, or Docker. All inspection, extraction, thumbnail generation, and file cleanup execute locally on D-drive storage using discovered `ffmpeg` and `ffprobe` executables.

## Local Toolchain & Subprocess Security (`ml/video/ffmpeg.py`)
- **Executable Discovery**: `resolve_ffmpeg_toolchain()` locates `ffmpeg` and `ffprobe` via explicit configured overrides (`FFMPEG_EXECUTABLE_OVERRIDE`, `FFPROBE_EXECUTABLE_OVERRIDE`) or system `PATH`. Missing tools raise `VideoToolUnavailableError`.
- **No Shell Execution**: Every subprocess call uses `shell=False` with explicit argument lists, bounded stdout/stderr buffers (`512 KiB`), and hard subprocess timeouts (`FFPROBE_TIMEOUT_SECONDS=20`, `FFMPEG_TIMEOUT_SECONDS=60`).
- **Local Filesystem Enforcement**: `validate_local_video_path()` rejects null bytes, leading `-` argument flags, and URI schemes (`http:`, `https:`, `rtsp:`, `rtmp:`, `pipe:`, `concat:`, `subfile:`, `data:`, `file:`). Both `ffprobe` and `ffmpeg` are invoked with `-protocol_whitelist file` prior to `-i` so libavformat cannot follow embedded network manifests or non-local protocols.

## FFprobe Validation & Metadata Extraction
Before ingesting any uploaded or local video:
1. Bounded upload streaming / local copy computes SHA-256 into `storage/videos/.tmp/` and enforces `MAX_VIDEO_UPLOAD_SIZE_BYTES` (default `104,857,600` bytes / 100 MiB).
2. `probe_video_file()` verifies `format_name` matches the expected container family (`mp4`/`mov` via `mov,mp4,m4a,3gp,3g2,mj2`; `webm`/`mkv` via `matroska,webm`), preventing disguised containers.
3. Requires at least one active non-`attached_pic` video stream, positive display dimensions within `MAX_VIDEO_WIDTH` (3840) and `MAX_VIDEO_HEIGHT` (2160), finite positive duration (`<= MAX_VIDEO_DURATION_MS`, 30 min default), audio stream presence (`has_audio`), `time_base`, `start_time_ms`, fractional rates (`avg_frame_rate`, `r_frame_rate`), rotation angle, and VFR detection (`is_variable_frame_rate`).
4. Rotational display-matrix side data (`±90`, `±270`) adjusts stored canonical display width and height cleanly.

## Frame Sampling Strategies (`ml/video/sampling.py`)
- **Uniform Timestamp Sampling (Baseline)**: Default interval `2000 ms` (`DEFAULT_VIDEO_SAMPLING_INTERVAL_MS`), capped at `DEFAULT_VIDEO_MAX_FRAMES=60` (hard ceiling `HARD_MAX_VIDEO_FRAMES=300`), optionally bounded by `[start_ms, end_ms]`. Extracted with FFmpeg `select` + `showinfo` + `-fps_mode vfr` so real decoded presentation timestamps (`pts_time`) are captured rather than blindly assuming constant frame rate.
- **Scene-Change Sampling (Optional)**: Uses FFmpeg `select='gt(scene, threshold)'` (`DEFAULT_VIDEO_SCENE_THRESHOLD=0.30`) seeded by the first valid frame, providing an independently measurable alternative when content cuts rapidly or stays static for long stretches.

## Bounded Storage & Zero-Orphan Policy
- Original videos remain untouched in `storage/videos/<media_id>.<ext>`.
- Cover thumbnails and per-frame thumbnails are saved atomically as compressed WEBP/JPEG under `storage/thumbnails/` and `storage/thumbnails/video_frames/<media_id>/<run_id>/`.
- Full-resolution intermediate PNG frames exist only inside temporary `storage/videos/.tmp/extract_<run_id>/` during processing and are removed immediately inside a `finally:` block.

