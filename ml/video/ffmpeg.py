"""Safe local-only FFmpeg and FFprobe discovery, validation, metadata, and extraction."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.video.sampling import VideoSamplingConfig

ALLOWED_VIDEO_EXTENSION_TO_CONTAINER: dict[str, str] = {
    ".mp4": "mp4",
    ".mov": "mov",
    ".webm": "webm",
    ".mkv": "mkv",
}

ALLOWED_VIDEO_MIME_TO_CONTAINERS: dict[str, set[str]] = {
    "video/mp4": {"mp4"},
    "video/quicktime": {"mov"},
    "video/webm": {"webm"},
    "video/x-matroska": {"mkv"},
    "video/mkv": {"mkv"},
    "application/x-matroska": {"mkv"},
}

CONTAINER_TO_CANONICAL_MIME: dict[str, str] = {
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "webm": "video/webm",
    "mkv": "video/x-matroska",
}

CONTAINER_TO_DEMUXER_TOKENS: dict[str, set[str]] = {
    "mp4": {"mp4", "mov"},
    "mov": {"mov", "mp4"},
    "webm": {"webm", "matroska"},
    "mkv": {"matroska", "webm"},
}

_DISALLOWED_URI_PREFIXES: tuple[str, ...] = (
    "http:",
    "https:",
    "rtsp:",
    "rtmp:",
    "rtp:",
    "tcp:",
    "udp:",
    "pipe:",
    "concat:",
    "subfile:",
    "data:",
    "ftp:",
    "gopher:",
    "hls:",
    "file:",
)

_SHOWINFO_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
_MAX_CAPTURE_BYTES = 1024 * 512


class VideoProcessingError(RuntimeError):
    """Raised when local FFmpeg or FFprobe execution fails cleanly."""


class VideoToolUnavailableError(VideoProcessingError):
    """Raised when FFmpeg or FFprobe binaries cannot be located on disk."""


class VideoValidationError(ValueError):
    """Raised when a local video file fails security, container, stream, or size checks."""


@dataclass(frozen=True)
class FFmpegToolchain:
    """Resolved local paths to validated FFmpeg and FFprobe binaries."""

    ffmpeg_path: Path
    ffprobe_path: Path


@dataclass(frozen=True)
class ProbedVideoMetadata:
    """Structured video stream and container metadata parsed safely from FFprobe JSON."""

    duration_ms: int
    width: int
    height: int
    coded_width: int
    coded_height: int
    video_codec: str
    container_format: str
    canonical_container: str
    average_frame_rate: str
    nominal_frame_rate: str
    avg_fps_value: float | None
    nominal_fps_value: float | None
    time_base: str
    start_time_ms: int
    has_audio: bool
    rotation: int
    is_variable_frame_rate: bool
    file_size_bytes: int


@dataclass(frozen=True)
class ExtractedFrameFile:
    """Extracted local frame artifact produced inside a bounded staging directory."""

    frame_number: int
    timestamp_ms: int
    image_path: Path


def _resolve_binary(name: str, override: str | None) -> Path:
    if override is not None and override.strip():
        candidate = Path(override.strip()).expanduser().resolve()
        if not candidate.is_file():
            raise VideoToolUnavailableError(f"Configured {name} binary does not exist: {candidate}")
        return candidate

    found = shutil.which(name)
    if not found:
        raise VideoToolUnavailableError(
            f"Required local executable '{name}' was not found on PATH."
        )
    resolved = Path(found).resolve()
    if not resolved.is_file():
        raise VideoToolUnavailableError(f"Resolved '{name}' binary is missing: {resolved}")
    return resolved


def resolve_ffmpeg_toolchain(
    *,
    ffmpeg_override: str | None = None,
    ffprobe_override: str | None = None,
) -> FFmpegToolchain:
    """Discover local FFmpeg and FFprobe executables without modifying system state."""
    ffmpeg_path = _resolve_binary("ffmpeg", ffmpeg_override)
    ffprobe_path = _resolve_binary("ffprobe", ffprobe_override)
    return FFmpegToolchain(ffmpeg_path=ffmpeg_path, ffprobe_path=ffprobe_path)


def validate_local_video_path(file_path: str | Path) -> Path:
    """Ensure target path is a plain existing local filesystem path without network schemes."""
    raw = str(file_path)
    if not raw or "\x00" in raw:
        raise VideoValidationError("Invalid video path.")

    lowered = raw.strip().lower()
    if "://" in lowered or lowered.startswith(_DISALLOWED_URI_PREFIXES) or lowered.startswith("-"):
        raise VideoValidationError(
            "Only plain local filesystem paths are permitted for FFmpeg processing."
        )

    candidate = Path(raw).expanduser().resolve()
    if not candidate.is_file():
        raise VideoValidationError("Video file does not exist on local disk.")
    return candidate


def parse_rational_rate(raw_value: str | None) -> tuple[str, float | None]:
    """Parse FFprobe fractional rates like '30000/1001' safely without eval."""
    cleaned = (raw_value or "0/0").strip()
    if not cleaned or cleaned.upper() == "N/A":
        return "0/0", None
    if "/" in cleaned:
        parts = cleaned.split("/", maxsplit=1)
        try:
            num = float(parts[0])
            den = float(parts[1])
        except ValueError:
            return cleaned, None
        if den <= 0.0 or not (math.isfinite(num) and math.isfinite(den)):
            return cleaned, None
        val = num / den
        return cleaned, val if (math.isfinite(val) and val > 0.0) else None
    try:
        val = float(cleaned)
    except ValueError:
        return cleaned, None
    return cleaned, val if (math.isfinite(val) and val > 0.0) else None


def _normalize_rotation(raw_degrees: float) -> int:
    rounded = round(raw_degrees)
    norm = ((rounded + 180) % 360) - 180
    return norm


def _extract_rotation_degrees(stream: dict[str, Any]) -> int:
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if isinstance(entry, dict) and "rotation" in entry:
                try:
                    return _normalize_rotation(float(entry["rotation"]))
                except (TypeError, ValueError):
                    pass

    tags = stream.get("tags")
    if isinstance(tags, dict) and "rotate" in tags:
        try:
            return _normalize_rotation(float(tags["rotate"]))
        except (TypeError, ValueError):
            pass
    return 0


def _run_subprocess_safe(
    cmd: list[str],
    *,
    timeout_seconds: int,
    binary_stdout: bool = False,
) -> subprocess.CompletedProcess[Any]:
    """Run local FFmpeg/FFprobe command with shell=False, timeout, and bounded output."""
    try:
        completed = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            timeout=max(1, int(timeout_seconds)),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoProcessingError(
            f"Local video subprocess timed out after {timeout_seconds}s."
        ) from exc
    except OSError as exc:
        raise VideoProcessingError("Failed to start local FFmpeg/FFprobe process.") from exc

    stderr_bytes = completed.stderr or b""
    if len(stderr_bytes) > _MAX_CAPTURE_BYTES:
        stderr_bytes = stderr_bytes[-_MAX_CAPTURE_BYTES:]
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")

    if not binary_stdout:
        stdout_bytes = completed.stdout or b""
        if len(stdout_bytes) > _MAX_CAPTURE_BYTES:
            raise VideoProcessingError("FFprobe output exceeded bounded safety buffer.")
        stdout_data: Any = stdout_bytes.decode("utf-8", errors="replace")
    else:
        stdout_data = completed.stdout or b""

    return subprocess.CompletedProcess(
        args=completed.args,
        returncode=completed.returncode,
        stdout=stdout_data,
        stderr=stderr_text,
    )


def _compute_scaled_dimensions(
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int] | None:
    """Return exact scaled dimensions preserving aspect ratio without upscaling."""
    if width <= max_width and height <= max_height:
        return None
    scale = min(max_width / width, max_height / height)
    target_w = max(2, round(width * scale))
    target_h = max(2, round(height * scale))
    return target_w, target_h


def probe_video_file(
    file_path: Path,
    *,
    expected_container: str | None = None,
    max_size_bytes: int = 104_857_600,
    max_duration_ms: int = 1_800_000,
    max_width: int = 3840,
    max_height: int = 2160,
    toolchain: FFmpegToolchain | None = None,
    timeout_seconds: int = 20,
) -> ProbedVideoMetadata:
    """Inspect local video container and streams safely via FFprobe JSON output."""
    resolved_path = validate_local_video_path(file_path)
    file_size = resolved_path.stat().st_size
    if file_size <= 0:
        raise VideoValidationError("Video file is empty.")
    if file_size > max_size_bytes:
        raise VideoValidationError(
            f"Video file exceeds maximum allowed size ({max_size_bytes} bytes)."
        )

    tools = toolchain or resolve_ffmpeg_toolchain()
    cmd = [
        str(tools.ffprobe_path),
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(resolved_path),
    ]
    result = _run_subprocess_safe(cmd, timeout_seconds=timeout_seconds, binary_stdout=False)
    if result.returncode != 0:
        raise VideoValidationError(
            f"FFprobe rejected file as invalid or unreadable: {result.stderr.strip()[:240]}"
        )

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VideoValidationError("FFprobe returned malformed JSON metadata.") from exc

    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []
    raw_format_name = str(fmt.get("format_name") or "").strip().lower()
    if not raw_format_name:
        raise VideoValidationError("Missing container format in video metadata.")

    format_tokens = {tok.strip() for tok in raw_format_name.split(",") if tok.strip()}
    if expected_container is not None:
        allowed_tokens = CONTAINER_TO_DEMUXER_TOKENS.get(expected_container)
        if not allowed_tokens or not (format_tokens & allowed_tokens):
            raise VideoValidationError(
                f"Container format '{raw_format_name}' mismatches expected '{expected_container}'."
            )
        canonical_container = expected_container
    else:
        if "mp4" in format_tokens or "mov" in format_tokens:
            canonical_container = "mp4"
        elif "webm" in format_tokens or "matroska" in format_tokens:
            canonical_container = "mkv"
        else:
            raise VideoValidationError(f"Unsupported video container format: '{raw_format_name}'.")

    video_streams = [
        s
        for s in streams
        if isinstance(s, dict)
        and s.get("codec_type") == "video"
        and int((s.get("disposition") or {}).get("attached_pic", 0)) == 0
    ]
    if not video_streams:
        raise VideoValidationError("Video file contains no valid video stream.")
    vstream = video_streams[0]

    coded_width = int(vstream.get("width") or 0)
    coded_height = int(vstream.get("height") or 0)
    if coded_width <= 0 or coded_height <= 0:
        raise VideoValidationError("Video stream has invalid non-positive dimensions.")

    rotation = _extract_rotation_degrees(vstream)
    if abs(rotation) in {90, 270}:
        display_width, display_height = coded_height, coded_width
    else:
        display_width, display_height = coded_width, coded_height

    if display_width > max_width or display_height > max_height:
        raise VideoValidationError(
            f"Video resolution {display_width}x{display_height} exceeds configured bounds "
            f"{max_width}x{max_height}."
        )

    duration_sec: float | None = None
    for raw_dur in (vstream.get("duration"), fmt.get("duration")):
        if raw_dur is None or str(raw_dur).upper() == "N/A":
            continue
        try:
            parsed = float(raw_dur)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed) and parsed > 0.0:
            duration_sec = parsed
            break

    if duration_sec is None:
        raise VideoValidationError("Video stream has missing or non-positive duration.")

    duration_ms = max(1, round(duration_sec * 1000.0))
    if duration_ms > max_duration_ms:
        raise VideoValidationError(
            f"Video duration ({duration_ms} ms) exceeds maximum allowed ({max_duration_ms} ms)."
        )

    video_codec = str(vstream.get("codec_name") or "").strip().lower()
    if not video_codec:
        raise VideoValidationError("Missing video codec metadata.")

    avg_fr_str, avg_fps = parse_rational_rate(vstream.get("avg_frame_rate"))
    r_fr_str, r_fps = parse_rational_rate(vstream.get("r_frame_rate"))
    time_base = str(vstream.get("time_base") or "1/1000").strip()

    start_sec_raw = vstream.get("start_time") or fmt.get("start_time") or 0.0
    try:
        start_sec = float(start_sec_raw)
        start_time_ms = max(0, round(start_sec * 1000.0)) if math.isfinite(start_sec) else 0
    except (TypeError, ValueError):
        start_time_ms = 0

    has_audio = any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams)
    is_vfr = False
    if avg_fps is not None and r_fps is not None:
        is_vfr = abs(avg_fps - r_fps) / max(r_fps, 1e-6) > 0.02

    return ProbedVideoMetadata(
        duration_ms=duration_ms,
        width=display_width,
        height=display_height,
        coded_width=coded_width,
        coded_height=coded_height,
        video_codec=video_codec,
        container_format=raw_format_name,
        canonical_container=canonical_container,
        average_frame_rate=avg_fr_str,
        nominal_frame_rate=r_fr_str,
        avg_fps_value=avg_fps,
        nominal_fps_value=r_fps,
        time_base=time_base,
        start_time_ms=start_time_ms,
        has_audio=has_audio,
        rotation=rotation,
        is_variable_frame_rate=is_vfr,
        file_size_bytes=file_size,
    )


def extract_single_frame_png_bytes(
    file_path: Path,
    *,
    timestamp_ms: int = 0,
    max_width: int = 1280,
    max_height: int = 720,
    toolchain: FFmpegToolchain | None = None,
    timeout_seconds: int = 30,
    video_width: int | None = None,
    video_height: int | None = None,
) -> bytes:
    """Decode a single rotated local video frame directly to in-memory PNG bytes."""
    resolved_path = validate_local_video_path(file_path)
    tools = toolchain or resolve_ffmpeg_toolchain()
    ts_sec = max(0, int(timestamp_ms)) / 1000.0

    cmd = [
        str(tools.ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
    ]
    if ts_sec > 0.0:
        cmd.extend(["-ss", f"{ts_sec:.6f}"])
    cmd.extend(["-i", str(resolved_path), "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", "1"])

    if video_width and video_height:
        scaled = _compute_scaled_dimensions(video_width, video_height, max_width, max_height)
        if scaled is not None:
            cmd.extend(["-vf", f"scale={scaled[0]}:{scaled[1]}:flags=lanczos"])

    cmd.extend(["-f", "image2pipe", "-vcodec", "png", "-"])
    result = _run_subprocess_safe(cmd, timeout_seconds=timeout_seconds, binary_stdout=True)
    if result.returncode != 0 or not result.stdout:
        raise VideoProcessingError(
            f"FFmpeg single-frame extraction failed: {result.stderr.strip()[:240]}"
        )
    return bytes(result.stdout)


def extract_frames_with_ffmpeg(
    file_path: Path,
    output_dir: Path,
    *,
    config: VideoSamplingConfig,
    metadata: ProbedVideoMetadata,
    toolchain: FFmpegToolchain | None = None,
    timeout_seconds: int = 60,
) -> list[ExtractedFrameFile]:
    """Extract sampled local video frames as PNG files alongside real decoded timestamps."""
    resolved_path = validate_local_video_path(file_path)
    tools = toolchain or resolve_ffmpeg_toolchain()
    output_dir.mkdir(parents=True, exist_ok=True)

    time_bounds: list[str] = []
    if config.start_ms > 0:
        time_bounds.append(f"gte(t,{config.start_ms / 1000.0:.6f})")
    if config.end_ms is not None:
        end_bound_s = min(config.end_ms, metadata.duration_ms) / 1000.0
        time_bounds.append(f"lte(t,{end_bound_s:.6f})")
    bound_prefix = f"({'*'.join(time_bounds)})*" if time_bounds else ""

    if config.strategy == "uniform":
        interval_s = config.interval_ms / 1000.0
        select_expr = (
            f"{bound_prefix}"
            f"if(isnan(prev_selected_t),1,gte(t-prev_selected_t+0.0005,{interval_s:.6f}))"
        )
    else:
        select_expr = (
            f"{bound_prefix}if(isnan(prev_selected_t),1,gt(scene,{config.scene_threshold:.4f}))"
        )

    filters: list[str] = [f"select='{select_expr}'"]
    scaled = _compute_scaled_dimensions(
        metadata.width,
        metadata.height,
        config.max_extract_width,
        config.max_extract_height,
    )
    if scaled is not None:
        filters.append(f"scale={scaled[0]}:{scaled[1]}:flags=lanczos")
    filters.append("showinfo")

    pattern = output_dir / "frame_%06d.png"
    cmd: list[str] = [
        str(tools.ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "info",
        "-protocol_whitelist",
        "file",
    ]
    if config.start_ms > 0:
        cmd.extend(["-copyts", "-ss", f"{config.start_ms / 1000.0:.6f}"])
    if config.end_ms is not None:
        end_s = min(config.end_ms, metadata.duration_ms) / 1000.0
        cmd.extend(["-to", f"{end_s:.6f}"])

    cmd.extend(
        [
            "-i",
            str(resolved_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            ",".join(filters),
            "-fps_mode",
            "vfr",
            "-frames:v",
            str(config.max_frames),
            str(pattern),
        ]
    )
    result = _run_subprocess_safe(cmd, timeout_seconds=timeout_seconds, binary_stdout=False)
    if result.returncode != 0:
        raise VideoProcessingError(f"FFmpeg frame extraction failed: {result.stderr.strip()[:280]}")

    files = sorted(output_dir.glob("frame_*.png"))
    if not files:
        if config.start_ms < metadata.duration_ms:
            raw_png = extract_single_frame_png_bytes(
                resolved_path,
                timestamp_ms=config.start_ms,
                max_width=config.max_extract_width,
                max_height=config.max_extract_height,
                toolchain=tools,
                timeout_seconds=timeout_seconds,
                video_width=metadata.width,
                video_height=metadata.height,
            )
            fallback_path = output_dir / "frame_000001.png"
            fallback_path.write_bytes(raw_png)
            return [
                ExtractedFrameFile(
                    frame_number=0,
                    timestamp_ms=int(config.start_ms),
                    image_path=fallback_path,
                )
            ]
        return []

    parsed_ts_ms: list[int] = []
    for match in _SHOWINFO_PTS_TIME_RE.finditer(result.stderr):
        ts_val = float(match.group(1))
        if math.isfinite(ts_val):
            ts_ms = max(0, round(ts_val * 1000.0))
            parsed_ts_ms.append(min(ts_ms, metadata.duration_ms))

    # Deduplicate monotonic timestamps within 1ms to preserve strict run uniqueness.
    extracted: list[ExtractedFrameFile] = []
    last_ts = -1
    for idx, frame_file in enumerate(files):
        if idx < len(parsed_ts_ms):
            ts_ms = parsed_ts_ms[idx]
        else:
            ts_ms = int(config.start_ms) + idx * config.interval_ms
        if ts_ms <= last_ts:
            ts_ms = last_ts + 1
        last_ts = ts_ms
        extracted.append(
            ExtractedFrameFile(
                frame_number=idx,
                timestamp_ms=ts_ms,
                image_path=frame_file,
            )
        )
    return extracted
