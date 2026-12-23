"""Video frame fingerprint utilities and bounded atomic thumbnail generation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from ml.preprocessing.thumbnail import ThumbnailConfig


def compute_frame_fingerprint(
    *,
    source_sha256: str,
    timestamp_ms: int,
    width: int,
    height: int,
    image: Image.Image,
) -> str:
    """Compute a deterministic fingerprint from source video hash, timestamp, and pixels."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    pixel_digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    payload = f"{source_sha256}:{int(timestamp_ms)}:{int(width)}x{int(height)}:{pixel_digest}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_segment_fingerprint(
    *,
    source_sha256: str,
    segment_strategy: str,
    start_timestamp_ms: int,
    end_timestamp_ms: int,
    frame_fingerprints: Sequence[str],
) -> str:
    """Compute deterministic fingerprint for a temporal segment and its member frames."""
    payload = {
        "source_sha256": source_sha256,
        "segment_strategy": segment_strategy,
        "start_timestamp_ms": int(start_timestamp_ms),
        "end_timestamp_ms": int(end_timestamp_ms),
        "frames": list(frame_fingerprints),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def save_pil_thumbnail_atomic(
    image: Image.Image,
    destination_path: Path,
    config: ThumbnailConfig | None = None,
) -> tuple[int, int]:
    """Save an aspect-preserving preview thumbnail from an already decoded PIL Image."""
    cfg = config or ThumbnailConfig()
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination_path.with_name(f".tmp_{destination_path.name}")

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    thumb = rgb.copy()
    try:
        thumb.thumbnail((cfg.max_width, cfg.max_height), Image.Resampling.LANCZOS)
        save_kwargs: dict[str, object] = {
            "format": cfg.output_format,
            "quality": cfg.quality,
        }
        if cfg.output_format == "JPEG":
            save_kwargs["optimize"] = True
        elif cfg.output_format == "WEBP":
            save_kwargs["method"] = 4
        thumb.save(temp_path, **save_kwargs)
        os.replace(temp_path, destination_path)
        return thumb.size
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    finally:
        thumb.close()
