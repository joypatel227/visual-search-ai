"""FFmpeg/FFprobe validation, frame sampling, duplicate detection, and deletion sync tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import UnsupportedMediaTypeError, ValidationAppError
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.service import MediaService
from backend.app.modules.media.validation import validate_video_file
from backend.app.modules.video.service import VideoIntelligenceService
from ml.encoders.registry import EncoderRegistry
from ml.video.ffmpeg import VideoToolUnavailableError, resolve_ffmpeg_toolchain


def _ffmpeg_available() -> bool:
    try:
        resolve_ffmpeg_toolchain()
        return True
    except VideoToolUnavailableError:
        return False


def _make_synth_mp4(dest: Path, *, rotation: int | None = None, duration_s: float = 4.0) -> Path:
    tc = resolve_ffmpeg_toolchain()
    half = max(1.0, duration_s / 2.0)
    cmd = [
        str(tc.ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=320x240:d={half}:r=10",
        "-f",
        "lavfi",
        "-i",
        f"color=c=white:s=320x240:d={duration_s - half}:r=10",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    ]
    if rotation is None:
        cmd.append(str(dest))
        subprocess.run(cmd, check=True)
        return dest

    raw_tmp = dest.with_name(f".raw_{dest.name}")
    cmd.append(str(raw_tmp))
    subprocess.run(cmd, check=True)
    rot_cmd = [
        str(tc.ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-display_rotation:v:0",
        str(rotation),
        "-i",
        str(raw_tmp),
        "-c",
        "copy",
        str(dest),
    ]
    subprocess.run(rot_cmd, check=True)
    raw_tmp.unlink(missing_ok=True)
    return dest


def _make_synth_webm(dest: Path) -> Path:
    tc = resolve_ffmpeg_toolchain()
    cmd = [
        str(tc.ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x240:d=2.0:r=10",
        "-c:v",
        "libvpx",
        str(dest),
    ]
    subprocess.run(cmd, check=True)
    return dest


@pytest.mark.skipif(not _ffmpeg_available(), reason="Local FFmpeg/FFprobe not installed.")
def test_video_validation_rejects_corrupt_mismatched_and_disallowed(tmp_path: Path) -> None:
    """FFprobe validator rejects corrupted files, unsupported extensions, and container spoofing."""
    fake = tmp_path / "corrupt.mp4"
    fake.write_bytes(b"not-actually-an-mp4-container")
    with pytest.raises(ValidationAppError):
        validate_video_file(
            fake,
            original_filename="corrupt.mp4",
            max_size_bytes=10_000_000,
            max_duration_ms=60_000,
            max_width=1920,
            max_height=1080,
        )

    avi = tmp_path / "clip.avi"
    avi.write_bytes(b"RIFF")
    with pytest.raises(UnsupportedMediaTypeError):
        validate_video_file(
            avi,
            original_filename="clip.avi",
            max_size_bytes=10_000_000,
            max_duration_ms=60_000,
            max_width=1920,
            max_height=1080,
        )

    # WebM file disguised with .mp4 extension must fail container validation
    real_webm = _make_synth_webm(tmp_path / "actual.webm")
    spoofed_mp4 = tmp_path / "spoofed.mp4"
    spoofed_mp4.write_bytes(real_webm.read_bytes())
    with pytest.raises(ValidationAppError):
        validate_video_file(
            spoofed_mp4,
            original_filename="spoofed.mp4",
            max_size_bytes=10_000_000,
            max_duration_ms=60_000,
            max_width=1920,
            max_height=1080,
        )


@pytest.mark.skipif(not _ffmpeg_available(), reason="Local FFmpeg/FFprobe not installed.")
def test_video_ingest_dedup_uniform_scene_rotation_and_delete(tmp_path: Path) -> None:
    """Full lifecycle: ingest, dedup, uniform/scene extraction, rotation metadata, and cleanup."""
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        datasets_dir=tmp_path / "datasets",
        log_level="WARNING",
        device_preference="cpu",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)

    mp4_path = _make_synth_mp4(tmp_path / "scene_cut.mp4", duration_s=4.0)
    rot_path = _make_synth_mp4(tmp_path / "rotated.mp4", rotation=90, duration_s=2.0)

    try:
        with db.session_factory() as session:
            media_svc = MediaService(session, settings, paths)
            encoder_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
            vid_svc = VideoIntelligenceService(session, settings, paths, encoder_reg)

            ing1 = media_svc.ingest_local_video(mp4_path, source_type="local_folder")
            assert ing1.is_duplicate is False
            assert ing1.asset.media_type == "video"
            assert ing1.asset.processing_status == "ready"
            assert (paths.storage_dir / ing1.asset.relative_storage_path).is_file()
            assert ing1.asset.thumbnail_path is not None
            assert (paths.storage_dir / ing1.asset.thumbnail_path).is_file()

            # Exact duplicate SHA-256 reuse
            ing_dup = media_svc.ingest_local_video(mp4_path, source_type="local_folder")
            assert ing_dup.is_duplicate is True
            assert ing_dup.asset.id == ing1.asset.id

            # Rotated video swaps display dimensions cleanly
            ing_rot = media_svc.ingest_local_video(rot_path, source_type="local_folder")
            assert abs(ing_rot.asset.video_metadata.rotation) == 90
            assert ing_rot.asset.width == 240
            assert ing_rot.asset.height == 320

            # Uniform sampling without loading CLIP weights (generate_embeddings=False)
            proc_u = vid_svc.process_video(
                ing1.asset.id,
                strategy="uniform",
                interval_ms=2000,
                segment_window_ms=3000,
                segment_stride_ms=1500,
                generate_embeddings=False,
            )
            assert proc_u.reused is False
            assert proc_u.frames_extracted >= 2
            assert proc_u.segments_created >= 1
            # Staging temp extraction dir must be empty/removed
            assert not list((paths.videos_dir / ".tmp").glob("extract_*"))

            # Idempotent reuse
            proc_u2 = vid_svc.process_video(
                ing1.asset.id,
                strategy="uniform",
                interval_ms=2000,
                segment_window_ms=3000,
                segment_stride_ms=1500,
                generate_embeddings=False,
            )
            assert proc_u2.reused is True
            assert proc_u2.run.id == proc_u.run.id

            # Optional scene-change pass captures cut around ~2000ms
            proc_s = vid_svc.process_video(
                ing1.asset.id,
                strategy="scene_change",
                scene_threshold=0.25,
                generate_embeddings=False,
            )
            assert proc_s.frames_extracted >= 2

            frames, _ = vid_svc.list_frames(ing1.asset.id, processing_run_id=proc_u.run.id)
            thumb_rel = frames[0].thumbnail_relative_path
            assert thumb_rel is not None
            assert (paths.storage_dir / thumb_rel).is_file()

            # Deleting video removes original video, cover thumb, and all frame thumbnails
            stored_video_rel = ing1.asset.relative_storage_path
            stored_cover_rel = ing1.asset.thumbnail_path
            media_svc.delete_media(ing1.asset.id, force=True)

            assert not (paths.storage_dir / stored_video_rel).exists()
            assert not (paths.storage_dir / stored_cover_rel).exists()
            assert not (paths.storage_dir / thumb_rel).exists()
    finally:
        db.dispose()
