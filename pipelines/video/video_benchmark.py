"""Reproducible offline video ingestion, FFmpeg sampling, CLIP encoding, and search benchmark."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import get_project_root, initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.video.search_service import VideoSearchService
from backend.app.modules.video.service import VideoIntelligenceService
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from ml.video.ffmpeg import extract_frames_with_ffmpeg, probe_video_file, resolve_ffmpeg_toolchain
from ml.video.sampling import VideoSamplingConfig


@dataclass(frozen=True)
class VideoBenchmarkReport:
    """Measured local CPU video processing, CLIP inference, indexing, and search metrics."""

    generated_at: str
    device: str
    model_identifier: str
    model_revision: str
    clip_duration_ms: int
    sampling_interval_ms: int
    uniform_frames_extracted: int
    scene_frames_extracted: int
    ffprobe_ms: float
    ffmpeg_uniform_extract_ms: float
    ffmpeg_uniform_fps: float
    ffmpeg_scene_extract_ms: float
    cold_model_load_ms: float
    video_ingest_ms: float
    video_process_ms: float
    frame_encode_ms_per_frame: float
    segment_pool_count: int
    frame_index_build_ms: float
    segment_index_build_ms: float
    text_to_frame_search_ms: float
    text_to_segment_search_ms: float
    text_combined_search_ms: float
    process_rss_mb: float
    video_file_bytes: int
    thumbnail_bytes_total: int
    frame_npy_bytes_total: int
    segment_npy_bytes_total: int
    index_artifact_bytes_total: int
    synthetic_fixture_note: str


def _dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def run_video_benchmark(
    *,
    duration_seconds: int = 12,
    sampling_interval_ms: int = 2000,
    output_json_path: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run an isolated end-to-end offline FFmpeg + CLIP video benchmark in D-drive temp storage."""
    base_settings = get_settings()
    project_root = get_project_root()
    resolved_models_dir = models_dir or (project_root / "storage" / "models")
    preferred_temp = Path(r"D:\Temp")
    temp_dir = preferred_temp if preferred_temp.is_dir() else None
    temp_root = Path(tempfile.mkdtemp(prefix="vsa_video_bench_", dir=temp_dir))

    try:
        bench_storage = temp_root / "storage"
        bench_settings = Settings(
            _env_file=None,
            storage_dir=bench_storage,
            models_dir=resolved_models_dir,
            offline_mode=True,
            default_model_id=base_settings.default_model_id,
            default_model_revision=base_settings.default_model_revision,
            default_video_sampling_interval_ms=sampling_interval_ms,
        )
        storage_paths = initialize_storage(bench_settings)
        db = DatabaseManager(storage_paths.database_file)
        Base.metadata.create_all(db.engine)

        tc = resolve_ffmpeg_toolchain()
        raw_vid = temp_root / "synthetic_bench_clip.mp4"
        half_d = max(2, duration_seconds // 2)
        ffmpeg_gen_cmd = [
            str(tc.ffmpeg_path),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=640x360:rate=15:duration={half_d}",
            "-f",
            "lavfi",
            "-i",
            f"smptebars=size=640x360:rate=15:duration={duration_seconds - half_d}",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(raw_vid),
        ]
        subprocess.run(ffmpeg_gen_cmd, check=True)

        t0 = time.perf_counter()
        probed = probe_video_file(raw_vid, expected_container="mp4", toolchain=tc)
        ffprobe_ms = (time.perf_counter() - t0) * 1000.0

        u_dir = temp_root / "u_frames"
        t1 = time.perf_counter()
        u_frames = extract_frames_with_ffmpeg(
            raw_vid,
            u_dir,
            config=VideoSamplingConfig(strategy="uniform", interval_ms=sampling_interval_ms),
            metadata=probed,
            toolchain=tc,
        )
        u_ms = (time.perf_counter() - t1) * 1000.0
        u_fps = (len(u_frames) / max(u_ms / 1000.0, 1e-6)) if u_frames else 0.0

        s_dir = temp_root / "s_frames"
        t2 = time.perf_counter()
        s_frames = extract_frames_with_ffmpeg(
            raw_vid,
            s_dir,
            config=VideoSamplingConfig(strategy="scene_change", scene_threshold=0.25),
            metadata=probed,
            toolchain=tc,
        )
        s_ms = (time.perf_counter() - t2) * 1000.0

        encoder_registry = EncoderRegistry(
            bench_settings, storage_paths.models_dir, storage_paths.storage_dir
        )
        index_registry = LoadedIndexRegistry(max_loaded=bench_settings.max_loaded_indexes)

        cold_t0 = time.perf_counter()
        encoder_registry.get_encoder(load_immediately=True)
        cold_load_ms = (time.perf_counter() - cold_t0) * 1000.0

        with db.session_factory() as session:
            media_svc = MediaService(session, bench_settings, storage_paths)
            vid_svc = VideoIntelligenceService(
                session, bench_settings, storage_paths, encoder_registry
            )
            idx_svc = VectorIndexService(session, bench_settings, storage_paths, index_registry)
            search_svc = VideoSearchService(
                session, bench_settings, storage_paths, encoder_registry, index_registry
            )

            ing_t0 = time.perf_counter()
            ing = media_svc.ingest_local_video(raw_vid, source_type="benchmark")
            ingest_ms = (time.perf_counter() - ing_t0) * 1000.0

            proc_t0 = time.perf_counter()
            proc = vid_svc.process_video(
                ing.asset.id,
                strategy="uniform",
                interval_ms=sampling_interval_ms,
                generate_embeddings=True,
                generate_segment_embeddings=True,
            )
            proc_ms = (time.perf_counter() - proc_t0) * 1000.0

            model_row = idx_svc.emb_repo.list_models()[0]
            f_idx = idx_svc.create_index(
                index_name=f"bench_vf_{uuid.uuid4().hex[:6]}",
                model_id=model_row.id,
                index_domain="video_frame",
            )
            fb_t0 = time.perf_counter()
            idx_svc.build_or_rebuild_index(f_idx.id)
            fb_ms = (time.perf_counter() - fb_t0) * 1000.0

            s_idx = idx_svc.create_index(
                index_name=f"bench_vs_{uuid.uuid4().hex[:6]}",
                model_id=model_row.id,
                index_domain="video_segment",
            )
            sb_t0 = time.perf_counter()
            idx_svc.build_or_rebuild_index(s_idx.id)
            sb_ms = (time.perf_counter() - sb_t0) * 1000.0

            sf_res = search_svc.search_by_text(
                "colorful television test pattern",
                frame_index_id=f_idx.id,
                search_domain="video_frame",
                score_aggregation="max_frame",
            )
            ss_res = search_svc.search_by_text(
                "colorful television test pattern",
                segment_index_id=s_idx.id,
                search_domain="video_segment",
                score_aggregation="segment",
            )
            sc_res = search_svc.search_by_text(
                "colorful television test pattern",
                frame_index_id=f_idx.id,
                segment_index_id=s_idx.id,
                search_domain="combined",
                score_aggregation="combined",
            )

        db.dispose()
        rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
        report = VideoBenchmarkReport(
            generated_at=datetime.now(UTC).isoformat(),
            device=encoder_registry.get_encoder(load_immediately=False)
            .get_device_info()
            .get("device", "cpu"),
            model_identifier=bench_settings.default_model_id,
            model_revision=bench_settings.default_model_revision,
            clip_duration_ms=probed.duration_ms,
            sampling_interval_ms=sampling_interval_ms,
            uniform_frames_extracted=len(u_frames),
            scene_frames_extracted=len(s_frames),
            ffprobe_ms=round(ffprobe_ms, 2),
            ffmpeg_uniform_extract_ms=round(u_ms, 2),
            ffmpeg_uniform_fps=round(u_fps, 2),
            ffmpeg_scene_extract_ms=round(s_ms, 2),
            cold_model_load_ms=round(cold_load_ms, 2),
            video_ingest_ms=round(ingest_ms, 2),
            video_process_ms=round(proc_ms, 2),
            frame_encode_ms_per_frame=round(proc_ms / max(1, proc.frame_embeddings_generated), 2),
            segment_pool_count=proc.segments_created,
            frame_index_build_ms=round(fb_ms, 2),
            segment_index_build_ms=round(sb_ms, 2),
            text_to_frame_search_ms=round(sf_res.total_ms, 2),
            text_to_segment_search_ms=round(ss_res.total_ms, 2),
            text_combined_search_ms=round(sc_res.total_ms, 2),
            process_rss_mb=round(rss_mb, 2),
            video_file_bytes=int(raw_vid.stat().st_size),
            thumbnail_bytes_total=_dir_bytes(storage_paths.thumbnails_dir),
            frame_npy_bytes_total=_dir_bytes(storage_paths.embeddings_dir / "video_frames"),
            segment_npy_bytes_total=_dir_bytes(storage_paths.embeddings_dir / "video_segments"),
            index_artifact_bytes_total=_dir_bytes(storage_paths.indexes_dir),
            synthetic_fixture_note=(
                "Benchmark ran offline using a deterministic FFmpeg-generated synthetic "
                "testsrc2/smptebars clip for runtime, storage, and latency measurement."
            ),
        )
        payload = asdict(report)
        if output_json_path is not None:
            output_json_path.parent.mkdir(parents=True, exist_ok=True)
            output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
