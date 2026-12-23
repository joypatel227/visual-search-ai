"""Video sampling, thumbnail extraction, temporal segment building, and CLIP frame encoding."""

from __future__ import annotations

import io
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, StorageError, ValidationAppError
from backend.app.core.storage import StoragePaths, ensure_within_directory
from backend.app.database.models import (
    MediaAsset,
    MLModel,
    ProcessingJob,
    VectorIndex,
    VectorIndexEntry,
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
    VideoProcessingRun,
    VideoSegment,
    VideoSegmentEmbedding,
)
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.storage_service import LocalMediaStorageService
from backend.app.modules.video.repository import VideoRepository
from ml.embeddings.storage import load_embedding_npy, save_embedding_npy
from ml.encoders.base import MultimodalEncoder
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import convert_image_to_rgb
from ml.preprocessing.thumbnail import ThumbnailConfig, thumbnail_extension
from ml.video.ffmpeg import (
    VideoProcessingError,
    VideoToolUnavailableError,
    VideoValidationError,
    extract_frames_with_ffmpeg,
    extract_single_frame_png_bytes,
    probe_video_file,
    resolve_ffmpeg_toolchain,
)
from ml.video.frames import (
    compute_frame_fingerprint,
    compute_segment_fingerprint,
    save_pil_thumbnail_atomic,
)
from ml.video.sampling import (
    SamplingStrategyType,
    VideoSamplingConfig,
    build_temporal_segments,
    compute_sampling_config_fingerprint,
    validate_sampling_config,
)
from ml.video.temporal import pool_frame_embeddings_mean


@dataclass
class ProcessVideoResult:
    """Outcome of running or idempotently reusing a video processing pipeline run."""

    run: VideoProcessingRun
    reused: bool
    frames_extracted: int
    segments_created: int
    frame_embeddings_generated: int = 0
    frame_embeddings_reused: int = 0
    segment_embeddings_generated: int = 0
    segment_embeddings_reused: int = 0
    elapsed_ms: float = 0.0


@dataclass
class BatchVideoFrameEmbeddingSummary:
    """Outcome summary of bounded batch video frame + pooled segment embedding generation."""

    job: ProcessingJob
    model: MLModel
    newly_generated_frames: int = 0
    skipped_existing_frames: int = 0
    failed_frames: int = 0
    segment_embeddings_generated: int = 0
    segment_embeddings_reused: int = 0
    elapsed_ms: float = 0.0
    errors: list[str] = field(default_factory=list)


class VideoIntelligenceService:
    """Coordinates FFmpeg frame sampling, thumbnails, segments, and CLIP video embeddings."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.repo = VideoRepository(session)
        self.media_repo = MediaRepository(session)
        self.emb_service = EmbeddingService(session, settings, storage_paths, encoder_registry)
        self.storage = LocalMediaStorageService(storage_paths)

    def _thumbnail_config(self) -> ThumbnailConfig:
        return ThumbnailConfig(
            max_width=self.settings.thumbnail_max_width,
            max_height=self.settings.thumbnail_max_height,
            quality=self.settings.thumbnail_quality,
            output_format=self.settings.thumbnail_format,
            rgba_background=self.settings.rgba_background_color,
        )

    def _resolve_ready_video_asset(self, media_id: str) -> MediaAsset:
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")
        if asset.media_type != "video":
            raise ValidationAppError(
                "Target media asset is not a video.",
                error_code="invalid_media_type",
            )
        if asset.processing_status != "ready":
            raise ValidationAppError(
                f"Video asset '{asset.id}' is not ready (status='{asset.processing_status}')."
            )
        return asset

    def _resolve_video_file_path(self, asset: MediaAsset) -> Path:
        path = self.storage.resolve_stored_file(
            asset.relative_storage_path,
            expected_root=self.storage_paths.videos_dir,
        )
        if not path.is_file():
            raise NotFoundError("Stored original video file is missing from disk.")
        return path

    def get_video_metadata(
        self,
        media_id: str,
    ) -> tuple[MediaAsset, VideoMetadata, VideoProcessingRun | None]:
        """Return ready video MediaAsset, its FFprobe VideoMetadata, and latest run."""
        asset = self._resolve_ready_video_asset(media_id)
        meta = self.repo.get_video_metadata(asset.id)
        if meta is None:
            raise NotFoundError("Video technical metadata has not been recorded for this asset.")
        latest_run = self.repo.get_latest_processing_run(asset.id)
        return asset, meta, latest_run

    def list_frames(
        self,
        media_id: str,
        *,
        processing_run_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[VideoFrame], int]:
        asset = self._resolve_ready_video_asset(media_id)
        resolved_run_id = processing_run_id
        if resolved_run_id is None:
            latest = self.repo.get_latest_processing_run(asset.id, status="ready")
            if latest is None:
                return [], 0
            resolved_run_id = latest.id
        return self.repo.list_frames_for_video(
            asset.id,
            processing_run_id=resolved_run_id,
            limit=limit,
            offset=offset,
        )

    def list_segments(
        self,
        media_id: str,
        *,
        processing_run_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[VideoSegment], int]:
        asset = self._resolve_ready_video_asset(media_id)
        resolved_run_id = processing_run_id
        if resolved_run_id is None:
            latest = self.repo.get_latest_processing_run(asset.id, status="ready")
            if latest is None:
                return [], 0
            resolved_run_id = latest.id
        return self.repo.list_segments_for_video(
            asset.id,
            processing_run_id=resolved_run_id,
            limit=limit,
            offset=offset,
        )

    def get_frame_detail(self, frame_id: str) -> VideoFrame:
        frame = self.repo.get_frame_by_id(frame_id)
        if frame is None:
            raise NotFoundError("Video frame not found.")
        return frame

    def resolve_frame_thumbnail_file(self, frame_id: str) -> tuple[VideoFrame, Path]:
        frame = self.get_frame_detail(frame_id)
        if not frame.thumbnail_relative_path:
            raise NotFoundError("Thumbnail is not available for this video frame.")
        path = self.storage.resolve_stored_file(
            frame.thumbnail_relative_path,
            expected_root=self.storage_paths.thumbnails_dir,
        )
        if not path.is_file():
            raise NotFoundError("Stored video frame thumbnail file is missing from disk.")
        return frame, path

    def _build_sampling_config(
        self,
        *,
        strategy: SamplingStrategyType | None = None,
        interval_ms: int | None = None,
        max_frames: int | None = None,
        start_ms: int = 0,
        end_ms: int | None = None,
        scene_threshold: float | None = None,
        max_extract_width: int | None = None,
        max_extract_height: int | None = None,
        segment_window_ms: int | None = None,
        segment_stride_ms: int | None = None,
    ) -> VideoSamplingConfig:
        cfg = VideoSamplingConfig(
            strategy=strategy or self.settings.default_video_sampling_strategy,
            interval_ms=(
                interval_ms
                if interval_ms is not None
                else self.settings.default_video_sampling_interval_ms
            ),
            max_frames=(
                max_frames if max_frames is not None else self.settings.default_video_max_frames
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            scene_threshold=(
                scene_threshold
                if scene_threshold is not None
                else self.settings.default_video_scene_threshold
            ),
            max_extract_width=(
                max_extract_width
                if max_extract_width is not None
                else self.settings.video_extract_max_width
            ),
            max_extract_height=(
                max_extract_height
                if max_extract_height is not None
                else self.settings.video_extract_max_height
            ),
            segment_window_ms=(
                segment_window_ms
                if segment_window_ms is not None
                else self.settings.default_video_segment_window_ms
            ),
            segment_stride_ms=(
                segment_stride_ms
                if segment_stride_ms is not None
                else self.settings.default_video_segment_stride_ms
            ),
        )
        try:
            validate_sampling_config(cfg, hard_max_frames=self.settings.hard_max_video_frames)
        except ValueError as exc:
            raise ValidationAppError(str(exc)) from exc
        return cfg

    def _build_frame_embedding_path(
        self,
        model_id: str,
        frame_id: str,
    ) -> tuple[Path, str]:
        target = ensure_within_directory(
            self.storage_paths.embeddings_dir / "video_frames" / model_id / f"{frame_id}.npy",
            self.storage_paths.embeddings_dir,
        )
        rel = target.relative_to(self.storage_paths.storage_dir).as_posix()
        return target, rel

    def _build_segment_embedding_path(
        self,
        model_id: str,
        segment_id: str,
    ) -> tuple[Path, str]:
        target = ensure_within_directory(
            self.storage_paths.embeddings_dir / "video_segments" / model_id / f"{segment_id}.npy",
            self.storage_paths.embeddings_dir,
        )
        rel = target.relative_to(self.storage_paths.storage_dir).as_posix()
        return target, rel

    def is_frame_embedding_valid(
        self,
        emb: VideoFrameEmbedding,
        frame: VideoFrame,
        asset: MediaAsset,
        model: MLModel,
    ) -> bool:
        """Verify stored frame embedding matches video checksum, frame fingerprint, and model."""
        if emb.processing_status != "ready":
            return False
        if emb.source_sha256_hash != asset.sha256_hash:
            return False
        if emb.frame_fingerprint != frame.frame_fingerprint:
            return False
        if emb.preprocessing_fingerprint != model.preprocessing_fingerprint:
            return False
        if emb.embedding_dimension != model.embedding_dimension:
            return False
        abs_path = ensure_within_directory(
            self.storage_paths.storage_dir / emb.relative_embedding_path,
            self.storage_paths.embeddings_dir,
        )
        return abs_path.is_file()

    def is_segment_embedding_valid(
        self,
        emb: VideoSegmentEmbedding,
        model: MLModel,
    ) -> bool:
        """Verify stored segment embedding exists cleanly and matches model provenance."""
        if emb.processing_status != "ready":
            return False
        if emb.preprocessing_fingerprint != model.preprocessing_fingerprint:
            return False
        if emb.embedding_dimension != model.embedding_dimension:
            return False
        abs_path = ensure_within_directory(
            self.storage_paths.storage_dir / emb.relative_embedding_path,
            self.storage_paths.embeddings_dir,
        )
        return abs_path.is_file()

    def load_persisted_frame_vector(self, emb: VideoFrameEmbedding) -> np.ndarray:
        abs_path = ensure_within_directory(
            self.storage_paths.storage_dir / emb.relative_embedding_path,
            self.storage_paths.embeddings_dir,
        )
        return load_embedding_npy(
            abs_path,
            expected_dim=emb.embedding_dimension,
            expected_checksum=emb.embedding_checksum,
        )

    def _persist_frame_vector(
        self,
        *,
        frame: VideoFrame,
        asset: MediaAsset,
        model: MLModel,
        vector: np.ndarray,
        inference_device: str,
        inference_precision: str,
    ) -> VideoFrameEmbedding:
        target_abs, rel_path = self._build_frame_embedding_path(model.id, frame.id)
        existing = self.repo.get_frame_embedding_by_frame_and_model(frame.id, model.id)
        if existing is None:
            record = VideoFrameEmbedding(
                id=str(uuid.uuid4()),
                video_frame_id=frame.id,
                media_asset_id=asset.id,
                model_id=model.id,
                embedding_dimension=model.embedding_dimension,
                dtype="float32",
                normalized=True,
                relative_embedding_path=rel_path,
                source_sha256_hash=asset.sha256_hash,
                frame_fingerprint=frame.frame_fingerprint,
                embedding_checksum="0" * 64,
                preprocessing_fingerprint=model.preprocessing_fingerprint,
                processing_status="processing",
                inference_device=inference_device,
                inference_precision=inference_precision,
            )
            self.session.add(record)
            self.session.flush()
        else:
            record = existing
            record.processing_status = "processing"
            record.processing_error = None
            record.relative_embedding_path = rel_path
            record.source_sha256_hash = asset.sha256_hash
            record.frame_fingerprint = frame.frame_fingerprint
            record.preprocessing_fingerprint = model.preprocessing_fingerprint
            record.inference_device = inference_device
            record.inference_precision = inference_precision
            self.session.flush()

        wrote_file = False
        try:
            checksum = save_embedding_npy(target_abs, vector)
            wrote_file = True
            record.embedding_dimension = int(vector.shape[0])
            record.dtype = "float32"
            record.normalized = True
            record.embedding_checksum = checksum
            record.processing_status = "ready"
            record.processing_error = None
            record.generated_at = datetime.now(UTC)

            affected_indexes = list(
                self.session.execute(
                    select(VectorIndexEntry.index_id)
                    .distinct()
                    .where(VectorIndexEntry.video_frame_embedding_id == record.id)
                )
                .scalars()
                .all()
            )
            if affected_indexes:
                self.session.execute(
                    update(VectorIndexEntry)
                    .where(VectorIndexEntry.video_frame_embedding_id == record.id)
                    .values(sync_state="stale")
                )
                self.session.execute(
                    update(VectorIndex)
                    .where(VectorIndex.id.in_(affected_indexes), VectorIndex.status == "ready")
                    .values(status="stale")
                )
            self.session.commit()
            self.session.refresh(record)
            return record
        except Exception as exc:
            self.session.rollback()
            if wrote_file and target_abs.exists():
                target_abs.unlink(missing_ok=True)
            raise ValidationAppError("Failed to persist video frame embedding.") from exc

    def _persist_segment_vector(
        self,
        *,
        segment: VideoSegment,
        model: MLModel,
        vector: np.ndarray,
        aggregation_strategy: str = "mean_pool",
    ) -> VideoSegmentEmbedding:
        target_abs, rel_path = self._build_segment_embedding_path(model.id, segment.id)
        existing = self.repo.get_segment_embedding_by_segment_and_model(
            segment.id,
            model.id,
            aggregation_strategy=aggregation_strategy,
        )
        if existing is None:
            record = VideoSegmentEmbedding(
                id=str(uuid.uuid4()),
                video_segment_id=segment.id,
                media_asset_id=segment.media_asset_id,
                model_id=model.id,
                embedding_dimension=model.embedding_dimension,
                dtype="float32",
                normalized=True,
                aggregation_strategy=aggregation_strategy,
                embedding_checksum="0" * 64,
                preprocessing_fingerprint=model.preprocessing_fingerprint,
                relative_embedding_path=rel_path,
                processing_status="processing",
            )
            self.session.add(record)
            self.session.flush()
        else:
            record = existing
            record.processing_status = "processing"
            record.processing_error = None
            record.relative_embedding_path = rel_path
            record.preprocessing_fingerprint = model.preprocessing_fingerprint
            self.session.flush()

        wrote_file = False
        try:
            checksum = save_embedding_npy(target_abs, vector)
            wrote_file = True
            record.embedding_dimension = int(vector.shape[0])
            record.dtype = "float32"
            record.normalized = True
            record.embedding_checksum = checksum
            record.processing_status = "ready"
            record.processing_error = None

            affected_indexes = list(
                self.session.execute(
                    select(VectorIndexEntry.index_id)
                    .distinct()
                    .where(VectorIndexEntry.video_segment_embedding_id == record.id)
                )
                .scalars()
                .all()
            )
            if affected_indexes:
                self.session.execute(
                    update(VectorIndexEntry)
                    .where(VectorIndexEntry.video_segment_embedding_id == record.id)
                    .values(sync_state="stale")
                )
                self.session.execute(
                    update(VectorIndex)
                    .where(VectorIndex.id.in_(affected_indexes), VectorIndex.status == "ready")
                    .values(status="stale")
                )
            self.session.commit()
            self.session.refresh(record)
            return record
        except Exception as exc:
            self.session.rollback()
            if wrote_file and target_abs.exists():
                target_abs.unlink(missing_ok=True)
            raise ValidationAppError("Failed to persist pooled video segment embedding.") from exc

    def _cleanup_superseded_run(self, run: VideoProcessingRun) -> None:
        """Delete an existing identical run and its disk artifacts before forced reprocessing."""
        frame_thumbs = [
            f.thumbnail_relative_path
            for f in self.session.execute(
                select(VideoFrame).where(VideoFrame.processing_run_id == run.id)
            )
            .scalars()
            .all()
            if f.thumbnail_relative_path
        ]
        frame_embs = list(
            self.session.execute(
                select(VideoFrameEmbedding.relative_embedding_path)
                .join(VideoFrame, VideoFrame.id == VideoFrameEmbedding.video_frame_id)
                .where(VideoFrame.processing_run_id == run.id)
            )
            .scalars()
            .all()
        )
        seg_embs = list(
            self.session.execute(
                select(VideoSegmentEmbedding.relative_embedding_path)
                .join(VideoSegment, VideoSegment.id == VideoSegmentEmbedding.video_segment_id)
                .where(VideoSegment.processing_run_id == run.id)
            )
            .scalars()
            .all()
        )
        affected_indexes = list(
            self.session.execute(
                select(VectorIndexEntry.index_id)
                .distinct()
                .where(VectorIndexEntry.media_asset_id == run.media_asset_id)
            )
            .scalars()
            .all()
        )
        self.session.delete(run)
        if affected_indexes:
            self.session.execute(
                update(VectorIndex)
                .where(VectorIndex.id.in_(affected_indexes), VectorIndex.status == "ready")
                .values(status="stale")
            )
        self.session.flush()

        for rel in frame_thumbs:
            self.storage.delete_stored_relative_path(rel)
        for rel in frame_embs:
            self.storage.delete_stored_relative_path(rel)
        for rel in seg_embs:
            self.storage.delete_stored_relative_path(rel)
        run_thumb_dir = (
            self.storage_paths.thumbnails_dir / "video_frames" / run.media_asset_id / run.id
        )
        if run_thumb_dir.is_dir():
            shutil.rmtree(run_thumb_dir, ignore_errors=True)

    def _encode_frames_and_segments_for_run(
        self,
        *,
        run: VideoProcessingRun,
        asset: MediaAsset,
        model_id: str | None = None,
        staged_image_paths_by_frame_id: dict[str, Path] | None = None,
        generate_segments: bool = True,
        regenerate: bool = False,
    ) -> tuple[int, int, int, int]:
        """Generate or reuse Float32 CLIP frame and pooled segment embeddings for a run."""
        encoder, model = self.emb_service.get_or_load_encoder(model_id=model_id)
        frames, _ = self.repo.list_frames_for_video(
            asset.id,
            processing_run_id=run.id,
            limit=max(1000, self.settings.hard_max_video_frames),
            offset=0,
        )
        batch_size = max(1, min(self.settings.video_frame_batch_size, 32))
        generated_frames = 0
        reused_frames = 0
        video_path: Path | None = None
        toolchain = None

        pending: list[VideoFrame] = []
        for frame in frames:
            if not regenerate:
                existing = self.repo.get_frame_embedding_by_frame_and_model(frame.id, model.id)
                if existing is not None and self.is_frame_embedding_valid(
                    existing, frame, asset, model
                ):
                    reused_frames += 1
                    continue
            pending.append(frame)

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            pil_images: list[Image.Image] = []
            encoded_chunk_frames: list[VideoFrame] = []
            try:
                for frame in chunk:
                    staged = (
                        staged_image_paths_by_frame_id.get(frame.id)
                        if staged_image_paths_by_frame_id
                        else None
                    )
                    if staged is not None and staged.is_file():
                        with Image.open(staged) as src_img:
                            pil_images.append(
                                convert_image_to_rgb(
                                    src_img,
                                    rgba_background=self.settings.rgba_background_color,
                                )
                            )
                    else:
                        if video_path is None:
                            video_path = self._resolve_video_file_path(asset)
                        if toolchain is None:
                            toolchain = resolve_ffmpeg_toolchain(
                                ffmpeg_override=self.settings.ffmpeg_executable_override,
                                ffprobe_override=self.settings.ffprobe_executable_override,
                            )
                        png_bytes = extract_single_frame_png_bytes(
                            video_path,
                            timestamp_ms=frame.timestamp_ms,
                            max_width=self.settings.video_extract_max_width,
                            max_height=self.settings.video_extract_max_height,
                            toolchain=toolchain,
                            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
                            video_width=asset.width,
                            video_height=asset.height,
                        )
                        with Image.open(io.BytesIO(png_bytes)) as src_img:
                            pil_images.append(
                                convert_image_to_rgb(
                                    src_img,
                                    rgba_background=self.settings.rgba_background_color,
                                )
                            )
                    encoded_chunk_frames.append(frame)

                encoded_results = encoder.encode_images(pil_images)
            finally:
                for img in pil_images:
                    img.close()

            for frame, enc in zip(encoded_chunk_frames, encoded_results, strict=True):
                self._persist_frame_vector(
                    frame=frame,
                    asset=asset,
                    model=model,
                    vector=enc.embedding,
                    inference_device=enc.device,
                    inference_precision=enc.precision,
                )
                generated_frames += 1

        seg_generated = 0
        seg_reused = 0
        if generate_segments:
            seg_generated, seg_reused = self._generate_segment_embeddings_for_run(
                run=run,
                asset=asset,
                model=model,
                regenerate=regenerate,
            )

        return generated_frames, reused_frames, seg_generated, seg_reused

    def _generate_segment_embeddings_for_run(
        self,
        *,
        run: VideoProcessingRun,
        asset: MediaAsset,
        model: MLModel,
        regenerate: bool = False,
    ) -> tuple[int, int]:
        segments, _ = self.repo.list_segments_for_video(
            asset.id,
            processing_run_id=run.id,
            limit=2000,
            offset=0,
        )
        if not segments:
            return 0, 0

        frames, _ = self.repo.list_frames_for_video(
            asset.id,
            processing_run_id=run.id,
            limit=max(1000, self.settings.hard_max_video_frames),
            offset=0,
        )
        frame_vectors_by_ts: list[tuple[int, np.ndarray]] = []
        for frame in frames:
            emb = self.repo.get_frame_embedding_by_frame_and_model(frame.id, model.id)
            if emb is not None and self.is_frame_embedding_valid(emb, frame, asset, model):
                frame_vectors_by_ts.append(
                    (frame.timestamp_ms, self.load_persisted_frame_vector(emb))
                )

        if not frame_vectors_by_ts:
            return 0, 0

        generated = 0
        reused = 0
        last_segment_index = max(s.segment_index for s in segments)
        for segment in segments:
            if not regenerate:
                existing = self.repo.get_segment_embedding_by_segment_and_model(
                    segment.id,
                    model.id,
                    aggregation_strategy="mean_pool",
                )
                if existing is not None and self.is_segment_embedding_valid(existing, model):
                    reused += 1
                    continue

            is_last = segment.segment_index == last_segment_index
            member_vecs = [
                vec
                for ts_ms, vec in frame_vectors_by_ts
                if (
                    ts_ms >= segment.start_timestamp_ms
                    and (
                        ts_ms <= segment.end_timestamp_ms
                        if is_last
                        else ts_ms < segment.end_timestamp_ms
                    )
                )
            ]
            if not member_vecs:
                member_vecs = [
                    vec
                    for ts_ms, vec in frame_vectors_by_ts
                    if segment.start_timestamp_ms <= ts_ms <= segment.end_timestamp_ms
                ]
            if not member_vecs:
                continue

            pooled = pool_frame_embeddings_mean(
                member_vecs,
                expected_dim=model.embedding_dimension,
            )
            self._persist_segment_vector(
                segment=segment,
                model=model,
                vector=pooled,
                aggregation_strategy="mean_pool",
            )
            generated += 1

        return generated, reused

    def process_video(
        self,
        media_id: str,
        *,
        strategy: SamplingStrategyType | None = None,
        interval_ms: int | None = None,
        max_frames: int | None = None,
        start_ms: int = 0,
        end_ms: int | None = None,
        scene_threshold: float | None = None,
        max_extract_width: int | None = None,
        max_extract_height: int | None = None,
        segment_window_ms: int | None = None,
        segment_stride_ms: int | None = None,
        generate_embeddings: bool = True,
        generate_segment_embeddings: bool = True,
        force_reprocess: bool = False,
        model_id: str | None = None,
    ) -> ProcessVideoResult:
        """Sample frames, generate thumbnails, build temporal segments, and optionally encode."""
        t0 = time.perf_counter()
        asset = self._resolve_ready_video_asset(media_id)
        video_path = self._resolve_video_file_path(asset)
        cfg = self._build_sampling_config(
            strategy=strategy,
            interval_ms=interval_ms,
            max_frames=max_frames,
            start_ms=start_ms,
            end_ms=end_ms,
            scene_threshold=scene_threshold,
            max_extract_width=max_extract_width,
            max_extract_height=max_extract_height,
            segment_window_ms=segment_window_ms,
            segment_stride_ms=segment_stride_ms,
        )
        config_fp = compute_sampling_config_fingerprint(cfg)

        existing = self.repo.get_ready_run_by_fingerprint(
            media_asset_id=asset.id,
            source_checksum=asset.sha256_hash,
            sampling_config_fingerprint=config_fp,
        )
        if existing is not None and not force_reprocess:
            f_gen = f_reused = s_gen = s_reused = 0
            if generate_embeddings:
                f_gen, f_reused, s_gen, s_reused = self._encode_frames_and_segments_for_run(
                    run=existing,
                    asset=asset,
                    model_id=model_id,
                    generate_segments=generate_segment_embeddings,
                    regenerate=False,
                )
            _, frame_total = self.repo.list_frames_for_video(
                asset.id, processing_run_id=existing.id, limit=1, offset=0
            )
            _, seg_total = self.repo.list_segments_for_video(
                asset.id, processing_run_id=existing.id, limit=1, offset=0
            )
            return ProcessVideoResult(
                run=existing,
                reused=True,
                frames_extracted=frame_total,
                segments_created=seg_total,
                frame_embeddings_generated=f_gen,
                frame_embeddings_reused=f_reused,
                segment_embeddings_generated=s_gen,
                segment_embeddings_reused=s_reused,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if existing is not None and force_reprocess:
            self._cleanup_superseded_run(existing)

        run = VideoProcessingRun(
            id=str(uuid.uuid4()),
            media_asset_id=asset.id,
            source_checksum=asset.sha256_hash,
            sampling_strategy=cfg.strategy,
            sampling_config_fingerprint=config_fp,
            sampling_interval_ms=cfg.interval_ms if cfg.strategy == "uniform" else None,
            maximum_frames=cfg.max_frames,
            scene_threshold=cfg.scene_threshold if cfg.strategy == "scene_change" else None,
            segment_window_ms=cfg.segment_window_ms,
            segment_stride_ms=cfg.segment_stride_ms,
            processing_status="processing",
            started_at=datetime.now(UTC),
        )
        self.session.add(run)
        self.session.commit()
        self.session.refresh(run)

        temp_extract_dir = self.storage._video_temp_dir / f"extract_{run.id}"
        created_thumb_rels: list[str] = []

        try:
            toolchain = resolve_ffmpeg_toolchain(
                ffmpeg_override=self.settings.ffmpeg_executable_override,
                ffprobe_override=self.settings.ffprobe_executable_override,
            )
            probed = probe_video_file(
                video_path,
                max_size_bytes=self.settings.max_video_upload_size_bytes,
                max_duration_ms=self.settings.max_video_duration_ms,
                max_width=self.settings.max_video_width,
                max_height=self.settings.max_video_height,
                toolchain=toolchain,
                timeout_seconds=self.settings.ffprobe_timeout_seconds,
            )
            if cfg.start_ms >= probed.duration_ms:
                raise ValidationAppError("start_ms must be smaller than video duration.")

            extracted_files = extract_frames_with_ffmpeg(
                video_path,
                temp_extract_dir,
                config=cfg,
                metadata=probed,
                toolchain=toolchain,
                timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            )

            thumb_cfg = self._thumbnail_config()
            thumb_ext = thumbnail_extension(thumb_cfg.output_format)

            frame_rows: list[VideoFrame] = []
            frame_fps: list[str] = []
            staged_paths_map: dict[str, Path] = {}

            for item in extracted_files:
                with Image.open(item.image_path) as decoded:
                    rgb = convert_image_to_rgb(
                        decoded,
                        rgba_background=self.settings.rgba_background_color,
                    )
                    try:
                        fw, fh = rgb.size
                        frame_fp = compute_frame_fingerprint(
                            source_sha256=asset.sha256_hash,
                            timestamp_ms=item.timestamp_ms,
                            width=fw,
                            height=fh,
                            image=rgb,
                        )
                        frame_id = str(uuid.uuid4())
                        thumb_name = f"frame_{item.frame_number:06d}{thumb_ext}"
                        thumb_abs, thumb_rel = (
                            self.storage.resolve_video_frame_thumbnail_destination(
                                asset.id,
                                run.id,
                                thumb_name,
                            )
                        )
                        save_pil_thumbnail_atomic(rgb, thumb_abs, config=thumb_cfg)
                        created_thumb_rels.append(thumb_rel)
                    finally:
                        rgb.close()

                frame_row = VideoFrame(
                    id=frame_id,
                    media_asset_id=asset.id,
                    processing_run_id=run.id,
                    frame_number=item.frame_number,
                    timestamp_ms=item.timestamp_ms,
                    width=fw,
                    height=fh,
                    thumbnail_relative_path=thumb_rel,
                    frame_fingerprint=frame_fp,
                )
                self.session.add(frame_row)
                frame_rows.append(frame_row)
                frame_fps.append(frame_fp)
                staged_paths_map[frame_id] = item.image_path

            self.session.flush()

            planned_segments = build_temporal_segments(
                probed.duration_ms,
                [f.timestamp_ms for f in frame_rows],
                window_ms=cfg.segment_window_ms,
                stride_ms=cfg.segment_stride_ms,
            )
            for pseg in planned_segments:
                member_fps = [frame_fps[idx] for idx in pseg.frame_indices]
                seg_fp = compute_segment_fingerprint(
                    source_sha256=asset.sha256_hash,
                    segment_strategy="fixed_window",
                    start_timestamp_ms=pseg.start_timestamp_ms,
                    end_timestamp_ms=pseg.end_timestamp_ms,
                    frame_fingerprints=member_fps,
                )
                seg_row = VideoSegment(
                    id=str(uuid.uuid4()),
                    media_asset_id=asset.id,
                    processing_run_id=run.id,
                    segment_index=pseg.segment_index,
                    start_timestamp_ms=pseg.start_timestamp_ms,
                    end_timestamp_ms=pseg.end_timestamp_ms,
                    segment_strategy="fixed_window",
                    frame_count=len(pseg.frame_indices),
                    segment_fingerprint=seg_fp,
                )
                self.session.add(seg_row)

            run.total_frames = len(frame_rows)
            run.processed_frames = len(frame_rows)
            run.failed_frames = 0
            run.processing_status = "ready"
            run.error_summary = None
            run.completed_at = datetime.now(UTC)
            self.session.commit()
            self.session.refresh(run)

            f_gen = f_reused = s_gen = s_reused = 0
            if generate_embeddings and frame_rows:
                f_gen, f_reused, s_gen, s_reused = self._encode_frames_and_segments_for_run(
                    run=run,
                    asset=asset,
                    model_id=model_id,
                    staged_image_paths_by_frame_id=staged_paths_map,
                    generate_segments=generate_segment_embeddings,
                    regenerate=force_reprocess,
                )

            return ProcessVideoResult(
                run=run,
                reused=False,
                frames_extracted=len(frame_rows),
                segments_created=len(planned_segments),
                frame_embeddings_generated=f_gen,
                frame_embeddings_reused=f_reused,
                segment_embeddings_generated=s_gen,
                segment_embeddings_reused=s_reused,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            self.session.rollback()
            for rel in created_thumb_rels:
                self.storage.delete_stored_relative_path(rel)
            run_row = self.repo.get_processing_run_by_id(run.id)
            if run_row is not None and run_row.processing_status != "ready":
                run_row.processing_status = "failed"
                run_row.error_summary = str(exc)[:1000]
                run_row.completed_at = datetime.now(UTC)
                self.session.commit()

            if isinstance(
                exc,
                (VideoToolUnavailableError, VideoValidationError, VideoProcessingError),
            ):
                raise StorageError(f"Video frame processing failed: {exc}") from exc
            raise
        finally:
            if temp_extract_dir.is_dir():
                shutil.rmtree(temp_extract_dir, ignore_errors=True)

    def generate_frame_embeddings_batch(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        frame_ids: list[str] | None = None,
        limit: int | None = None,
        batch_size: int | None = None,
        regenerate: bool = False,
        generate_segment_embeddings: bool = True,
        model_id: str | None = None,
    ) -> BatchVideoFrameEmbeddingSummary:
        """Encode extracted video frames and mean-pooled segments in bounded CPU batches."""
        t0 = time.perf_counter()
        encoder, model = self.emb_service.get_or_load_encoder(model_id=model_id)
        job = self.media_repo.create_job("video_frame_embedding_generation", total_items=0)
        self.session.commit()

        frames = self.repo.list_frames_for_scope(
            dataset_id=dataset_id,
            media_ids=media_ids,
            frame_ids=frame_ids,
            limit=limit or 5000,
        )
        if limit is not None:
            frames = frames[:limit]

        job.total_items = len(frames)
        summary = BatchVideoFrameEmbeddingSummary(job=job, model=model)
        eff_batch = max(1, min(batch_size or self.settings.video_frame_batch_size, 32))

        pending: list[VideoFrame] = []
        affected_runs: dict[str, tuple[VideoProcessingRun, MediaAsset]] = {}

        for frame in frames:
            asset = frame.media_asset
            if not regenerate:
                existing = self.repo.get_frame_embedding_by_frame_and_model(frame.id, model.id)
                if existing is not None and self.is_frame_embedding_valid(
                    existing, frame, asset, model
                ):
                    summary.skipped_existing_frames += 1
                    job.processed_items += 1
                    job.skipped_items += 1
                    continue
            pending.append(frame)

        toolchain = resolve_ffmpeg_toolchain(
            ffmpeg_override=self.settings.ffmpeg_executable_override,
            ffprobe_override=self.settings.ffprobe_executable_override,
        )

        # Group pending frames by video asset to keep file resolution localized.
        by_asset: dict[str, list[VideoFrame]] = {}
        for frame in pending:
            by_asset.setdefault(frame.media_asset_id, []).append(frame)

        for asset_frames in by_asset.values():
            asset = asset_frames[0].media_asset
            try:
                video_path = self._resolve_video_file_path(asset)
            except Exception as exc:
                for _frame in asset_frames:
                    summary.failed_frames += 1
                    job.processed_items += 1
                    job.failed_items += 1
                    summary.errors.append(f"{asset.id}: {exc}")
                continue

            for start in range(0, len(asset_frames), eff_batch):
                chunk = asset_frames[start : start + eff_batch]
                imgs: list[Image.Image] = []
                valid_chunk: list[VideoFrame] = []
                try:
                    for frame in chunk:
                        try:
                            png_bytes = extract_single_frame_png_bytes(
                                video_path,
                                timestamp_ms=frame.timestamp_ms,
                                max_width=self.settings.video_extract_max_width,
                                max_height=self.settings.video_extract_max_height,
                                toolchain=toolchain,
                                timeout_seconds=self.settings.ffmpeg_timeout_seconds,
                                video_width=asset.width,
                                video_height=asset.height,
                            )
                            with Image.open(io.BytesIO(png_bytes)) as src_img:
                                imgs.append(
                                    convert_image_to_rgb(
                                        src_img,
                                        rgba_background=self.settings.rgba_background_color,
                                    )
                                )
                            valid_chunk.append(frame)
                        except Exception as exc:
                            summary.failed_frames += 1
                            job.processed_items += 1
                            job.failed_items += 1
                            summary.errors.append(f"{frame.id}: {exc}")

                    if valid_chunk:
                        encoded_list = encoder.encode_images(imgs)
                        for frame, enc in zip(valid_chunk, encoded_list, strict=True):
                            self._persist_frame_vector(
                                frame=frame,
                                asset=asset,
                                model=model,
                                vector=enc.embedding,
                                inference_device=enc.device,
                                inference_precision=enc.precision,
                            )
                            summary.newly_generated_frames += 1
                            job.processed_items += 1
                            job.successful_items += 1
                            run_obj = self.repo.get_processing_run_by_id(frame.processing_run_id)
                            if run_obj is not None:
                                affected_runs[run_obj.id] = (run_obj, asset)
                finally:
                    for img in imgs:
                        img.close()

        if generate_segment_embeddings:
            # Also ensure any run touched directly via already-present frames gets pooled.
            seen_run_ids: set[str] = set(affected_runs.keys())
            for frame in frames:
                if frame.processing_run_id not in seen_run_ids:
                    run_obj = self.repo.get_processing_run_by_id(frame.processing_run_id)
                    if run_obj is not None:
                        affected_runs[run_obj.id] = (run_obj, frame.media_asset)
                        seen_run_ids.add(run_obj.id)

            for run_obj, asset in affected_runs.values():
                s_gen, s_reused = self._generate_segment_embeddings_for_run(
                    run=run_obj,
                    asset=asset,
                    model=model,
                    regenerate=regenerate,
                )
                summary.segment_embeddings_generated += s_gen
                summary.segment_embeddings_reused += s_reused

        job.status = "completed_with_errors" if summary.errors else "completed"
        if summary.errors:
            job.error_summary = "; ".join(summary.errors[:20])[:1000]
        job.completed_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(job)
        summary.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return summary

    def encode_single_frame_on_demand(
        self,
        frame_id: str,
        *,
        model_id: str | None = None,
    ) -> tuple[VideoFrame, VideoFrameEmbedding, np.ndarray]:
        """Load cached CLIP vector for a frame or generate and persist it safely."""
        frame = self.get_frame_detail(frame_id)
        asset = self._resolve_ready_video_asset(frame.media_asset_id)
        encoder: MultimodalEncoder
        encoder, model = self.emb_service.get_or_load_encoder(model_id=model_id)

        existing = self.repo.get_frame_embedding_by_frame_and_model(frame.id, model.id)
        if existing is not None and self.is_frame_embedding_valid(existing, frame, asset, model):
            return frame, existing, self.load_persisted_frame_vector(existing)

        video_path = self._resolve_video_file_path(asset)
        toolchain = resolve_ffmpeg_toolchain(
            ffmpeg_override=self.settings.ffmpeg_executable_override,
            ffprobe_override=self.settings.ffprobe_executable_override,
        )
        png_bytes = extract_single_frame_png_bytes(
            video_path,
            timestamp_ms=frame.timestamp_ms,
            max_width=self.settings.video_extract_max_width,
            max_height=self.settings.video_extract_max_height,
            toolchain=toolchain,
            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            video_width=asset.width,
            video_height=asset.height,
        )
        with Image.open(io.BytesIO(png_bytes)) as src_img:
            rgb = convert_image_to_rgb(
                src_img,
                rgba_background=self.settings.rgba_background_color,
            )
            try:
                enc = encoder.encode_images([rgb])[0]
            finally:
                rgb.close()

        emb_row = self._persist_frame_vector(
            frame=frame,
            asset=asset,
            model=model,
            vector=enc.embedding,
            inference_device=enc.device,
            inference_precision=enc.precision,
        )
        return frame, emb_row, enc.embedding
