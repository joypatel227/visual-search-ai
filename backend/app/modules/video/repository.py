"""SQLAlchemy repository for Phase 07 video metadata, runs, frames, segments, and embeddings."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    DatasetAsset,
    MediaAsset,
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
    VideoProcessingRun,
    VideoSegment,
    VideoSegmentEmbedding,
)


class VideoRepository:
    """Database access layer for video domain entities and embeddings."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_video_metadata(self, media_asset_id: str) -> VideoMetadata | None:
        return self.session.execute(
            select(VideoMetadata).where(VideoMetadata.media_asset_id == media_asset_id)
        ).scalar_one_or_none()

    def get_latest_processing_run(
        self,
        media_asset_id: str,
        *,
        status: str | None = None,
    ) -> VideoProcessingRun | None:
        stmt = (
            select(VideoProcessingRun)
            .where(VideoProcessingRun.media_asset_id == media_asset_id)
            .order_by(VideoProcessingRun.created_at.desc(), VideoProcessingRun.id.desc())
            .limit(1)
        )
        if status is not None:
            stmt = stmt.where(VideoProcessingRun.processing_status == status)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_ready_run_by_fingerprint(
        self,
        *,
        media_asset_id: str,
        source_checksum: str,
        sampling_config_fingerprint: str,
    ) -> VideoProcessingRun | None:
        stmt = select(VideoProcessingRun).where(
            VideoProcessingRun.media_asset_id == media_asset_id,
            VideoProcessingRun.source_checksum == source_checksum,
            VideoProcessingRun.sampling_config_fingerprint == sampling_config_fingerprint,
            VideoProcessingRun.processing_status == "ready",
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_processing_run_by_id(self, run_id: str) -> VideoProcessingRun | None:
        return self.session.execute(
            select(VideoProcessingRun).where(VideoProcessingRun.id == run_id)
        ).scalar_one_or_none()

    def list_frames_for_video(
        self,
        media_asset_id: str,
        *,
        processing_run_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[VideoFrame], int]:
        base = select(VideoFrame).where(VideoFrame.media_asset_id == media_asset_id)
        count_stmt = select(func.count(VideoFrame.id)).where(
            VideoFrame.media_asset_id == media_asset_id
        )
        if processing_run_id is not None:
            base = base.where(VideoFrame.processing_run_id == processing_run_id)
            count_stmt = count_stmt.where(VideoFrame.processing_run_id == processing_run_id)

        total = int(self.session.execute(count_stmt).scalar_one())
        items = list(
            self.session.execute(
                base.options(selectinload(VideoFrame.embeddings))
                .order_by(VideoFrame.timestamp_ms.asc(), VideoFrame.frame_number.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return items, total

    def list_segments_for_video(
        self,
        media_asset_id: str,
        *,
        processing_run_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[VideoSegment], int]:
        base = select(VideoSegment).where(VideoSegment.media_asset_id == media_asset_id)
        count_stmt = select(func.count(VideoSegment.id)).where(
            VideoSegment.media_asset_id == media_asset_id
        )
        if processing_run_id is not None:
            base = base.where(VideoSegment.processing_run_id == processing_run_id)
            count_stmt = count_stmt.where(VideoSegment.processing_run_id == processing_run_id)

        total = int(self.session.execute(count_stmt).scalar_one())
        items = list(
            self.session.execute(
                base.options(selectinload(VideoSegment.embeddings))
                .order_by(VideoSegment.start_timestamp_ms.asc(), VideoSegment.segment_index.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return items, total

    def get_frame_by_id(self, frame_id: str) -> VideoFrame | None:
        return self.session.execute(
            select(VideoFrame)
            .options(
                selectinload(VideoFrame.embeddings),
                selectinload(VideoFrame.media_asset),
                selectinload(VideoFrame.processing_run),
            )
            .where(VideoFrame.id == frame_id)
        ).scalar_one_or_none()

    def get_frame_embedding_by_frame_and_model(
        self,
        video_frame_id: str,
        model_id: str,
    ) -> VideoFrameEmbedding | None:
        return self.session.execute(
            select(VideoFrameEmbedding).where(
                VideoFrameEmbedding.video_frame_id == video_frame_id,
                VideoFrameEmbedding.model_id == model_id,
            )
        ).scalar_one_or_none()

    def get_segment_embedding_by_segment_and_model(
        self,
        video_segment_id: str,
        model_id: str,
        aggregation_strategy: str = "mean_pool",
    ) -> VideoSegmentEmbedding | None:
        return self.session.execute(
            select(VideoSegmentEmbedding).where(
                VideoSegmentEmbedding.video_segment_id == video_segment_id,
                VideoSegmentEmbedding.model_id == model_id,
                VideoSegmentEmbedding.aggregation_strategy == aggregation_strategy,
            )
        ).scalar_one_or_none()

    def list_frames_for_scope(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        frame_ids: list[str] | None = None,
        limit: int = 2000,
    ) -> list[VideoFrame]:
        stmt = (
            select(VideoFrame)
            .join(MediaAsset, MediaAsset.id == VideoFrame.media_asset_id)
            .join(VideoProcessingRun, VideoProcessingRun.id == VideoFrame.processing_run_id)
            .options(selectinload(VideoFrame.media_asset))
            .where(
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "video",
                VideoProcessingRun.processing_status == "ready",
            )
        )
        if frame_ids is not None:
            if not frame_ids:
                return []
            stmt = stmt.where(VideoFrame.id.in_(frame_ids))
        if media_ids is not None:
            if not media_ids:
                return []
            stmt = stmt.where(VideoFrame.media_asset_id.in_(media_ids))
        if dataset_id is not None:
            stmt = stmt.where(
                VideoFrame.media_asset_id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        stmt = stmt.order_by(
            VideoFrame.media_asset_id.asc(),
            VideoFrame.timestamp_ms.asc(),
            VideoFrame.frame_number.asc(),
        ).limit(limit)
        return list(self.session.execute(stmt).scalars().all())

    def list_ready_videos_for_scope(
        self,
        *,
        dataset_id: str | None = None,
        media_ids: list[str] | None = None,
        limit: int = 200,
    ) -> list[MediaAsset]:
        stmt = select(MediaAsset).where(
            MediaAsset.media_type == "video",
            MediaAsset.processing_status == "ready",
        )
        if media_ids is not None:
            if not media_ids:
                return []
            stmt = stmt.where(MediaAsset.id.in_(media_ids))
        if dataset_id is not None:
            stmt = stmt.where(
                MediaAsset.id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        stmt = stmt.order_by(MediaAsset.created_at.asc(), MediaAsset.id.asc()).limit(limit)
        return list(self.session.execute(stmt).scalars().all())
