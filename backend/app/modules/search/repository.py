"""SQLAlchemy repository for vector indexes, stable vector IDs, and metadata filtering."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    DatasetAsset,
    MediaAsset,
    MediaEmbedding,
    MediaRegion,
    RegionEmbedding,
    VectorIndex,
    VectorIndexEntry,
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
    VideoSegment,
    VideoSegmentEmbedding,
)

MIME_BY_FORMAT: dict[str, str] = {
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}


class IndexRepository:
    """Database access layer for VectorIndex, VectorIndexEntry, and filtered lookups."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # VectorIndex operations
    # ------------------------------------------------------------------
    def create_index(self, index_row: VectorIndex) -> VectorIndex:
        self.session.add(index_row)
        self.session.flush()
        return index_row

    def get_index_by_id(self, index_id: str) -> VectorIndex | None:
        stmt = (
            select(VectorIndex)
            .options(selectinload(VectorIndex.model))
            .where(VectorIndex.id == index_id)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_index_by_name(self, index_name: str) -> VectorIndex | None:
        stmt = (
            select(VectorIndex)
            .options(selectinload(VectorIndex.model))
            .where(VectorIndex.index_name == index_name)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_index_by_scope(
        self,
        *,
        model_id: str,
        index_domain: str = "image",
        scope_type: str,
        dataset_id: str | None,
        backend_type: str,
    ) -> VectorIndex | None:
        stmt = (
            select(VectorIndex)
            .options(selectinload(VectorIndex.model))
            .where(
                VectorIndex.model_id == model_id,
                VectorIndex.index_domain == index_domain,
                VectorIndex.scope_type == scope_type,
                VectorIndex.backend_type == backend_type,
            )
        )
        if dataset_id is None:
            stmt = stmt.where(VectorIndex.dataset_id.is_(None))
        else:
            stmt = stmt.where(VectorIndex.dataset_id == dataset_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_indexes(
        self,
        *,
        model_id: str | None = None,
        index_domain: str | None = None,
        dataset_id: str | None = None,
        status: str | None = None,
    ) -> list[VectorIndex]:
        stmt = (
            select(VectorIndex)
            .options(selectinload(VectorIndex.model))
            .order_by(VectorIndex.created_at.desc(), VectorIndex.index_name.asc())
        )
        if model_id is not None:
            stmt = stmt.where(VectorIndex.model_id == model_id)
        if index_domain is not None:
            stmt = stmt.where(VectorIndex.index_domain == index_domain)
        if dataset_id is not None:
            stmt = stmt.where(VectorIndex.dataset_id == dataset_id)
        if status is not None:
            stmt = stmt.where(VectorIndex.status == status)
        return list(self.session.execute(stmt).scalars().all())

    def delete_index(self, index_row: VectorIndex) -> None:
        self.session.delete(index_row)
        self.session.flush()

    # ------------------------------------------------------------------
    # VectorIndexEntry & Eligible Embedding Queries
    # ------------------------------------------------------------------
    def list_entries(self, index_id: str) -> list[VectorIndexEntry]:
        stmt = (
            select(VectorIndexEntry)
            .where(VectorIndexEntry.index_id == index_id)
            .order_by(VectorIndexEntry.vector_id.asc())
        )
        return list(self.session.execute(stmt).scalars().all())

    def get_entries_by_vector_ids(
        self,
        index_id: str,
        vector_ids: list[int],
    ) -> dict[int, tuple[VectorIndexEntry, MediaAsset, MediaEmbedding]]:
        if not vector_ids:
            return {}
        stmt = (
            select(VectorIndexEntry, MediaAsset, MediaEmbedding)
            .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
            .join(MediaEmbedding, MediaEmbedding.id == VectorIndexEntry.media_embedding_id)
            .where(
                VectorIndexEntry.index_id == index_id,
                VectorIndexEntry.vector_id.in_(vector_ids),
                MediaAsset.processing_status == "ready",
                MediaEmbedding.processing_status == "ready",
            )
        )
        result: dict[int, tuple[VectorIndexEntry, MediaAsset, MediaEmbedding]] = {}
        for entry, asset, emb in self.session.execute(stmt).all():
            result[int(entry.vector_id)] = (entry, asset, emb)
        return result

    def fetch_dataset_memberships_map(
        self,
        media_asset_ids: list[str],
    ) -> dict[str, list[dict[str, str]]]:
        if not media_asset_ids:
            return {}
        stmt = (
            select(DatasetAsset.media_asset_id, DatasetAsset.dataset_id, DatasetAsset.split)
            .where(DatasetAsset.media_asset_id.in_(media_asset_ids))
            .order_by(DatasetAsset.created_at.asc())
        )
        grouped: dict[str, list[dict[str, str]]] = {mid: [] for mid in media_asset_ids}
        for media_id, ds_id, split in self.session.execute(stmt).all():
            grouped.setdefault(str(media_id), []).append(
                {"dataset_id": str(ds_id), "split": str(split)}
            )
        return grouped

    def fetch_eligible_embeddings_batch(
        self,
        *,
        model_id: str,
        dataset_id: str | None = None,
        batch_size: int = 128,
        after_created_at: datetime | None = None,
        after_id: str | None = None,
    ) -> list[tuple[MediaEmbedding, MediaAsset]]:
        """Fetch ready embeddings compatible with model_id in bounded deterministic batches."""
        stmt = (
            select(MediaEmbedding, MediaAsset)
            .join(MediaAsset, MediaAsset.id == MediaEmbedding.media_asset_id)
            .where(
                MediaEmbedding.model_id == model_id,
                MediaEmbedding.processing_status == "ready",
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "image",
                MediaEmbedding.source_sha256_hash == MediaAsset.sha256_hash,
            )
        )
        if dataset_id is not None:
            stmt = stmt.where(
                MediaAsset.id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        if after_created_at is not None and after_id is not None:
            stmt = stmt.where(
                or_(
                    MediaEmbedding.created_at > after_created_at,
                    and_(
                        MediaEmbedding.created_at == after_created_at,
                        MediaEmbedding.id > after_id,
                    ),
                )
            )
        stmt = stmt.order_by(MediaEmbedding.created_at.asc(), MediaEmbedding.id.asc()).limit(
            batch_size
        )
        return [(row[0], row[1]) for row in self.session.execute(stmt).all()]

    def find_eligible_vector_ids(
        self,
        index_id: str,
        *,
        index_dataset_id: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        media_type: str | None = None,
        image_format: str | None = None,
        source_type: str | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        exclude_media_id: str | None = None,
    ) -> set[int]:
        """Return exact set of vector_ids satisfying metadata filters and integrity checks."""
        stmt = (
            select(VectorIndexEntry.vector_id)
            .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
            .join(MediaEmbedding, MediaEmbedding.id == VectorIndexEntry.media_embedding_id)
            .where(
                VectorIndexEntry.index_id == index_id,
                VectorIndexEntry.sync_state == "synced",
                MediaAsset.processing_status == "ready",
                MediaEmbedding.processing_status == "ready",
                MediaEmbedding.source_sha256_hash == MediaAsset.sha256_hash,
                VectorIndexEntry.embedding_checksum == MediaEmbedding.embedding_checksum,
            )
        )

        effective_ds = dataset_id or index_dataset_id
        if effective_ds is not None or split is not None:
            ds_subq = select(DatasetAsset.media_asset_id)
            if effective_ds is not None:
                ds_subq = ds_subq.where(DatasetAsset.dataset_id == effective_ds)
            if split is not None:
                ds_subq = ds_subq.where(DatasetAsset.split == split)
            stmt = stmt.where(MediaAsset.id.in_(ds_subq))

        if media_type is not None:
            stmt = stmt.where(MediaAsset.media_type == media_type)
        if image_format is not None:
            mime = MIME_BY_FORMAT.get(image_format.strip().lower(), image_format)
            stmt = stmt.where(MediaAsset.mime_type == mime)
        if source_type is not None:
            stmt = stmt.where(MediaAsset.source_type == source_type)
        if min_width is not None:
            stmt = stmt.where(MediaAsset.width >= min_width)
        if max_width is not None:
            stmt = stmt.where(MediaAsset.width <= max_width)
        if min_height is not None:
            stmt = stmt.where(MediaAsset.height >= min_height)
        if max_height is not None:
            stmt = stmt.where(MediaAsset.height <= max_height)
        if created_after is not None:
            stmt = stmt.where(MediaAsset.created_at >= created_after)
        if created_before is not None:
            stmt = stmt.where(MediaAsset.created_at <= created_before)
        if exclude_media_id is not None:
            stmt = stmt.where(MediaAsset.id != exclude_media_id)

        return {int(vid) for vid in self.session.execute(stmt).scalars().all()}

    # ------------------------------------------------------------------
    # Region-Domain Vector Index Entry Lookups & Exact Metadata Filtering
    # ------------------------------------------------------------------
    def get_region_entries_by_vector_ids(
        self,
        index_id: str,
        vector_ids: list[int],
    ) -> dict[int, tuple[VectorIndexEntry, MediaRegion, MediaAsset, RegionEmbedding]]:
        if not vector_ids:
            return {}
        stmt = (
            select(VectorIndexEntry, MediaRegion, MediaAsset, RegionEmbedding)
            .join(MediaRegion, MediaRegion.id == VectorIndexEntry.region_id)
            .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
            .join(RegionEmbedding, RegionEmbedding.id == VectorIndexEntry.region_embedding_id)
            .where(
                VectorIndexEntry.index_id == index_id,
                VectorIndexEntry.vector_id.in_(vector_ids),
                MediaAsset.processing_status == "ready",
                RegionEmbedding.processing_status == "ready",
            )
        )
        result: dict[int, tuple[VectorIndexEntry, MediaRegion, MediaAsset, RegionEmbedding]] = {}
        for entry, region, asset, reg_emb in self.session.execute(stmt).all():
            result[int(entry.vector_id)] = (entry, region, asset, reg_emb)
        return result

    def fetch_eligible_region_embeddings_batch(
        self,
        *,
        model_id: str,
        dataset_id: str | None = None,
        batch_size: int = 128,
        after_created_at: datetime | None = None,
        after_id: str | None = None,
    ) -> list[tuple[RegionEmbedding, MediaRegion, MediaAsset]]:
        """Fetch ready RegionEmbeddings compatible with model_id in bounded batches."""
        stmt = (
            select(RegionEmbedding, MediaRegion, MediaAsset)
            .join(MediaRegion, MediaRegion.id == RegionEmbedding.region_id)
            .join(MediaAsset, MediaAsset.id == MediaRegion.parent_media_asset_id)
            .where(
                RegionEmbedding.model_id == model_id,
                RegionEmbedding.processing_status == "ready",
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "image",
                RegionEmbedding.source_sha256_hash == MediaAsset.sha256_hash,
            )
        )
        if dataset_id is not None:
            stmt = stmt.where(
                MediaAsset.id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        if after_created_at is not None and after_id is not None:
            stmt = stmt.where(
                or_(
                    RegionEmbedding.created_at > after_created_at,
                    and_(
                        RegionEmbedding.created_at == after_created_at,
                        RegionEmbedding.id > after_id,
                    ),
                )
            )
        stmt = stmt.order_by(
            RegionEmbedding.created_at.asc(),
            RegionEmbedding.id.asc(),
        ).limit(batch_size)
        return [(row[0], row[1], row[2]) for row in self.session.execute(stmt).all()]

    def find_eligible_region_vector_ids(
        self,
        index_id: str,
        *,
        index_dataset_id: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        media_type: str | None = None,
        image_format: str | None = None,
        source_type: str | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        class_label: str | None = None,
        min_confidence: float | None = None,
        min_area_pixels: float | None = None,
        region_type: str | None = None,
        exclude_region_id: str | None = None,
        exclude_media_id: str | None = None,
    ) -> set[int]:
        """Return exact set of region vector_ids matching object and media metadata filters."""
        stmt = (
            select(VectorIndexEntry.vector_id)
            .join(MediaRegion, MediaRegion.id == VectorIndexEntry.region_id)
            .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
            .join(RegionEmbedding, RegionEmbedding.id == VectorIndexEntry.region_embedding_id)
            .where(
                VectorIndexEntry.index_id == index_id,
                VectorIndexEntry.sync_state == "synced",
                VectorIndexEntry.region_embedding_id.is_not(None),
                MediaAsset.processing_status == "ready",
                RegionEmbedding.processing_status == "ready",
                RegionEmbedding.source_sha256_hash == MediaAsset.sha256_hash,
                VectorIndexEntry.embedding_checksum == RegionEmbedding.embedding_checksum,
            )
        )

        effective_ds = dataset_id or index_dataset_id
        if effective_ds is not None or split is not None:
            ds_subq = select(DatasetAsset.media_asset_id)
            if effective_ds is not None:
                ds_subq = ds_subq.where(DatasetAsset.dataset_id == effective_ds)
            if split is not None:
                ds_subq = ds_subq.where(DatasetAsset.split == split)
            stmt = stmt.where(MediaAsset.id.in_(ds_subq))

        if media_type is not None:
            stmt = stmt.where(MediaAsset.media_type == media_type)
        if image_format is not None:
            mime = MIME_BY_FORMAT.get(image_format.strip().lower(), image_format)
            stmt = stmt.where(MediaAsset.mime_type == mime)
        if source_type is not None:
            stmt = stmt.where(MediaAsset.source_type == source_type)
        if min_width is not None:
            stmt = stmt.where(MediaAsset.width >= min_width)
        if max_width is not None:
            stmt = stmt.where(MediaAsset.width <= max_width)
        if min_height is not None:
            stmt = stmt.where(MediaAsset.height >= min_height)
        if max_height is not None:
            stmt = stmt.where(MediaAsset.height <= max_height)
        if created_after is not None:
            stmt = stmt.where(MediaAsset.created_at >= created_after)
        if created_before is not None:
            stmt = stmt.where(MediaAsset.created_at <= created_before)
        if class_label is not None:
            stmt = stmt.where(MediaRegion.class_label == class_label.strip().lower())
        if min_confidence is not None:
            stmt = stmt.where(
                MediaRegion.confidence.is_not(None),
                MediaRegion.confidence >= min_confidence,
            )
        if min_area_pixels is not None:
            stmt = stmt.where(MediaRegion.area_pixels >= min_area_pixels)
        if region_type is not None:
            stmt = stmt.where(MediaRegion.region_type == region_type)
        if exclude_region_id is not None:
            stmt = stmt.where(MediaRegion.id != exclude_region_id)
        if exclude_media_id is not None:
            stmt = stmt.where(MediaAsset.id != exclude_media_id)

        return {int(vid) for vid in self.session.execute(stmt).scalars().all()}

    def map_media_ids_to_image_vectors(
        self,
        index_id: str,
        eligible_vector_ids: set[int],
    ) -> dict[str, tuple[int, MediaAsset, MediaEmbedding]]:
        """Resolve eligible image-domain vector entries keyed by MediaAsset.id."""
        if not eligible_vector_ids:
            return {}
        id_list = sorted(eligible_vector_ids)
        out: dict[str, tuple[int, MediaAsset, MediaEmbedding]] = {}
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            stmt = (
                select(VectorIndexEntry.vector_id, MediaAsset, MediaEmbedding)
                .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
                .join(MediaEmbedding, MediaEmbedding.id == VectorIndexEntry.media_embedding_id)
                .where(
                    VectorIndexEntry.index_id == index_id,
                    VectorIndexEntry.vector_id.in_(chunk),
                    MediaAsset.processing_status == "ready",
                    MediaEmbedding.processing_status == "ready",
                )
            )
            for vid, asset, emb in self.session.execute(stmt).all():
                out[asset.id] = (int(vid), asset, emb)
        return out

    def map_media_ids_to_region_vectors(
        self,
        region_index_id: str,
        eligible_vector_ids: set[int],
    ) -> dict[str, list[tuple[int, MediaRegion, MediaAsset, RegionEmbedding]]]:
        """Resolve eligible region-domain entries grouped by parent MediaAsset.id."""
        if not eligible_vector_ids:
            return {}
        id_list = sorted(eligible_vector_ids)
        grouped: dict[str, list[tuple[int, MediaRegion, MediaAsset, RegionEmbedding]]] = {}
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            stmt = (
                select(VectorIndexEntry.vector_id, MediaRegion, MediaAsset, RegionEmbedding)
                .join(MediaRegion, MediaRegion.id == VectorIndexEntry.region_id)
                .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
                .join(
                    RegionEmbedding,
                    RegionEmbedding.id == VectorIndexEntry.region_embedding_id,
                )
                .where(
                    VectorIndexEntry.index_id == region_index_id,
                    VectorIndexEntry.vector_id.in_(chunk),
                    MediaAsset.processing_status == "ready",
                    RegionEmbedding.processing_status == "ready",
                )
            )
            for vid, region, asset, reg_emb in self.session.execute(stmt).all():
                grouped.setdefault(asset.id, []).append((int(vid), region, asset, reg_emb))
        return grouped

    def find_media_ids_with_excluded_classes(
        self,
        media_ids: list[str],
        excluded_class_labels: set[str],
    ) -> set[str]:
        """Return MediaAsset IDs containing verified detector regions matching excluded classes."""
        if not media_ids or not excluded_class_labels:
            return set()
        normalized = sorted({c.strip().lower() for c in excluded_class_labels if c.strip()})
        if not normalized:
            return set()
        found: set[str] = set()
        for start in range(0, len(media_ids), 500):
            chunk = media_ids[start : start + 500]
            stmt = (
                select(MediaRegion.parent_media_asset_id)
                .where(
                    MediaRegion.parent_media_asset_id.in_(chunk),
                    MediaRegion.class_label.in_(normalized),
                )
                .distinct()
            )
            for mid in self.session.execute(stmt).scalars().all():
                found.add(str(mid))
        return found

    # ------------------------------------------------------------------
    # Video-Frame & Video-Segment Domain Index Lookups & Exact Filters
    # ------------------------------------------------------------------
    def _apply_common_video_filters(
        self,
        stmt: Any,
        *,
        index_dataset_id: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        source_type: str | None = None,
        video_codec: str | None = None,
        container_format: str | None = None,
        has_audio: bool | None = None,
        min_duration_ms: int | None = None,
        max_duration_ms: int | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        target_media_id: str | None = None,
        exclude_media_id: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> Any:
        effective_ds = dataset_id or index_dataset_id
        if effective_ds is not None or split is not None:
            ds_subq = select(DatasetAsset.media_asset_id)
            if effective_ds is not None:
                ds_subq = ds_subq.where(DatasetAsset.dataset_id == effective_ds)
            if split is not None:
                ds_subq = ds_subq.where(DatasetAsset.split == split)
            stmt = stmt.where(MediaAsset.id.in_(ds_subq))

        if source_type is not None:
            stmt = stmt.where(MediaAsset.source_type == source_type)
        if video_codec is not None:
            stmt = stmt.where(VideoMetadata.video_codec == video_codec.strip().lower())
        if container_format is not None:
            stmt = stmt.where(
                VideoMetadata.container_format.contains(container_format.strip().lower())
            )
        if has_audio is not None:
            stmt = stmt.where(VideoMetadata.has_audio.is_(has_audio))
        if min_duration_ms is not None:
            stmt = stmt.where(VideoMetadata.duration_ms >= min_duration_ms)
        if max_duration_ms is not None:
            stmt = stmt.where(VideoMetadata.duration_ms <= max_duration_ms)
        if min_width is not None:
            stmt = stmt.where(MediaAsset.width >= min_width)
        if max_width is not None:
            stmt = stmt.where(MediaAsset.width <= max_width)
        if min_height is not None:
            stmt = stmt.where(MediaAsset.height >= min_height)
        if max_height is not None:
            stmt = stmt.where(MediaAsset.height <= max_height)
        if target_media_id is not None:
            stmt = stmt.where(MediaAsset.id == target_media_id)
        if exclude_media_id is not None:
            stmt = stmt.where(MediaAsset.id != exclude_media_id)
        if created_after is not None:
            stmt = stmt.where(MediaAsset.created_at >= created_after)
        if created_before is not None:
            stmt = stmt.where(MediaAsset.created_at <= created_before)
        return stmt

    def fetch_eligible_video_frame_embeddings_batch(
        self,
        *,
        model_id: str,
        dataset_id: str | None = None,
        batch_size: int = 128,
        after_created_at: datetime | None = None,
        after_id: str | None = None,
    ) -> list[tuple[VideoFrameEmbedding, VideoFrame, MediaAsset]]:
        """Fetch ready VideoFrameEmbeddings compatible with model_id in bounded batches."""
        stmt = (
            select(VideoFrameEmbedding, VideoFrame, MediaAsset)
            .join(VideoFrame, VideoFrame.id == VideoFrameEmbedding.video_frame_id)
            .join(MediaAsset, MediaAsset.id == VideoFrameEmbedding.media_asset_id)
            .where(
                VideoFrameEmbedding.model_id == model_id,
                VideoFrameEmbedding.processing_status == "ready",
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "video",
                VideoFrameEmbedding.source_sha256_hash == MediaAsset.sha256_hash,
            )
        )
        if dataset_id is not None:
            stmt = stmt.where(
                MediaAsset.id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        if after_created_at is not None and after_id is not None:
            stmt = stmt.where(
                or_(
                    VideoFrameEmbedding.created_at > after_created_at,
                    and_(
                        VideoFrameEmbedding.created_at == after_created_at,
                        VideoFrameEmbedding.id > after_id,
                    ),
                )
            )
        stmt = stmt.order_by(
            VideoFrameEmbedding.created_at.asc(),
            VideoFrameEmbedding.id.asc(),
        ).limit(batch_size)
        return [(row[0], row[1], row[2]) for row in self.session.execute(stmt).all()]

    def find_eligible_video_frame_vector_ids(
        self,
        index_id: str,
        *,
        index_dataset_id: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        source_type: str | None = None,
        video_codec: str | None = None,
        container_format: str | None = None,
        has_audio: bool | None = None,
        min_duration_ms: int | None = None,
        max_duration_ms: int | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        min_timestamp_ms: int | None = None,
        max_timestamp_ms: int | None = None,
        target_media_id: str | None = None,
        exclude_media_id: str | None = None,
        exclude_frame_id: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> set[int]:
        """Return exact eligible video_frame vector_ids matching video and frame filters."""
        stmt = (
            select(VectorIndexEntry.vector_id)
            .join(VideoFrame, VideoFrame.id == VectorIndexEntry.video_frame_id)
            .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
            .join(VideoMetadata, VideoMetadata.media_asset_id == MediaAsset.id)
            .join(
                VideoFrameEmbedding,
                VideoFrameEmbedding.id == VectorIndexEntry.video_frame_embedding_id,
            )
            .where(
                VectorIndexEntry.index_id == index_id,
                VectorIndexEntry.sync_state == "synced",
                VectorIndexEntry.video_frame_embedding_id.is_not(None),
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "video",
                VideoFrameEmbedding.processing_status == "ready",
                VideoFrameEmbedding.source_sha256_hash == MediaAsset.sha256_hash,
                VectorIndexEntry.embedding_checksum == VideoFrameEmbedding.embedding_checksum,
            )
        )
        stmt = self._apply_common_video_filters(
            stmt,
            index_dataset_id=index_dataset_id,
            dataset_id=dataset_id,
            split=split,
            source_type=source_type,
            video_codec=video_codec,
            container_format=container_format,
            has_audio=has_audio,
            min_duration_ms=min_duration_ms,
            max_duration_ms=max_duration_ms,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            target_media_id=target_media_id,
            exclude_media_id=exclude_media_id,
            created_after=created_after,
            created_before=created_before,
        )
        if min_timestamp_ms is not None:
            stmt = stmt.where(VideoFrame.timestamp_ms >= min_timestamp_ms)
        if max_timestamp_ms is not None:
            stmt = stmt.where(VideoFrame.timestamp_ms <= max_timestamp_ms)
        if exclude_frame_id is not None:
            stmt = stmt.where(VideoFrame.id != exclude_frame_id)
        return {int(vid) for vid in self.session.execute(stmt).scalars().all()}

    def get_video_frame_entries_by_vector_ids(
        self,
        index_id: str,
        vector_ids: list[int],
    ) -> dict[
        int,
        tuple[VectorIndexEntry, VideoFrame, MediaAsset, VideoFrameEmbedding, VideoMetadata | None],
    ]:
        if not vector_ids:
            return {}
        out: dict[
            int,
            tuple[
                VectorIndexEntry,
                VideoFrame,
                MediaAsset,
                VideoFrameEmbedding,
                VideoMetadata | None,
            ],
        ] = {}
        id_list = sorted(vector_ids)
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            stmt = (
                select(
                    VectorIndexEntry,
                    VideoFrame,
                    MediaAsset,
                    VideoFrameEmbedding,
                    VideoMetadata,
                )
                .join(VideoFrame, VideoFrame.id == VectorIndexEntry.video_frame_id)
                .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
                .join(
                    VideoFrameEmbedding,
                    VideoFrameEmbedding.id == VectorIndexEntry.video_frame_embedding_id,
                )
                .outerjoin(VideoMetadata, VideoMetadata.media_asset_id == MediaAsset.id)
                .where(
                    VectorIndexEntry.index_id == index_id,
                    VectorIndexEntry.vector_id.in_(chunk),
                    MediaAsset.processing_status == "ready",
                    VideoFrameEmbedding.processing_status == "ready",
                )
            )
            for entry, frame, asset, emb, meta in self.session.execute(stmt).all():
                out[int(entry.vector_id)] = (entry, frame, asset, emb, meta)
        return out

    def fetch_eligible_video_segment_embeddings_batch(
        self,
        *,
        model_id: str,
        dataset_id: str | None = None,
        batch_size: int = 128,
        after_created_at: datetime | None = None,
        after_id: str | None = None,
    ) -> list[tuple[VideoSegmentEmbedding, VideoSegment, MediaAsset]]:
        """Fetch ready VideoSegmentEmbeddings compatible with model_id in bounded batches."""
        stmt = (
            select(VideoSegmentEmbedding, VideoSegment, MediaAsset)
            .join(VideoSegment, VideoSegment.id == VideoSegmentEmbedding.video_segment_id)
            .join(MediaAsset, MediaAsset.id == VideoSegmentEmbedding.media_asset_id)
            .where(
                VideoSegmentEmbedding.model_id == model_id,
                VideoSegmentEmbedding.processing_status == "ready",
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "video",
            )
        )
        if dataset_id is not None:
            stmt = stmt.where(
                MediaAsset.id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )
        if after_created_at is not None and after_id is not None:
            stmt = stmt.where(
                or_(
                    VideoSegmentEmbedding.created_at > after_created_at,
                    and_(
                        VideoSegmentEmbedding.created_at == after_created_at,
                        VideoSegmentEmbedding.id > after_id,
                    ),
                )
            )
        stmt = stmt.order_by(
            VideoSegmentEmbedding.created_at.asc(),
            VideoSegmentEmbedding.id.asc(),
        ).limit(batch_size)
        return [(row[0], row[1], row[2]) for row in self.session.execute(stmt).all()]

    def find_eligible_video_segment_vector_ids(
        self,
        index_id: str,
        *,
        index_dataset_id: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        source_type: str | None = None,
        video_codec: str | None = None,
        container_format: str | None = None,
        has_audio: bool | None = None,
        min_duration_ms: int | None = None,
        max_duration_ms: int | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        min_timestamp_ms: int | None = None,
        max_timestamp_ms: int | None = None,
        target_media_id: str | None = None,
        exclude_media_id: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> set[int]:
        """Return exact eligible video_segment vector_ids matching video and window filters."""
        stmt = (
            select(VectorIndexEntry.vector_id)
            .join(VideoSegment, VideoSegment.id == VectorIndexEntry.video_segment_id)
            .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
            .join(VideoMetadata, VideoMetadata.media_asset_id == MediaAsset.id)
            .join(
                VideoSegmentEmbedding,
                VideoSegmentEmbedding.id == VectorIndexEntry.video_segment_embedding_id,
            )
            .where(
                VectorIndexEntry.index_id == index_id,
                VectorIndexEntry.sync_state == "synced",
                VectorIndexEntry.video_segment_embedding_id.is_not(None),
                MediaAsset.processing_status == "ready",
                MediaAsset.media_type == "video",
                VideoSegmentEmbedding.processing_status == "ready",
                VectorIndexEntry.embedding_checksum == VideoSegmentEmbedding.embedding_checksum,
            )
        )
        stmt = self._apply_common_video_filters(
            stmt,
            index_dataset_id=index_dataset_id,
            dataset_id=dataset_id,
            split=split,
            source_type=source_type,
            video_codec=video_codec,
            container_format=container_format,
            has_audio=has_audio,
            min_duration_ms=min_duration_ms,
            max_duration_ms=max_duration_ms,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            target_media_id=target_media_id,
            exclude_media_id=exclude_media_id,
            created_after=created_after,
            created_before=created_before,
        )
        if min_timestamp_ms is not None:
            stmt = stmt.where(VideoSegment.end_timestamp_ms >= min_timestamp_ms)
        if max_timestamp_ms is not None:
            stmt = stmt.where(VideoSegment.start_timestamp_ms <= max_timestamp_ms)
        return {int(vid) for vid in self.session.execute(stmt).scalars().all()}

    def get_video_segment_entries_by_vector_ids(
        self,
        index_id: str,
        vector_ids: list[int],
    ) -> dict[
        int,
        tuple[
            VectorIndexEntry,
            VideoSegment,
            MediaAsset,
            VideoSegmentEmbedding,
            VideoMetadata | None,
        ],
    ]:
        if not vector_ids:
            return {}
        out: dict[
            int,
            tuple[
                VectorIndexEntry,
                VideoSegment,
                MediaAsset,
                VideoSegmentEmbedding,
                VideoMetadata | None,
            ],
        ] = {}
        id_list = sorted(vector_ids)
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            stmt = (
                select(
                    VectorIndexEntry,
                    VideoSegment,
                    MediaAsset,
                    VideoSegmentEmbedding,
                    VideoMetadata,
                )
                .join(VideoSegment, VideoSegment.id == VectorIndexEntry.video_segment_id)
                .join(MediaAsset, MediaAsset.id == VectorIndexEntry.media_asset_id)
                .join(
                    VideoSegmentEmbedding,
                    VideoSegmentEmbedding.id == VectorIndexEntry.video_segment_embedding_id,
                )
                .outerjoin(VideoMetadata, VideoMetadata.media_asset_id == MediaAsset.id)
                .where(
                    VectorIndexEntry.index_id == index_id,
                    VectorIndexEntry.vector_id.in_(chunk),
                    MediaAsset.processing_status == "ready",
                    VideoSegmentEmbedding.processing_status == "ready",
                )
            )
            for entry, seg, asset, emb, meta in self.session.execute(stmt).all():
                out[int(entry.vector_id)] = (entry, seg, asset, emb, meta)
        return out
