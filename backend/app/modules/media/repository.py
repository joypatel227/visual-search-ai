"""SQLAlchemy repository for media assets, datasets, captions, jobs, and statistics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    Dataset,
    DatasetAsset,
    DetectionRun,
    LexicalDocument,
    MediaAsset,
    MediaCaption,
    MediaEmbedding,
    MediaRegion,
    ProcessingJob,
    VectorIndex,
    VectorIndexEntry,
    VideoFrame,
    VideoSegment,
)


@dataclass(frozen=True)
class CrossSplitDuplicateItem:
    """Identical media asset (SHA-256) present across multiple dataset splits."""

    media_asset_id: str
    sha256_hash: str
    splits: list[str]
    dataset_ids: list[str]


class MediaRepository:
    """Database access layer for Phase 02 media and dataset persistence."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # MediaAsset operations
    # ------------------------------------------------------------------
    def get_media_by_id(self, media_id: str) -> MediaAsset | None:
        stmt = (
            select(MediaAsset)
            .options(
                selectinload(MediaAsset.captions),
                selectinload(MediaAsset.dataset_memberships),
            )
            .where(MediaAsset.id == media_id)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_media_by_sha256(self, sha256_hash: str) -> MediaAsset | None:
        stmt = select(MediaAsset).where(MediaAsset.sha256_hash == sha256_hash)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_media(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        media_type: str | None = None,
        processing_status: str | None = None,
        source_type: str | None = None,
        dataset_id: str | None = None,
        search_query: str | None = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
    ) -> tuple[list[MediaAsset], int]:
        base = select(MediaAsset)
        count_stmt = select(func.count(func.distinct(MediaAsset.id)))

        if dataset_id is not None:
            base = base.join(DatasetAsset, DatasetAsset.media_asset_id == MediaAsset.id).where(
                DatasetAsset.dataset_id == dataset_id
            )
            count_stmt = count_stmt.join(
                DatasetAsset, DatasetAsset.media_asset_id == MediaAsset.id
            ).where(DatasetAsset.dataset_id == dataset_id)

        if media_type is not None:
            base = base.where(MediaAsset.media_type == media_type)
            count_stmt = count_stmt.where(MediaAsset.media_type == media_type)
        if processing_status is not None:
            base = base.where(MediaAsset.processing_status == processing_status)
            count_stmt = count_stmt.where(MediaAsset.processing_status == processing_status)
        if source_type is not None:
            base = base.where(MediaAsset.source_type == source_type)
            count_stmt = count_stmt.where(MediaAsset.source_type == source_type)
        if search_query and search_query.strip():
            pattern = f"%{search_query.strip()}%"
            base = base.where(MediaAsset.original_filename.ilike(pattern))
            count_stmt = count_stmt.where(MediaAsset.original_filename.ilike(pattern))

        sort_columns = {
            "created_at": MediaAsset.created_at,
            "original_filename": MediaAsset.original_filename,
            "file_size_bytes": MediaAsset.file_size_bytes,
            "width": MediaAsset.width,
        }
        col = sort_columns.get(sort_by, MediaAsset.created_at)
        order_expr = col.asc() if sort_order == "asc" else col.desc()

        total = int(self.session.execute(count_stmt).scalar_one())
        items_stmt = (
            base.distinct().order_by(order_expr, MediaAsset.id.asc()).limit(limit).offset(offset)
        )
        items = list(self.session.execute(items_stmt).scalars().all())
        return items, total

    def add_media(self, asset: MediaAsset) -> MediaAsset:
        self.session.add(asset)
        self.session.flush()
        return asset

    def delete_media(self, asset: MediaAsset) -> None:
        self.session.delete(asset)
        self.session.flush()

    # ------------------------------------------------------------------
    # Dataset & Membership operations
    # ------------------------------------------------------------------
    def create_dataset(self, dataset: Dataset) -> Dataset:
        self.session.add(dataset)
        self.session.flush()
        return dataset

    def get_dataset_by_id(self, dataset_id: str) -> Dataset | None:
        stmt = select(Dataset).where(Dataset.id == dataset_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_dataset_by_name(self, name: str) -> Dataset | None:
        stmt = select(Dataset).where(Dataset.name == name)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_datasets(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[tuple[Dataset, int]], int]:
        total = int(self.session.execute(select(func.count(Dataset.id))).scalar_one())
        counts_subq = (
            select(
                DatasetAsset.dataset_id,
                func.count(DatasetAsset.id).label("asset_count"),
            )
            .group_by(DatasetAsset.dataset_id)
            .subquery()
        )
        stmt = (
            select(Dataset, func.coalesce(counts_subq.c.asset_count, 0))
            .outerjoin(counts_subq, Dataset.id == counts_subq.c.dataset_id)
            .order_by(Dataset.created_at.desc(), Dataset.name.asc())
            .limit(limit)
            .offset(offset)
        )
        rows = [(row[0], int(row[1])) for row in self.session.execute(stmt).all()]
        return rows, total

    def get_dataset_membership(
        self,
        dataset_id: str,
        media_asset_id: str,
        split: str,
    ) -> DatasetAsset | None:
        stmt = select(DatasetAsset).where(
            DatasetAsset.dataset_id == dataset_id,
            DatasetAsset.media_asset_id == media_asset_id,
            DatasetAsset.split == split,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_dataset_memberships_for_media(self, media_asset_id: str) -> list[DatasetAsset]:
        stmt = select(DatasetAsset).where(DatasetAsset.media_asset_id == media_asset_id)
        return list(self.session.execute(stmt).scalars().all())

    def get_or_create_dataset_membership(
        self,
        *,
        dataset_id: str,
        media_asset_id: str,
        split: str = "unspecified",
        external_sample_id: str | None = None,
    ) -> tuple[DatasetAsset, bool]:
        existing = self.get_dataset_membership(dataset_id, media_asset_id, split)
        if existing is not None:
            if external_sample_id and not existing.external_sample_id:
                existing.external_sample_id = external_sample_id
                self.session.flush()
            return existing, False

        membership = DatasetAsset(
            dataset_id=dataset_id,
            media_asset_id=media_asset_id,
            split=split,
            external_sample_id=external_sample_id,
        )
        self.session.add(membership)
        self.session.flush()
        return membership, True

    def delete_dataset_memberships_for_media(
        self,
        *,
        dataset_id: str,
        media_asset_id: str,
    ) -> int:
        stmt = select(DatasetAsset).where(
            DatasetAsset.dataset_id == dataset_id,
            DatasetAsset.media_asset_id == media_asset_id,
        )
        rows = list(self.session.execute(stmt).scalars().all())
        for row in rows:
            self.session.delete(row)
        self.session.flush()
        return len(rows)

    def list_dataset_assets(
        self,
        dataset_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        split: str | None = None,
    ) -> tuple[list[DatasetAsset], int]:
        base = (
            select(DatasetAsset)
            .options(
                selectinload(DatasetAsset.media_asset).selectinload(MediaAsset.captions),
                selectinload(DatasetAsset.captions),
            )
            .where(DatasetAsset.dataset_id == dataset_id)
        )
        count_stmt = select(func.count(DatasetAsset.id)).where(
            DatasetAsset.dataset_id == dataset_id
        )
        if split is not None:
            base = base.where(DatasetAsset.split == split)
            count_stmt = count_stmt.where(DatasetAsset.split == split)

        total = int(self.session.execute(count_stmt).scalar_one())
        items = list(
            self.session.execute(
                base.order_by(DatasetAsset.created_at.desc(), DatasetAsset.id.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return items, total

    # ------------------------------------------------------------------
    # Captions
    # ------------------------------------------------------------------
    def add_caption_if_missing(
        self,
        *,
        media_asset_id: str,
        dataset_asset_id: str | None,
        caption: str,
        language: str = "en",
        source: str = "manual",
    ) -> tuple[MediaCaption, bool]:
        cleaned = caption.strip()
        stmt = select(MediaCaption).where(
            MediaCaption.media_asset_id == media_asset_id,
            MediaCaption.dataset_asset_id == dataset_asset_id,
            MediaCaption.caption == cleaned,
            MediaCaption.language == language,
        )
        existing = self.session.execute(stmt).scalar_one_or_none()
        if existing is not None:
            return existing, False

        row = MediaCaption(
            media_asset_id=media_asset_id,
            dataset_asset_id=dataset_asset_id,
            caption=cleaned,
            language=language,
            source=source,
        )
        self.session.add(row)
        self.session.flush()
        return row, True

    # ------------------------------------------------------------------
    # ProcessingJob operations
    # ------------------------------------------------------------------
    def create_job(self, job_type: str, *, total_items: int = 0) -> ProcessingJob:
        job = ProcessingJob(
            job_type=job_type,
            status="running",
            total_items=total_items,
            started_at=datetime.now(UTC),
        )
        self.session.add(job)
        self.session.flush()
        return job

    def get_job_by_id(self, job_id: str) -> ProcessingJob | None:
        return self.session.execute(
            select(ProcessingJob).where(ProcessingJob.id == job_id)
        ).scalar_one_or_none()

    def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 20,
    ) -> list[ProcessingJob]:
        stmt = select(ProcessingJob).order_by(ProcessingJob.created_at.desc()).limit(limit)
        if status is not None:
            stmt = stmt.where(ProcessingJob.status == status)
        return list(self.session.execute(stmt).scalars().all())

    def list_jobs_paginated(
        self,
        *,
        status: str | None = None,
        job_type: str | None = None,
        media_asset_id: str | None = None,
        dataset_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ProcessingJob], int, int]:
        stmt = select(ProcessingJob)
        cnt_stmt = select(func.count(ProcessingJob.id))
        if status is not None:
            stmt = stmt.where(ProcessingJob.status == status)
            cnt_stmt = cnt_stmt.where(ProcessingJob.status == status)
        if job_type is not None:
            stmt = stmt.where(ProcessingJob.job_type == job_type)
            cnt_stmt = cnt_stmt.where(ProcessingJob.job_type == job_type)
        if media_asset_id is not None:
            stmt = stmt.where(ProcessingJob.media_asset_id == media_asset_id)
            cnt_stmt = cnt_stmt.where(ProcessingJob.media_asset_id == media_asset_id)
        if dataset_id is not None:
            stmt = stmt.where(ProcessingJob.dataset_id == dataset_id)
            cnt_stmt = cnt_stmt.where(ProcessingJob.dataset_id == dataset_id)

        total = int(self.session.execute(cnt_stmt).scalar_one())
        active_cnt = int(
            self.session.execute(
                select(func.count(ProcessingJob.id)).where(
                    ProcessingJob.status.in_(["queued", "running", "cancel_requested"])
                )
            ).scalar_one()
        )
        items = list(
            self.session.execute(
                stmt.order_by(ProcessingJob.created_at.desc(), ProcessingJob.id.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return items, total, active_cnt

    def compute_asset_processing_status(self, asset: MediaAsset) -> dict[str, Any]:
        """Compute lightweight embedding, detection, video, lexical, and index states."""
        emb_count = int(
            self.session.execute(
                select(func.count(MediaEmbedding.id)).where(
                    MediaEmbedding.media_asset_id == asset.id,
                    MediaEmbedding.processing_status == "ready",
                )
            ).scalar_one()
        )
        region_count = int(
            self.session.execute(
                select(func.count(MediaRegion.id)).where(
                    MediaRegion.parent_media_asset_id == asset.id
                )
            ).scalar_one()
        )
        det_ready = (
            int(
                self.session.execute(
                    select(func.count(DetectionRun.id)).where(
                        DetectionRun.media_asset_id == asset.id,
                        DetectionRun.processing_status == "ready",
                    )
                ).scalar_one()
            )
            > 0
        )
        vf_count = int(
            self.session.execute(
                select(func.count(VideoFrame.id)).where(VideoFrame.media_asset_id == asset.id)
            ).scalar_one()
        )
        vs_count = int(
            self.session.execute(
                select(func.count(VideoSegment.id)).where(VideoSegment.media_asset_id == asset.id)
            ).scalar_one()
        )
        lex_exists = (
            self.session.execute(
                select(LexicalDocument.id).where(LexicalDocument.media_asset_id == asset.id)
            ).scalar_one_or_none()
            is not None
        )
        idx_rows = list(
            self.session.execute(
                select(VectorIndex.index_domain, VectorIndex.status, VectorIndexEntry.sync_state)
                .join(VectorIndexEntry, VectorIndexEntry.index_id == VectorIndex.id)
                .where(VectorIndexEntry.media_asset_id == asset.id)
            ).all()
        )
        indexed_domains = sorted({str(dom) for dom, _st, _ss in idx_rows})
        stale_count = sum(1 for _dom, st, ss in idx_rows if st == "stale" or ss == "stale")
        return {
            "media_id": asset.id,
            "media_type": asset.media_type,
            "file_processing_status": asset.processing_status,
            "embedding_ready": emb_count > 0,
            "embedding_count": emb_count,
            "detection_ready": det_ready,
            "region_count": region_count,
            "video_processed": vf_count > 0 or vs_count > 0,
            "video_frame_count": vf_count,
            "video_segment_count": vs_count,
            "lexical_indexed": lex_exists,
            "indexed_domains": indexed_domains,
            "stale_index_count": stale_count,
        }

    # ------------------------------------------------------------------
    # Computed statistics & cross-split duplicate detection
    # ------------------------------------------------------------------
    def compute_statistics(self, *, dataset_id: str | None = None) -> dict[str, Any]:
        """Compute live SQL statistics and detect cross-split duplicate image hashes."""
        if dataset_id is not None:
            asset_ids_subq = select(DatasetAsset.media_asset_id).where(
                DatasetAsset.dataset_id == dataset_id
            )
            media_filter = MediaAsset.id.in_(asset_ids_subq)
            membership_filter = DatasetAsset.dataset_id == dataset_id
        else:
            media_filter = True  # type: ignore[assignment]
            membership_filter = True  # type: ignore[assignment]

        total_media_assets = int(
            self.session.execute(select(func.count(MediaAsset.id)).where(media_filter)).scalar_one()
        )
        total_dataset_memberships = int(
            self.session.execute(
                select(func.count(DatasetAsset.id)).where(membership_filter)
            ).scalar_one()
        )
        unique_images = int(
            self.session.execute(
                select(func.count(func.distinct(MediaAsset.sha256_hash))).where(
                    media_filter,
                    MediaAsset.media_type == "image",
                )
            ).scalar_one()
        )
        total_storage_bytes = int(
            self.session.execute(
                select(func.coalesce(func.sum(MediaAsset.file_size_bytes), 0)).where(media_filter)
            ).scalar_one()
        )

        # Processing status counts
        status_counts = {"pending": 0, "processing": 0, "ready": 0, "failed": 0}
        for row_status, cnt in self.session.execute(
            select(MediaAsset.processing_status, func.count(MediaAsset.id))
            .where(media_filter)
            .group_by(MediaAsset.processing_status)
        ).all():
            status_counts[str(row_status)] = int(cnt)

        # Format distribution
        format_distribution: dict[str, int] = {}
        for mime, cnt in self.session.execute(
            select(MediaAsset.mime_type, func.count(MediaAsset.id))
            .where(media_filter)
            .group_by(MediaAsset.mime_type)
        ).all():
            format_distribution[str(mime)] = int(cnt)

        # Dimension distribution
        dim_row = self.session.execute(
            select(
                func.min(MediaAsset.width),
                func.max(MediaAsset.width),
                func.avg(MediaAsset.width),
                func.min(MediaAsset.height),
                func.max(MediaAsset.height),
                func.avg(MediaAsset.height),
            ).where(media_filter)
        ).one()

        resolution_buckets = {
            "small_lt_512px": 0,
            "medium_512_to_1920px": 0,
            "large_gt_1920px": 0,
        }
        for w, h in self.session.execute(
            select(MediaAsset.width, MediaAsset.height).where(media_filter)
        ).all():
            longest = max(int(w), int(h))
            if longest < 512:
                resolution_buckets["small_lt_512px"] += 1
            elif longest <= 1920:
                resolution_buckets["medium_512_to_1920px"] += 1
            else:
                resolution_buckets["large_gt_1920px"] += 1

        # Split counts
        split_counts = {"train": 0, "validation": 0, "test": 0, "unspecified": 0}
        for split_name, cnt in self.session.execute(
            select(DatasetAsset.split, func.count(DatasetAsset.id))
            .where(membership_filter)
            .group_by(DatasetAsset.split)
        ).all():
            split_counts[str(split_name)] = int(cnt)

        # Caption count
        if dataset_id is not None:
            da_ids_subq = select(DatasetAsset.id).where(DatasetAsset.dataset_id == dataset_id)
            caption_count = int(
                self.session.execute(
                    select(func.count(MediaCaption.id)).where(
                        MediaCaption.dataset_asset_id.in_(da_ids_subq)
                    )
                ).scalar_one()
            )
        else:
            caption_count = int(
                self.session.execute(select(func.count(MediaCaption.id))).scalar_one()
            )

        # Duplicate & cross-split analysis
        duplicate_files_reused = max(0, total_dataset_memberships - total_media_assets)
        cross_split_stmt = select(
            DatasetAsset.media_asset_id,
            MediaAsset.sha256_hash,
            DatasetAsset.split,
            DatasetAsset.dataset_id,
        ).join(MediaAsset, MediaAsset.id == DatasetAsset.media_asset_id)
        if dataset_id is not None:
            # Inspect all memberships for assets appearing inside the target dataset
            # so cross-dataset split leakage is also surfaced accurately.
            cross_split_stmt = cross_split_stmt.where(
                DatasetAsset.media_asset_id.in_(
                    select(DatasetAsset.media_asset_id).where(DatasetAsset.dataset_id == dataset_id)
                )
            )

        grouped: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"sha256_hash": "", "splits": set(), "dataset_ids": set()}
        )
        for media_id, sha256, split_val, ds_id in self.session.execute(cross_split_stmt).all():
            entry = grouped[str(media_id)]
            entry["sha256_hash"] = str(sha256)
            entry["splits"].add(str(split_val))
            entry["dataset_ids"].add(str(ds_id))

        cross_split_duplicates = [
            CrossSplitDuplicateItem(
                media_asset_id=media_id,
                sha256_hash=info["sha256_hash"],
                splits=sorted(info["splits"]),
                dataset_ids=sorted(info["dataset_ids"]),
            )
            for media_id, info in grouped.items()
            if len(info["splits"]) > 1
        ]

        return {
            "total_media_assets": total_media_assets,
            "total_dataset_memberships": total_dataset_memberships,
            "unique_images": unique_images,
            "duplicate_files_reused": duplicate_files_reused,
            "processing_status_counts": status_counts,
            "format_distribution": format_distribution,
            "dimension_distribution": {
                "min_width": int(dim_row[0]) if dim_row[0] is not None else None,
                "max_width": int(dim_row[1]) if dim_row[1] is not None else None,
                "avg_width": round(float(dim_row[2]), 2) if dim_row[2] is not None else None,
                "min_height": int(dim_row[3]) if dim_row[3] is not None else None,
                "max_height": int(dim_row[4]) if dim_row[4] is not None else None,
                "avg_height": round(float(dim_row[5]), 2) if dim_row[5] is not None else None,
                "buckets": resolution_buckets,
            },
            "total_storage_bytes": total_storage_bytes,
            "caption_count": caption_count,
            "split_counts": split_counts,
            "cross_split_duplicate_count": len(cross_split_duplicates),
            "cross_split_duplicates": [
                {
                    "media_asset_id": item.media_asset_id,
                    "sha256_hash": item.sha256_hash,
                    "splits": item.splits,
                    "dataset_ids": item.dataset_ids,
                }
                for item in cross_split_duplicates
            ],
        }
