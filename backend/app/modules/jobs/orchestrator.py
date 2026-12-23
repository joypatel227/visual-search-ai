"""Stage-wise idempotent media and dataset processing orchestrator."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import LexicalIndexState, RegionEmbedding, VectorIndex
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.lexical_service import LexicalIndexService
from backend.app.modules.video.service import VideoIntelligenceService
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Raised cleanly at safe stage boundaries when cooperative cancellation triggers."""


class MediaProcessingOrchestrator:
    """Executes idempotent image and video processing stages with safe cancel hooks."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
        index_registry: LoadedIndexRegistry,
        detector_registry: DetectorRegistry | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.index_registry = index_registry
        self.detector_registry = detector_registry
        self.media_repo = MediaRepository(session)
        self.emb_service = EmbeddingService(session, settings, storage_paths, encoder_registry)
        self.index_service = VectorIndexService(session, settings, storage_paths, index_registry)
        self.lexical_service = LexicalIndexService(session, settings)

    def _check_cancel(self, should_cancel: Callable[[], bool] | None) -> None:
        if should_cancel is not None and should_cancel():
            raise JobCancelledError("Job cancelled cooperatively between stages.")

    def _sync_relevant_indexes(
        self,
        *,
        domains: tuple[str, ...],
        model_id: str | None,
        create_missing_indexes: bool,
    ) -> dict[str, Any]:
        synced: list[dict[str, Any]] = []
        created: list[str] = []
        for dom in domains:
            candidates = list(
                self.session.execute(select(VectorIndex).where(VectorIndex.index_domain == dom))
                .scalars()
                .all()
            )
            if not candidates and create_missing_indexes:
                default_name = {
                    "image": self.settings.default_index_name,
                    "region": self.settings.default_region_index_name,
                    "video_frame": self.settings.default_video_frame_index_name,
                    "video_segment": self.settings.default_video_segment_index_name,
                }.get(dom, f"global_{dom}_clip_vit_b32")
                if self.index_service.repo.get_index_by_name(default_name) is None:
                    row = self.index_service.create_index(
                        index_name=default_name,
                        model_id=model_id,
                        index_domain=dom,
                        scope_type="global",
                    )
                    candidates.append(row)
                    created.append(row.id)

            for idx_row in candidates:
                res = (
                    self.index_service.build_or_rebuild_index(idx_row.id, rebuild=False)
                    if not idx_row.active_generation
                    else self.index_service.sync_index(idx_row.id)
                )
                synced.append(
                    {
                        "index_id": idx_row.id,
                        "index_domain": dom,
                        "vector_count": res.index.vector_count,
                        "added": res.added_count,
                        "removed": res.removed_count,
                    }
                )

        lex_state = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        lexical_synced = False
        if (
            lex_state is not None and lex_state.status in {"ready", "stale"}
        ) or create_missing_indexes:
            self.lexical_service.rebuild_or_sync(force_rebuild=False)
            lexical_synced = True

        return {
            "synced_indexes": synced,
            "created_index_ids": created,
            "lexical_synced": lexical_synced,
        }

    def process_media_asset(
        self,
        media_id: str,
        *,
        generate_embedding: bool = True,
        detect_objects: bool = False,
        generate_region_embeddings: bool = False,
        sample_video_frames: bool = True,
        generate_video_embeddings: bool = True,
        sync_indexes: bool = True,
        create_missing_indexes: bool = False,
        force: bool = False,
        model_id: str | None = None,
        on_stage: Callable[[str, float], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run bounded idempotent stages for one ready image or video asset."""
        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Media asset not found.")

        outcomes: dict[str, Any] = {
            "media_id": asset.id,
            "media_type": asset.media_type,
        }
        resolved_model_id: str | None = model_id

        if asset.media_type == "image":
            self._check_cancel(should_cancel)
            if generate_embedding:
                if on_stage:
                    on_stage("image_embedding", 20.0)
                emb_res = self.emb_service.encode_media_asset(
                    asset.id,
                    model_id=model_id,
                    force=force,
                    return_vector=False,
                )
                resolved_model_id = emb_res.model.id
                outcomes["embedding"] = {
                    "embedding_id": emb_res.embedding.id,
                    "model_id": emb_res.model.id,
                    "reused": emb_res.reused,
                }

            self._check_cancel(should_cancel)
            if detect_objects and self.detector_registry is not None:
                if on_stage:
                    on_stage("object_detection", 50.0)
                det_svc = DetectionAndRegionService(
                    self.session,
                    self.settings,
                    self.storage_paths,
                    self.detector_registry,
                    self.encoder_registry,
                )
                det_res = det_svc.detect_media_asset(asset.id, force=force)
                outcomes["detection"] = {
                    "run_id": det_res.run.id,
                    "region_count": len(det_res.regions),
                    "reused": det_res.reused,
                }

            self._check_cancel(should_cancel)
            if generate_region_embeddings and self.detector_registry is not None:
                if on_stage:
                    on_stage("region_embeddings", 75.0)
                det_svc = DetectionAndRegionService(
                    self.session,
                    self.settings,
                    self.storage_paths,
                    self.detector_registry,
                    self.encoder_registry,
                )
                reg_sum = det_svc.encode_regions_batch(
                    media_ids=[asset.id],
                    regenerate=force,
                    model_id=resolved_model_id,
                )
                resolved_model_id = reg_sum.model.id
                outcomes["region_embeddings"] = {
                    "newly_generated": reg_sum.newly_generated,
                    "skipped_existing": reg_sum.skipped_existing,
                    "failed": reg_sum.failed_items,
                }

            self._check_cancel(should_cancel)
            if sync_indexes:
                if on_stage:
                    on_stage("index_synchronization", 90.0)
                active_domains: list[str] = ["image"]
                if detect_objects or generate_region_embeddings:
                    active_domains.append("region")
                outcomes["index_sync"] = self._sync_relevant_indexes(
                    domains=tuple(active_domains),
                    model_id=resolved_model_id,
                    create_missing_indexes=create_missing_indexes,
                )
        else:
            self._check_cancel(should_cancel)
            if sample_video_frames or generate_video_embeddings:
                if on_stage:
                    on_stage("video_processing_and_embedding", 45.0)
                vid_svc = VideoIntelligenceService(
                    self.session,
                    self.settings,
                    self.storage_paths,
                    self.encoder_registry,
                )
                v_res = vid_svc.process_video(
                    asset.id,
                    generate_embeddings=generate_video_embeddings,
                    generate_segment_embeddings=generate_video_embeddings,
                    force_reprocess=force,
                    model_id=model_id,
                )
                outcomes["video_processing"] = {
                    "run_id": v_res.run.id,
                    "reused": v_res.reused,
                    "frames_extracted": v_res.frames_extracted,
                    "segments_created": v_res.segments_created,
                    "frame_embeddings_generated": v_res.frame_embeddings_generated,
                    "segment_embeddings_generated": v_res.segment_embeddings_generated,
                }

            self._check_cancel(should_cancel)
            if sync_indexes:
                if on_stage:
                    on_stage("video_index_synchronization", 90.0)
                outcomes["index_sync"] = self._sync_relevant_indexes(
                    domains=("video_frame", "video_segment"),
                    model_id=resolved_model_id,
                    create_missing_indexes=create_missing_indexes,
                )

        if on_stage:
            on_stage("completed", 100.0)
        return outcomes

    def process_dataset(
        self,
        dataset_id: str,
        *,
        generate_embeddings: bool = True,
        detect_objects: bool = False,
        generate_region_embeddings: bool = False,
        process_videos: bool = True,
        sync_indexes: bool = True,
        force: bool = False,
        max_assets: int | None = None,
        on_progress: Callable[[str, float, int, int, int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Process dataset media safely asset-by-asset with isolated failures & cancel hooks."""
        ds = self.media_repo.get_dataset_by_id(dataset_id)
        if ds is None:
            raise NotFoundError("Dataset not found.")

        assets, _ = self.media_repo.list_media(
            limit=max_assets or 2000,
            offset=0,
            processing_status="ready",
            dataset_id=dataset_id,
        )
        total = len(assets)
        processed = successful = failed = skipped = 0
        errors: list[str] = []

        for idx, asset in enumerate(assets, start=1):
            self._check_cancel(should_cancel)
            if asset.media_type == "video" and not process_videos:
                processed += 1
                skipped += 1
            else:
                try:
                    self.process_media_asset(
                        asset.id,
                        generate_embedding=generate_embeddings,
                        detect_objects=detect_objects,
                        generate_region_embeddings=generate_region_embeddings,
                        sample_video_frames=process_videos,
                        generate_video_embeddings=process_videos,
                        sync_indexes=False,
                        force=force,
                        should_cancel=should_cancel,
                    )
                    processed += 1
                    successful += 1
                except JobCancelledError:
                    raise
                except Exception as exc:
                    processed += 1
                    failed += 1
                    errors.append(f"{asset.id}: {exc}")

            if on_progress:
                pct = round((idx / float(max(total, 1))) * 90.0, 2)
                on_progress(
                    f"dataset_asset_{idx}_of_{total}",
                    pct,
                    processed,
                    successful,
                    failed,
                    skipped,
                )

        if sync_indexes:
            self._check_cancel(should_cancel)
            has_images = any(a.media_type == "image" for a in assets)
            has_videos = any(a.media_type == "video" for a in assets)
            domains: list[str] = []
            if generate_embeddings and has_images:
                domains.append("image")
            has_existing_regions = (
                has_images
                and self.session.execute(select(RegionEmbedding.id).limit(1)).scalar_one_or_none()
                is not None
            )
            if (detect_objects or generate_region_embeddings or has_existing_regions) and has_images:
                domains.append("region")
            if process_videos and has_videos:
                domains.extend(["video_frame", "video_segment"])
            if domains:
                self._sync_relevant_indexes(
                    domains=tuple(dict.fromkeys(domains)),
                    model_id=None,
                    create_missing_indexes=True,
                )

        if on_progress:
            on_progress("completed", 100.0, processed, successful, failed, skipped)
        return {
            "dataset_id": dataset_id,
            "total_assets": total,
            "processed": processed,
            "successful": successful,
            "failed": failed,
            "skipped": skipped,
            "errors": errors,
        }
