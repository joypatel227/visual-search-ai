"""Offline real RT-DETR R18vd + real CLIP ViT-B/32 end-to-end object search test."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from backend.tests.test_real_clip_integration import _clip_artifacts_ready
from ml.detection.model_manager import inspect_local_detector_artifacts
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry

REAL_TEAM_IMAGE = Path(r"D:\Shriyu\website\dist\assets\about\about-hero-team.webp")
REAL_GUARD_IMAGE = Path(r"D:\Shriyu\website\dist\assets\our-work\rakshak-web-showcase.jpg")


def _real_detector_and_clip_ready() -> bool:
    if not _clip_artifacts_ready():
        return False
    settings = Settings()
    st = inspect_local_detector_artifacts(
        settings.models_dir.resolve(),
        settings.default_detector_id,
        settings.default_detector_revision,
        storage_root=settings.storage_dir.resolve(),
        verify_provenance_checksum=True,
    )
    return st.available and REAL_TEAM_IMAGE.is_file() and REAL_GUARD_IMAGE.is_file()


@pytest.mark.skipif(
    not _real_detector_and_clip_ready(),
    reason="Real RT-DETR / CLIP offline artifacts or workspace images unavailable.",
)
def test_real_offline_rtdetr_clip_region_search(tmp_path: Path) -> None:
    """Verify offline RT-DETR detection -> CLIP region crop encoding -> object retrieval."""
    base_settings = Settings()
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        models_dir=base_settings.models_dir.resolve(),
        log_level="WARNING",
        device_preference="cpu",
        offline_mode=True,
        default_vector_backend="numpy",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    det_reg = DetectorRegistry(settings, paths.models_dir, paths.storage_dir)
    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=2)

    try:
        with db.session_scope() as session:
            media_svc = MediaService(session, settings, paths)
            a_team = media_svc.ingest_local_file(REAL_TEAM_IMAGE, source_type="local_folder").asset
            a_guard = media_svc.ingest_local_file(
                REAL_GUARD_IMAGE, source_type="local_folder"
            ).asset

            reg_svc = DetectionAndRegionService(session, settings, paths, det_reg, enc_reg)
            det_res = reg_svc.detect_dataset_or_media(media_ids=[a_team.id, a_guard.id])
            assert det_res.newly_detected == 2
            assert det_res.total_regions >= 10

            # Unload detector before loading CLIP to minimize peak host memory
            det_reg.unload_all()

            emb_res = reg_svc.encode_regions_batch(media_ids=[a_team.id, a_guard.id])
            assert emb_res.failed_items == 0
            assert emb_res.newly_generated == det_res.total_regions

            idx_svc = VectorIndexService(session, settings, paths, idx_reg)
            reg_idx = idx_svc.create_index(
                index_name="real_rtdetr_regions",
                model_id=emb_res.model.id,
                index_domain="region",
            )
            built = idx_svc.build_or_rebuild_index(reg_idx.id)
            assert built.index.status == "ready"
            assert built.index.vector_count == emb_res.newly_generated

            search_svc = SemanticSearchService(
                session, settings, paths, enc_reg, idx_reg, detector_registry=det_reg
            )
            laptop_search = search_svc.search_objects_by_text(
                query="a laptop computer with code on the screen",
                index_id=reg_idx.id,
                top_k=3,
                filters=ObjectSearchFilterParams(class_label="laptop"),
            )
            assert len(laptop_search.region_hits) >= 1
            assert laptop_search.region_hits[0].parent_media_id == a_team.id
            assert laptop_search.region_hits[0].class_label == "laptop"

            grouped = search_svc.search_objects_by_text(
                query="coffee cup on a wooden desk",
                index_id=reg_idx.id,
                top_k=2,
                group_by_parent_image=True,
            )
            assert grouped.grouped_hits[0].parent_media_id == a_team.id
            assert grouped.grouped_hits[0].best_region.class_label == "cup"

            # Region-to-region query using laptop region finds regions across index cleanly
            top_lap_region = laptop_search.region_hits[0].region_id
            r2r = search_svc.search_objects_by_region_id(
                region_id=top_lap_region,
                index_id=reg_idx.id,
                top_k=5,
                exclude_query_region=True,
            )
            assert len(r2r.region_hits) >= 1
            assert all(h.region_id != top_lap_region for h in r2r.region_hits)
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
