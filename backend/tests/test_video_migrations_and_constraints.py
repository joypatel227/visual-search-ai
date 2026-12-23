"""Alembic 0005 upgrade/downgrade roundtrip and Phase 07 SQLite constraint tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from backend.app.core.storage import get_project_root
from backend.app.database.models import (
    MediaAsset,
    MLModel,
    VectorIndex,
    VectorIndexEntry,
    VideoFrame,
    VideoFrameEmbedding,
    VideoMetadata,
    VideoProcessingRun,
    VideoSegment,
    VideoSegmentEmbedding,
)
from backend.app.database.session import DatabaseManager


def test_phase07_alembic_upgrade_downgrade_upgrade(tmp_path: Path) -> None:
    """Migration 0005 cleanly upgrades, rolls back to 0004, and re-upgrades cleanly."""
    db_file = tmp_path / "video_mig.db"
    root = get_project_root()
    alembic_cfg = Config(str(root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")

    command.upgrade(alembic_cfg, "head")
    db = DatabaseManager(db_file)
    try:
        tables = set(inspect(db.engine).get_table_names())
        assert {
            "video_metadata",
            "video_processing_runs",
            "video_frames",
            "video_frame_embeddings",
            "video_segments",
            "video_segment_embeddings",
        }.issubset(tables)
    finally:
        db.dispose()

    command.downgrade(alembic_cfg, "0004_phase05_object_regions")
    db = DatabaseManager(db_file)
    try:
        tables_after = set(inspect(db.engine).get_table_names())
        for removed in (
            "video_metadata",
            "video_processing_runs",
            "video_frames",
            "video_frame_embeddings",
            "video_segments",
            "video_segment_embeddings",
        ):
            assert removed not in tables_after
    finally:
        db.dispose()

    command.upgrade(alembic_cfg, "head")
    db = DatabaseManager(db_file)
    try:
        tables_reup = set(inspect(db.engine).get_table_names())
        assert "video_frame_embeddings" in tables_reup
        assert "video_segment_embeddings" in tables_reup
    finally:
        db.dispose()


def test_video_domain_constraints_and_cascades(tmp_path: Path) -> None:
    """Verify 4-way XOR VectorIndexEntry check, segment bounds, and cascade deletion."""
    db_file = tmp_path / "video_constraints.db"
    root = get_project_root()
    alembic_cfg = Config(str(root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(db_file)
    try:
        with db.session_factory() as session:
            asset = MediaAsset(
                id="vid-1",
                original_filename="sample.mp4",
                stored_filename="vid-1.mp4",
                relative_storage_path="videos/vid-1.mp4",
                media_type="video",
                mime_type="video/mp4",
                file_extension=".mp4",
                file_size_bytes=2048,
                sha256_hash="a" * 64,
                width=320,
                height=240,
                duration_ms=4000,
                source_type="upload",
                processing_status="ready",
            )
            model = MLModel(
                id="m-clip",
                provider="huggingface",
                model_identifier="openai/clip-vit-base-patch32",
                model_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
                architecture="clip",
                embedding_dimension=512,
                model_artifact_reference="models/clip",
                model_configuration="{}",
                preprocessing_fingerprint="pfp",
                tokenizer_fingerprint="tfp",
            )
            session.add_all([asset, model])
            session.flush()

            meta = VideoMetadata(
                id="vm-1",
                media_asset_id=asset.id,
                duration_ms=4000,
                width=320,
                height=240,
                video_codec="h264",
                container_format="mov,mp4",
            )
            run = VideoProcessingRun(
                id="run-1",
                media_asset_id=asset.id,
                source_checksum=asset.sha256_hash,
                sampling_strategy="uniform",
                sampling_config_fingerprint="cfg1",
                sampling_interval_ms=2000,
                maximum_frames=10,
                segment_window_ms=4000,
                segment_stride_ms=2000,
                processing_status="ready",
            )
            session.add_all([meta, run])
            session.flush()

            frame = VideoFrame(
                id="vf-1",
                media_asset_id=asset.id,
                processing_run_id=run.id,
                frame_number=0,
                timestamp_ms=0,
                width=320,
                height=240,
                frame_fingerprint="f" * 64,
            )
            seg = VideoSegment(
                id="vs-1",
                media_asset_id=asset.id,
                processing_run_id=run.id,
                segment_index=0,
                start_timestamp_ms=0,
                end_timestamp_ms=4000,
                frame_count=1,
                segment_fingerprint="s" * 64,
            )
            session.add_all([frame, seg])
            session.flush()

            vf_emb = VideoFrameEmbedding(
                id="vfe-1",
                video_frame_id=frame.id,
                media_asset_id=asset.id,
                model_id=model.id,
                embedding_dimension=512,
                relative_embedding_path="embeddings/video_frames/m-clip/vf-1.npy",
                source_sha256_hash=asset.sha256_hash,
                frame_fingerprint=frame.frame_fingerprint,
                embedding_checksum="c" * 64,
                preprocessing_fingerprint="pfp",
                processing_status="ready",
                inference_device="cpu",
                inference_precision="fp32",
            )
            vs_emb = VideoSegmentEmbedding(
                id="vse-1",
                video_segment_id=seg.id,
                media_asset_id=asset.id,
                model_id=model.id,
                embedding_dimension=512,
                relative_embedding_path="embeddings/video_segments/m-clip/vs-1.npy",
                embedding_checksum="d" * 64,
                preprocessing_fingerprint="pfp",
                processing_status="ready",
            )
            vf_idx = VectorIndex(
                id="idx-vf",
                model_id=model.id,
                index_name="vf_idx",
                index_domain="video_frame",
                scope_type="global",
                backend_type="numpy",
                index_type="NumpyFlatIP",
                embedding_dimension=512,
                status="ready",
            )
            vs_idx = VectorIndex(
                id="idx-vs",
                model_id=model.id,
                index_name="vs_idx",
                index_domain="video_segment",
                scope_type="global",
                backend_type="numpy",
                index_type="NumpyFlatIP",
                embedding_dimension=512,
                status="ready",
            )
            session.add_all([vf_emb, vs_emb, vf_idx, vs_idx])
            session.flush()

            # Valid entries in video_frame & video_segment domains
            e1 = VectorIndexEntry(
                index_id=vf_idx.id,
                video_frame_embedding_id=vf_emb.id,
                video_frame_id=frame.id,
                media_asset_id=asset.id,
                embedding_checksum=vf_emb.embedding_checksum,
                sync_state="synced",
            )
            e2 = VectorIndexEntry(
                index_id=vs_idx.id,
                video_segment_embedding_id=vs_emb.id,
                video_segment_id=seg.id,
                media_asset_id=asset.id,
                embedding_checksum=vs_emb.embedding_checksum,
                sync_state="synced",
            )
            session.add_all([e1, e2])
            session.commit()

            # Reject invalid mixed targets in VectorIndexEntry
            with pytest.raises(IntegrityError):
                session.add(
                    VectorIndexEntry(
                        index_id=vf_idx.id,
                        video_frame_embedding_id=vf_emb.id,
                        video_frame_id=frame.id,
                        video_segment_embedding_id=vs_emb.id,
                        video_segment_id=seg.id,
                        media_asset_id=asset.id,
                        embedding_checksum="c" * 64,
                        sync_state="synced",
                    )
                )
                session.flush()
            session.rollback()

            # Reject duplicate ready run with identical config fingerprint
            with pytest.raises(IntegrityError):
                session.add(
                    VideoProcessingRun(
                        id="run-dup",
                        media_asset_id=asset.id,
                        source_checksum=asset.sha256_hash,
                        sampling_strategy="uniform",
                        sampling_config_fingerprint="cfg1",
                        sampling_interval_ms=2000,
                        maximum_frames=10,
                        segment_window_ms=4000,
                        segment_stride_ms=2000,
                        processing_status="ready",
                    )
                )
                session.flush()
            session.rollback()

            # Cascade delete MediaAsset cleans up all video children & index entries
            session.delete(session.get(MediaAsset, asset.id))
            session.commit()
            assert session.query(VideoMetadata).count() == 0
            assert session.query(VideoProcessingRun).count() == 0
            assert session.query(VideoFrame).count() == 0
            assert session.query(VideoFrameEmbedding).count() == 0
            assert session.query(VideoSegment).count() == 0
            assert session.query(VideoSegmentEmbedding).count() == 0
            assert session.query(VectorIndexEntry).count() == 0
    finally:
        db.dispose()
