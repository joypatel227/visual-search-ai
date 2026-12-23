"""Tests for Alembic migrations and SQLite domain constraints."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from backend.app.core.storage import get_project_root
from backend.app.database.models import (
    Dataset,
    DatasetAsset,
    DetectionRun,
    DetectorModel,
    MediaAsset,
    MediaCaption,
    MediaEmbedding,
    MediaRegion,
    MLModel,
    RegionEmbedding,
    VectorIndex,
    VectorIndexEntry,
)
from backend.app.database.session import DatabaseManager


def test_alembic_upgrade_downgrade_roundtrip(tmp_path: Path) -> None:
    """Alembic migrations cleanly create, downgrade, and recreate all tables."""
    db_file = tmp_path / "migrated.db"
    root = get_project_root()
    alembic_cfg = Config(str(root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")

    command.upgrade(alembic_cfg, "head")
    db = DatabaseManager(db_file)
    try:
        tables = set(inspect(db.engine).get_table_names())
        assert {
            "media_assets",
            "datasets",
            "dataset_assets",
            "media_captions",
            "processing_jobs",
            "ml_models",
            "media_embeddings",
            "vector_indexes",
            "vector_index_entries",
            "detector_models",
            "detection_runs",
            "media_regions",
            "region_embeddings",
            "alembic_version",
        }.issubset(tables)
    finally:
        db.dispose()

    command.downgrade(alembic_cfg, "base")
    db = DatabaseManager(db_file)
    try:
        tables_after_down = set(inspect(db.engine).get_table_names())
        assert "media_assets" not in tables_after_down
        assert "ml_models" not in tables_after_down
        assert "media_embeddings" not in tables_after_down
        assert "vector_indexes" not in tables_after_down
        assert "vector_index_entries" not in tables_after_down
        assert "detector_models" not in tables_after_down
        assert "detection_runs" not in tables_after_down
        assert "media_regions" not in tables_after_down
        assert "region_embeddings" not in tables_after_down
    finally:
        db.dispose()

    command.upgrade(alembic_cfg, "head")


def test_database_constraints_and_cascades(tmp_path: Path) -> None:
    """Unique hashes, check constraints, foreign keys, and cascades are enforced."""
    db_file = tmp_path / "constraints.db"
    root = get_project_root()
    alembic_cfg = Config(str(root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(db_file)
    try:
        with db.session_scope() as session:
            ds = Dataset(name="ds1", description="test", source="local", dataset_type="custom")
            asset = MediaAsset(
                original_filename="a.jpg",
                stored_filename="a1.jpg",
                relative_storage_path="images/a1.jpg",
                media_type="image",
                mime_type="image/jpeg",
                file_extension=".jpg",
                file_size_bytes=123,
                sha256_hash="0" * 64,
                width=10,
                height=10,
                source_type="upload",
                processing_status="ready",
            )
            session.add_all([ds, asset])
            session.flush()
            da = DatasetAsset(dataset_id=ds.id, media_asset_id=asset.id, split="train")
            session.add(da)
            session.flush()
            session.add(
                MediaCaption(
                    media_asset_id=asset.id,
                    dataset_asset_id=da.id,
                    caption="A valid caption",
                )
            )

        # Duplicate SHA-256 fails uniqueness
        with pytest.raises(IntegrityError), db.session_scope() as session:
            session.add(
                MediaAsset(
                    original_filename="b.jpg",
                    stored_filename="b1.jpg",
                    relative_storage_path="images/b1.jpg",
                    media_type="image",
                    mime_type="image/jpeg",
                    file_extension=".jpg",
                    file_size_bytes=123,
                    sha256_hash="0" * 64,
                    width=10,
                    height=10,
                    source_type="upload",
                    processing_status="ready",
                )
            )

        # Empty caption fails check constraint
        with pytest.raises(IntegrityError), db.session_scope() as session:
            existing_asset = session.execute(text("SELECT id FROM media_assets")).scalar_one()
            session.add(MediaCaption(media_asset_id=existing_asset, caption="   "))

        # Deleting dataset cascades dataset_assets and linked captions
        with db.session_scope() as session:
            ds_row = session.query(Dataset).filter_by(name="ds1").one()
            session.delete(ds_row)

        with db.session_scope() as session:
            assert session.query(DatasetAsset).count() == 0
            assert session.query(MediaCaption).count() == 0
            assert session.query(MediaAsset).count() == 1

            # Verify MLModel and MediaEmbedding constraints & cascade delete on MediaAsset
            asset_id = session.execute(text("SELECT id FROM media_assets")).scalar_one()
            model = MLModel(
                provider="huggingface",
                model_identifier="openai/clip-vit-base-patch32",
                model_revision="rev-test",
                architecture="CLIPModel",
                embedding_dimension=512,
                model_artifact_reference="models/test",
                model_configuration="{}",
                preprocessing_fingerprint="a" * 64,
                tokenizer_fingerprint="b" * 64,
            )
            session.add(model)
            session.flush()
            session.add(
                MediaEmbedding(
                    media_asset_id=asset_id,
                    model_id=model.id,
                    embedding_dimension=512,
                    dtype="float32",
                    normalized=True,
                    relative_embedding_path="embeddings/m1/a1.npy",
                    source_sha256_hash="0" * 64,
                    embedding_checksum="1" * 64,
                    preprocessing_fingerprint="a" * 64,
                    processing_status="ready",
                    inference_device="cpu",
                    inference_precision="fp32",
                )
            )

        with db.session_scope() as session:
            assert session.query(MediaEmbedding).count() == 1
            media_row = session.query(MediaAsset).one()
            session.delete(media_row)

        with db.session_scope() as session:
            assert session.query(MediaEmbedding).count() == 0
            assert session.query(MLModel).count() == 1
    finally:
        db.dispose()


def test_vector_index_constraints_autoincrement_and_cascades(tmp_path: Path) -> None:
    """Verify partial unique scope indexes, non-reused autoincrement vector IDs, and cascades."""
    db_file = tmp_path / "vec_constraints.db"
    root = get_project_root()
    alembic_cfg = Config(str(root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(db_file)
    try:
        with db.session_scope() as session:
            ds = Dataset(name="ds_vec", description="test", source="local", dataset_type="custom")
            a1 = MediaAsset(
                original_filename="v1.jpg",
                stored_filename="v1.jpg",
                relative_storage_path="images/v1.jpg",
                media_type="image",
                mime_type="image/jpeg",
                file_extension=".jpg",
                file_size_bytes=100,
                sha256_hash="1" * 64,
                width=10,
                height=10,
                source_type="upload",
                processing_status="ready",
            )
            a2 = MediaAsset(
                original_filename="v2.jpg",
                stored_filename="v2.jpg",
                relative_storage_path="images/v2.jpg",
                media_type="image",
                mime_type="image/jpeg",
                file_extension=".jpg",
                file_size_bytes=100,
                sha256_hash="2" * 64,
                width=10,
                height=10,
                source_type="upload",
                processing_status="ready",
            )
            model = MLModel(
                provider="huggingface",
                model_identifier="openai/clip-vit-base-patch32",
                model_revision="rev-vec",
                architecture="CLIPModel",
                embedding_dimension=512,
                model_artifact_reference="models/test",
                model_configuration="{}",
                preprocessing_fingerprint="a" * 64,
                tokenizer_fingerprint="b" * 64,
            )
            session.add_all([ds, a1, a2, model])
            session.flush()

            e1 = MediaEmbedding(
                media_asset_id=a1.id,
                model_id=model.id,
                embedding_dimension=512,
                dtype="float32",
                normalized=True,
                relative_embedding_path="embeddings/m/v1.npy",
                source_sha256_hash=a1.sha256_hash,
                embedding_checksum="c" * 64,
                preprocessing_fingerprint="a" * 64,
                processing_status="ready",
                inference_device="cpu",
                inference_precision="fp32",
            )
            e2 = MediaEmbedding(
                media_asset_id=a2.id,
                model_id=model.id,
                embedding_dimension=512,
                dtype="float32",
                normalized=True,
                relative_embedding_path="embeddings/m/v2.npy",
                source_sha256_hash=a2.sha256_hash,
                embedding_checksum="d" * 64,
                preprocessing_fingerprint="a" * 64,
                processing_status="ready",
                inference_device="cpu",
                inference_precision="fp32",
            )
            idx_global = VectorIndex(
                model_id=model.id,
                index_name="g1",
                scope_type="global",
                backend_type="numpy",
                index_type="FlatIP",
                similarity_metric="cosine_ip",
                embedding_dimension=512,
            )
            idx_ds = VectorIndex(
                model_id=model.id,
                index_name="ds1_idx",
                scope_type="dataset",
                dataset_id=ds.id,
                backend_type="numpy",
                index_type="FlatIP",
                similarity_metric="cosine_ip",
                embedding_dimension=512,
            )
            session.add_all([e1, e2, idx_global, idx_ds])
            session.flush()

            ve1 = VectorIndexEntry(
                index_id=idx_global.id,
                media_embedding_id=e1.id,
                media_asset_id=a1.id,
                embedding_checksum=e1.embedding_checksum,
            )
            session.add(ve1)
            session.flush()
            first_vid = ve1.vector_id
            assert first_vid == 1

            # Delete first entry and insert second -> AUTOINCREMENT never reuses 1
            session.delete(ve1)
            session.flush()
            ve2 = VectorIndexEntry(
                index_id=idx_global.id,
                media_embedding_id=e2.id,
                media_asset_id=a2.id,
                embedding_checksum=e2.embedding_checksum,
            )
            session.add(ve2)
            session.flush()
            assert ve2.vector_id == 2

        # Partial unique index prevents duplicate global scope per model
        with pytest.raises(IntegrityError), db.session_scope() as session:
            model_id = session.execute(text("SELECT id FROM ml_models")).scalar_one()
            session.add(
                VectorIndex(
                    model_id=model_id,
                    index_name="g2_dup",
                    scope_type="global",
                    backend_type="numpy",
                    index_type="FlatIP",
                    similarity_metric="cosine_ip",
                    embedding_dimension=512,
                )
            )

        # Partial unique index prevents duplicate dataset scope per (model, dataset)
        with pytest.raises(IntegrityError), db.session_scope() as session:
            model_id = session.execute(text("SELECT id FROM ml_models")).scalar_one()
            ds_id = session.execute(text("SELECT id FROM datasets")).scalar_one()
            session.add(
                VectorIndex(
                    model_id=model_id,
                    index_name="ds2_dup",
                    scope_type="dataset",
                    dataset_id=ds_id,
                    backend_type="numpy",
                    index_type="FlatIP",
                    similarity_metric="cosine_ip",
                    embedding_dimension=512,
                )
            )

        # Deleting VectorIndex cascades cleanly to VectorIndexEntry
        with db.session_scope() as session:
            idx_row = session.query(VectorIndex).filter_by(index_name="g1").one()
            session.delete(idx_row)

        with db.session_scope() as session:
            assert session.query(VectorIndexEntry).count() == 0
    finally:
        db.dispose()


def test_phase05_domain_isolation_constraints_and_cascades(tmp_path: Path) -> None:
    """Verify domain isolation, XOR VectorIndexEntry constraints, region checks, and cascades."""
    db_file = tmp_path / "phase05_constraints.db"
    root = get_project_root()
    alembic_cfg = Config(str(root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(alembic_cfg, "head")

    db = DatabaseManager(db_file)
    try:
        with db.session_scope() as session:
            asset = MediaAsset(
                original_filename="obj.jpg",
                stored_filename="obj.jpg",
                relative_storage_path="images/obj.jpg",
                media_type="image",
                mime_type="image/jpeg",
                file_extension=".jpg",
                file_size_bytes=512,
                sha256_hash="7" * 64,
                width=400,
                height=300,
                source_type="upload",
                processing_status="ready",
            )
            enc_model = MLModel(
                provider="huggingface",
                model_identifier="openai/clip-vit-base-patch32",
                model_revision="rev-clip",
                architecture="CLIPModel",
                embedding_dimension=512,
                model_artifact_reference="models/clip",
                model_configuration="{}",
                preprocessing_fingerprint="a" * 64,
                tokenizer_fingerprint="b" * 64,
            )
            det_model = DetectorModel(
                provider="huggingface",
                model_identifier="PekingU/rtdetr_r18vd",
                model_revision="rev-det",
                architecture="RTDetrForObjectDetection",
                num_classes=80,
                model_artifact_reference="models/det",
                weights_sha256="w" * 64,
                model_configuration="{}",
                preprocessing_fingerprint="p" * 64,
                license_name="Apache-2.0",
            )
            session.add_all([asset, enc_model, det_model])
            session.flush()

            run = DetectionRun(
                media_asset_id=asset.id,
                detector_model_id=det_model.id,
                source_media_checksum=asset.sha256_hash,
                detection_config_fingerprint="c" * 64,
                confidence_threshold=0.45,
                iou_threshold=0.50,
                max_detections=25,
                processing_status="ready",
                detection_count=1,
            )
            session.add(run)
            session.flush()

            region = MediaRegion(
                parent_media_asset_id=asset.id,
                detection_run_id=run.id,
                region_type="detected",
                class_id=0,
                class_label="person",
                confidence=0.91,
                x1=20.0,
                y1=15.0,
                x2=220.0,
                y2=240.0,
                normalized_x1=0.05,
                normalized_y1=0.05,
                normalized_x2=0.55,
                normalized_y2=0.80,
                area_pixels=45000.0,
                source_width=400,
                source_height=300,
                region_fingerprint="r" * 64,
            )
            session.add(region)
            session.flush()

            reg_emb = RegionEmbedding(
                region_id=region.id,
                model_id=enc_model.id,
                embedding_dimension=512,
                dtype="float32",
                normalized=True,
                relative_embedding_path="embeddings/regions/m/r.npy",
                source_sha256_hash=asset.sha256_hash,
                embedding_checksum="e" * 64,
                preprocessing_fingerprint="a" * 64,
                crop_padding_ratio=0.05,
                processing_status="ready",
                inference_device="cpu",
                inference_precision="fp32",
            )
            idx_img = VectorIndex(
                model_id=enc_model.id,
                index_name="global_img",
                index_domain="image",
                scope_type="global",
                backend_type="numpy",
                index_type="FlatIP",
                embedding_dimension=512,
            )
            idx_reg = VectorIndex(
                model_id=enc_model.id,
                index_name="global_reg",
                index_domain="region",
                scope_type="global",
                backend_type="numpy",
                index_type="FlatIP",
                embedding_dimension=512,
            )
            session.add_all([reg_emb, idx_img, idx_reg])
            session.flush()

            session.add(
                VectorIndexEntry(
                    index_id=idx_reg.id,
                    media_embedding_id=None,
                    region_embedding_id=reg_emb.id,
                    region_id=region.id,
                    media_asset_id=asset.id,
                    embedding_checksum=reg_emb.embedding_checksum,
                )
            )

        # Duplicate global region index for same model fails partial unique constraint
        with pytest.raises(IntegrityError), db.session_scope() as session:
            m_id = session.execute(text("SELECT id FROM ml_models")).scalar_one()
            session.add(
                VectorIndex(
                    model_id=m_id,
                    index_name="global_reg_dup",
                    index_domain="region",
                    scope_type="global",
                    backend_type="numpy",
                    index_type="FlatIP",
                    embedding_dimension=512,
                )
            )

        # VectorIndexEntry violating XOR constraint fails check constraint
        with pytest.raises(IntegrityError), db.session_scope() as session:
            idx_id = session.execute(
                text("SELECT id FROM vector_indexes WHERE index_domain='region'")
            ).scalar_one()
            asset_id = session.execute(text("SELECT id FROM media_assets")).scalar_one()
            session.add(
                VectorIndexEntry(
                    index_id=idx_id,
                    media_embedding_id=None,
                    region_embedding_id=None,
                    region_id=None,
                    media_asset_id=asset_id,
                    embedding_checksum="0" * 64,
                )
            )

        # Inverted region bbox rejected by check constraint
        with pytest.raises(IntegrityError), db.session_scope() as session:
            asset_id = session.execute(text("SELECT id FROM media_assets")).scalar_one()
            session.add(
                MediaRegion(
                    parent_media_asset_id=asset_id,
                    region_type="manual",
                    class_label="box",
                    x1=100.0,
                    y1=20.0,
                    x2=50.0,
                    y2=100.0,
                    normalized_x1=0.25,
                    normalized_y1=0.06,
                    normalized_x2=0.12,
                    normalized_y2=0.33,
                    area_pixels=100.0,
                    source_width=400,
                    source_height=300,
                    region_fingerprint="x" * 64,
                )
            )

        # Parent MediaAsset deletion cascades cleanly through runs, regions, embeddings, & entries
        with db.session_scope() as session:
            asset_row = session.query(MediaAsset).one()
            session.delete(asset_row)

        with db.session_scope() as session:
            assert session.query(DetectionRun).count() == 0
            assert session.query(MediaRegion).count() == 0
            assert session.query(RegionEmbedding).count() == 0
            assert session.query(VectorIndexEntry).count() == 0
    finally:
        db.dispose()
