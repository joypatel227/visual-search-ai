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
    MediaAsset,
    MediaCaption,
    MediaEmbedding,
    MLModel,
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
