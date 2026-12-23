"""Tests for Phase 08 Alembic migration 0006, SQLite FTS5 BM25, fallback & lifecycle sync."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from alembic import command
from alembic.config import Config
from PIL import Image
from sqlalchemy import inspect, text

from backend.app.core.config import Settings
from backend.app.core.storage import get_project_root, initialize_storage
from backend.app.database.models import (
    DetectionRun,
    DetectorModel,
    MediaCaption,
    MediaRegion,
)
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.lexical_service import LexicalIndexService


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _alembic_cfg(db_path: Path) -> Config:
    root = get_project_root()
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    return cfg


def test_alembic_migration_0006_upgrade_downgrade_upgrade_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "mig_roundtrip.db"
    cfg = _alembic_cfg(db_file)
    command.upgrade(cfg, "head")

    db = DatabaseManager(db_file)
    try:
        insp = inspect(db.engine)
        tables = set(insp.get_table_names())
        assert {"lexical_documents", "lexical_index_state", "media_lexical_fts"} <= tables

        command.downgrade(cfg, "0005_phase07_video_search")
        insp_down = inspect(db.engine)
        tables_down = set(insp_down.get_table_names())
        assert "lexical_documents" not in tables_down
        assert "lexical_index_state" not in tables_down
        assert "media_lexical_fts" not in tables_down

        command.upgrade(cfg, "head")
        insp_up2 = inspect(db.engine)
        assert "media_lexical_fts" in set(insp_up2.get_table_names())
    finally:
        db.dispose()


def test_lexical_fts5_lifecycle_injection_safety_fallback_and_delete(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, storage_dir=tmp_path / "storage", log_level="WARNING")
    paths = initialize_storage(settings)
    cfg = _alembic_cfg(paths.database_file)
    command.upgrade(cfg, "head")

    db = DatabaseManager(paths.database_file)
    try:
        with db.session_factory() as session:
            media_svc = MediaService(session, settings, paths)
            lex_svc = LexicalIndexService(session, settings)
            assert lex_svc.is_fts5_compiled() is True
            assert lex_svc.get_status().status == "unbuilt"

            # Ingest 2 images with distinct filenames and captions
            img1 = _png_bytes((200, 10, 10))
            tmp1 = tmp_path / "hero_laptop_desk.png"
            tmp1.write_bytes(img1)
            res1 = media_svc.ingest_local_file(
                tmp1,
                source_type="local_folder",
                captions=[("silver notebook laptop beside mechanical keyboard", "en", "manual")],
            )

            img2 = _png_bytes((10, 10, 200))
            tmp2 = tmp_path / "outdoor_bicycle_street.png"
            tmp2.write_bytes(img2)
            res2 = media_svc.ingest_local_file(
                tmp2,
                source_type="local_folder",
                captions=[("parked blue mountain bicycle along brick alley", "en", "manual")],
            )

            rebuilt = lex_svc.rebuild_or_sync(force_rebuild=False)
            assert rebuilt.backend_type == "sqlite_fts5"
            assert rebuilt.status == "ready"
            assert rebuilt.total_documents == 2
            assert rebuilt.added_count == 2

            # Verify no-op incremental sync reports skipped_unchanged=2
            noop = lex_svc.rebuild_or_sync(force_rebuild=False)
            assert noop.skipped_unchanged == 2
            assert noop.added_count == 0
            assert noop.updated_count == 0

            # Verify FTS5 BM25 direction & ranking (raw_fts5_bm25 is negative; raw_score > 0)
            fts_out = lex_svc.search_lexical("laptop keyboard")
            assert fts_out.backend_type == "sqlite_fts5"
            assert len(fts_out.candidates) == 1
            assert fts_out.candidates[0].parent_media_id == res1.asset.id
            assert fts_out.candidates[0].metadata["raw_fts5_bm25"] < 0.0
            assert fts_out.candidates[0].raw_score > 0.0

            # Unsafe FTS5 operators / punctuation must never trigger SQL syntax errors
            for tricky_q in (
                'AND OR NOT * : "hero_laptop_desk.png" (keyboard)',
                "near(laptop, 5) OR captions_text:bicycle",
                "--- *** ???",
            ):
                safe_out = lex_svc.search_lexical(tricky_q)
                assert isinstance(safe_out.candidates, list)

            # Pure-Python BM25 fallback toggle must agree on top hit
            py_cfg = Settings(
                _env_file=None,
                storage_dir=tmp_path / "storage",
                lexical_force_python_fallback=True,
                log_level="WARNING",
            )
            py_lex = LexicalIndexService(session, py_cfg)
            py_out = py_lex.search_lexical("mountain bicycle alley")
            assert py_out.backend_type == "python_bm25_fallback"
            assert len(py_out.candidates) == 1
            assert py_out.candidates[0].parent_media_id == res2.asset.id

            # Incremental detector label + caption update propagates cleanly on sync
            det_model = DetectorModel(
                id=str(uuid.uuid4()),
                provider="huggingface",
                model_identifier="PekingU/rtdetr_r18vd",
                model_revision="test_rev",
                architecture="rtdetr_r18vd",
                num_classes=80,
                model_artifact_reference="test_ref",
                weights_sha256="a" * 64,
                model_configuration='{"labels": {"0": "bicycle"}}',
                preprocessing_fingerprint="p" * 64,
                license_name="Apache-2.0",
            )
            session.add(det_model)
            run = DetectionRun(
                id=str(uuid.uuid4()),
                media_asset_id=res2.asset.id,
                detector_model_id=det_model.id,
                source_media_checksum=res2.asset.sha256_hash,
                detection_config_fingerprint="fp1",
                confidence_threshold=0.5,
                iou_threshold=0.5,
                max_detections=50,
                processing_status="ready",
                detection_count=1,
            )
            session.add(run)
            session.flush()
            session.add(
                MediaRegion(
                    id=str(uuid.uuid4()),
                    parent_media_asset_id=res2.asset.id,
                    detection_run_id=run.id,
                    region_type="detected",
                    class_id=0,
                    class_label="traffic_light_special",
                    confidence=0.92,
                    x1=1.0,
                    y1=1.0,
                    x2=10.0,
                    y2=10.0,
                    normalized_x1=0.01,
                    normalized_y1=0.01,
                    normalized_x2=0.2,
                    normalized_y2=0.2,
                    area_pixels=81.0,
                    source_width=64,
                    source_height=64,
                    region_fingerprint="rfp1",
                )
            )
            session.add(
                MediaCaption(
                    id=str(uuid.uuid4()),
                    media_asset_id=res1.asset.id,
                    caption="additional desk workspace note",
                    language="en",
                    source="manual",
                )
            )
            session.commit()

            inc_sync = lex_svc.rebuild_or_sync(force_rebuild=False)
            assert inc_sync.updated_count == 2
            lbl_hit = lex_svc.search_lexical("traffic_light_special")
            assert len(lbl_hit.candidates) == 1
            assert lbl_hit.candidates[0].parent_media_id == res2.asset.id

            assert lex_svc.verify_integrity().integrity_ok is True

            # Simulated FTS5 corruption detected and recovered via force_rebuild
            session.execute(
                text(
                    "DELETE FROM media_lexical_fts WHERE rowid = "
                    "(SELECT MIN(rowid) FROM media_lexical_fts)"
                )
            )
            session.commit()
            broken_ver = lex_svc.verify_integrity()
            assert broken_ver.integrity_ok is False
            assert broken_ver.status == "corrupted"
            repaired = lex_svc.rebuild_or_sync(force_rebuild=True)
            assert repaired.status == "ready"
            assert lex_svc.verify_integrity().integrity_ok is True

            # Deleting a media asset purges both lexical_documents & FTS5 via service/trigger
            media_svc.delete_media(res1.asset.id)
            after_del = lex_svc.search_lexical("laptop keyboard", allow_stale=True)
            assert after_del.candidates == []
            assert (
                session.execute(
                    text("SELECT COUNT(*) FROM media_lexical_fts WHERE media_asset_id = :mid"),
                    {"mid": res1.asset.id},
                ).scalar_one()
                == 0
            )
            lex_svc.rebuild_or_sync(force_rebuild=False)
            assert lex_svc.verify_integrity().total_documents == 1
    finally:
        db.dispose()
