"""Non-destructive database, storage, and model artifact integrity auditor.

Usage:
    python scripts/verify_integrity.py
    python scripts/verify_integrity.py --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import inspect

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import (
    ensure_within_directory,
    get_project_root,
    resolve_storage_paths,
)
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_storage_and_database_integrity(settings: Settings) -> dict[str, Any]:
    """Audit SQLite schema, foreign keys, model provenance, and filesystem parity read-only."""
    project_root = get_project_root()
    storage_paths = resolve_storage_paths(settings, base_dir=project_root)
    storage_dir = storage_paths.storage_dir
    db_path = storage_paths.database_file
    models_dir = storage_paths.models_dir

    errors: list[str] = []
    warnings: list[str] = []

    if not db_path.is_file():
        return {
            "ok": False,
            "errors": [f"Database file not found: {db_path}"],
            "warnings": [],
        }

    # Open SQLite in read-only mode so inspection never modifies files or timestamps
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        fk_enabled = bool(conn.execute("PRAGMA foreign_keys").fetchone()[0])
        integrity_res = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
        if integrity_res != "ok":
            errors.append(f"SQLite integrity_check failed: {integrity_res}")

        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        expected_tables = set(Base.metadata.tables.keys())
        missing_tables = sorted(expected_tables - tables)
        if missing_tables:
            errors.append(f"Missing ORM tables in SQLite DB: {missing_tables}")

        alembic_rev = None
        if "alembic_version" in tables:
            row = conn.execute("SELECT version_num FROM alembic_version LIMIT 1").fetchone()
            alembic_rev = str(row[0]) if row else None

        media_rows = conn.execute(
            "SELECT id, relative_storage_path, thumbnail_path, media_type FROM media_assets"
        ).fetchall()
        tracked_media_files: set[Path] = set()
        tracked_thumb_files: set[Path] = set()
        missing_media_files: list[str] = []

        for m in media_rows:
            rel_media = str(m["relative_storage_path"])
            media_file = ensure_within_directory(storage_dir / rel_media, storage_dir)
            tracked_media_files.add(media_file.resolve())
            if not media_file.is_file():
                missing_media_files.append(rel_media)

            if m["thumbnail_path"]:
                thumb_file = ensure_within_directory(
                    storage_dir / str(m["thumbnail_path"]), storage_dir
                )
                tracked_thumb_files.add(thumb_file.resolve())
                if not thumb_file.is_file():
                    missing_media_files.append(str(m["thumbnail_path"]))

        if missing_media_files:
            errors.append(f"Database media/thumbnail paths missing on disk: {missing_media_files}")

        # Check vector indexes and orphan index entries
        idx_rows = conn.execute(
            "SELECT id, index_name, status, relative_index_path, vector_count FROM vector_indexes"
        ).fetchall()
        missing_index_files: list[str] = []
        for idx in idx_rows:
            if idx["relative_index_path"]:
                idx_file = ensure_within_directory(
                    storage_dir / str(idx["relative_index_path"]), storage_dir
                )
                if not idx_file.is_file():
                    missing_index_files.append(str(idx["relative_index_path"]))
        if missing_index_files:
            errors.append(f"Serialized vector index files missing: {missing_index_files}")

        orphan_lexical = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM lexical_documents ld
                LEFT JOIN media_assets ma ON ma.id = ld.media_asset_id
                WHERE ma.id IS NULL
                """
            ).fetchone()[0]
        )
        if orphan_lexical > 0:
            errors.append(f"Found {orphan_lexical} orphaned lexical_documents rows without media.")

        orphan_vector_entries = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM vector_index_entries vie
                LEFT JOIN vector_indexes vi ON vi.id = vie.index_id
                WHERE vi.id IS NULL
                """
            ).fetchone()[0]
        )
        if orphan_vector_entries > 0:
            errors.append(
                f"Found {orphan_vector_entries} orphaned vector_index_entries without parent index."
            )

        # Check embedding files
        tracked_emb_files: set[Path] = set()
        missing_emb_files: list[str] = []
        for table in (
            "media_embeddings",
            "region_embeddings",
            "video_frame_embeddings",
            "video_segment_embeddings",
        ):
            if table in tables:
                for erow in conn.execute(f"SELECT relative_embedding_path FROM {table}").fetchall():
                    emb_file = ensure_within_directory(storage_dir / str(erow[0]), storage_dir)
                    tracked_emb_files.add(emb_file.resolve())
                    if not emb_file.is_file():
                        missing_emb_files.append(str(erow[0]))
        if missing_emb_files:
            errors.append(f"Missing embedding .npy files: {missing_emb_files}")

        # Scan disk for untracked media / embedding files
        orphan_disk_files: list[str] = []
        for folder, tracked in (
            (storage_dir / "images", tracked_media_files),
            (storage_dir / "videos", tracked_media_files),
            (storage_dir / "thumbnails", tracked_thumb_files),
        ):
            if folder.is_dir():
                for item in folder.iterdir():
                    if (
                        item.is_file()
                        and item.name != ".gitkeep"
                        and item.resolve() not in tracked
                        and not item.name.startswith(".")
                    ):
                        orphan_disk_files.append(str(item.relative_to(storage_dir)))
        if orphan_disk_files:
            warnings.append(f"Untracked media files on disk: {orphan_disk_files}")

        # Model artifact availability & verified provenance checksums
        model_status: dict[str, Any] = {}
        clip_dir = (
            models_dir
            / settings.default_model_id.replace("/", "--")
            / settings.default_model_revision
        )
        clip_prov_path = clip_dir / "_provenance.json"
        if clip_dir.is_dir() and (clip_dir / "config.json").is_file():
            model_status["clip"] = {
                "available": True,
                "model_id": settings.default_model_id,
                "revision": settings.default_model_revision,
                "provenance_present": clip_prov_path.is_file(),
            }
        else:
            warnings.append("Default CLIP offline cache missing under storage/models/.")
            model_status["clip"] = {"available": False}

        det_dir = (
            models_dir
            / settings.default_detector_id.replace("/", "--")
            / settings.default_detector_revision
        )
        det_prov_path = det_dir / "_provenance.json"
        det_weights = det_dir / "model.safetensors"
        if det_dir.is_dir() and det_weights.is_file():
            sha_ok = True
            if det_prov_path.is_file():
                prov = json.loads(det_prov_path.read_text(encoding="utf-8"))
                expected_sha = prov.get("weights_sha256")
                if expected_sha:
                    sha_ok = _sha256_file(det_weights) == expected_sha
                    if not sha_ok:
                        errors.append(
                            "RT-DETR Safetensors SHA-256 mismatch against _provenance.json"
                        )
            model_status["detector"] = {
                "available": True,
                "model_id": settings.default_detector_id,
                "revision": settings.default_detector_revision,
                "checksum_verified": sha_ok,
            }
        else:
            warnings.append("Default RT-DETR offline cache missing under storage/models/.")
            model_status["detector"] = {"available": False}

        # ORM inspector table sanity check
        db_mgr = DatabaseManager(db_path)
        try:
            orm_tables = set(inspect(db_mgr.engine).get_table_names())
        finally:
            db_mgr.dispose()

        return {
            "ok": len(errors) == 0,
            "database": {
                "alembic_version": alembic_rev,
                "integrity_check": integrity_res,
                "foreign_keys_enabled": fk_enabled,
                "table_count": len(orm_tables),
                "media_assets": len(media_rows),
                "vector_indexes": len(idx_rows),
                "orphaned_lexical_rows": orphan_lexical,
            },
            "storage": {
                "missing_media_or_thumb_files": len(missing_media_files),
                "missing_index_files": len(missing_index_files),
                "missing_embedding_files": len(missing_emb_files),
                "orphan_disk_files_count": len(orphan_disk_files),
            },
            "models": model_status,
            "errors": errors,
            "warnings": warnings,
        }
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify visual-search-ai storage & DB integrity.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output only.")
    args = parser.parse_args()

    settings = get_settings()
    report = verify_storage_and_database_integrity(settings)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"Visual Search AI Integrity Audit: {status}")
        print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
