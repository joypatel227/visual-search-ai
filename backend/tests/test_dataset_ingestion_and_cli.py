"""Tests for folder/manifest ingestion, splits, cross-split duplicates, stats, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from pipelines.ingestion.cli import run_cli


def _write_rgb_image(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def test_folder_and_manifest_ingestion_endpoints_stats_and_traversal_guard(
    api_client: TestClient,
    isolated_settings: Settings,
) -> None:
    """Folder & manifest ingestion, repeated runs, splits, cross-split detection, and security."""
    datasets_root = isolated_settings.datasets_dir
    raw_dir = datasets_root / "raw" / "mini_set"
    _write_rgb_image(raw_dir / "cat.jpg", (255, 10, 10), (100, 80))
    _write_rgb_image(raw_dir / "sub" / "dog.png", (10, 255, 10), (640, 480))
    (raw_dir / "broken.jpg").write_bytes(b"corrupt-jpeg-data")

    ds_resp = api_client.post(
        "/v1/datasets",
        json={
            "name": "mini-folder-ds",
            "description": "Local folder test dataset",
            "source": "synthetic-test",
            "dataset_type": "local_folder",
        },
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["data"]["id"]

    # Path traversal and absolute path attempts must be rejected
    bad_rel = api_client.post(
        f"/v1/datasets/{ds_id}/ingest",
        json={"mode": "folder", "relative_path": "../outside"},
    )
    assert bad_rel.status_code == 422

    bad_abs = api_client.post(
        f"/v1/datasets/{ds_id}/ingest",
        json={"mode": "folder", "relative_path": r"C:\Windows"},
    )
    assert bad_abs.status_code == 422

    # Ingest folder (2 valid, 1 corrupted)
    ingest_1 = api_client.post(
        f"/v1/datasets/{ds_id}/ingest",
        json={"mode": "folder", "relative_path": "raw/mini_set", "split": "train"},
    )
    assert ingest_1.status_code == 200
    d1 = ingest_1.json()["data"]
    assert d1["new_assets_created"] == 2
    assert d1["memberships_created"] == 2
    assert d1["job"]["failed_items"] == 1
    assert d1["job"]["status"] == "completed_with_errors"

    job_check = api_client.get(f"/v1/processing/jobs/{d1['job']['id']}")
    assert job_check.status_code == 200
    assert job_check.json()["data"]["failed_items"] == 1

    # Repeated folder ingestion reuses existing assets without duplicate memberships
    ingest_2 = api_client.post(
        f"/v1/datasets/{ds_id}/ingest",
        json={
            "mode": "folder",
            "relative_path": "raw/mini_set",
            "split": "train",
            "max_samples": 2,
        },
    )
    assert ingest_2.status_code == 200
    d2 = ingest_2.json()["data"]
    assert d2["new_assets_created"] == 0
    assert d2["memberships_created"] == 0

    # Create caption manifest with multiple captions, splits, and a cross-split duplicate.
    manifest_dir = datasets_root / "raw" / "manifest_pack"
    _write_rgb_image(manifest_dir / "images" / "bird.webp", (10, 10, 255), (2000, 1200))
    _write_rgb_image(manifest_dir / "images" / "cat_dup.jpg", (255, 10, 10), (100, 80))

    manifest_file = manifest_dir / "captions.jsonl"
    entries = [
        {
            "image_path": "images/bird.webp",
            "external_sample_id": "sample_bird",
            "split": "validation",
            "captions": ["A blue bird photo", "Synthetic blue square representing a bird"],
        },
        {
            "image_path": "images/cat_dup.jpg",
            "external_sample_id": "sample_cat_test",
            "split": "test",
            "caption": "Same image bytes placed into test split",
        },
        {
            "image_path": "../../outside.jpg",
            "external_sample_id": "traversal_attempt",
            "split": "train",
            "caption": "Should fail safely",
        },
    ]
    manifest_file.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")

    ds_manifest_id = api_client.post(
        "/v1/datasets",
        json={"name": "manifest-ds", "dataset_type": "caption_manifest"},
    ).json()["data"]["id"]

    m_ingest = api_client.post(
        f"/v1/datasets/{ds_manifest_id}/ingest",
        json={"mode": "manifest", "relative_path": "raw/manifest_pack/captions.jsonl"},
    )
    assert m_ingest.status_code == 200
    m_data = m_ingest.json()["data"]
    assert m_data["new_assets_created"] == 1  # bird.webp is new
    assert m_data["duplicate_assets_reused"] == 1  # cat_dup matches cat.jpg SHA-256
    assert m_data["captions_added"] == 3
    assert m_data["job"]["failed_items"] == 1  # traversal entry blocked

    # Verify assets endpoint & split filter + multiple captions
    val_assets = api_client.get(
        f"/v1/datasets/{ds_manifest_id}/assets",
        params={"split": "validation"},
    ).json()["data"]
    assert val_assets["total"] == 1
    assert len(val_assets["items"][0]["captions"]) == 2

    # Verify statistics detect cross-split duplicate (cat.jpg in train + test) cleanly.
    ds_detail = api_client.get(f"/v1/datasets/{ds_manifest_id}").json()["data"]
    stats = ds_detail["statistics"]
    assert stats["caption_count"] == 3
    assert stats["split_counts"]["validation"] == 1
    assert stats["split_counts"]["test"] == 1
    assert stats["cross_split_duplicate_count"] == 1
    assert stats["cross_split_duplicates"][0]["splits"] == ["test", "train"]


def test_cli_ingestion_stats_failures_and_integrity_verification(tmp_path: Path) -> None:
    """CLI commands ingest folders/manifests, compute stats, list failures, and verify."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
    )
    # Create tables in isolated SQLite DB before CLI execution
    db = DatabaseManager(settings.database_path)
    Base.metadata.create_all(db.engine)
    db.dispose()

    img_dir = tmp_path / "source_images"
    _write_rgb_image(img_dir / "one.jpg", (50, 60, 70), (120, 90))
    _write_rgb_image(img_dir / "two.png", (80, 90, 100), (200, 150))
    (img_dir / "bad.png").write_bytes(b"corrupt")

    res_folder = run_cli(
        [
            "ingest-folder",
            "--dataset-name",
            "cli-ds",
            "--path",
            str(img_dir),
            "--split",
            "train",
            "--max-samples",
            "3",
        ],
        settings=settings,
    )
    assert res_folder["successful_items"] == 2
    assert res_folder["failed_items"] == 1

    # JSON manifest CLI
    manifest_dir = tmp_path / "json_manifest"
    _write_rgb_image(manifest_dir / "three.webp", (10, 120, 180), (300, 200))
    manifest_path = manifest_dir / "dataset.json"
    manifest_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "image_path": "three.webp",
                        "split": "test",
                        "captions": ["Caption A", "Caption B"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_manifest = run_cli(
        [
            "ingest-manifest",
            "--dataset-name",
            "cli-manifest-ds",
            "--manifest",
            str(manifest_path),
        ],
        settings=settings,
    )
    assert res_manifest["captions_added"] == 2

    stats = run_cli(["stats", "--dataset-name", "cli-manifest-ds"], settings=settings)
    assert stats["total_media_assets"] == 1
    assert stats["caption_count"] == 2
    assert stats["split_counts"]["test"] == 1

    failures = run_cli(["failures", "--job-id", res_folder["job_id"]], settings=settings)
    assert len(failures["jobs_with_errors"]) == 1

    verify = run_cli(["verify"], settings=settings)
    assert verify["verified_ok"] == 3
    assert verify["failed_items"] == 0
