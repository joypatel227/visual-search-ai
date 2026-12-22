"""Integration tests for Phase 02 media upload, serving, pagination, and deletion APIs."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.main import create_app


def _make_image_bytes(
    fmt: str, size: tuple[int, int] = (80, 60), color: tuple[int, int, int] = (10, 80, 200)
) -> bytes:
    buf = io.BytesIO()
    mode = "RGBA" if fmt == "PNG" else "RGB"
    img = Image.new(mode, size, color=color if mode == "RGB" else (*color, 255))
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_upload_valid_jpeg_png_webp_serving_and_duplicate_reuse(
    api_client: TestClient,
) -> None:
    """Uploading JPEG, PNG, and WebP stores originals, generates thumbnails, and deduplicates."""
    samples = [
        ("photo.jpg", _make_image_bytes("JPEG", (120, 80), (200, 10, 10)), "image/jpeg"),
        ("graphic.png", _make_image_bytes("PNG", (90, 90), (10, 200, 10)), "image/png"),
        ("web.webp", _make_image_bytes("WEBP", (64, 48), (10, 10, 200)), "image/webp"),
    ]

    uploaded_ids: list[str] = []
    for filename, payload, mime in samples:
        resp = api_client.post(
            "/v1/media/upload",
            files={"file": (filename, payload, mime)},
            headers={"X-Request-ID": f"req-{filename}"},
        )
        assert resp.status_code == 201
        assert resp.headers["x-request-id"] == f"req-{filename}"
        data = resp.json()["data"]
        assert data["is_duplicate"] is False
        asset = data["asset"]
        assert asset["mime_type"] == mime
        assert asset["processing_status"] == "ready"
        assert asset["thumbnail_url"] == f"/v1/media/{asset['id']}/thumbnail"
        uploaded_ids.append(asset["id"])

        # Serve original content and generated thumbnail
        content_resp = api_client.get(asset["content_url"])
        assert content_resp.status_code == 200
        assert content_resp.content == payload

        thumb_resp = api_client.get(asset["thumbnail_url"])
        assert thumb_resp.status_code == 200
        assert len(thumb_resp.content) > 0

    # Re-upload identical JPEG bytes -> HTTP 200 + is_duplicate=True
    dup_resp = api_client.post(
        "/v1/media/upload",
        files={"file": ("duplicate_name.jpg", samples[0][1], "image/jpeg")},
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["data"]["is_duplicate"] is True
    assert dup_resp.json()["data"]["asset"]["id"] == uploaded_ids[0]


def test_upload_rejects_corrupted_empty_bad_mime_and_oversized(tmp_path: Path) -> None:
    """Upload endpoint rejects empty, corrupt, mismatched MIME, and oversized payloads."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        max_upload_size_bytes=1024,
        log_level="WARNING",
        device_preference="cpu",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        Base.metadata.create_all(app.state.db.engine)

        # Empty upload
        r_empty = client.post(
            "/v1/media/upload",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert r_empty.status_code == 422

        # Corrupted payload
        r_corrupt = client.post(
            "/v1/media/upload",
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert r_corrupt.status_code == 422

        # Incorrect MIME
        png_bytes = _make_image_bytes("PNG", (20, 20))
        r_mime = client.post(
            "/v1/media/upload",
            files={"file": ("valid.png", png_bytes, "text/plain")},
        )
        assert r_mime.status_code == 415

        # Oversized payload (> 1024 bytes)
        big_bytes = b"\xff" * 2048
        r_big = client.post(
            "/v1/media/upload",
            files={"file": ("big.jpg", big_bytes, "image/jpeg")},
        )
        assert r_big.status_code == 413


def test_media_pagination_filtering_and_shared_dataset_deletion(
    api_client: TestClient,
) -> None:
    """List pagination/filtering and shared dataset membership deletion work cleanly."""
    ds1 = api_client.post("/v1/datasets", json={"name": "ds-one"}).json()["data"]["id"]
    ds2 = api_client.post("/v1/datasets", json={"name": "ds-two"}).json()["data"]["id"]

    img_a = _make_image_bytes("JPEG", (40, 40), (10, 20, 30))
    img_b = _make_image_bytes("PNG", (50, 50), (40, 50, 60))

    r1 = api_client.post(
        "/v1/media/upload",
        files={"file": ("a.jpg", img_a, "image/jpeg")},
        data={"dataset_id": ds1, "split": "train"},
    )
    assert r1.status_code == 201
    media_a_id = r1.json()["data"]["asset"]["id"]

    # Share media_a with ds2 via duplicate hash upload
    r1_dup = api_client.post(
        "/v1/media/upload",
        files={"file": ("a_copy.jpg", img_a, "image/jpeg")},
        data={"dataset_id": ds2, "split": "validation"},
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json()["data"]["membership_created"] is True

    r2 = api_client.post(
        "/v1/media/upload",
        files={"file": ("b.png", img_b, "image/png")},
        data={"dataset_id": ds1, "split": "test"},
    )
    assert r2.status_code == 201
    media_b_id = r2.json()["data"]["asset"]["id"]

    # Pagination & filter check
    page1 = api_client.get("/v1/media", params={"limit": 1, "offset": 0}).json()["data"]
    assert page1["total"] == 2
    assert len(page1["items"]) == 1

    filtered = api_client.get(
        "/v1/media",
        params={"dataset_id": ds2, "processing_status": "ready"},
    ).json()["data"]
    assert filtered["total"] == 1
    assert filtered["items"][0]["id"] == media_a_id

    # Deleting shared media without force/dataset_id returns 409 Conflict
    conflict = api_client.delete(f"/v1/media/{media_a_id}")
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "shared_dataset_membership"

    # Detach only from ds1 while preserving ds2 and content
    detach = api_client.delete(f"/v1/media/{media_a_id}", params={"dataset_id": ds1})
    assert detach.status_code == 200
    assert detach.json()["data"]["deleted_completely"] is False
    assert detach.json()["data"]["detached_dataset_id"] == ds1
    assert api_client.get(f"/v1/media/{media_a_id}/content").status_code == 200

    # Delete standalone media_b completely and verify 404 afterwards
    deleted_b = api_client.delete(f"/v1/media/{media_b_id}")
    assert deleted_b.status_code == 200
    assert deleted_b.json()["data"]["deleted_completely"] is True
    assert api_client.get(f"/v1/media/{media_b_id}").status_code == 404
    assert api_client.get(f"/v1/media/{media_b_id}/content").status_code == 404
