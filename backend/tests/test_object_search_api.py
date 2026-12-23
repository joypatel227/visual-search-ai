"""Integration tests for Phase 05 detector, region, and object search HTTP endpoints."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.core.config import Settings
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.main import create_app
from backend.tests.test_detection_service_and_region_sync import DeterministicMockDetector
from backend.tests.test_embedding_service_and_pipeline import DeterministicMockEncoder


def _scene_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (200, 160)) -> bytes:
    img = Image.new("RGB", size, color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 90, 100), fill=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_detection_region_embedding_and_object_search_api(tmp_path: Path) -> None:
    """Exercise /v1/detectors, /v1/media/*/detect, /v1/regions/*, and /v1/search/objects/*."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
        default_vector_backend="numpy",
        default_top_k=5,
        max_top_k=20,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        Base.metadata.create_all(app.state.db.engine)
        app.state.detector_registry.register_detector(
            (settings.default_detector_id, settings.default_detector_revision, "cpu", "auto"),
            DeterministicMockDetector(
                model_identifier=settings.default_detector_id,
                model_revision=settings.default_detector_revision,
            ),
        )
        app.state.encoder_registry.register_encoder(
            (settings.default_model_id, settings.default_model_revision, "cpu", "auto"),
            DeterministicMockEncoder(
                model_identifier=settings.default_model_id,
                model_revision=settings.default_model_revision,
                max_ctx=8,
            ),
        )

        # GET /v1/detectors
        det_list = client.get("/v1/detectors")
        assert det_list.status_code == 200
        assert det_list.json()["data"]["total"] >= 1

        # Upload two assets across datasets
        ds1 = client.post("/v1/datasets", json={"name": "ds_obj_1"}).json()["data"]["id"]
        ds2 = client.post("/v1/datasets", json={"name": "ds_obj_2"}).json()["data"]["id"]
        m1 = client.post(
            "/v1/media/upload",
            data={"dataset_id": ds1, "split": "train"},
            files={"file": ("room1.png", _scene_png_bytes((220, 20, 20)), "image/png")},
        ).json()["data"]["asset"]["id"]
        m2 = client.post(
            "/v1/media/upload",
            data={"dataset_id": ds2, "split": "test"},
            files={"file": ("room2.png", _scene_png_bytes((20, 20, 220), (300, 220)), "image/png")},
        ).json()["data"]["asset"]["id"]

        # POST /v1/media/{media_id}/detect + dedup reuse
        d1 = client.post(f"/v1/media/{m1}/detect", json={"confidence_threshold": 0.45})
        assert d1.status_code == 200
        assert d1.json()["data"]["reused"] is False
        assert d1.json()["data"]["detection_count"] == 3
        first_region_id = d1.json()["data"]["regions"][0]["id"]

        d1_dup = client.post(f"/v1/media/{m1}/detect", json={"confidence_threshold": 0.45})
        assert d1_dup.status_code == 200
        assert d1_dup.json()["data"]["reused"] is True

        # POST /v1/media/detect/batch + GET /v1/media/{media_id}/regions
        dbatch = client.post("/v1/media/detect/batch", json={"dataset_id": ds2})
        assert dbatch.status_code == 200
        assert dbatch.json()["data"]["newly_detected"] == 1

        reg_list = client.get(
            f"/v1/media/{m1}/regions",
            params={"class_label": "person", "min_confidence": 0.8},
        )
        assert reg_list.status_code == 200
        assert reg_list.json()["data"]["total"] == 1

        # GET /v1/regions/{region_id} & POST /v1/regions/{region_id}/embed
        r_detail = client.get(f"/v1/regions/{first_region_id}")
        assert r_detail.status_code == 200
        assert r_detail.json()["data"]["class_label"] == "person"

        remb1 = client.post(f"/v1/regions/{first_region_id}/embed", json={"include_vector": True})
        assert remb1.status_code == 200
        assert remb1.json()["data"]["reused"] is False
        assert len(remb1.json()["data"]["embedding"]["vector"]) == 512

        remb_batch = client.post("/v1/regions/embeddings/batch", json={"batch_size": 4})
        assert remb_batch.status_code == 200
        assert remb_batch.json()["data"]["newly_generated"] == 5
        assert remb_batch.json()["data"]["skipped_existing"] == 1

        # Create & build isolated region index
        idx_reg = client.post(
            "/v1/indexes",
            json={
                "index_name": "api_region_idx",
                "index_domain": "region",
                "scope_type": "global",
                "backend_preference": "numpy",
            },
        )
        assert idx_reg.status_code == 201
        reg_idx_id = idx_reg.json()["data"]["id"]
        assert client.post(f"/v1/indexes/{reg_idx_id}/build").json()["data"]["added_count"] == 6

        lst_reg = client.get("/v1/indexes", params={"index_domain": "region"})
        assert lst_reg.status_code == 200
        assert lst_reg.json()["data"]["total"] == 1

        # POST /v1/search/objects/text ungrouped + class/dataset filters + grouped by parent
        otxt = client.post(
            "/v1/search/objects/text",
            json={
                "query": "laptop",
                "index_id": reg_idx_id,
                "top_k": 5,
                "filters": {"class_label": "laptop", "dataset_id": ds2},
            },
        )
        assert otxt.status_code == 200
        odata = otxt.json()["data"]
        assert odata["index_domain"] == "region"
        assert odata["returned_count"] == 1
        assert odata["results"][0]["parent_media_id"] == m2
        assert odata["results"][0]["class_label"] == "laptop"

        ogrp = client.post(
            "/v1/search/objects/text",
            json={
                "query": "person",
                "index_id": reg_idx_id,
                "top_k": 2,
                "group_by_parent_image": True,
            },
        )
        assert ogrp.status_code == 200
        gdata = ogrp.json()["data"]
        assert gdata["grouping_mode"] == "parent_image"
        assert gdata["top_k_target"] == "parent_images"
        assert gdata["returned_count"] == 2

        # POST /v1/search/objects/region/{region_id}
        rsearch = client.post(
            f"/v1/search/objects/region/{first_region_id}",
            json={"index_id": reg_idx_id, "top_k": 10, "exclude_query_region": True},
        )
        assert rsearch.status_code == 200
        assert all(h["region_id"] != first_region_id for h in rsearch.json()["data"]["results"])

        # POST /v1/search/objects/image/upload with valid crop & zero disk/DB leftovers
        media_before = client.get("/v1/media").json()["data"]["total"]
        crop_up = client.post(
            "/v1/search/objects/image/upload",
            data={
                "index_id": reg_idx_id,
                "top_k": "3",
                "crop_x1": "10",
                "crop_y1": "10",
                "crop_x2": "90",
                "crop_y2": "100",
            },
            files={"file": ("crop_q.png", _scene_png_bytes((220, 20, 20)), "image/png")},
        )
        assert crop_up.status_code == 200
        assert crop_up.json()["data"]["query_type"] == "upload_crop_object_search"
        assert client.get("/v1/media").json()["data"]["total"] == media_before
        assert list((tmp_path / "storage" / "images" / "tmp").glob("*")) == []

        # Out-of-bounds or partial crop coordinates return 422 without leaving temp files
        bad_crop = client.post(
            "/v1/search/objects/image/upload",
            data={
                "index_id": reg_idx_id,
                "crop_x1": "10",
                "crop_y1": "10",
                "crop_x2": "9999",
                "crop_y2": "100",
            },
            files={"file": ("bad_crop.png", _scene_png_bytes((220, 20, 20)), "image/png")},
        )
        assert bad_crop.status_code == 422
        assert list((tmp_path / "storage" / "images" / "tmp").glob("*")) == []

        # Delete m2 -> stale 409 -> /sync removes 3 vectors -> 0 deleted hits
        assert client.delete(f"/v1/media/{m2}").status_code == 200
        assert (
            client.post(
                "/v1/search/objects/text",
                json={"query": "person", "index_id": reg_idx_id},
            ).status_code
            == 409
        )
        sync_op = client.post(f"/v1/indexes/{reg_idx_id}/sync")
        assert sync_op.status_code == 200
        assert sync_op.json()["data"]["removed_count"] == 3
        post_del = client.post(
            "/v1/search/objects/text",
            json={"query": "person", "index_id": reg_idx_id},
        )
        assert post_del.status_code == 200
        assert all(h["parent_media_id"] != m2 for h in post_del.json()["data"]["results"])
