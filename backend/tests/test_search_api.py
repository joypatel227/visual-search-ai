"""Integration tests for Phase 04 vector index and semantic search HTTP APIs."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.main import create_app
from backend.tests.test_embedding_service_and_pipeline import DeterministicMockEncoder


def _img_bytes(color: tuple[int, int, int], size: tuple[int, int], fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def test_vector_index_and_semantic_search_api_end_to_end(tmp_path: Path) -> None:
    """Exercise all /v1/indexes and /v1/search endpoints including filters and upload cleanup."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
        default_vector_backend="numpy",
        default_top_k=5,
        max_top_k=10,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        Base.metadata.create_all(app.state.db.engine)
        mock_encoder = DeterministicMockEncoder(
            model_identifier=settings.default_model_id,
            model_revision=settings.default_model_revision,
            max_ctx=8,
        )
        app.state.encoder_registry.register_encoder(
            (settings.default_model_id, settings.default_model_revision, "cpu", "auto"),
            mock_encoder,
        )

        # Create two datasets to validate dataset/split/format/dimension filtering
        ds1_id = client.post(
            "/v1/datasets",
            json={"name": "eval_set_a", "description": "A"},
        ).json()["data"]["id"]
        ds2_id = client.post(
            "/v1/datasets",
            json={"name": "eval_set_b", "description": "B"},
        ).json()["data"]["id"]

        u1 = client.post(
            "/v1/media/upload",
            data={"dataset_id": ds1_id, "split": "train"},
            files={"file": ("small.png", _img_bytes((220, 30, 30), (64, 64), "PNG"), "image/png")},
        ).json()["data"]["asset"]["id"]
        u2 = client.post(
            "/v1/media/upload",
            data={"dataset_id": ds1_id, "split": "validation"},
            files={
                "file": ("wide.jpg", _img_bytes((30, 220, 30), (160, 80), "JPEG"), "image/jpeg")
            },
        ).json()["data"]["asset"]["id"]
        u3 = client.post(
            "/v1/media/upload",
            data={"dataset_id": ds2_id, "split": "test"},
            files={"file": ("tall.png", _img_bytes((30, 30, 220), (80, 140), "PNG"), "image/png")},
        ).json()["data"]["asset"]["id"]

        # Creating an index before any model is registered returns 404
        pre_idx = client.post(
            "/v1/indexes",
            json={"index_name": "early_fail", "backend_preference": "numpy"},
        )
        assert pre_idx.status_code == 404

        # Encoding text registers the default MLModel in SQLite
        assert client.post("/v1/embeddings/text", json={"text": "seed"}).status_code == 200

        # Create & build empty index -> search returns 0 results cleanly
        crt_resp = client.post(
            "/v1/indexes",
            json={
                "index_name": "api_global",
                "scope_type": "global",
                "backend_preference": "numpy",
            },
        )
        assert crt_resp.status_code == 201
        index_id = crt_resp.json()["data"]["id"]
        empty_bld = client.post(f"/v1/indexes/{index_id}/build")
        assert empty_bld.status_code == 200
        assert empty_bld.json()["data"]["index"]["vector_count"] == 0
        empty_search = client.post("/v1/search/text", json={"query": "visual sample", "top_k": 5})
        assert empty_search.status_code == 200
        assert empty_search.json()["data"]["returned_count"] == 0
        assert empty_search.json()["data"]["results"] == []

        # Generate embeddings via Phase 03 batch endpoint
        assert client.post("/v1/embeddings/batch", json={"batch_size": 4}).status_code == 200

        # Build, inspect, list, and verify
        bld_resp = client.post(f"/v1/indexes/{index_id}/build")
        assert bld_resp.status_code == 200
        assert bld_resp.json()["data"]["added_count"] == 3
        assert bld_resp.json()["data"]["integrity_ok"] is True

        lst = client.get("/v1/indexes")
        assert lst.status_code == 200
        assert lst.json()["data"]["total"] == 1

        insp = client.get(f"/v1/indexes/{index_id}")
        assert insp.status_code == 200
        assert insp.json()["data"]["vector_count"] == 3

        vrf = client.post(f"/v1/indexes/{index_id}/verify")
        assert vrf.status_code == 200
        assert vrf.json()["data"]["integrity_ok"] is True

        # POST /v1/search/text with exact metadata filtering
        t_all = client.post("/v1/search/text", json={"query": "visual sample", "top_k": 5})
        assert t_all.status_code == 200
        t_data = t_all.json()["data"]
        assert t_data["query_type"] == "text_to_image"
        assert t_data["backend_type"] == "numpy"
        assert t_data["returned_count"] == 3
        assert t_data["results"][0]["similarity_score"] >= t_data["results"][1]["similarity_score"]

        t_filtered = client.post(
            "/v1/search/text",
            json={
                "query": "visual sample",
                "top_k": 5,
                "filters": {
                    "dataset_id": ds1_id,
                    "image_format": "jpeg",
                    "min_width": 100,
                },
            },
        )
        assert t_filtered.status_code == 200
        assert [h["media_id"] for h in t_filtered.json()["data"]["results"]] == [u2]

        # Top-K bound validation & overlong non-truncated query rejection
        assert client.post("/v1/search/text", json={"query": "ok", "top_k": 999}).status_code == 422
        assert (
            client.post(
                "/v1/search/text",
                json={
                    "query": "one two three four five six seven eight nine ten",
                    "truncate": False,
                },
            ).status_code
            == 422
        )

        # POST /v1/search/image/{media_id} excludes self by default; optional include works
        img_excl = client.post(f"/v1/search/image/{u1}", json={"top_k": 5})
        assert img_excl.status_code == 200
        excl_ids = [h["media_id"] for h in img_excl.json()["data"]["results"]]
        assert u1 not in excl_ids
        assert set(excl_ids) == {u2, u3}

        img_incl = client.post(
            f"/v1/search/image/{u1}",
            json={"top_k": 5, "exclude_query_media": False},
        )
        assert img_incl.status_code == 200
        assert img_incl.json()["data"]["results"][0]["media_id"] == u1
        assert img_incl.json()["data"]["results"][0]["similarity_score"] > 0.999

        # POST /v1/search/image/upload searches cleanly without saving media or temp files
        stored_before = len(list((tmp_path / "storage" / "images").rglob("*")))
        query_png = _img_bytes((220, 30, 30), (64, 64), "PNG")
        up_search = client.post(
            "/v1/search/image/upload",
            data={"top_k": "2"},
            files={"file": ("query.png", query_png, "image/png")},
        )
        assert up_search.status_code == 200
        assert up_search.json()["data"]["query_type"] == "upload_image_search"
        assert up_search.json()["data"]["returned_count"] == 2
        assert client.get("/v1/media").json()["data"]["total"] == 3
        temp_leftovers = list((tmp_path / "storage" / "images" / "tmp").glob("*"))
        assert temp_leftovers == []
        assert len(list((tmp_path / "storage" / "images").rglob("*"))) == stored_before

        # Corrupted uploaded query rejected safely with zero leftovers
        bad_up = client.post(
            "/v1/search/image/upload",
            files={"file": ("bad.png", b"not-a-valid-png", "image/png")},
        )
        assert bad_up.status_code == 422
        assert list((tmp_path / "storage" / "images" / "tmp").glob("*")) == []

        # Delete u3 -> search returns 409 until sync -> u3 gone -> rebuild & delete index
        assert client.delete(f"/v1/media/{u3}").status_code == 200
        assert (
            client.post(
                "/v1/search/text", json={"query": "visual", "index_id": index_id}
            ).status_code
            == 409
        )
        sync_resp = client.post(f"/v1/indexes/{index_id}/sync")
        assert sync_resp.status_code == 200
        assert sync_resp.json()["data"]["removed_count"] == 1
        after_sync = client.post("/v1/search/text", json={"query": "visual", "index_id": index_id})
        assert after_sync.status_code == 200
        assert u3 not in {h["media_id"] for h in after_sync.json()["data"]["results"]}

        assert client.post(f"/v1/indexes/{index_id}/rebuild").status_code == 200
        assert client.delete(f"/v1/indexes/{index_id}").status_code == 200
        assert client.get(f"/v1/indexes/{index_id}").status_code == 404
