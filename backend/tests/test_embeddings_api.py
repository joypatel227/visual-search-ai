"""Integration tests for Phase 03 models, text/image embeddings, batch, and similarity APIs."""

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


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_models_and_embedding_endpoints_with_mock_encoder(tmp_path: Path) -> None:
    """All Phase 03 API endpoints validate inputs, enforce limits, and persist embeddings."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
        max_text_inputs_per_request=3,
        max_text_characters=120,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        Base.metadata.create_all(app.state.db.engine)

        # Register mock encoder so tests run deterministically without model weights on disk
        mock_encoder = DeterministicMockEncoder(
            model_identifier=settings.default_model_id,
            model_revision=settings.default_model_revision,
            max_ctx=5,
        )
        app.state.encoder_registry.register_encoder(
            (settings.default_model_id, settings.default_model_revision, "cpu", "auto"),
            mock_encoder,
        )

        # GET /v1/models and /v1/models/{id}
        m_list = client.get("/v1/models")
        assert m_list.status_code == 200
        assert m_list.json()["data"]["total"] >= 1

        m_get = client.get(f"/v1/models/{settings.default_model_id}")
        assert m_get.status_code == 200
        assert m_get.json()["data"]["model_identifier"] == settings.default_model_id

        # Upload two images
        up1 = client.post(
            "/v1/media/upload",
            files={"file": ("one.jpg", _jpeg_bytes((200, 10, 10)), "image/jpeg")},
        )
        up2 = client.post(
            "/v1/media/upload",
            files={"file": ("two.jpg", _jpeg_bytes((10, 200, 10)), "image/jpeg")},
        )
        id1 = up1.json()["data"]["asset"]["id"]
        id2 = up2.json()["data"]["asset"]["id"]

        # POST /v1/embeddings/images/{media_id}
        enc_img = client.post(f"/v1/embeddings/images/{id1}")
        assert enc_img.status_code == 200
        assert enc_img.json()["data"]["reused"] is False
        assert enc_img.json()["data"]["embedding"]["embedding_dimension"] == 512
        assert enc_img.json()["data"]["embedding"]["vector"] is None

        # Repeated image encode reuses valid embedding
        enc_img_dup = client.post(f"/v1/embeddings/images/{id1}")
        assert enc_img_dup.status_code == 200
        assert enc_img_dup.json()["data"]["reused"] is True

        # GET /v1/embeddings/media/{media_id} with & without include_vector
        insp_meta = client.get(f"/v1/embeddings/media/{id1}")
        assert insp_meta.status_code == 200
        assert insp_meta.json()["data"]["items"][0]["vector"] is None

        insp_vec = client.get(
            f"/v1/embeddings/media/{id1}",
            params={"include_vector": "true"},
        )
        assert insp_vec.status_code == 200
        assert len(insp_vec.json()["data"]["items"][0]["vector"]) == 512

        # POST /v1/embeddings/batch encodes id2 and skips id1
        batch_resp = client.post("/v1/embeddings/batch", json={"batch_size": 2})
        assert batch_resp.status_code == 200
        b_data = batch_resp.json()["data"]
        assert b_data["newly_generated"] == 1
        assert b_data["skipped_existing"] == 1
        assert b_data["failed_items"] == 0

        # Check job endpoint integration
        job_resp = client.get(f"/v1/processing/jobs/{b_data['job_id']}")
        assert job_resp.status_code == 200
        assert job_resp.json()["data"]["job_type"] == "batch_embedding"

        # POST /v1/embeddings/text validation, truncation, and batch bounds
        bad_empty = client.post("/v1/embeddings/text", json={"text": "   "})
        assert bad_empty.status_code == 422

        too_many = client.post(
            "/v1/embeddings/text",
            json={"texts": ["a", "b", "c", "d"]},
        )
        assert too_many.status_code == 422

        over_ctx = client.post(
            "/v1/embeddings/text",
            json={"text": "one two three four five six seven", "truncate": False},
        )
        assert over_ctx.status_code == 422
        assert over_ctx.json()["error"]["code"] == "text_context_exceeded"

        trunc_ok = client.post(
            "/v1/embeddings/text",
            json={"text": "one two three four five six seven", "truncate": True},
        )
        assert trunc_ok.status_code == 200
        t_item = trunc_ok.json()["data"]["items"][0]
        assert t_item["was_truncated"] is True
        assert t_item["original_token_count"] == 7
        assert t_item["used_token_count"] == 5
        assert len(t_item["vector"]) == 512

        # POST /v1/embeddings/similarity
        sim_resp = client.post(
            "/v1/embeddings/similarity",
            json={
                "query_text": "red square",
                "target_media_ids": [id1, id2],
                "target_texts": ["blue circle"],
            },
        )
        assert sim_resp.status_code == 200
        comps = sim_resp.json()["data"]["comparisons"]
        assert len(comps) == 3
        assert "cosine_similarity" in comps[0]
        assert "euclidean_distance" in comps[0]
