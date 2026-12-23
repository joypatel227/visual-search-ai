"""Real offline CLIP + RT-DETR end-to-end API tests for Phase 06 compositional routes."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.main import create_app
from ml.detection.model_manager import inspect_local_detector_artifacts
from ml.encoders.model_manager import inspect_local_artifacts

_DEFAULT_CFG = get_settings()
_CLIP_READY = inspect_local_artifacts(
    _DEFAULT_CFG.models_dir,
    _DEFAULT_CFG.default_model_id,
    _DEFAULT_CFG.default_model_revision,
    storage_root=_DEFAULT_CFG.storage_dir,
).available
_DET_READY = inspect_local_detector_artifacts(
    _DEFAULT_CFG.models_dir,
    _DEFAULT_CFG.default_detector_id,
    _DEFAULT_CFG.default_detector_revision,
    storage_root=_DEFAULT_CFG.storage_dir,
).available

_WORK_ASSETS = Path(r"D:\Shriyu\website\dist\assets")


@pytest.mark.skipif(
    not (_CLIP_READY and _DET_READY and _WORK_ASSETS.is_dir()),
    reason="Real offline CLIP/RT-DETR artifacts or workspace sample images missing.",
)
def test_real_compositional_api_and_upload_cleanup(tmp_path: Path) -> None:
    """Exercise all 5 /v1/search/compositional/* routes using real CLIP + RT-DETR weights."""
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        datasets_dir=tmp_path / "datasets",
        models_dir=_DEFAULT_CFG.models_dir.resolve(),
        default_model_id=_DEFAULT_CFG.default_model_id,
        default_model_revision=_DEFAULT_CFG.default_model_revision,
        default_detector_id=_DEFAULT_CFG.default_detector_id,
        default_detector_revision=_DEFAULT_CFG.default_detector_revision,
        default_vector_backend="numpy",
        offline_mode=True,
        log_level="WARNING",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    db.dispose()

    app = create_app(settings=settings)
    sample_files = [
        ("case-fintech-ledger.webp", _WORK_ASSETS / "custom-software" / "case-fintech-ledger.webp"),
        ("about-hero-team.webp", _WORK_ASSETS / "about" / "about-hero-team.webp"),
        ("philosophy.webp", _WORK_ASSETS / "about" / "philosophy.webp"),
    ]

    with TestClient(app) as client:
        media_ids: list[str] = []
        for fname, fpath in sample_files:
            up = client.post(
                "/v1/media/upload",
                files={"file": (fname, fpath.read_bytes(), "image/webp")},
            )
            assert up.status_code in (200, 201), up.text
            media_ids.append(up.json()["data"]["asset"]["id"])

        assert client.post("/v1/embeddings/batch", json={"media_ids": media_ids}).status_code == 200
        assert (
            client.post("/v1/media/detect/batch", json={"media_ids": media_ids}).status_code == 200
        )
        assert (
            client.post("/v1/regions/embeddings/batch", json={"media_ids": media_ids}).status_code
            == 200
        )

        idx_img = client.post(
            "/v1/indexes",
            json={"index_name": "p06_api_img", "index_domain": "image", "scope_type": "global"},
        ).json()["data"]["id"]
        assert client.post(f"/v1/indexes/{idx_img}/build").status_code == 200

        idx_reg = client.post(
            "/v1/indexes",
            json={"index_name": "p06_api_reg", "index_domain": "region", "scope_type": "global"},
        ).json()["data"]["id"]
        assert client.post(f"/v1/indexes/{idx_reg}/build").status_code == 200

        # 1. Image + text compositional retrieval
        r_img = client.post(
            "/v1/search/compositional/image",
            json={
                "media_id": media_ids[1],
                "target_text": "computer keyboard and monitor on a desk",
                "image_weight": 0.3,
                "text_weight": 0.7,
                "retrieval_domain": "context",
                "top_k": 3,
                "exact_candidate_scan": True,
            },
        )
        assert r_img.status_code == 200, r_img.text
        d_img = r_img.json()["data"]
        assert d_img["search_strategy"] == "weighted_embedding"
        assert d_img["returned_count"] == 2  # ref media excluded
        assert all(hit["parent_media_id"] != media_ids[1] for hit in d_img["results"])

        # 2. Region + text compositional retrieval
        regs_resp = client.get(f"/v1/media/{media_ids[1]}/regions")
        assert regs_resp.status_code == 200
        region_id = regs_resp.json()["data"]["items"][0]["id"]
        r_reg = client.post(
            "/v1/search/compositional/region",
            json={
                "region_id": region_id,
                "target_text": "silver open laptop",
                "retrieval_domain": "region",
                "top_k": 3,
            },
        )
        assert r_reg.status_code == 200, r_reg.text
        assert all(hit["region_id"] != region_id for hit in r_reg.json()["data"]["results"])

        # 3. Uploaded image + crop + text search (plus invalid crop & zero persistence check)
        buf = io.BytesIO()
        tmp_img = Image.new("RGB", (200, 200), (240, 240, 240))
        ImageDraw.Draw(tmp_img).rectangle([40, 40, 160, 160], fill=(30, 30, 35))
        tmp_img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        r_bad_crop = client.post(
            "/v1/search/compositional/upload",
            files={"file": ("q.png", png_bytes, "image/png")},
            data={"target_text": "dark laptop", "crop_x1": "10", "crop_y1": "10"},
        )
        assert r_bad_crop.status_code == 422

        r_up = client.post(
            "/v1/search/compositional/upload",
            files={"file": ("q.png", png_bytes, "image/png")},
            data={
                "target_text": "dark desk keyboard and screen",
                "crop_x1": "20",
                "crop_y1": "20",
                "crop_x2": "180",
                "crop_y2": "180",
                "retrieval_domain": "context",
                "top_k": 3,
            },
        )
        assert r_up.status_code == 200, r_up.text
        assert r_up.json()["data"]["query_interpretation"]["reference_type"] == "upload_crop"
        assert client.get("/v1/media").json()["data"]["total"] == len(media_ids)
        tmp_dir = paths.images_dir / ".tmp"
        assert list(tmp_dir.iterdir()) == [] if tmp_dir.is_dir() else True

        # 4. Concept-based retrieval
        r_cc = client.post(
            "/v1/search/compositional/concepts",
            json={
                "query": "office computer desk setup",
                "positive_concepts": ["computer monitor", "keyboard"],
                "negative_concepts": ["golden retriever dog"],
                "top_k": 3,
            },
        )
        assert r_cc.status_code == 200, r_cc.text
        assert r_cc.json()["data"]["results"][0]["concepts"] is not None

        # 5. Spatial compositional retrieval on mouse next to keyboard regression
        r_sp = client.post(
            "/v1/search/compositional/spatial",
            json={
                "query": "a computer mouse next to a keyboard",
                "top_k": 3,
                "exact_candidate_scan": True,
            },
        )
        assert r_sp.status_code == 200, r_sp.text
        d_sp = r_sp.json()["data"]
        assert d_sp["query_interpretation"]["parsed_spatial_query"] is True
        assert d_sp["results"][0]["original_filename"] == "case-fintech-ledger.webp"
        assert d_sp["results"][0]["all_spatial_satisfied"] is True
