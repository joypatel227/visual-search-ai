"""Real offline CLIP + RT-DETR + FFmpeg + FTS5 end-to-end Phase 08 API & persistence tests."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import get_project_root, initialize_storage
from backend.app.main import create_app
from ml.detection.model_manager import inspect_local_detector_artifacts
from ml.encoders.model_manager import inspect_local_artifacts
from ml.video.ffmpeg import VideoToolUnavailableError, resolve_ffmpeg_toolchain

_CFG = get_settings()
_CLIP_READY = inspect_local_artifacts(
    _CFG.models_dir,
    _CFG.default_model_id,
    _CFG.default_model_revision,
    storage_root=_CFG.storage_dir,
).available
_DET_READY = inspect_local_detector_artifacts(
    _CFG.models_dir,
    _CFG.default_detector_id,
    _CFG.default_detector_revision,
    storage_root=_CFG.storage_dir,
).available


def _ffmpeg_ready() -> bool:
    try:
        resolve_ffmpeg_toolchain()
        return True
    except VideoToolUnavailableError:
        return False


def _make_png(color: tuple[int, int, int], *, stripe: tuple[int, int, int] | None = None) -> bytes:
    img = Image.new("RGB", (224, 224), color=color)
    if stripe is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle((40, 60, 180, 160), fill=stripe)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_clip(dest: Path) -> bytes:
    tc = resolve_ffmpeg_toolchain()
    cmd = [
        str(tc.ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=224x224:d=2.0:r=6",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=224x224:d=2.0:r=6",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    subprocess.run(cmd, check=True)
    return dest.read_bytes()


@pytest.mark.skipif(
    not (_CLIP_READY and _DET_READY and _ffmpeg_ready()),
    reason="Offline CLIP, RT-DETR, or FFmpeg binary not available.",
)
def test_phase08_hybrid_api_end_to_end_compare_constraints_and_restart(tmp_path: Path) -> None:
    """Exercise FTS5, all hybrid endpoints, compare, MMR, hard filters & restart persistence."""
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        datasets_dir=tmp_path / "datasets",
        models_dir=_CFG.models_dir.resolve(),
        default_model_id=_CFG.default_model_id,
        default_model_revision=_CFG.default_model_revision,
        default_detector_id=_CFG.default_detector_id,
        default_detector_revision=_CFG.default_detector_revision,
        default_vector_backend="numpy",
        offline_mode=True,
        log_level="WARNING",
    )
    paths = initialize_storage(settings)
    root = get_project_root()
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{paths.database_file.as_posix()}")
    command.upgrade(cfg, "head")

    red_img = _make_png((215, 25, 25), stripe=(250, 220, 40))
    blue_img = _make_png((25, 45, 210))
    green_img = _make_png((20, 175, 45))
    vid_bytes = _make_clip(tmp_path / "red_blue_clip.mp4")

    with TestClient(create_app(settings)) as client:
        # 1. Check lexical initial status & hybrid profiles
        st0 = client.get("/v1/search/lexical/status")
        assert st0.status_code == 200
        assert st0.json()["data"]["fts5_compiled"] is True
        assert st0.json()["data"]["status"] == "unbuilt"

        prof_resp = client.get("/v1/search/hybrid/profiles")
        assert prof_resp.status_code == 200
        assert len(prof_resp.json()["data"]) == 8

        # 2. Upload images & video
        u1 = client.post(
            "/v1/media/upload",
            files={"file": ("crimson_banner_hero.png", red_img, "image/png")},
        )
        u2 = client.post(
            "/v1/media/upload",
            files={"file": ("ocean_azure_frame.png", blue_img, "image/png")},
        )
        u3 = client.post(
            "/v1/media/upload",
            files={"file": ("emerald_leaf_card.png", green_img, "image/png")},
        )
        uv = client.post(
            "/v1/media/video/upload",
            files={"file": ("red_blue_clip.mp4", vid_bytes, "video/mp4")},
        )
        assert u1.status_code == 201 and u2.status_code == 201 and u3.status_code == 201
        assert uv.status_code == 201
        m1_id = u1.json()["data"]["asset"]["id"]
        m2_id = u2.json()["data"]["asset"]["id"]
        vid_id = uv.json()["data"]["asset"]["id"]

        # 3. Generate embeddings (image batch) + process video
        emb_batch = client.post("/v1/embeddings/batch", json={})
        assert emb_batch.status_code == 200, emb_batch.text
        model_id = emb_batch.json()["data"]["model_id"]

        vp = client.post(
            f"/v1/media/{vid_id}/video/process",
            json={
                "strategy": "uniform",
                "interval_ms": 1000,
                "segment_window_ms": 2000,
                "segment_stride_ms": 1000,
                "generate_embeddings": True,
                "generate_segment_embeddings": True,
            },
        )
        assert vp.status_code == 200

        # 4. Build vector indexes across image, video_frame, video_segment
        for dom, nm in (
            ("image", "h_img"),
            ("video_frame", "h_vf"),
            ("video_segment", "h_vs"),
        ):
            cr = client.post(
                "/v1/indexes",
                json={
                    "index_name": nm,
                    "model_id": model_id,
                    "index_domain": dom,
                    "scope_type": "global",
                    "backend_preference": "numpy",
                },
            )
            assert cr.status_code == 201, cr.text
            idx_id = cr.json()["data"]["id"]
            bd = client.post(f"/v1/indexes/{idx_id}/build", json={})
            assert bd.status_code == 200, bd.text

        # 5. Build & verify lexical FTS5 index
        reb = client.post("/v1/search/lexical/rebuild", json={"force_rebuild": False})
        assert reb.status_code == 200
        assert reb.json()["data"]["backend_type"] == "sqlite_fts5"
        assert reb.json()["data"]["total_documents"] == 4

        ver = client.post("/v1/search/lexical/verify")
        assert ver.status_code == 200
        assert ver.json()["data"]["integrity_ok"] is True

        # 6. Hybrid text search: exact filename token boosts m1 reliably to #1 with explanation
        t_resp = client.post(
            "/v1/search/hybrid/text",
            json={"query": "crimson_banner_hero", "top_k": 3, "filters": {"media_type": "image"}},
        )
        assert t_resp.status_code == 200, t_resp.text
        t_data = t_resp.json()["data"]
        assert t_data["lexical_backend"] == "sqlite_fts5"
        assert t_data["hits"][0]["media_id"] == m1_id
        assert (
            t_data["hits"][0]["explanation"]["feature_contributions"]["exact_filename_match"][
                "available"
            ]
            is True
        )
        assert all(h["media_type"] == "image" for h in t_data["hits"])

        # 7. Hybrid image search excludes reference image
        i_resp = client.post(
            "/v1/search/hybrid/image",
            json={"media_id": m2_id, "query_text": "colorful graphic", "top_k": 3},
        )
        assert i_resp.status_code == 200
        assert all(h["media_id"] != m2_id for h in i_resp.json()["data"]["hits"])

        # 8. Hybrid compositional search
        c_resp = client.post(
            "/v1/search/hybrid/compositional",
            json={
                "reference_media_id": m1_id,
                "query_text": "blue ocean color",
                "positive_concepts": ["blue backdrop"],
                "negative_concepts": ["red brick"],
                "filters": {"media_type": "image"},
                "top_k": 3,
            },
        )
        assert c_resp.status_code == 200
        assert c_resp.json()["data"]["hits"][0]["explanation"]["concept_scores"]["positive_scores"]

        # 9. Hybrid video search preserves localized timestamp intervals
        v_resp = client.post(
            "/v1/search/hybrid/video",
            json={"query": "red screen color", "top_k": 3},
        )
        assert v_resp.status_code == 200, v_resp.text
        v_hits = v_resp.json()["data"]["hits"]
        assert len(v_hits) == 1
        assert v_hits[0]["media_id"] == vid_id
        assert len(v_hits[0]["localized_intervals"]) >= 1

        # 10. Side-by-side compare endpoint across 7 strategies + MMR
        cmp_resp = client.post(
            "/v1/search/hybrid/compare",
            json={"query": "blue ocean emerald", "top_k": 3, "filters": {"media_type": "image"}},
        )
        assert cmp_resp.status_code == 200
        strat_names = [s["strategy_name"] for s in cmp_resp.json()["data"]["strategies"]]
        assert strat_names == [
            "dense_only",
            "sparse_only",
            "weighted_score",
            "rrf",
            "weighted_rrf",
            "hybrid_rerank",
            "hybrid_rerank_mmr",
        ]

        # 11. Heuristic no-match gate returns [] cleanly on absurd threshold
        nm_resp = client.post(
            "/v1/search/hybrid/text",
            json={
                "query": "nonexistent submarine spacecraft",
                "enable_no_match_threshold": True,
                "min_dense_confidence": 0.99,
                "top_k": 5,
            },
        )
        assert nm_resp.status_code == 200
        assert nm_resp.json()["data"]["hits"] == []
        assert nm_resp.json()["data"]["confidence_signals"]["no_match_triggered"] is True

    # 12. Fresh app restart must load FTS5 & indexes persistently with zero rebuild calls
    with TestClient(create_app(settings)) as restarted:
        st_restart = restarted.get("/v1/search/lexical/status")
        assert st_restart.status_code == 200
        assert st_restart.json()["data"]["status"] == "ready"
        assert st_restart.json()["data"]["total_documents"] == 4

        r_txt = restarted.post(
            "/v1/search/hybrid/text",
            json={"query": "ocean_azure_frame", "top_k": 2, "filters": {"media_type": "image"}},
        )
        assert r_txt.status_code == 200
        assert r_txt.json()["data"]["hits"][0]["media_id"] == m2_id
