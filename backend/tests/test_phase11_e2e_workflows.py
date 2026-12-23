"""End-to-end Phase 11 offline Workflows A-I verification (CLIP + RT-DETR + FFmpeg)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image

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
_STAGED_TEAM_IMG = (
    get_project_root()
    / "datasets"
    / "processed"
    / "phase09_staging"
    / "images"
    / "about-hero-team.webp"
)


def _ffmpeg_ready() -> bool:
    try:
        resolve_ffmpeg_toolchain()
        return True
    except VideoToolUnavailableError:
        return False


def _alembic_cfg(db_path: Path) -> Config:
    root = get_project_root()
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    return cfg


def _make_png(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=color).save(buf, format="PNG")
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
    not (_CLIP_READY and _DET_READY and _ffmpeg_ready() and _STAGED_TEAM_IMG.is_file()),
    reason="Offline CLIP, RT-DETR, FFmpeg, or staged test image is unavailable.",
)
def test_phase11_e2e_workflows_a_through_i_offline(tmp_path: Path) -> None:
    """Exercise all nine E2E Workflows (A-I) completely offline on local storage."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        models_dir=_CFG.models_dir.resolve(),
        log_level="WARNING",
        device_preference="cpu",
        offline_mode=True,
        default_vector_backend="numpy",
    )
    paths = initialize_storage(settings)
    command.upgrade(_alembic_cfg(paths.database_file), "head")

    # Stage real + synthetic benchmark JSONs with distinct provenance tags for Workflow I
    bdir = paths.datasets_dir / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    for src_name in ("phase09_eval_report.json", "phase10_smoke_and_readiness.json"):
        src_path = get_project_root() / "datasets" / "benchmarks" / src_name
        if src_path.is_file():
            shutil.copyfile(src_path, bdir / src_name)

    app = create_app(settings)
    with TestClient(app) as client:
        # ------------------------------------------------------------------
        # Workflow A: Upload Images -> Process -> Text & Image Semantic Search
        # ------------------------------------------------------------------
        blue_res = client.post(
            "/v1/media/upload",
            files={"file": ("solid_blue.png", _make_png((0, 20, 250)), "image/png")},
        )
        assert blue_res.status_code == 201
        blue_id = blue_res.json()["data"]["asset"]["id"]

        team_bytes = _STAGED_TEAM_IMG.read_bytes()
        team_res = client.post(
            "/v1/media/upload",
            files={"file": ("about-hero-team.webp", team_bytes, "image/webp")},
        )
        assert team_res.status_code == 201
        team_id = team_res.json()["data"]["asset"]["id"]

        proc_blue = client.post(
            f"/v1/media/{blue_id}/process",
            json={
                "run_in_background": False,
                "generate_embedding": True,
                "create_missing_indexes": True,
            },
        )
        assert proc_blue.status_code == 200
        assert proc_blue.json()["data"]["status"] == "completed"

        # ------------------------------------------------------------------
        # Workflow B: Detect Objects -> Region Indexing -> Object Retrieval
        # ------------------------------------------------------------------
        proc_team = client.post(
            f"/v1/media/{team_id}/process",
            json={
                "run_in_background": False,
                "generate_embedding": True,
                "detect_objects": True,
                "generate_region_embeddings": True,
                "sync_indexes": True,
                "create_missing_indexes": True,
            },
        )
        assert proc_team.status_code == 200
        assert proc_team.json()["data"]["status"] == "completed"

        sem_txt = client.post(
            "/v1/search",
            json={"mode": "semantic", "target": "image", "query": "solid blue background"},
        )
        assert sem_txt.status_code == 200
        sem_hits = sem_txt.json()["data"]["results"]
        assert sem_hits and sem_hits[0]["result_type"] == "image"
        assert sem_hits[0]["parent_media_id"] == blue_id

        sem_i2i = client.post(
            "/v1/search",
            json={"mode": "semantic", "target": "image", "reference_media_id": blue_id},
        )
        assert sem_i2i.status_code == 200

        regions_resp = client.get(f"/v1/media/{team_id}/regions")
        assert regions_resp.status_code == 200
        assert regions_resp.json()["data"]["total"] >= 1

        obj_search = client.post(
            "/v1/search",
            json={"mode": "object", "target": "region", "query": "a person"},
        )
        assert obj_search.status_code == 200
        obj_hits = obj_search.json()["data"]["results"]
        assert obj_hits
        first_obj = obj_hits[0]
        assert first_obj["result_type"] == "region"
        assert len(first_obj["bbox_xyxy"]) == 4
        assert first_obj["source_width"] > 0

        # ------------------------------------------------------------------
        # Workflow C: Compositional Search & Temporary Upload Query
        # ------------------------------------------------------------------
        comp_res = client.post(
            "/v1/search",
            json={
                "mode": "compositional",
                "target": "image",
                "reference_media_id": blue_id,
                "query": "group of people collaborating",
                "image_weight": 0.25,
                "text_weight": 0.75,
            },
        )
        assert comp_res.status_code == 200
        assert comp_res.json()["data"]["resolved_mode"] == "compositional"

        up_search = client.post(
            "/v1/search/upload",
            files={"file": ("temp_query.png", _make_png((240, 20, 20)), "image/png")},
            data={"mode": "semantic", "target": "image", "query": "blue"},
        )
        assert up_search.status_code == 200
        # Ensure uploaded query image was never ingested permanently into MediaAsset
        assert client.get("/v1/media").json()["data"]["total"] == 2

        # ------------------------------------------------------------------
        # Workflow D: Video Ingestion -> Processing -> Timestamp Search & Range
        # ------------------------------------------------------------------
        clip_bytes = _make_clip(tmp_path / "sample_clip.mp4")
        v_up = client.post(
            "/v1/media/video/upload",
            files={"file": ("red_then_blue.mp4", clip_bytes, "video/mp4")},
        )
        assert v_up.status_code in (200, 201)
        vid_id = v_up.json()["data"]["asset"]["id"]

        proc_vid = client.post(
            f"/v1/media/{vid_id}/process",
            json={
                "run_in_background": False,
                "sample_video_frames": True,
                "generate_video_embeddings": True,
                "sync_indexes": True,
                "create_missing_indexes": True,
            },
        )
        assert proc_vid.status_code == 200

        v_search = client.post(
            "/v1/search",
            json={
                "mode": "video",
                "target": "video_segment",
                "query": "solid red frame",
            },
        )
        assert v_search.status_code == 200
        vhits = v_search.json()["data"]["results"]
        assert vhits
        assert vhits[0]["result_type"] == "video_segment"
        assert "#t=" in str(vhits[0]["playback_url"])
        vf_search = client.post(
            "/v1/search",
            json={
                "mode": "video",
                "target": "video_frame",
                "query": "solid red frame",
            },
        )
        assert vf_search.status_code == 200
        vf_hits = vf_search.json()["data"]["results"]
        assert vf_hits
        assert vf_hits[0]["result_type"] == "video_frame"
        assert client.get(vf_hits[0]["frame_thumbnail_url"]).status_code == 200

        rng_ok = client.get(f"/v1/media/{vid_id}/content", headers={"Range": "bytes=0-511"})
        assert rng_ok.status_code == 206
        assert len(rng_ok.content) == 512
        rng_bad = client.get(f"/v1/media/{vid_id}/content", headers={"Range": "bytes=99999999-"})
        assert rng_bad.status_code == 416

        # ------------------------------------------------------------------
        # Workflow E: Hybrid Retrieval + Captioning + Lexical Rebuild
        # ------------------------------------------------------------------
        cap_res = client.post(
            f"/v1/media/{blue_id}/captions",
            json={"caption": "solid blue cobalt swatch", "language": "en"},
        )
        assert cap_res.status_code == 201
        assert (
            client.post("/v1/search/lexical/rebuild", json={"force_rebuild": True}).status_code
            == 200
        )

        hyb_res = client.post(
            "/v1/search",
            json={
                "mode": "hybrid",
                "target": "all",
                "query": "solid blue cobalt swatch",
            },
        )
        assert hyb_res.status_code == 200
        hdata = hyb_res.json()["data"]
        assert hdata["resolved_mode"] == "hybrid"
        assert any(hit["parent_media_id"] == blue_id for hit in hdata["results"])
        assert hdata["results"][0]["explanation"] is not None
        assert "not" in hdata["score_semantics"].lower()

        hyb_img = client.post(
            "/v1/search",
            json={
                "mode": "hybrid",
                "target": "image",
                "query": "cobalt",
            },
        )
        assert hyb_img.status_code == 200
        assert hyb_img.json()["data"]["results"][0]["parent_media_id"] == blue_id

        lex_img = client.post(
            "/v1/search",
            json={
                "mode": "lexical",
                "target": "image",
                "query": "cobalt",
            },
        )
        assert lex_img.status_code == 200
        assert lex_img.json()["data"]["results"][0]["parent_media_id"] == blue_id

        # ------------------------------------------------------------------
        # Workflow F: Dataset Attach -> Background Job Polling
        # ------------------------------------------------------------------
        ds = client.post(
            "/v1/datasets", json={"name": "e2e_ds", "description": "workflow f"}
        ).json()["data"]
        client.post(f"/v1/datasets/{ds['id']}/media/{blue_id}", json={"split": "train"})
        ds_job = client.post(
            f"/v1/datasets/{ds['id']}/process",
            json={"run_in_background": True, "detect_objects": False},
        )
        assert ds_job.status_code in (200, 202)
        ds_job_id = ds_job.json()["data"]["id"]

        deadline = time.monotonic() + 20.0
        ds_done = False
        while time.monotonic() < deadline:
            jp = client.get(f"/v1/jobs/{ds_job_id}").json()["data"]
            if jp["status"] in {"completed", "completed_with_errors"}:
                assert jp["progress_percent"] == 100.0
                ds_done = True
                break
            time.sleep(0.1)
        assert ds_done is True

        # ------------------------------------------------------------------
        # Workflow G: Delete Media -> Sync Stale Index -> Removed From Results
        # ------------------------------------------------------------------
        del_res = client.delete(f"/v1/media/{blue_id}?force=true")
        assert del_res.status_code == 200
        idxs = client.get("/v1/indexes").json()["data"]["items"]
        img_idx = next(x for x in idxs if x["index_domain"] == "image")
        sync_res = client.post(f"/v1/indexes/{img_idx['id']}/sync")
        assert sync_res.status_code == 200

        after_del = client.post(
            "/v1/search",
            json={"mode": "semantic", "target": "image", "query": "solid blue background"},
        ).json()["data"]["results"]
        assert all(hit["parent_media_id"] != blue_id for hit in after_del)

        # ------------------------------------------------------------------
        # Workflow H & I: Models, Adaptations & Evaluation Provenance
        # ------------------------------------------------------------------
        def_m = client.get("/v1/models/default").json()["data"]
        assert def_m["source"] == "pretrained_baseline"
        assert client.get("/v1/models/adaptations").status_code == 200

        bms = client.get("/v1/evaluation/benchmarks").json()["data"]["items"]
        prov_map = {item["filename"]: item["provenance_classification"] for item in bms}
        if "phase10_smoke_and_readiness.json" in prov_map:
            assert prov_map["phase10_smoke_and_readiness.json"] == "synthetic_training_smoke_test"
        if "phase09_eval_report.json" in prov_map:
            assert prov_map["phase09_eval_report.json"] == "real_workspace_and_heldout_evaluation"

        dash_text = json.dumps(client.get("/v1/dashboard/summary").json())
        assert ":\\" not in dash_text
