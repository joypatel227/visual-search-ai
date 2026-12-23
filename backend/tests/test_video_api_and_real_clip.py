"""Real offline FFmpeg + CLIP API, byte-range, search, deletion sync, and restart tests."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.main import create_app
from ml.encoders.model_manager import inspect_local_artifacts
from ml.video.ffmpeg import VideoToolUnavailableError, resolve_ffmpeg_toolchain

_DEFAULT_CFG = get_settings()
_CLIP_READY = inspect_local_artifacts(
    _DEFAULT_CFG.models_dir,
    _DEFAULT_CFG.default_model_id,
    _DEFAULT_CFG.default_model_revision,
    storage_root=_DEFAULT_CFG.storage_dir,
).available


def _ffmpeg_ready() -> bool:
    try:
        resolve_ffmpeg_toolchain()
        return True
    except VideoToolUnavailableError:
        return False


def _create_colored_clip(dest: Path, *, first_color: str, second_color: str) -> bytes:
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
        f"color=c={first_color}:s=224x224:d=2.0:r=8",
        "-f",
        "lavfi",
        "-i",
        f"color=c={second_color}:s=224x224:d=2.0:r=8",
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


def _create_png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(
    not (_CLIP_READY and _ffmpeg_ready()),
    reason="Offline CLIP ViT-B/32 model or FFmpeg binary is unavailable.",
)
def test_real_video_api_range_search_deletion_sync_and_restart(tmp_path: Path) -> None:
    """Exercise all video APIs with real CLIP + FFmpeg, byte-range serving, and restart."""
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        datasets_dir=tmp_path / "datasets",
        models_dir=_DEFAULT_CFG.models_dir.resolve(),
        default_model_id=_DEFAULT_CFG.default_model_id,
        default_model_revision=_DEFAULT_CFG.default_model_revision,
        default_vector_backend="numpy",
        offline_mode=True,
        log_level="WARNING",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    db.dispose()

    v1_bytes = _create_colored_clip(
        tmp_path / "vid_red_blue.mp4", first_color="red", second_color="blue"
    )
    v2_bytes = _create_colored_clip(
        tmp_path / "vid_green_yellow.mp4", first_color="green", second_color="yellow"
    )
    red_img_bytes = _create_png_bytes((220, 20, 20))

    with TestClient(create_app(settings)) as client:
        # Upload video 1 & duplicate video 1
        up1 = client.post(
            "/v1/media/video/upload",
            files={"file": ("vid_red_blue.mp4", v1_bytes, "video/mp4")},
        )
        assert up1.status_code == 201, up1.text
        v1_id = up1.json()["data"]["asset"]["id"]
        assert up1.json()["data"]["asset"]["media_type"] == "video"

        up1_dup = client.post(
            "/v1/media/video/upload",
            files={"file": ("vid_red_blue_copy.mp4", v1_bytes, "video/mp4")},
        )
        assert up1_dup.status_code == 200
        assert up1_dup.json()["data"]["is_duplicate"] is True
        assert up1_dup.json()["data"]["asset"]["id"] == v1_id

        up2 = client.post(
            "/v1/media/video/upload",
            files={"file": ("vid_green_yellow.mp4", v2_bytes, "video/mp4")},
        )
        assert up2.status_code == 201
        v2_id = up2.json()["data"]["asset"]["id"]

        up_img = client.post(
            "/v1/media/upload",
            files={"file": ("ref_red.png", red_img_bytes, "image/png")},
        )
        assert up_img.status_code == 201
        img_id = up_img.json()["data"]["asset"]["id"]

        # Verify HTTP byte-range serving on /content (200, 206, 416)
        full_resp = client.get(f"/v1/media/{v1_id}/content")
        assert full_resp.status_code == 200
        assert full_resp.headers.get("accept-ranges") == "bytes"
        assert len(full_resp.content) == len(v1_bytes)

        part_resp = client.get(
            f"/v1/media/{v1_id}/content",
            headers={"Range": "bytes=0-255"},
        )
        assert part_resp.status_code == 206
        assert len(part_resp.content) == 256
        assert part_resp.headers["content-range"] == f"bytes 0-255/{len(v1_bytes)}"

        bad_range = client.get(
            f"/v1/media/{v1_id}/content",
            headers={"Range": f"bytes={len(v1_bytes) + 100}-"},
        )
        assert bad_range.status_code == 416

        # Process both videos (extract frames, thumbnails, segments, CLIP frame & segment vectors)
        for vid in (v1_id, v2_id):
            pr = client.post(
                f"/v1/media/{vid}/video/process",
                json={
                    "strategy": "uniform",
                    "interval_ms": 2000,
                    "segment_window_ms": 3000,
                    "segment_stride_ms": 1500,
                    "generate_embeddings": True,
                    "generate_segment_embeddings": True,
                },
            )
            assert pr.status_code == 200, pr.text
            assert pr.json()["data"]["frames_extracted"] >= 2
            assert pr.json()["data"]["frame_embeddings_generated"] >= 2
            assert pr.json()["data"]["segment_embeddings_generated"] >= 1

        # Verify metadata, frames, segments, frame thumbnail & detail
        meta_resp = client.get(f"/v1/media/{v1_id}/video/metadata")
        assert meta_resp.status_code == 200
        assert meta_resp.json()["data"]["video_metadata"]["video_codec"] == "h264"

        frames_resp = client.get(f"/v1/media/{v1_id}/video/frames")
        assert frames_resp.status_code == 200
        v1_frames = frames_resp.json()["data"]["items"]
        first_frame_id = v1_frames[0]["id"]

        assert client.get(f"/v1/video/frames/{first_frame_id}").status_code == 200
        assert client.get(f"/v1/video/frames/{first_frame_id}/thumbnail").status_code == 200
        assert client.get(f"/v1/media/{v1_id}/video/segments").status_code == 200

        # Batch frame embeddings endpoint (should idempotently skip existing)
        batch_resp = client.post(
            "/v1/video/frames/embeddings/batch",
            json={"media_ids": [v1_id, v2_id]},
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["data"]["skipped_existing_frames"] >= 4

        # Create & build isolated video_frame and video_segment vector indexes + image index
        vf_idx_id = client.post(
            "/v1/indexes",
            json={"index_name": "p07_vf", "index_domain": "video_frame", "scope_type": "global"},
        ).json()["data"]["id"]
        assert client.post(f"/v1/indexes/{vf_idx_id}/build", json={}).status_code == 200

        vs_idx_id = client.post(
            "/v1/indexes",
            json={"index_name": "p07_vs", "index_domain": "video_segment", "scope_type": "global"},
        ).json()["data"]["id"]
        assert client.post(f"/v1/indexes/{vs_idx_id}/build", json={}).status_code == 200

        # Verify zero image assets enter video indexes (create global image index cleanly too)
        img_idx_id = client.post(
            "/v1/indexes",
            json={"index_name": "p07_img", "index_domain": "image", "scope_type": "global"},
        ).json()["data"]["id"]
        assert client.post("/v1/embeddings/batch", json={"media_ids": [img_id]}).status_code == 200
        img_build = client.post(f"/v1/indexes/{img_idx_id}/build", json={})
        assert img_build.status_code == 200
        assert img_build.json()["data"]["index"]["vector_count"] == 1

        # Text-to-video search across modes + localized timestamps
        st = client.post(
            "/v1/search/video/text",
            json={
                "query": "solid red color screen",
                "search_domain": "combined",
                "score_aggregation": "combined",
                "top_k": 5,
            },
        )
        assert st.status_code == 200, st.text
        st_data = st.json()["data"]
        assert st_data["video_hits"][0]["media_id"] == v1_id
        assert len(st_data["interval_hits"]) >= 1
        assert len(st_data["segment_hits"]) >= 1

        # Image-to-video & uploaded image-to-video
        si = client.post(
            "/v1/search/video/image",
            json={"media_id": img_id, "top_k": 5},
        )
        assert si.status_code == 200
        assert si.json()["data"]["video_hits"][0]["media_id"] == v1_id

        si_up = client.post(
            "/v1/search/video/image/upload",
            files={"file": ("query_red.png", red_img_bytes, "image/png")},
        )
        assert si_up.status_code == 200
        assert si_up.json()["data"]["video_hits"][0]["media_id"] == v1_id
        # Staging temp dir must have no lingering uploaded query files
        assert not list((paths.images_dir / ".tmp").iterdir())

        # Frame-to-frame similarity
        sf = client.post(
            f"/v1/search/video/frame/{first_frame_id}",
            json={"exclude_query_frame": True, "exclude_same_video": False, "top_k": 5},
        )
        assert sf.status_code == 200
        returned_frame_ids = {h["frame_id"] for h in sf.json()["data"]["frame_hits"]}
        assert first_frame_id not in returned_frame_ids

        # Compositional video search boundary equivalence: beta=0 matches pure image search
        comp_pure_img = client.post(
            "/v1/search/video/compositional",
            json={
                "reference_media_id": img_id,
                "query_text": "green forest trees",
                "image_weight": 1.0,
                "text_weight": 0.0,
                "top_k": 5,
            },
        )
        assert comp_pure_img.status_code == 200
        np.testing.assert_allclose(
            [h["similarity_score"] for h in comp_pure_img.json()["data"]["frame_hits"]],
            [h["similarity_score"] for h in si.json()["data"]["frame_hits"]],
            atol=1e-5,
        )

        # Uploaded compositional video search
        comp_up = client.post(
            "/v1/search/video/compositional/upload",
            files={"file": ("query_red.png", red_img_bytes, "image/png")},
            data={
                "query_text": "blue ocean background",
                "image_weight": "0.5",
                "text_weight": "0.5",
            },
        )
        assert comp_up.status_code == 200

        # Metadata filter check
        flt_res = client.post(
            "/v1/search/video/text",
            json={
                "query": "solid green screen",
                "filters": {"video_codec": "h264", "min_timestamp_ms": 0, "media_id": v2_id},
            },
        )
        assert flt_res.status_code == 200
        assert all(h["media_id"] == v2_id for h in flt_res.json()["data"]["video_hits"])

        # Deletion synchronization: delete v1 -> indexes marked stale -> sync -> v1 gone
        assert client.delete(f"/v1/media/{v1_id}").status_code == 200
        assert client.get(f"/v1/indexes/{vf_idx_id}").json()["data"]["status"] == "stale"
        assert client.get(f"/v1/indexes/{vs_idx_id}").json()["data"]["status"] == "stale"
        assert client.post(f"/v1/indexes/{vf_idx_id}/sync").status_code == 200
        assert client.post(f"/v1/indexes/{vs_idx_id}/sync").status_code == 200

        after_del = client.post(
            "/v1/search/video/text",
            json={"query": "solid color", "search_domain": "combined", "top_k": 5},
        )
        assert after_del.status_code == 200
        assert all(h["media_id"] != v1_id for h in after_del.json()["data"]["video_hits"])
        assert all(h["media_id"] != v1_id for h in after_del.json()["data"]["segment_hits"])

    # Restart persistence verification in a fresh app instance
    with TestClient(create_app(settings)) as fresh_client:
        restarted = fresh_client.post(
            "/v1/search/video/text",
            json={"query": "solid green screen", "search_domain": "combined", "top_k": 5},
        )
        assert restarted.status_code == 200
        assert restarted.json()["data"]["video_hits"][0]["media_id"] == v2_id
