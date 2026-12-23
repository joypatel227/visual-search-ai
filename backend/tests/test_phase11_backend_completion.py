"""Comprehensive Phase 11 tests: migrations, security, jobs, media/dataset CRUD & search."""

from __future__ import annotations

import io
import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect, text

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import get_project_root, initialize_storage
from backend.app.database.models import ProcessingJob
from backend.app.database.session import DatabaseManager
from backend.app.main import create_app
from backend.app.modules.jobs.orchestrator import JobCancelledError, MediaProcessingOrchestrator
from backend.app.modules.search.unified_service import UnifiedSearchService
from backend.app.schemas.unified_search import UnifiedSearchRequest


def _alembic_cfg(db_path: Path) -> Config:
    root = get_project_root()
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "backend" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    return cfg


def _make_png(color: tuple[int, int, int], *, size: tuple[int, int] = (96, 96)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _migrated_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = get_settings()
    kwargs: dict[str, object] = {
        "_env_file": None,
        "environment": "test",
        "datasets_dir": tmp_path / "datasets",
        "storage_dir": tmp_path / "storage",
        "models_dir": base.models_dir.resolve(),
        "log_level": "WARNING",
        "device_preference": "cpu",
        "offline_mode": True,
        "default_vector_backend": "numpy",
    }
    kwargs.update(overrides)
    settings = Settings(**kwargs)  # type: ignore[arg-type]
    paths = initialize_storage(settings)
    command.upgrade(_alembic_cfg(paths.database_file), "head")
    return settings


def test_alembic_migration_0008_roundtrip_and_constraints(tmp_path: Path) -> None:
    """Verify reversible 0008 migration columns and expanded SQLite job CHECK constraints."""
    db_file = tmp_path / "mig0008.db"
    cfg = _alembic_cfg(db_file)
    command.upgrade(cfg, "head")

    db = DatabaseManager(db_file)
    try:
        cols = {col["name"] for col in inspect(db.engine).get_columns("processing_jobs")}
        expected_new = {
            "media_asset_id",
            "dataset_id",
            "parent_job_id",
            "current_stage",
            "progress_percent",
            "request_fingerprint",
            "payload_json",
            "result_summary_json",
            "cancel_requested_at",
            "interrupted_at",
            "updated_at",
        }
        assert expected_new <= cols

        # Downgrade to 0007 and verify Phase 11 columns removed cleanly
        command.downgrade(cfg, "0007_phase10_model_adaptation")
        cols_down = {col["name"] for col in inspect(db.engine).get_columns("processing_jobs")}
        assert "request_fingerprint" not in cols_down
        assert "interrupted_at" not in cols_down

        # Re-upgrade cleanly and verify SQLite check constraints
        command.upgrade(cfg, "head")
        cols_reup = {col["name"] for col in inspect(db.engine).get_columns("processing_jobs")}
        assert expected_new <= cols_reup

        with db.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO processing_jobs "
                    "(id, job_type, status, total_items, processed_items, successful_items, "
                    "failed_items, skipped_items, progress_percent, payload_json, "
                    "result_summary_json, created_at, updated_at) "
                    "VALUES (:id, 'media_processing', 'interrupted', 1, 0, 0, 0, 0, 55.0, "
                    "'{}', '{}', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                ),
                {"id": str(uuid.uuid4())},
            )
            bad_pct_failed = False
            try:
                conn.execute(
                    text(
                        "INSERT INTO processing_jobs "
                        "(id, job_type, status, total_items, processed_items, successful_items, "
                        "failed_items, skipped_items, progress_percent, payload_json, "
                        "result_summary_json, created_at, updated_at) "
                        "VALUES (:id, 'media_processing', 'queued', 1, 0, 0, 0, 0, 125.0, "
                        "'{}', '{}', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                    ),
                    {"id": str(uuid.uuid4())},
                )
            except Exception:
                bad_pct_failed = True
            assert bad_pct_failed is True
    finally:
        db.dispose()


def test_security_middlewares_and_host_path_sanitization(tmp_path: Path) -> None:
    """Verify TrustedHostMiddleware, JSON request-size cap, & zero host path leakage."""
    settings = _migrated_settings(tmp_path, max_json_request_bytes=1024)

    # Plant synthetic benchmark/experiment artifacts containing host-like paths
    bdir = settings.datasets_dir / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "sample_synthetic_benchmark.json").write_text(
        json.dumps(
            {
                "experiment_dir": "D:\\Users\\Private\\secret_dir",
                "nested": {"path": "C:\\Users\\Alice\\hidden.jpg"},
                "metric": 0.91,
            }
        ),
        encoding="utf-8",
    )

    exp_dir = settings.storage_dir / "experiments" / "smoke_leak_check"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metadata.json").write_text(
        json.dumps(
            {
                "experiment_id": "smoke_leak_check",
                "experiment_type": "smoke_test",
                "experiment_name": "synthetic_smoke_check",
                "created_at_utc": "2026-12-23T00:00:00Z",
                "dataset_id": "synthetic_ds",
                "model_identifier": "openai/clip-vit-base-patch32",
                "status": "completed",
                "experiment_dir": "D:\\Private\\Path\\smoke_leak_check",
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "metrics.json").write_text(
        json.dumps({"best_checkpoint_path": "D:\\Private\\ckpt.pt", "loss": 0.12}),
        encoding="utf-8",
    )
    (exp_dir / "per_query.json").write_text("[]", encoding="utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Host header validation
        bad_host = client.get("/health/live", headers={"Host": "evil.example.com"})
        assert bad_host.status_code == 400

        # 2. Oversized JSON payload triggers 413 cleanly with X-Request-ID
        big_desc = "x" * 1200
        too_big = client.post(
            "/v1/datasets",
            json={"name": "oversized", "description": big_desc},
        )
        assert too_big.status_code == 413
        assert too_big.headers.get("X-Request-ID")
        assert too_big.json()["error"]["code"] == "payload_too_large"

        # 3. Multipart file upload > max_json_request_bytes bypasses JSON middleware cleanly
        arr = np.random.default_rng(11).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        png_buf = io.BytesIO()
        Image.fromarray(arr).save(png_buf, format="PNG")
        png = png_buf.getvalue()
        assert len(png) > 1024
        up_resp = client.post(
            "/v1/media/upload",
            files={"file": ("larger_than_json_cap.png", png, "image/png")},
        )
        assert up_resp.status_code == 201

        # 4. Path sanitization across read-only insight endpoints
        for endpoint in (
            "/v1/evaluation/runs",
            "/v1/evaluation/runs/smoke_leak_check",
            "/v1/evaluation/benchmarks",
            "/v1/training/readiness",
            "/v1/training/experiments",
            "/v1/dashboard/summary",
        ):
            res = client.get(endpoint)
            assert res.status_code == 200, f"{endpoint}: {res.text}"
            serialized = json.dumps(res.json())
            assert "D:\\" not in serialized and "C:\\" not in serialized
            assert "best_checkpoint_path" not in serialized

        # 5. Path traversal ID guard
        bad_id = client.get("/v1/evaluation/runs/..;bad")
        assert bad_id.status_code == 422


def test_unified_search_validation_routing_and_capabilities(tmp_path: Path) -> None:
    """Verify mode/target guards, model-index compatibility, profiles & deterministic routing."""
    settings = _migrated_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        caps = client.get("/v1/search/capabilities")
        assert caps.status_code == 200
        cdata = caps.json()["data"]
        assert cdata["vector_backend_active"] == "numpy"
        assert cdata["faiss_available"] is False
        assert "auto" in cdata["supported_modes"]
        assert "video_segment" in cdata["supported_targets"]

        profs = client.get("/v1/search/profiles")
        assert profs.status_code == 200
        pdata = profs.json()["data"]
        assert pdata["validated_default_profile"] == "phase09_validated_hybrid"
        assert any(p["status"] == "validated_default" for p in pdata["profiles"])

        # Incompatible combination 1: lexical + visual input
        lex_img = client.post(
            "/v1/search",
            json={"mode": "lexical", "target": "image", "query": "cat", "reference_media_id": "1"},
        )
        assert lex_img.status_code == 422
        assert lex_img.json()["error"]["code"] == "invalid_search_combination"

        # Incompatible combination 2: object + video target
        obj_vid = client.post(
            "/v1/search",
            json={"mode": "object", "target": "video", "query": "car"},
        )
        assert obj_vid.status_code == 422
        assert obj_vid.json()["error"]["code"] == "invalid_search_combination"

        # Deterministic routing checks directly against UnifiedSearchService
        with app.state.db.session_scope() as session:
            svc = UnifiedSearchService(
                session,
                app.state.settings,
                app.state.storage_paths,
                app.state.encoder_registry,
                app.state.index_registry,
                detector_registry=app.state.detector_registry,
            )
            m_vid, t_vid, _, _ = svc._validate_and_route(
                UnifiedSearchRequest(mode="auto", target="video", query="car"),
            )
            assert (m_vid, t_vid) == ("video", "video")

            m_sp, _, _, _ = svc._validate_and_route(
                UnifiedSearchRequest(
                    mode="auto",
                    target="image",
                    spatial_constraints=[
                        {"subject": "person", "relationship": "left_of", "object": "tv"}
                    ],
                )
            )
            assert m_sp == "spatial"

            m_comp, _, _, _ = svc._validate_and_route(
                UnifiedSearchRequest(
                    mode="auto",
                    target="image",
                    reference_media_id="abc",
                    query="darker tone",
                )
            )
            assert m_comp == "compositional"

            m_obj, _, _, _ = svc._validate_and_route(
                UnifiedSearchRequest(mode="auto", target="region", reference_region_id="reg1")
            )
            assert m_obj == "object"

            # Verify default phase09_validated_hybrid maps cleanly to valid balanced_hybrid preset
            u_req = UnifiedSearchRequest(
                mode="auto",
                target="image",
                query="engineering team",
                profile="phase09_validated_hybrid",
            )
            h_opts = svc._to_hybrid_options(
                u_req,
                svc._effective_filters(u_req),
                domains=("image",),
            )
            assert h_opts.profile == "balanced_hybrid"
            assert h_opts.rrf_k == 60
            assert h_opts.lexical_field_weights is not None
            assert h_opts.lexical_field_weights["detector_labels_text"] == 0.0


def test_media_and_dataset_completion_crud_and_captions(tmp_path: Path) -> None:
    """Verify batch upload, media filter/sort/status/captions, & non-destructive dataset ops."""
    settings = _migrated_settings(tmp_path, max_upload_batch_files=3)
    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Batch upload with 2 valid PNGs + 1 rejected text file
        b_res = client.post(
            "/v1/media/upload/batch",
            files=[
                ("files", ("alpha_small.png", _make_png((255, 0, 0), size=(64, 64)), "image/png")),
                ("files", ("beta_large.png", _make_png((0, 0, 255), size=(128, 128)), "image/png")),
                ("files", ("invalid.txt", b"hello", "text/plain")),
            ],
        )
        assert b_res.status_code == 200
        bdata = b_res.json()["data"]
        assert bdata["total_files"] == 3
        assert bdata["created_count"] == 2
        assert bdata["failed_count"] == 1
        alpha_id = next(
            x["asset"]["id"] for x in bdata["items"] if x["filename"] == "alpha_small.png"
        )
        beta_id = next(
            x["asset"]["id"] for x in bdata["items"] if x["filename"] == "beta_large.png"
        )

        # 2. Exceeding batch upload limit fails cleanly
        over_res = client.post(
            "/v1/media/upload/batch",
            files=[
                ("files", (f"f{i}.png", _make_png((i * 40, 10, 10)), "image/png")) for i in range(4)
            ],
        )
        assert over_res.status_code == 422

        # 3. Search, sort & has_more on GET /v1/media
        list_res = client.get("/v1/media?search=.png&sort_by=width&sort_order=desc&limit=1")
        assert list_res.status_code == 200
        ldata = list_res.json()["data"]
        assert ldata["total"] == 2
        assert ldata["has_more"] is True
        assert ldata["items"][0]["id"] == beta_id

        # 4. Per-media status & manual caption endpoint
        st_res = client.get(f"/v1/media/{alpha_id}/status")
        assert st_res.status_code == 200
        st_data = st_res.json()["data"]
        assert st_data["embedding_ready"] is False
        assert st_data["indexed_domains"] == []

        cap_res = client.post(
            f"/v1/media/{alpha_id}/captions",
            json={"caption": "crimson red square sample", "language": "en"},
        )
        assert cap_res.status_code == 201
        assert cap_res.json()["data"]["caption"] == "crimson red square sample"

        # 5. Dataset update, attach, detach & delete preserving shared MediaAsset
        ds_create = client.post("/v1/datasets", json={"name": "ds_phase11", "description": "v1"})
        assert ds_create.status_code == 201
        ds_id = ds_create.json()["data"]["id"]

        ds_patch = client.patch(
            f"/v1/datasets/{ds_id}",
            json={"description": "v2 updated", "license_information": "MIT"},
        )
        assert ds_patch.status_code == 200
        assert ds_patch.json()["data"]["description"] == "v2 updated"

        att = client.post(f"/v1/datasets/{ds_id}/media/{alpha_id}", json={"split": "train"})
        assert att.status_code == 200

        det = client.delete(f"/v1/datasets/{ds_id}/media/{alpha_id}")
        assert det.status_code == 200
        assert client.get(f"/v1/media/{alpha_id}").status_code == 200

        # Reattach both and delete dataset -> shared MediaAssets stay intact
        assert (
            client.post(
                f"/v1/datasets/{ds_id}/media/{alpha_id}", json={"split": "validation"}
            ).status_code
            == 200
        )
        assert (
            client.post(f"/v1/datasets/{ds_id}/media/{beta_id}", json={"split": "test"}).status_code
            == 200
        )
        ds_del = client.delete(f"/v1/datasets/{ds_id}")
        assert ds_del.status_code == 200
        assert ds_del.json()["data"]["detached_memberships_count"] == 2
        assert ds_del.json()["data"]["preserved_media_count"] == 2
        assert client.get(f"/v1/datasets/{ds_id}").status_code == 404
        assert client.get(f"/v1/media/{alpha_id}").status_code == 200


def test_models_training_and_dashboard_do_not_load_ml_weights(tmp_path: Path) -> None:
    """Inspecting models, readiness, & dashboard must keep CLIP & RT-DETR unloaded in RAM."""
    settings = _migrated_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        for path in (
            "/v1/models/status",
            "/v1/models/default",
            "/v1/models/adaptations",
            "/v1/training/readiness",
            "/v1/training/experiments",
            "/v1/dashboard/summary",
        ):
            r = client.get(path)
            assert r.status_code == 200, f"{path}: {r.text}"

        dash = client.get("/v1/dashboard/summary").json()["data"]
        assert dash["models"]["clip_loaded_in_memory"] is False
        assert dash["models"]["detector_loaded_in_memory"] is False
        assert dash["indexes"]["faiss_available"] is False


def test_durable_jobs_conflict_cancel_retry_and_restart_recovery(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify duplicate conflict 409, cooperative cancel, restart recovery & linked retry."""
    settings = _migrated_settings(tmp_path)

    started_evt = threading.Event()
    release_evt = threading.Event()
    fail_mode = {"cancel_after_release": False}

    def _fake_process(self, media_id: str, **kwargs):
        started_evt.set()
        release_evt.wait(timeout=5.0)
        should_cancel = kwargs.get("should_cancel")
        if should_cancel is not None and should_cancel():
            raise JobCancelledError("Cancelled cleanly in test stub.")
        on_stage = kwargs.get("on_stage")
        if on_stage:
            on_stage("completed", 100.0)
        return {"media_id": media_id, "stub": True}

    monkeypatch.setattr(MediaProcessingOrchestrator, "process_media_asset", _fake_process)

    app1 = create_app(settings)
    with TestClient(app1) as client:
        up = client.post(
            "/v1/media/upload",
            files={"file": ("job_target.png", _make_png((10, 200, 10)), "image/png")},
        )
        assert up.status_code == 201
        media_id = up.json()["data"]["asset"]["id"]

        # 1. Start background job
        j1_res = client.post(
            f"/v1/media/{media_id}/process",
            json={"run_in_background": True, "generate_embedding": True},
        )
        assert j1_res.status_code == 202
        job_id = j1_res.json()["data"]["job_id"]
        assert started_evt.wait(timeout=5.0)

        # 2. Duplicate equivalent job -> 409 Conflict
        dup_res = client.post(
            f"/v1/media/{media_id}/process",
            json={"run_in_background": True, "generate_embedding": True},
        )
        assert dup_res.status_code == 409
        assert dup_res.json()["error"]["code"] == "duplicate_job_conflict"

        # 3. Cancel active running job cooperatively -> becomes cancel_requested -> cancelled
        can_res = client.post(f"/v1/jobs/{job_id}/cancel")
        assert can_res.status_code == 200
        assert can_res.json()["data"]["status"] in {"cancel_requested", "cancelled"}
        fail_mode["cancel_after_release"] = True
        release_evt.set()

        deadline = time.monotonic() + 5.0
        final_status = None
        while time.monotonic() < deadline:
            poll = client.get(f"/v1/jobs/{job_id}").json()["data"]
            if poll["status"] == "cancelled":
                final_status = "cancelled"
                break
            time.sleep(0.05)
        assert final_status == "cancelled"

    # 4. Seed interrupted jobs into SQLite and simulate server restart recovery
    db = DatabaseManager(settings.storage_dir / "database" / "visual_search.db")
    orphan_id = str(uuid.uuid4())
    try:
        with db.session_scope() as session:
            session.add(
                ProcessingJob(
                    id=orphan_id,
                    job_type="media_processing",
                    status="running",
                    media_asset_id=media_id,
                    current_stage="image_embedding",
                    progress_percent=40.0,
                    request_fingerprint=f"seed_{orphan_id}",
                    payload_json=json.dumps({"generate_embedding": True}),
                    result_summary_json="{}",
                    total_items=1,
                )
            )
    finally:
        db.dispose()

    # Boot fresh app instance -> startup lifespan recovers orphan_id as 'interrupted'
    app2 = create_app(settings)
    with TestClient(app2) as client2:
        rec = client2.get(f"/v1/jobs/{orphan_id}")
        assert rec.status_code == 200
        rdata = rec.json()["data"]
        assert rdata["status"] == "interrupted"
        assert rdata["current_stage"] == "interrupted_on_restart"
        assert rdata["interrupted_at"] is not None

        # Retry interrupted job cleanly -> links parent_job_id and completes
        retry_res = client2.post(f"/v1/jobs/{orphan_id}/retry")
        assert retry_res.status_code == 200
        child_id = retry_res.json()["data"]["id"]
        assert retry_res.json()["data"]["parent_job_id"] == orphan_id

        deadline = time.monotonic() + 5.0
        child_status = None
        while time.monotonic() < deadline:
            cpoll = client2.get(f"/v1/jobs/{child_id}").json()["data"]
            if cpoll["status"] == "completed":
                child_status = "completed"
                assert cpoll["progress_percent"] == 100.0
                break
            time.sleep(0.05)
        assert child_status == "completed"
