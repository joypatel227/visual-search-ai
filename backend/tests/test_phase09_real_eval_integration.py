"""Real offline Phase 09 integration test across CLIP, RT-DETR, FFmpeg, & FTS5 tuning."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.search.hybrid_service import HybridSearchService
from ml.detection.model_manager import APPROVED_DETECTORS, inspect_local_detector_artifacts
from ml.detection.registry import DetectorRegistry
from ml.encoders.model_manager import APPROVED_MODELS, inspect_local_artifacts
from ml.encoders.registry import EncoderRegistry
from ml.evaluation.datasets.manifest import (
    EvalIntervalAnnotation,
    EvalMediaRecord,
    EvalQueryRecord,
    EvaluationDatasetManifest,
)
from ml.evaluation.datasets.splits import create_reproducible_splits, validate_split_leakage
from ml.retrieval.factory import LoadedIndexRegistry
from ml.video.ffmpeg import resolve_ffmpeg_toolchain
from pipelines.evaluation.runner import _ingest_and_index_manifest, _score_query_on_strategy


def _offline_stack_ready() -> tuple[bool, str]:
    settings = get_settings()
    clip_spec = APPROVED_MODELS["openai/clip-vit-base-patch32"]
    c_st = inspect_local_artifacts(
        settings.models_dir,
        clip_spec.model_identifier,
        clip_spec.default_revision,
        storage_root=settings.storage_dir,
    )
    if not c_st.available:
        return False, "CLIP ViT-B/32 offline artifacts unavailable"
    det_spec = APPROVED_DETECTORS["PekingU/rtdetr_r18vd"]
    d_st = inspect_local_detector_artifacts(
        settings.models_dir,
        det_spec.model_identifier,
        det_spec.default_revision,
        storage_root=settings.storage_dir,
    )
    if not d_st.available:
        return False, "RT-DETR R18vd offline artifacts unavailable"
    tc = resolve_ffmpeg_toolchain()
    if not tc.ffmpeg_path.is_file() or not tc.ffprobe_path.is_file():
        return False, "FFmpeg/FFprobe unavailable"
    return True, "ready"


_READY, _READY_REASON = _offline_stack_ready()


@pytest.mark.skipif(not _READY, reason=_READY_REASON)
def test_phase09_real_clip_rtdetr_ffmpeg_end_to_end(tmp_path: Path) -> None:
    """Verify full ingestion, split leakage audit, lexical tuning, & video evaluation offline."""
    staging = tmp_path / "staging"
    (staging / "images").mkdir(parents=True, exist_ok=True)
    (staging / "videos").mkdir(parents=True, exist_ok=True)

    # Create controlled distinct local PNG fixtures
    specs = [
        ("red_banner.png", (220, 30, 30)),
        ("blue_dashboard.png", (25, 70, 210)),
        ("green_card.png", (30, 175, 75)),
        ("laptop_screen.png", (40, 40, 45)),
    ]
    media_recs: list[EvalMediaRecord] = []
    for idx, (fname, color) in enumerate(specs, start=1):
        fp = staging / "images" / fname
        im = Image.new("RGB", (240, 180), color)
        if "laptop" in fname:
            d = ImageDraw.Draw(im)
            d.rectangle((50, 30, 190, 140), fill=(210, 220, 240))
        im.save(fp, format="PNG")
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        media_recs.append(
            EvalMediaRecord(
                media_id=f"img_{idx}",
                relative_path=f"images/{fname}",
                sha256_hash=sha,
                media_type="image",
                source_provenance="phase09_real_integration_test",
                license_or_permission="mit",
                width=240,
                height=180,
            )
        )

    # Controlled 4-second synthetic FFmpeg video fixture
    ffmpeg = resolve_ffmpeg_toolchain().ffmpeg_path
    assert ffmpeg.is_file()
    vpath = staging / "videos" / "syn_test.mp4"
    subprocess.run(
        [
            str(ffmpeg),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1d4ed8:s=240x180:r=4:d=2",
            "-f",
            "lavfi",
            "-i",
            "color=c=#dc2626:s=240x180:r=4:d=2",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(vpath),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    vsha = hashlib.sha256(vpath.read_bytes()).hexdigest()
    media_recs.append(
        EvalMediaRecord(
            media_id="vid_syn",
            relative_path="videos/syn_test.mp4",
            sha256_hash=vsha,
            media_type="video",
            source_provenance="synthetic_ffmpeg_fixture",
            license_or_permission="generated_test_fixture",
            width=240,
            height=180,
            duration_ms=4000,
        )
    )

    manifest = create_reproducible_splits(
        EvaluationDatasetManifest(
            dataset_id="p09_it",
            version="0.9.0",
            description="Phase 09 real integration fixture",
            media=media_recs,
            queries=[
                EvalQueryRecord(
                    query_id="q_red",
                    query_text="solid bright red screen",
                    category="semantic",
                    paraphrase_group="pg_red",
                    relevant_media_ids=("img_1",),
                    media_type_filter="image",
                    annotation_origin="synthetic_fixture",
                ),
                EvalQueryRecord(
                    query_id="q_laptop_screen",
                    query_text="laptop screen display",
                    category="exact_keyword",
                    paraphrase_group="pg_lap",
                    relevant_media_ids=("img_4",),
                    media_type_filter="image",
                    annotation_origin="synthetic_fixture",
                ),
                EvalQueryRecord(
                    query_id="q_vid_red",
                    query_text="bright red solid frame",
                    category="video_scene",
                    paraphrase_group="pg_vr",
                    relevant_media_ids=("vid_syn",),
                    relevant_intervals=(EvalIntervalAnnotation("vid_syn", 2000, 4000),),
                    media_type_filter="video",
                    annotation_origin="synthetic_fixture",
                ),
                EvalQueryRecord(
                    query_id="q_ood",
                    query_text="underwater bioluminescent jellyfish colony",
                    category="no_match_ood",
                    paraphrase_group="pg_ood",
                    is_no_match=True,
                    annotation_origin="synthetic_fixture",
                ),
            ],
        ),
        protocol="fixed_corpus_query_split",
        seed=42,
    )
    ok_leak, leak_issues = validate_split_leakage(manifest, media_root=staging)
    assert ok_leak is True, leak_issues

    work = tmp_path / "work"
    default_models_dir = get_settings().models_dir.resolve()
    settings = Settings(
        _env_file=None,
        storage_dir=work / "storage",
        datasets_dir=work / "datasets",
        models_dir=default_models_dir,
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    det_reg = DetectorRegistry(settings, paths.models_dir, paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=8)

    try:
        with db.session_factory() as session:
            m2db, db2m, stats = _ingest_and_index_manifest(
                session=session,
                settings=settings,
                storage_paths=paths,
                manifest=manifest,
                staging_root=staging,
                enc_reg=enc_reg,
                det_reg=det_reg,
                idx_reg=idx_reg,
            )
            assert stats["image_count"] == 4
            assert stats["video_count"] == 1
            assert stats["lexical_documents"] == 5

            h_svc = HybridSearchService(session, settings, paths, enc_reg, idx_reg, det_reg)
            # Evaluate lexical weight override forwarding end-to-end
            card, det = _score_query_on_strategy(
                hybrid_svc=h_svc,
                q=manifest.queries[1],
                manifest_to_db_id=m2db,
                db_to_manifest_id=db2m,
                strategy_name="phase09_tuned",
                k=5,
                lexical_weights={
                    "original_filename": 2.5,
                    "captions_text": 2.0,
                    "detector_labels_text": 0.0,
                    "dataset_names_text": 1.2,
                    "video_metadata_text": 1.0,
                    "user_descriptions_text": 1.0,
                },
                sparse_weight_override=0.55,
                rrf_k=60,
            )
            assert card.hit_rate_at_k == 1.0
            assert det["mrr"] == 1.0
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
        shutil.rmtree(work, ignore_errors=True)
