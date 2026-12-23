"""Offline real CLIP ViT-B/32 vector indexing and semantic search integration test."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.app.core.config import Settings
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.search_service import SemanticSearchService
from backend.tests.test_real_clip_integration import _clip_artifacts_ready
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline
from pipelines.indexing.index_pipeline import VectorIndexPipeline
from pipelines.indexing.retrieval_eval import EvaluationQuery, run_preliminary_evaluation


@pytest.mark.skipif(
    not _clip_artifacts_ready(),
    reason="Real CLIP ViT-B/32 artifacts not downloaded in storage/models/.",
)
def test_real_clip_end_to_end_index_search_and_eval(tmp_path: Path) -> None:
    """Verify offline CLIP + persistent NumPy vector index retrieval & evaluation metrics."""
    project_settings = Settings()
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        models_dir=project_settings.models_dir.resolve(),
        log_level="WARNING",
        device_preference="cpu",
        offline_mode=True,
        default_vector_backend="numpy",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=2)

    try:
        # Distinct striped vs checkerboard vs uniform test shapes (for software verification only)
        img_a = tmp_path / "samples" / "red_circle.png"
        img_a.parent.mkdir(parents=True, exist_ok=True)
        canvas_a = Image.new("RGB", (224, 224), color=(255, 255, 255))
        ImageDraw.Draw(canvas_a).ellipse((40, 40, 184, 184), fill=(210, 20, 20))
        canvas_a.save(img_a, format="PNG")

        img_b = tmp_path / "samples" / "blue_square.png"
        canvas_b = Image.new("RGB", (224, 224), color=(255, 255, 255))
        ImageDraw.Draw(canvas_b).rectangle((40, 40, 184, 184), fill=(20, 60, 210))
        canvas_b.save(img_b, format="PNG")

        with db.session_scope() as session:
            media_svc = MediaService(session, settings, paths)
            a_asset = media_svc.ingest_local_file(img_a, source_type="local_folder").asset
            b_asset = media_svc.ingest_local_file(img_b, source_type="local_folder").asset

            emb_pipe = BatchEmbeddingPipeline(session, settings, paths, enc_reg)
            emb_summary = emb_pipe.run()
            assert emb_summary.newly_generated == 2

            idx_pipe = VectorIndexPipeline(session, settings, paths, idx_reg)
            built = idx_pipe.create_and_build(index_name="real_clip_test")
            assert built.index.status == "ready"
            assert built.index.vector_count == 2

            search_svc = SemanticSearchService(session, settings, paths, enc_reg, idx_reg)
            text_res = search_svc.search_by_text(
                query="a red circle on a white background",
                index_id=built.index.id,
                top_k=2,
            )
            assert len(text_res.hits) == 2
            assert text_res.hits[0].media_id == a_asset.id

            img_res = search_svc.search_by_media_id(
                media_id=b_asset.id,
                index_id=built.index.id,
                exclude_query_media=False,
                top_k=2,
            )
            assert img_res.hits[0].media_id == b_asset.id
            assert img_res.hits[0].similarity_score == pytest.approx(1.0, abs=1e-4)

            upload_res = search_svc.search_by_local_query_image(
                image_path=img_a,
                original_filename="query_circle.png",
                index_id=built.index.id,
                top_k=2,
            )
            assert upload_res.hits[0].media_id == a_asset.id

            report = run_preliminary_evaluation(
                search_svc,
                [
                    EvaluationQuery(
                        query_id="q1",
                        query="a red circle on a white background",
                        category="easy",
                        relevant_media_ids=(a_asset.id,),
                    ),
                    EvaluationQuery(
                        query_id="q_neg",
                        query="an underwater coral reef",
                        category="unrelated",
                        relevant_media_ids=(),
                    ),
                ],
                index_id=built.index.id,
                k=2,
            )
            assert report["positive_query_count"] == 1
            assert report["negative_query_count"] == 1
            assert report["metrics_positive_queries"]["hit_rate@2"] == 1.0
    finally:
        idx_reg.clear()
        enc_reg.unload_all()
        db.dispose()
