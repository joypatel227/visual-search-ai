"""Unit tests for vector index lifecycle, sync, recovery, and retrieval eval metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import text

from backend.app.core.config import Settings
from backend.app.core.exceptions import ConflictError, IndexCorruptionError, IndexNotReadyError
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.models import Dataset, VectorIndexEntry
from backend.app.database.session import DatabaseManager
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.search_service import SemanticSearchService
from backend.tests.test_embedding_service_and_pipeline import DeterministicMockEncoder
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline
from pipelines.indexing.index_pipeline import VectorIndexPipeline
from pipelines.indexing.retrieval_eval import (
    EvaluationQuery,
    QueryEvaluationOutcome,
    aggregate_evaluation_outcomes,
    compute_query_metrics,
)


def _setup_env(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
        retained_index_generations=2,
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    mock = DeterministicMockEncoder(
        model_identifier=settings.default_model_id,
        model_revision=settings.default_model_revision,
    )
    enc_reg.register_encoder(
        (settings.default_model_id, settings.default_model_revision, "cpu", "auto"),
        mock,
    )
    idx_reg = LoadedIndexRegistry(max_loaded=2)
    return settings, paths, db, enc_reg, idx_reg


def _write_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")
    return path


def test_index_lifecycle_sync_deletion_corruption_and_recovery(tmp_path: Path) -> None:
    """Verify build, autoincrement mapping, incremental sync, deletion, corruption, and recovery."""
    settings, paths, db, enc_reg, idx_reg = _setup_env(tmp_path)
    try:
        img1 = _write_png(tmp_path / "src" / "red.png", (220, 20, 20))
        img2 = _write_png(tmp_path / "src" / "green.png", (20, 220, 20))
        img3 = _write_png(tmp_path / "src" / "blue.png", (20, 20, 220))

        with db.session_scope() as session:
            media_svc = MediaService(session, settings, paths)
            ds1 = Dataset(
                name="ds_alpha", description="alpha", source="local", dataset_type="custom"
            )
            ds2 = Dataset(name="ds_beta", description="beta", source="local", dataset_type="custom")
            session.add_all([ds1, ds2])
            session.flush()

            a1 = media_svc.ingest_local_file(
                img1, source_type="local_folder", dataset_id=ds1.id, split="train"
            ).asset
            a2 = media_svc.ingest_local_file(
                img2, source_type="local_folder", dataset_id=ds1.id, split="validation"
            ).asset
            a3 = media_svc.ingest_local_file(
                img3, source_type="local_folder", dataset_id=ds2.id, split="test"
            ).asset

            emb_pipeline = BatchEmbeddingPipeline(session, settings, paths, enc_reg)
            emb_pipeline.run(media_ids=[a1.id, a2.id])

            idx_svc = VectorIndexService(session, settings, paths, idx_reg)
            pipeline = VectorIndexPipeline(session, settings, paths, idx_reg)

            # Build global index with first 2 embeddings
            built = pipeline.create_and_build(index_name="global_test", backend_preference="numpy")
            assert built.index.status == "ready"
            assert built.index.vector_count == 2
            assert built.added_count == 2
            assert built.index.index_version == 1
            assert Path(paths.storage_dir / built.index.relative_index_path).is_file()

            # Model + scope isolation prevents second global index for the same model
            with pytest.raises(ConflictError):
                idx_svc.create_index(index_name="duplicate_global", model_id=built.index.model_id)

            # Verify manifest and index integrity passes
            ver = idx_svc.verify_index(built.index.id)
            assert ver.integrity_ok is True

            # Record assigned autoincrement vector_ids before mutation
            entries_before = {
                e.media_asset_id: e.vector_id for e in idx_svc.repo.list_entries(built.index.id)
            }
            assert set(entries_before.keys()) == {a1.id, a2.id}

            # Add 3rd embedding + regenerate 1st embedding -> marks index stale
            emb_svc = EmbeddingService(session, settings, paths, enc_reg)
            emb_svc.encode_media_asset(a3.id)
            emb_svc.encode_media_asset(a1.id, force=True)

            session.refresh(built.index)
            assert built.index.status == "stale"

            search_svc = SemanticSearchService(session, settings, paths, enc_reg, idx_reg)
            with pytest.raises(IndexNotReadyError):
                search_svc.search_by_text(query="red", index_id=built.index.id)

            # Incremental sync updates regenerated vector & adds a3 while removing nothing
            synced = idx_svc.sync_index(built.index.id)
            assert synced.index.status == "ready"
            assert synced.index.vector_count == 3
            assert synced.added_count == 1
            assert synced.updated_count == 1
            assert synced.removed_count == 0

            # Deleting media asset a2 marks index stale and removes entry upon sync
            media_svc.delete_media(a2.id)
            session.refresh(built.index)
            assert built.index.status == "stale"

            synced_after_del = idx_svc.sync_index(built.index.id)
            assert synced_after_del.removed_count == 1
            assert synced_after_del.index.vector_count == 2

            res = search_svc.search_by_text(query="blue", index_id=built.index.id, top_k=5)
            assert {h.media_id for h in res.hits} == {a1.id, a3.id}

            # Autoincrement guarantees new vector ID exceeds deleted ID (never reuses a2's old ID)
            deleted_old_vid = entries_before[a2.id]
            current_vids = {
                e.vector_id
                for e in session.query(VectorIndexEntry).filter_by(index_id=built.index.id).all()
            }
            assert deleted_old_vid not in current_vids

            # Generation pruning keeps at most retained_index_generations (=2)
            gen_dirs = [
                p
                for p in (paths.indexes_dir / built.index.id).iterdir()
                if p.is_dir() and not p.name.startswith(".tmp_")
            ]
            assert len(gen_dirs) == 2

            # Tampering manifest triggers IndexCorruptionError and marks corrupted
            manifest_path = (
                paths.storage_dir / synced_after_del.index.relative_index_path
            ).parent / "manifest.json"
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_data["model_id"] = "tampered-model"
            manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
            idx_reg.clear()
            with pytest.raises(IndexCorruptionError):
                idx_svc.verify_index(built.index.id)
            assert idx_svc.get_index(built.index.id).status == "corrupted"

            # Simulated interrupted build ('building' status) recovers cleanly via rebuild
            session.execute(
                text("UPDATE vector_indexes SET status = 'building' WHERE id = :idx"),
                {"idx": built.index.id},
            )
            session.commit()
            rebuilt = idx_svc.build_or_rebuild_index(built.index.id, rebuild=True)
            assert rebuilt.index.status == "ready"
            assert rebuilt.index.vector_count == 2
            assert idx_svc.verify_index(built.index.id).integrity_ok is True
    finally:
        idx_reg.clear()
        enc_reg.unload_all()
        db.dispose()


def test_retrieval_evaluation_metrics_math() -> None:
    """Verify Hit Rate@K, Precision@K, Recall@K, MRR, nDCG@K, and zero-relevant separation."""
    # Single relevant item at rank 2 -> MRR = 0.5, P@3 = 1/3, R@3 = 1.0, DCG = 1/log2(3), IDCG = 1.0
    m1 = compute_query_metrics(["x1", "rel1", "x2"], {"rel1"}, k=3)
    assert m1["hit_rate_at_k"] == 1.0
    assert m1["precision_at_k"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert m1["recall_at_k"] == 1.0
    assert m1["reciprocal_rank_at_k"] == pytest.approx(0.5, abs=1e-5)
    assert m1["ndcg_at_k"] == pytest.approx(1.0 / math.log2(3.0), abs=1e-5)

    # Zero-relevant negative query excluded cleanly
    m_neg = compute_query_metrics(["x1", "x2"], set(), k=3)
    assert m_neg["has_relevant_targets"] is False
    assert m_neg["hit_rate_at_k"] is None

    outcomes = [
        QueryEvaluationOutcome(
            query_id="q1",
            query="pos",
            category="easy",
            has_relevant_targets=True,
            relevant_count=1,
            returned_count=3,
            hits_in_top_k=1,
            hit_rate_at_k=1.0,
            precision_at_k=0.333333,
            recall_at_k=1.0,
            reciprocal_rank_at_k=0.5,
            ndcg_at_k=0.63093,
            first_relevant_rank=2,
            top1_similarity=0.32,
            mean_similarity=0.25,
            total_ms=10.0,
            top_hits=[],
        ),
        QueryEvaluationOutcome(
            query_id="q2",
            query="ood",
            category="unrelated",
            has_relevant_targets=False,
            relevant_count=0,
            relevant_count_dummy=0,  # wait check constructor exact args!
        )
        if False
        else QueryEvaluationOutcome(
            query_id="q2",
            query="ood",
            category="unrelated",
            has_relevant_targets=False,
            relevant_count=0,
            returned_count=3,
            hits_in_top_k=0,
            hit_rate_at_k=None,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank_at_k=None,
            ndcg_at_k=None,
            first_relevant_rank=None,
            top1_similarity=0.14,
            mean_similarity=0.11,
            total_ms=8.0,
            top_hits=[],
        ),
    ]
    report = aggregate_evaluation_outcomes(outcomes, k=3)
    assert report["positive_query_count"] == 1
    assert report["negative_query_count"] == 1
    assert report["metrics_positive_queries"]["mrr@3"] == pytest.approx(0.5, abs=1e-5)
    assert report["negative_query_summary"]["max_top1_similarity"] == pytest.approx(0.14, abs=1e-5)
    _ = EvaluationQuery(query_id="q", query="sample")
