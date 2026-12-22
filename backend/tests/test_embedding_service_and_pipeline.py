"""Unit tests for embedding persistence, model versioning, batch pipeline, and recovery."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.service import MediaService
from ml.embeddings.math import l2_normalize
from ml.encoders.base import (
    EncodedImageResult,
    EncodedTextResult,
    EncoderModelInfo,
    MultimodalEncoder,
)
from ml.encoders.registry import EncoderRegistry
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline
from pipelines.indexing.evaluation_tools import verify_persisted_embeddings


class DeterministicMockEncoder(MultimodalEncoder):
    """Deterministic unit-test encoder producing stable normalized 512-d vectors."""

    def __init__(
        self,
        *,
        model_identifier: str = "openai/clip-vit-base-patch32",
        model_revision: str = "mock-rev-1",
        preproc_fp: str = "preproc-v1",
        dim: int = 512,
        max_ctx: int = 77,
    ) -> None:
        self.model_identifier = model_identifier
        self.model_revision = model_revision
        self.preproc_fp = preproc_fp
        self.dim = dim
        self.max_ctx = max_ctx
        self.loaded = False
        self.image_calls = 0
        self.fail_on_filename: str | None = None

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def _hash_to_vec(self, seed_text: str) -> np.ndarray:
        digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        raw = rng.normal(size=self.dim).astype(np.float32)
        return l2_normalize(raw)

    def encode_image(self, source: Path | Image.Image) -> EncodedImageResult:
        return self.encode_images([source])[0]

    def encode_images(self, sources: Sequence[Path | Image.Image]) -> list[EncodedImageResult]:
        self.load()
        self.image_calls += len(sources)
        results: list[EncodedImageResult] = []
        for src in sources:
            if isinstance(src, Path):
                if self.fail_on_filename and src.name == self.fail_on_filename:
                    raise RuntimeError("Simulated per-image inference error")
                key = f"{self.model_revision}:{self.preproc_fp}:{src.read_bytes().hex()[:64]}"
            else:
                key = f"{self.model_revision}:{self.preproc_fp}:{src.size}"
            results.append(
                EncodedImageResult(
                    embedding=self._hash_to_vec(key),
                    raw_norm=10.5,
                    inference_ms=1.25,
                    device="cpu",
                    precision="fp32",
                )
            )
        return results

    def encode_text(
        self,
        text: str,
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> EncodedTextResult:
        return self.encode_texts([text], truncate=truncate, max_characters=max_characters)[0]

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        truncate: bool = False,
        max_characters: int = 2000,
    ) -> list[EncodedTextResult]:
        self.load()
        out: list[EncodedTextResult] = []
        for raw in texts:
            cleaned = raw.strip()
            if not cleaned:
                raise ValidationAppError("Text input must not be empty.")
            if len(cleaned) > max_characters:
                raise ValidationAppError("Text exceeds max characters.")
            words = cleaned.split()
            if len(words) > self.max_ctx and not truncate:
                raise ValidationAppError(
                    "Text context length exceeded.",
                    error_code="text_context_exceeded",
                )
            used = min(len(words), self.max_ctx)
            out.append(
                EncodedTextResult(
                    embedding=self._hash_to_vec(f"{self.model_revision}:{cleaned}"),
                    raw_norm=9.0,
                    original_token_count=len(words),
                    used_token_count=used,
                    max_context_tokens=self.max_ctx,
                    was_truncated=len(words) > self.max_ctx,
                    inference_ms=0.8,
                    device="cpu",
                    precision="fp32",
                )
            )
        return out

    def get_model_info(self) -> EncoderModelInfo:
        return EncoderModelInfo(
            provider="huggingface",
            model_identifier=self.model_identifier,
            model_revision=self.model_revision,
            architecture="CLIPModel",
            embedding_dimension=self.dim,
            max_context_tokens=self.max_ctx,
            image_input_size=224,
            patch_size=32,
            preprocessing_fingerprint=self.preproc_fp,
            tokenizer_fingerprint="tok-v1",
            weight_format="safetensors",
            artifact_bytes=12345,
            relative_artifact_ref="models/mock",
            loaded=self.loaded,
            device="cpu",
            precision="fp32",
            model_configuration={"projection_dim": self.dim},
        )

    def get_embedding_dimension(self) -> int:
        return self.dim

    def get_preprocessing_config(self) -> dict[str, object]:
        return {"size": 224}

    def get_device_info(self) -> dict[str, object]:
        return {"selected_device": "cpu", "selected_precision": "fp32"}


def _setup_env(tmp_path: Path) -> tuple[Settings, DatabaseManager, EncoderRegistry]:
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        device_preference="cpu",
    )
    paths = initialize_storage(settings, base_dir=tmp_path)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    registry = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    return settings, db, registry


def _create_ready_asset(
    session: object, settings: Settings, paths: object, path: Path, color: tuple[int, int, int]
) -> str:
    Image.new("RGB", (64, 64), color=color).save(path, format="JPEG")
    svc = MediaService(session, settings, paths)  # type: ignore[arg-type]
    return svc.ingest_local_file(path, source_type="local_folder").asset.id


def test_embedding_dedup_version_isolation_regeneration_and_media_delete_cleanup(
    tmp_path: Path,
) -> None:
    """Embeddings reuse valid cache, isolate revisions, regenerate, and clean up on media delete."""
    settings, db, registry = _setup_env(tmp_path)
    paths = initialize_storage(settings, base_dir=tmp_path)

    enc_v1 = DeterministicMockEncoder(model_revision="rev-1", preproc_fp="fp-1")
    enc_v2 = DeterministicMockEncoder(model_revision="rev-2", preproc_fp="fp-2")
    registry.register_encoder(("openai/clip-vit-base-patch32", "rev-1", "cpu", "auto"), enc_v1)
    registry.register_encoder(("openai/clip-vit-base-patch32", "rev-2", "cpu", "auto"), enc_v2)

    try:
        with db.session_scope() as session:
            asset_id = _create_ready_asset(
                session, settings, paths, tmp_path / "img1.jpg", (20, 120, 220)
            )
            emb_svc = EmbeddingService(session, settings, paths, registry)

            # First encode generates .npy
            res1 = emb_svc.encode_media_asset(asset_id, model_revision="rev-1")
            assert res1.reused is False
            assert enc_v1.image_calls == 1

            # Second encode reuses persisted embedding without re-running inference
            res2 = emb_svc.encode_media_asset(asset_id, model_revision="rev-1")
            assert res2.reused is True
            assert enc_v1.image_calls == 1

            # Explicit force=True regenerates
            res_force = emb_svc.encode_media_asset(asset_id, model_revision="rev-1", force=True)
            assert res_force.reused is False
            assert enc_v1.image_calls == 2

            # Separate model revision creates isolated model & embedding without overwriting rev-1
            res_v2 = emb_svc.encode_media_asset(asset_id, model_revision="rev-2")
            assert res_v2.model.id != res1.model.id
            assert (
                res_v2.embedding.relative_embedding_path != res1.embedding.relative_embedding_path
            )

            # Verify integrity of both .npy files
            ver = verify_persisted_embeddings(session, paths)
            assert ver["verified_ok"] == 2
            assert ver["failed_count"] == 0

            # Deleting parent MediaAsset removes both DB rows and both .npy files cleanly
            media_svc = MediaService(session, settings, paths)
            media_svc.delete_media(asset_id, force=True)

        remaining_npy = list(paths.embeddings_dir.rglob("*.npy"))
        assert remaining_npy == []
    finally:
        db.dispose()


def test_batch_pipeline_interruption_recovery_and_invalidation(tmp_path: Path) -> None:
    """Batch pipeline skips valid embeddings, recovers failed items, and detects staleness."""
    settings, db, registry = _setup_env(tmp_path)
    paths = initialize_storage(settings, base_dir=tmp_path)
    enc = DeterministicMockEncoder(model_revision="rev-batch")
    registry.register_encoder(("openai/clip-vit-base-patch32", "rev-batch", "cpu", "auto"), enc)

    try:
        with db.session_scope() as session:
            id1 = _create_ready_asset(session, settings, paths, tmp_path / "a.jpg", (10, 20, 30))
            id2 = _create_ready_asset(session, settings, paths, tmp_path / "b.jpg", (40, 50, 60))

            # Fail specifically on asset id2's stored file on first pass
            media_svc = MediaService(session, settings, paths)
            asset2 = media_svc.get_media(id2)
            enc.fail_on_filename = asset2.stored_filename

            pipeline = BatchEmbeddingPipeline(session, settings, paths, registry)
            first = pipeline.run(model_revision="rev-batch", batch_size=2)
            assert first.newly_generated == 1
            assert first.failed_items == 1
            assert first.job.status == "completed_with_errors"

            # Clear simulated error and re-run: id1 is skipped, id2 recovers cleanly
            enc.fail_on_filename = None
            second = pipeline.run(model_revision="rev-batch", batch_size=2)
            assert second.skipped_existing == 1
            assert second.newly_generated == 1
            assert second.failed_items == 0
            assert second.job.status == "completed"

            # Simulate source content hash change -> invalidates embedding so next run regenerates
            emb_svc = EmbeddingService(session, settings, paths, registry)
            row1 = emb_svc.repo.get_embedding_by_asset_and_model(id1, second.model.id)
            assert row1 is not None
            row1.source_sha256_hash = "f" * 64
            session.commit()

            third = pipeline.run(model_revision="rev-batch", batch_size=2)
            assert third.newly_generated == 1
            assert third.skipped_existing == 1
    finally:
        db.dispose()
