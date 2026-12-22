"""Real CLIP ViT-B/32 integration tests (executed only when local model artifacts exist)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.core.config import get_settings
from backend.app.core.storage import resolve_storage_paths
from ml.embeddings.math import l2_norm
from ml.encoders.clip_encoder import CLIPMultimodalEncoder
from ml.encoders.model_manager import inspect_local_artifacts


def _clip_artifacts_ready() -> bool:
    settings = get_settings()
    paths = resolve_storage_paths(settings)
    status = inspect_local_artifacts(
        paths.models_dir,
        settings.default_model_id,
        settings.default_model_revision,
        storage_root=paths.storage_dir,
    )
    return status.available


@pytest.mark.skipif(
    not _clip_artifacts_ready(),
    reason="Real CLIP ViT-B/32 artifacts not downloaded in storage/models/.",
)
def test_real_clip_offline_image_text_encoding_and_truncation(tmp_path: Path) -> None:
    """Real offline CLIP execution produces finite normalized 512-d vectors."""
    settings = get_settings()
    paths = resolve_storage_paths(settings)

    encoder = CLIPMultimodalEncoder(
        models_dir=paths.models_dir,
        storage_root=paths.storage_dir,
        model_identifier=settings.default_model_id,
        model_revision=settings.default_model_revision,
        device_preference="cpu",
        precision_preference="fp32",
    )
    try:
        encoder.load()
        info = encoder.get_model_info()
        assert info.embedding_dimension == 512
        assert info.max_context_tokens == 77
        assert info.loaded is True

        sample_path = tmp_path / "sample.jpg"
        Image.new("RGB", (320, 240), color=(30, 140, 220)).save(sample_path, format="JPEG")

        img_res = encoder.encode_image(sample_path)
        assert img_res.embedding.shape == (512,)
        assert img_res.embedding.dtype == np.float32
        assert np.isclose(l2_norm(img_res.embedding), 1.0, atol=1e-5)

        txt_res = encoder.encode_text("a blue solid texture photo")
        assert txt_res.embedding.shape == (512,)
        assert txt_res.was_truncated is False
        assert np.isclose(l2_norm(txt_res.embedding), 1.0, atol=1e-5)

        long_prompt = " ".join(["visual"] * 120)
        trunc_res = encoder.encode_text(long_prompt, truncate=True)
        assert trunc_res.was_truncated is True
        assert trunc_res.original_token_count > 77
        assert trunc_res.used_token_count == 77
    finally:
        encoder.unload()
