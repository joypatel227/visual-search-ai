"""Service-level integration tests using mocked dual encoders and synthetic vectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    IndexCorruptionError,
    IndexNotReadyError,
    ValidationAppError,
)
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.models import (
    Dataset,
    DetectionRun,
    DetectorModel,
    MediaAsset,
    MediaRegion,
)
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.compositional_service import CompositionalSearchService
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from ml.detection.registry import DetectorRegistry
from ml.embeddings.math import l2_normalize
from ml.encoders.base import EncodedImageResult, EncodedTextResult, MultimodalEncoder
from ml.encoders.registry import EncoderRegistry
from ml.retrieval.factory import LoadedIndexRegistry
from pipelines.indexing.compositional_eval import (
    CompositionalEvalQuery,
    evaluate_compositional_strategies,
)
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline


def _norm_vec(dim: int, weights: dict[int, float]) -> np.ndarray:
    arr = np.zeros((dim,), dtype=np.float32)
    for k, v in weights.items():
        arr[k] = float(v)
    return l2_normalize(arr)


class _DeterministicPhraseEncoder(MultimodalEncoder):
    """Keyword-mapped deterministic 16-D mock CLIP encoder for isolated workflow testing."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.loaded = True

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def _text_to_vec(self, text: str) -> np.ndarray:
        t = text.lower()
        w: dict[int, float] = {15: 0.05}
        if "laptop" in t or "code" in t:
            w[0] = 1.0
        if "black" in t or "dark" in t:
            w[1] = 1.0
        if "red" in t:
            w[2] = 1.0
        if "mouse" in t:
            w[3] = 1.0
        if "keyboard" in t:
            w[4] = 1.0
        if "cup" in t or "mug" in t:
            w[5] = 1.0
        if "logo" in t or "dog" in t:
            w[6] = 1.0
        return _norm_vec(self.dim, w)

    def encode_image(self, source: Path | Image.Image) -> EncodedImageResult:
        vec = _norm_vec(self.dim, {0: 0.8, 2: 0.6})
        if isinstance(source, Path):
            name = source.name.lower()
            if "black_desk" in name:
                vec = _norm_vec(self.dim, {0: 0.6, 1: 0.6, 3: 0.3, 4: 0.4})
            elif "mouse_kb" in name:
                vec = _norm_vec(self.dim, {0: 0.5, 3: 0.6, 4: 0.6})
            elif "logo_cup" in name:
                vec = _norm_vec(self.dim, {5: 0.6, 6: 0.8})
        return EncodedImageResult(
            embedding=vec, raw_norm=1.0, inference_ms=1.0, device="cpu", precision="fp32"
        )

    def encode_images(self, sources: Any) -> list[EncodedImageResult]:
        return [self.encode_image(s) for s in sources]

    def encode_text(
        self, text: str, *, truncate: bool = False, max_characters: int = 2000
    ) -> EncodedTextResult:
        _ = (truncate, max_characters)
        vec = self._text_to_vec(text)
        tokens = len(text.split())
        return EncodedTextResult(
            embedding=vec,
            raw_norm=1.0,
            original_token_count=tokens,
            used_token_count=tokens,
            max_context_tokens=77,
            was_truncated=False,
            inference_ms=0.5,
            device="cpu",
            precision="fp32",
        )

    def encode_texts(
        self, texts: Any, *, truncate: bool = False, max_characters: int = 2000
    ) -> list[EncodedTextResult]:
        return [
            self.encode_text(t, truncate=truncate, max_characters=max_characters) for t in texts
        ]

    def get_model_info(self) -> Any:
        from ml.encoders.base import EncoderModelInfo

        return EncoderModelInfo(
            provider="huggingface",
            model_identifier="openai/clip-vit-base-patch32",
            model_revision="mock_rev_16d",
            architecture="MockCLIP",
            embedding_dimension=self.dim,
            max_context_tokens=77,
            image_input_size=224,
            patch_size=32,
            preprocessing_fingerprint="fp_p06",
            tokenizer_fingerprint="fp_tok06",
            weight_format="safetensors",
            artifact_bytes=1024,
            relative_artifact_ref="mock",
            loaded=True,
            device="cpu",
            precision="fp32",
        )

    def get_embedding_dimension(self) -> int:
        return self.dim

    def get_preprocessing_config(self) -> dict[str, Any]:
        return {"size": 224}

    def get_device_info(self) -> dict[str, str]:
        return {"device": "cpu", "precision": "fp32"}


def _setup_env(
    tmp_path: Path,
) -> tuple[Settings, Any, DatabaseManager, EncoderRegistry, DetectorRegistry, LoadedIndexRegistry]:
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        datasets_dir=tmp_path / "datasets",
        default_model_id="openai/clip-vit-base-patch32",
        default_model_revision="mock_rev_16d",
        default_vector_backend="numpy",
        offline_mode=True,
        log_level="WARNING",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)
    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    enc_reg.register_encoder(
        ("openai/clip-vit-base-patch32", "mock_rev_16d", "auto", "auto"),
        _DeterministicPhraseEncoder(16),
    )
    det_reg = DetectorRegistry(settings, paths.models_dir, paths.storage_dir)
    idx_reg = LoadedIndexRegistry(max_loaded=4)
    return settings, paths, db, enc_reg, det_reg, idx_reg


def test_compositional_service_context_spatial_exclusion_and_index_errors(tmp_path: Path) -> None:
    """Verify model isolation, mutually exclusive refs, stale/corrupt gates, filters, and eval."""
    settings, paths, db, enc_reg, det_reg, idx_reg = _setup_env(tmp_path)

    sample_dir = tmp_path / "imgs"
    sample_dir.mkdir()
    p_red = sample_dir / "red_laptop.png"
    p_black = sample_dir / "black_desk.png"
    p_mk = sample_dir / "mouse_kb.png"
    p_logo = sample_dir / "logo_cup.png"
    for p, col in [
        (p_red, (200, 40, 40)),
        (p_black, (30, 30, 35)),
        (p_mk, (90, 90, 100)),
        (p_logo, (180, 160, 40)),
    ]:
        Image.new("RGB", (600, 400), col).save(p, format="PNG")

    try:
        with db.session_scope() as session:
            media_svc = MediaService(session, settings, paths)
            emb_pipe = BatchEmbeddingPipeline(session, settings, paths, enc_reg)
            det_svc = DetectionAndRegionService(session, settings, paths, det_reg, enc_reg)
            idx_svc = VectorIndexService(session, settings, paths, idx_reg)
            search_svc = SemanticSearchService(
                session, settings, paths, enc_reg, idx_reg, detector_registry=det_reg
            )
            comp_svc = CompositionalSearchService(
                session, settings, paths, enc_reg, idx_reg, detector_registry=det_reg
            )

            # Empty index returns empty gracefully
            m_red = media_svc.ingest_local_file(p_red, source_type="local_folder").asset
            m_black = media_svc.ingest_local_file(p_black, source_type="local_folder").asset
            m_mk = media_svc.ingest_local_file(p_mk, source_type="local_folder").asset
            m_logo = media_svc.ingest_local_file(p_logo, source_type="local_folder").asset

            emb_res = emb_pipe.run(media_ids=[m_red.id, m_black.id, m_mk.id, m_logo.id])

            # Insert deterministic regions directly cleanly
            det_model = DetectorModel(
                provider="mock",
                model_identifier="mock/det",
                model_revision="r1",
                architecture="Mock",
                num_classes=80,
                model_artifact_reference="mock",
                weights_sha256="a" * 64,
                model_configuration="{}",
                preprocessing_fingerprint="b" * 64,
                license_name="Apache-2.0",
            )
            session.add(det_model)
            session.flush()

            def _add_reg(
                asset_row: MediaAsset,
                lbl: str,
                box: tuple[float, float, float, float],
                vec_w: dict[int, float],
            ) -> str:
                run = DetectionRun(
                    media_asset_id=asset_row.id,
                    detector_model_id=det_model.id,
                    source_media_checksum=asset_row.sha256_hash,
                    detection_config_fingerprint=f"cfg_{asset_row.id}_{lbl}_{box[0]}",
                    confidence_threshold=0.45,
                    iou_threshold=0.5,
                    max_detections=25,
                    processing_status="ready",
                    detection_count=1,
                )
                session.add(run)
                session.flush()
                x1, y1, x2, y2 = box
                reg = MediaRegion(
                    parent_media_asset_id=asset_row.id,
                    detection_run_id=run.id,
                    region_type="detected",
                    class_id=1,
                    class_label=lbl,
                    confidence=0.9,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    normalized_x1=x1 / 600.0,
                    normalized_y1=y1 / 400.0,
                    normalized_x2=x2 / 600.0,
                    normalized_y2=y2 / 400.0,
                    area_pixels=(x2 - x1) * (y2 - y1),
                    source_width=600,
                    source_height=400,
                    region_fingerprint=f"fp_{asset_row.id}_{lbl}_{x1}",
                )
                session.add(reg)
                session.flush()
                det_svc._persist_region_vector(
                    region=reg,
                    asset=asset_row,
                    model=emb_res.model,
                    vector=_norm_vec(16, vec_w),
                    inference_device="cpu",
                    inference_precision="fp32",
                )
                return reg.id

            reg_black_laptop = _add_reg(
                m_black, "laptop", (60.0, 50.0, 360.0, 300.0), {0: 0.7, 1: 0.7}
            )
            _add_reg(m_mk, "keyboard", (60.0, 220.0, 360.0, 340.0), {4: 1.0})
            _add_reg(m_mk, "mouse", (390.0, 230.0, 480.0, 330.0), {3: 1.0})
            _add_reg(m_logo, "cup", (200.0, 100.0, 300.0, 240.0), {5: 0.6, 6: 0.8})

            img_idx = idx_svc.create_index(
                index_name="comp_test_img", model_id=emb_res.model.id, index_domain="image"
            )
            reg_idx = idx_svc.create_index(
                index_name="comp_test_reg", model_id=emb_res.model.id, index_domain="region"
            )

            # Empty/unbuilt index rejects search cleanly with IndexNotReadyError
            with pytest.raises(IndexNotReadyError):
                comp_svc.search_concepts(query="black laptop", image_index_id=img_idx.id)

            idx_svc.build_or_rebuild_index(img_idx.id)
            idx_svc.build_or_rebuild_index(reg_idx.id)

            # Mutually exclusive reference check
            with pytest.raises(ValidationAppError) as ex_ref:
                comp_svc._execute_compositional(
                    strategy="weighted_embedding",
                    retrieval_domain="image",
                    media_id=m_red.id,
                    region_id=reg_black_laptop,
                )
            assert ex_ref.value.error_code == "mutually_exclusive_references"

            # Model mismatch isolation check
            from backend.app.database.models import MLModel

            other_model = MLModel(
                provider="hf",
                model_identifier="other/model",
                model_revision="v2",
                architecture="Other",
                embedding_dimension=16,
                model_artifact_reference="other",
                model_configuration="{}",
                preprocessing_fingerprint="x" * 64,
                tokenizer_fingerprint="y" * 64,
            )
            session.add(other_model)
            session.flush()
            other_reg_idx = idx_svc.create_index(
                index_name="other_reg_idx", model_id=other_model.id, index_domain="region"
            )
            idx_svc.build_or_rebuild_index(other_reg_idx.id)
            with pytest.raises(ValidationAppError) as ex_mm:
                comp_svc.search_concepts(
                    query="laptop",
                    image_index_id=img_idx.id,
                    region_index_id=other_reg_idx.id,
                    allow_stale=True,
                )
            assert ex_mm.value.error_code == "model_mismatch"

            # Image + text weighted fusion with reference self-exclusion
            res_it = comp_svc.search_image_plus_text(
                media_id=m_red.id,
                target_text="black laptop",
                image_weight=0.3,
                text_weight=0.7,
                retrieval_domain="context",
                exclude_reference_media=True,
                image_index_id=img_idx.id,
                region_index_id=reg_idx.id,
            )
            assert all(h.parent_media_id != m_red.id for h in res_it.hits)
            assert res_it.hits[0].parent_media_id == m_black.id

            # Reference inclusion check (self-match allowed when exclude_reference_media=False)
            res_it_self = comp_svc.search_image_plus_text(
                media_id=m_red.id,
                target_text="laptop",
                image_weight=0.95,
                text_weight=0.05,
                retrieval_domain="image",
                exclude_reference_media=False,
                image_index_id=img_idx.id,
            )
            assert any(h.parent_media_id == m_red.id for h in res_it_self.hits)

            # Parent deduplication & deterministic ranking check
            res_it_repeat = comp_svc.search_image_plus_text(
                media_id=m_red.id,
                target_text="black laptop",
                image_weight=0.3,
                text_weight=0.7,
                retrieval_domain="context",
                exclude_reference_media=True,
                image_index_id=img_idx.id,
                region_index_id=reg_idx.id,
            )
            assert [(h.parent_media_id, h.final_score) for h in res_it.hits] == [
                (h.parent_media_id, h.final_score) for h in res_it_repeat.hits
            ]
            assert len(res_it.hits) == len({h.parent_media_id for h in res_it.hits})

            # Built empty dataset-scoped index returns 0 hits cleanly
            empty_ds = media_svc.repo.create_dataset(
                Dataset(name="empty_ds_p06", description="", source="local", dataset_type="custom")
            )
            session.commit()
            empty_ds_idx = idx_svc.create_index(
                index_name="empty_ds_img_p06",
                model_id=emb_res.model.id,
                index_domain="image",
                scope_type="dataset",
                dataset_id=empty_ds.id,
            )
            idx_svc.build_or_rebuild_index(empty_ds_idx.id)
            assert empty_ds_idx.vector_count == 0
            assert (
                comp_svc.search_concepts(
                    query="laptop",
                    retrieval_domain="image",
                    image_index_id=empty_ds_idx.id,
                ).hits
                == []
            )

            # Concept search with negative concept penalty & verified class exclusion
            res_cc = comp_svc.search_concepts(
                query="cup",
                positive_concepts=["cup"],
                negative_concepts=["logo"],
                exclude_class_labels=["laptop"],
                retrieval_domain="context",
                image_index_id=img_idx.id,
                region_index_id=reg_idx.id,
            )
            returned_ids = {h.parent_media_id for h in res_cc.hits}
            assert m_black.id not in returned_ids  # excluded via verified COCO class 'laptop'
            assert res_cc.hits[0].negative_concept_penalty > 0.0

            # Spatial constraint puts mouse+keyboard parent first with exact geometry
            res_sp = comp_svc.search_spatial(
                query="a computer mouse next to a keyboard",
                retrieval_domain="context",
                image_index_id=img_idx.id,
                region_index_id=reg_idx.id,
            )
            assert res_sp.parsed_spatial_query is True
            assert res_sp.hits[0].parent_media_id == m_mk.id
            assert res_sp.hits[0].all_spatial_satisfied is True
            assert res_sp.hits[0].spatial_evidence[0].subject_class_label == "mouse"
            assert res_sp.hits[0].spatial_evidence[0].object_class_label == "keyboard"

            # Metadata filtering (min_width impossible -> 0 results, exact)
            res_flt = comp_svc.search_concepts(
                query="black laptop",
                filters=ObjectSearchFilterParams(min_width=9999),
                image_index_id=img_idx.id,
                region_index_id=reg_idx.id,
            )
            assert res_flt.hits == []

            # Strategy evaluation over synthetic queries
            eval_report = evaluate_compositional_strategies(
                search_svc,
                comp_svc,
                [
                    CompositionalEvalQuery(
                        query_id="e1",
                        query="black laptop",
                        category="attribute_change",
                        reference_media_id=m_red.id,
                        source_description="red laptop",
                        target_text="black laptop",
                        relevant_media_ids=(m_black.id,),
                        hard_negative_media_ids=(m_logo.id,),
                    ),
                    CompositionalEvalQuery(
                        query_id="e2",
                        query="a mouse next to a keyboard",
                        category="spatial_relation",
                        relevant_media_ids=(m_mk.id,),
                    ),
                    CompositionalEvalQuery(
                        query_id="e3",
                        query="a dog on Mars",
                        category="negative_ood",
                        relevant_media_ids=(),
                    ),
                ],
                image_index_id=img_idx.id,
                region_index_id=reg_idx.id,
                k=3,
            )
            assert (
                eval_report["strategy_reports"]["spatial_context"]["diagnostics"][
                    "spatial_top1_satisfaction_rate"
                ]
                == 1.0
            )
            assert (
                eval_report["strategy_reports"]["weighted_embedding"]["diagnostics"][
                    "reference_self_match_count"
                ]
                == 0
            )

            # Stale index rejection & Corruption recovery check
            img_row = idx_svc.get_index(img_idx.id)
            img_row.status = "stale"
            session.commit()
            with pytest.raises(IndexNotReadyError):
                comp_svc.search_concepts(
                    query="laptop", retrieval_domain="image", image_index_id=img_idx.id
                )

            corrupt_path = paths.storage_dir / img_row.relative_index_path
            corrupt_path.write_bytes(b"corrupted")
            idx_reg.evict(img_idx.id)
            with pytest.raises(IndexCorruptionError):
                comp_svc.search_concepts(
                    query="laptop",
                    retrieval_domain="image",
                    image_index_id=img_idx.id,
                    allow_stale=True,
                )
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
