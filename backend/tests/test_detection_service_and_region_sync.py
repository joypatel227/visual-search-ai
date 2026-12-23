"""Unit tests for detection deduplication, region embeddings, domain isolation, and grouping."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.app.core.config import Settings
from backend.app.core.exceptions import IndexNotReadyError, ValidationAppError
from backend.app.core.storage import initialize_storage
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.service import MediaService
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from backend.tests.test_embedding_service_and_pipeline import DeterministicMockEncoder
from ml.detection.base import (
    BoundingBox,
    DetectedObject,
    DetectorModelInfo,
    ImageDetectionResult,
    ObjectDetector,
)
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import decode_and_verify_image
from ml.retrieval.factory import LoadedIndexRegistry


class DeterministicMockDetector(ObjectDetector):
    """Deterministic unit-test object detector outputting predictable pixel boxes."""

    def __init__(
        self,
        *,
        model_identifier: str = "PekingU/rtdetr_r18vd",
        model_revision: str = "mock-det-rev-1",
    ) -> None:
        self.model_identifier = model_identifier
        self.model_revision = model_revision
        self.loaded = False
        self.calls = 0

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def detect_image(
        self,
        source: Path | Image.Image,
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> ImageDetectionResult:
        return self.detect_batch(
            [source],
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )[0]

    def detect_batch(
        self,
        sources: Sequence[Path | Image.Image],
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> list[ImageDetectionResult]:
        self.load()
        conf = 0.45 if confidence_threshold is None else confidence_threshold
        iou = 0.50 if iou_threshold is None else iou_threshold
        max_det = 25 if max_detections is None else max_detections
        self.calls += len(sources)
        out: list[ImageDetectionResult] = []
        for src in sources:
            if isinstance(src, Path):
                img, _ = decode_and_verify_image(src, apply_exif_transpose=True)
                w, h = img.size
                img.close()
            else:
                w, h = src.size

            dets = [
                DetectedObject(
                    class_id=0,
                    class_label="person",
                    confidence=0.92,
                    bbox=BoundingBox(10.0, 10.0, min(90.0, w * 0.45), min(110.0, h - 5.0), w, h),
                    detector_model_id=self.model_identifier,
                    detector_revision=self.model_revision,
                ),
                DetectedObject(
                    class_id=63,
                    class_label="laptop",
                    confidence=0.84,
                    bbox=BoundingBox(min(100.0, w * 0.5), 20.0, w - 10.0, h - 10.0, w, h),
                    detector_model_id=self.model_identifier,
                    detector_revision=self.model_revision,
                ),
                DetectedObject(
                    class_id=41,
                    class_label="cup",
                    confidence=0.61,
                    bbox=BoundingBox(20.0, min(120.0, h * 0.5), min(70.0, w * 0.4), h - 5.0, w, h),
                    detector_model_id=self.model_identifier,
                    detector_revision=self.model_revision,
                ),
            ]
            filtered = [d for d in dets if d.confidence >= conf][:max_det]
            out.append(
                ImageDetectionResult(
                    source_width=w,
                    source_height=h,
                    detector_model_id=self.model_identifier,
                    detector_revision=self.model_revision,
                    confidence_threshold=conf,
                    iou_threshold=iou,
                    max_detections=max_det,
                    inference_ms=2.5,
                    device="cpu",
                    precision="fp32",
                    detections=filtered,
                )
            )
        return out

    def get_model_info(self) -> DetectorModelInfo:
        return DetectorModelInfo(
            provider="huggingface",
            model_identifier=self.model_identifier,
            model_revision=self.model_revision,
            architecture="RTDetrForObjectDetection",
            num_classes=80,
            id2label={0: "person", 41: "cup", 63: "laptop"},
            requires_nms=False,
            closed_vocabulary=True,
            preprocessing_fingerprint="det-preproc-v1",
            weight_format="safetensors",
            weights_sha256=hashlib.sha256(self.model_revision.encode()).hexdigest(),
            artifact_bytes=1024,
            relative_artifact_ref="models/mock-det",
            license_name="Apache-2.0",
            loaded=self.loaded,
            device="cpu",
            precision="fp32",
            model_configuration={"num_labels": 80},
        )

    def get_config(self) -> dict:
        return {"model_identifier": self.model_identifier, "model_revision": self.model_revision}

    def get_device_info(self) -> dict:
        return {"device": "cpu", "precision": "fp32", "loaded": self.loaded}


def _make_scene_png(path: Path, accent: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (240, 200), color=(235, 235, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 90, 110), fill=accent)
    draw.rectangle((110, 20, 225, 185), fill=(40, 40, 40))
    img.save(path, format="PNG")
    return path


def test_detection_region_embeddings_domain_isolation_sync_and_grouping(tmp_path: Path) -> None:
    """Verify dedup detection, isolated indexes, grouping by parent, and deletion sync."""
    settings = Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
        default_vector_backend="numpy",
    )
    paths = initialize_storage(settings)
    db = DatabaseManager(paths.database_file)
    Base.metadata.create_all(db.engine)

    det_reg = DetectorRegistry(settings, paths.models_dir, paths.storage_dir)
    mock_det = DeterministicMockDetector(
        model_identifier=settings.default_detector_id,
        model_revision=settings.default_detector_revision,
    )
    det_reg.register_detector(
        (settings.default_detector_id, settings.default_detector_revision, "cpu", "auto"),
        mock_det,
    )
    enc_reg = EncoderRegistry(settings, paths.models_dir, paths.storage_dir)
    mock_enc = DeterministicMockEncoder(
        model_identifier=settings.default_model_id,
        model_revision=settings.default_model_revision,
    )
    enc_reg.register_encoder(
        (settings.default_model_id, settings.default_model_revision, "cpu", "auto"),
        mock_enc,
    )
    idx_reg = LoadedIndexRegistry(max_loaded=4)

    try:
        p1 = _make_scene_png(tmp_path / "src" / "scene1.png", (210, 30, 30))
        p2 = _make_scene_png(tmp_path / "src" / "scene2.png", (30, 180, 40))

        with db.session_scope() as session:
            media_svc = MediaService(session, settings, paths)
            a1 = media_svc.ingest_local_file(p1, source_type="local_folder").asset
            a2 = media_svc.ingest_local_file(p2, source_type="local_folder").asset

            reg_svc = DetectionAndRegionService(session, settings, paths, det_reg, enc_reg)
            first = reg_svc.detect_media_asset(a1.id)
            assert first.reused is False
            assert len(first.regions) == 3

            # Identical run reuses existing DetectionRun without invoking detector again
            second = reg_svc.detect_media_asset(a1.id)
            assert second.reused is True
            assert mock_det.calls == 1

            # Detect remaining asset in batch (skips a1 cleanly, runs a2 -> +3 regions = 6 total)
            batch_det = reg_svc.detect_dataset_or_media()
            assert batch_det.reused_existing == 1
            assert batch_det.newly_detected == 1
            assert batch_det.total_regions == 6

            # Encode all regions + one global image embedding for a1 -> kept strictly separated
            emb_svc = EmbeddingService(session, settings, paths, enc_reg)
            global_img_emb = emb_svc.encode_media_asset(a1.id).embedding
            reg_batch = reg_svc.encode_regions_batch()
            assert reg_batch.newly_generated == 6
            assert reg_batch.failed_items == 0

            idx_svc = VectorIndexService(session, settings, paths, idx_reg)
            img_index = idx_svc.create_index(index_name="img_only", index_domain="image")
            reg_index = idx_svc.create_index(index_name="reg_only", index_domain="region")
            b_img = idx_svc.build_or_rebuild_index(img_index.id)
            b_reg = idx_svc.build_or_rebuild_index(reg_index.id)
            assert b_img.index.vector_count == 1
            assert b_reg.index.vector_count == 6

            search_svc = SemanticSearchService(
                session, settings, paths, enc_reg, idx_reg, detector_registry=det_reg
            )

            # Domain guard rejects cross-domain explicit index_id
            with pytest.raises(ValidationAppError):
                search_svc.search_objects_by_text(query="laptop", index_id=img_index.id)
            with pytest.raises(ValidationAppError):
                search_svc.search_by_text(query="laptop", index_id=reg_index.id)

            # Image search never sees regions & object search never sees full images
            img_hits = search_svc.search_by_text(query="scene", index_id=img_index.id, top_k=10)
            assert [h.embedding_id for h in img_hits.hits] == [global_img_emb.id]

            # Grouped parent search with top_k=2 returns both parents despite 3 regions each
            grp_hits = search_svc.search_objects_by_text(
                query="person",
                index_id=reg_index.id,
                top_k=2,
                group_by_parent_image=True,
            )
            assert grp_hits.grouping_mode == "parent_image"
            assert grp_hits.top_k_target == "parent_images"
            assert [g.parent_media_id for g in grp_hits.grouped_hits] != []
            assert len(grp_hits.grouped_hits) == 2
            assert all(g.matched_region_count == 3 for g in grp_hits.grouped_hits)

            # Class filter narrows strictly to matching COCO label
            lap_hits = search_svc.search_objects_by_text(
                query="laptop",
                index_id=reg_index.id,
                top_k=10,
                filters=ObjectSearchFilterParams(class_label="laptop"),
            )
            assert len(lap_hits.region_hits) == 2
            assert {h.class_label for h in lap_hits.region_hits} == {"laptop"}

            # Region-to-region excludes query region cleanly by default
            q_reg = first.regions[0]
            r2r = search_svc.search_objects_by_region_id(
                region_id=q_reg.id,
                index_id=reg_index.id,
                top_k=10,
                exclude_query_region=True,
            )
            assert len(r2r.region_hits) == 5
            assert all(h.region_id != q_reg.id for h in r2r.region_hits)

            # Deleting parent MediaAsset a2 cleans .npy files, marks stale, & sync removes vectors
            a2_regions = reg_svc.list_media_regions(a2.id)
            a2_npy_paths = [
                paths.storage_dir / e.relative_embedding_path
                for reg in a2_regions
                for e in reg.embeddings
            ]
            assert len(a2_npy_paths) == 3
            assert all(p.is_file() for p in a2_npy_paths)

            media_svc.delete_media(a2.id)
            assert all(not p.exists() for p in a2_npy_paths)

            session.refresh(reg_index)
            assert reg_index.status == "stale"
            with pytest.raises(IndexNotReadyError):
                search_svc.search_objects_by_text(query="person", index_id=reg_index.id)

            synced = idx_svc.sync_index(reg_index.id)
            assert synced.removed_count == 3
            assert synced.index.vector_count == 3
            after = search_svc.search_objects_by_text(
                query="person", index_id=reg_index.id, top_k=10
            )
            assert all(h.parent_media_id == a1.id for h in after.region_hits)
    finally:
        idx_reg.clear()
        det_reg.unload_all()
        enc_reg.unload_all()
        db.dispose()
