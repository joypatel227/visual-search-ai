"""Stateless Phase 06 compositional, concept, context-aware, and spatial search service."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import IndexNotReadyError, NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import MediaAsset, MediaRegion, VectorIndex
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.validation import validate_image_file
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.repository import IndexRepository
from backend.app.modules.search.search_service import ObjectSearchFilterParams
from ml.detection.boxes import BoundingBoxValidationError, clip_and_validate_box
from ml.detection.regions import extract_region_from_image
from ml.detection.registry import DetectorRegistry
from ml.encoders.base import EncodedTextResult
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import decode_and_verify_image
from ml.retrieval.base import VectorIndexBackend
from ml.retrieval.composition import (
    ConceptScoreEvidence,
    compose_text_difference_embedding,
    compose_weighted_embedding,
    compute_score_level_fusion,
    score_positive_negative_concepts,
    validate_fusion_weight,
)
from ml.retrieval.factory import LoadedIndexRegistry
from ml.retrieval.spatial import (
    SpatialPairResult,
    SpatialRegionCandidate,
    SpatialRelationshipType,
    SpatialThresholds,
    evaluate_spatial_constraint_on_regions,
    parse_spatial_query,
    resolve_coco_label_hint,
)
from ml.retrieval.validation import validate_vectors_for_index


@dataclass(frozen=True)
class SpatialConstraintSpec:
    """Validated structured spatial relationship between two candidate regions."""

    subject: str
    relationship: SpatialRelationshipType
    object: str
    subject_class_label: str | None = None
    object_class_label: str | None = None
    require_exact_class_match: bool = False
    min_role_similarity: float = 0.16


@dataclass(frozen=True)
class CompositionalHit:
    """Ranked compositional/context-aware retrieval hit with component evidence."""

    rank: int
    parent_media_id: str
    region_id: str | None
    vector_id: int | None
    image_similarity: float | None
    text_similarity: float | None
    global_similarity: float | None
    region_similarity: float | None
    positive_concept_score: float
    negative_concept_penalty: float
    spatial_bonus: float
    final_score: float
    concepts: ConceptScoreEvidence | None
    spatial_evidence: list[SpatialPairResult]
    all_spatial_satisfied: bool
    matched_regions: list[dict[str, Any]]
    asset: MediaAsset
    dataset_memberships: list[dict[str, str]]


@dataclass(frozen=True)
class CompositionalSearchBundle:
    """Complete compositional response envelope payload with timing & audit metadata."""

    search_strategy: str
    model_id: str
    model_identifier: str | None
    model_revision: str | None
    retrieval_domain: str
    image_index: VectorIndex | None
    region_index: VectorIndex | None
    applied_weights: dict[str, float]
    reference_type: str
    reference_id: str | None
    target_text: str | None
    source_description: str | None
    parsed_spatial_query: bool
    spatial_constraints_count: int
    positive_concepts_count: int
    negative_concepts_count: int
    excluded_class_labels: list[str]
    formula: str | None
    raw_composed_norm: float | None
    score_fusion_scaling_factor: float | None
    delta_norm: float | None
    parse_limitations: str | None
    requested_top_k: int
    candidate_pool_evaluated: int
    exact_candidate_scan: bool
    applied_filters: dict[str, Any]
    index_stale: bool
    truncation_info: dict[str, Any] | None
    reference_lookup_ms: float
    text_encode_ms: float
    image_encode_ms: float
    composition_ms: float
    global_search_ms: float
    region_search_ms: float
    spatial_eval_ms: float
    metadata_resolve_ms: float
    total_ms: float
    hits: list[CompositionalHit]
    limitations: list[str] = field(default_factory=list)


class CompositionalSearchService:
    """Stateless multimodal query composition, concept weighting, and spatial retrieval."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        encoder_registry: EncoderRegistry,
        index_registry: LoadedIndexRegistry,
        detector_registry: DetectorRegistry | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.encoder_registry = encoder_registry
        self.index_registry = index_registry
        self.detector_registry = detector_registry
        self.index_repo = IndexRepository(session)
        self.media_repo = MediaRepository(session)
        self.emb_service = EmbeddingService(session, settings, storage_paths, encoder_registry)
        self.index_service = VectorIndexService(session, settings, storage_paths, index_registry)

    def _validate_top_k_and_threshold(self, top_k: int | None, min_score: float | None) -> int:
        resolved = self.settings.default_top_k if top_k is None else int(top_k)
        if resolved < 1 or resolved > self.settings.max_top_k:
            raise ValidationAppError(f"top_k must be between 1 and {self.settings.max_top_k}.")
        if min_score is not None and (min_score < -1.0 or min_score > 1.0):
            raise ValidationAppError("min_score must be within [-1.0, 1.0].")
        return resolved

    def _spatial_thresholds(self) -> SpatialThresholds:
        return SpatialThresholds(
            near_max_edge_distance=self.settings.spatial_near_max_edge_distance,
            near_max_center_distance=self.settings.spatial_near_max_center_distance,
            overlap_min_iou=self.settings.spatial_overlap_min_iou,
            inside_min_containment=self.settings.spatial_inside_min_containment,
        )

    def _find_index_optional(
        self,
        *,
        index_domain: str,
        index_id: str | None,
        dataset_id: str | None,
        allow_stale: bool,
        required: bool,
    ) -> VectorIndex | None:
        if index_id is not None:
            row = self.index_service.get_index(index_id)
            if row.index_domain != index_domain:
                raise ValidationAppError(
                    f"Vector index '{row.index_name}' belongs to '{row.index_domain}' domain; "
                    f"expected '{index_domain}'.",
                    error_code="index_domain_mismatch",
                )
        else:
            candidates = self.index_repo.list_indexes(
                index_domain=index_domain,
                dataset_id=dataset_id,
            )
            if not candidates and dataset_id is not None:
                candidates = self.index_repo.list_indexes(index_domain=index_domain)
            if not candidates:
                if required:
                    raise IndexNotReadyError(
                        f"No '{index_domain}' vector index is available. Build one first."
                    )
                return None
            ready = [c for c in candidates if c.status == "ready"]
            if ready:
                row = ready[0]
            elif allow_stale:
                stale = [c for c in candidates if c.status == "stale"]
                row = stale[0] if stale else candidates[0]
            else:
                row = candidates[0]

        if row.status == "stale" and not allow_stale:
            raise IndexNotReadyError(
                f"Vector index '{row.index_name}' is stale; run sync or rebuild first.",
                details={"index_id": row.id, "status": row.status},
            )
        if row.status not in {"ready", "stale"}:
            if required or index_id is not None:
                raise IndexNotReadyError(
                    f"Vector index '{row.index_name}' is not ready (status='{row.status}').",
                    details={"index_id": row.id, "status": row.status},
                )
            return None
        return row

    def _resolve_domain_indexes(
        self,
        *,
        retrieval_domain: str,
        image_index_id: str | None,
        region_index_id: str | None,
        dataset_id: str | None,
        allow_stale: bool,
        needs_regions: bool,
    ) -> tuple[VectorIndex | None, VectorIndex | None, list[str]]:
        notes: list[str] = []
        img_idx: VectorIndex | None = None
        reg_idx: VectorIndex | None = None

        if retrieval_domain == "image":
            img_idx = self._find_index_optional(
                index_domain="image",
                index_id=image_index_id,
                dataset_id=dataset_id,
                allow_stale=allow_stale,
                required=True,
            )
            if needs_regions or region_index_id is not None:
                reg_idx = self._find_index_optional(
                    index_domain="region",
                    index_id=region_index_id,
                    dataset_id=dataset_id,
                    allow_stale=allow_stale,
                    required=(region_index_id is not None),
                )
        elif retrieval_domain == "region":
            reg_idx = self._find_index_optional(
                index_domain="region",
                index_id=region_index_id,
                dataset_id=dataset_id,
                allow_stale=allow_stale,
                required=True,
            )
            if image_index_id is not None:
                img_idx = self._find_index_optional(
                    index_domain="image",
                    index_id=image_index_id,
                    dataset_id=dataset_id,
                    allow_stale=allow_stale,
                    required=True,
                )
        elif retrieval_domain == "context":
            img_idx = self._find_index_optional(
                index_domain="image",
                index_id=image_index_id,
                dataset_id=dataset_id,
                allow_stale=allow_stale,
                required=(image_index_id is not None),
            )
            reg_idx = self._find_index_optional(
                index_domain="region",
                index_id=region_index_id,
                dataset_id=dataset_id,
                allow_stale=allow_stale,
                required=(region_index_id is not None),
            )
            if img_idx is None and reg_idx is None:
                raise IndexNotReadyError(
                    "Context-aware search requires at least one built image or region vector index."
                )
            if img_idx is None:
                notes.append(
                    "No ready image-domain index available; context scoring degraded to "
                    "region evidence only."
                )
            elif reg_idx is None:
                notes.append(
                    "No ready region-domain index available; context scoring degraded to "
                    "global image evidence only."
                )
        else:
            raise ValidationAppError(f"Unsupported retrieval_domain '{retrieval_domain}'.")

        if img_idx is not None and reg_idx is not None and img_idx.model_id != reg_idx.model_id:
            raise ValidationAppError(
                "Incompatible image and region vector index models; embeddings must share the "
                "exact model identity and revision.",
                error_code="model_mismatch",
                details={
                    "image_model_id": img_idx.model_id,
                    "region_model_id": reg_idx.model_id,
                },
            )
        return img_idx, reg_idx, notes

    def _validate_bounds_and_inputs(
        self,
        *,
        media_id: str | None,
        region_id: str | None,
        local_image_path: Path | None,
        positive_concepts: Sequence[str],
        negative_concepts: Sequence[str],
        spatial_constraints: Sequence[SpatialConstraintSpec],
    ) -> None:
        ref_count = sum(1 for item in (media_id, region_id, local_image_path) if item is not None)
        if ref_count > 1:
            raise ValidationAppError(
                "Reference media_id, region_id, and uploaded image are mutually exclusive.",
                error_code="mutually_exclusive_references",
            )
        if len(positive_concepts) > self.settings.compositional_max_concepts:
            raise ValidationAppError(
                f"positive_concepts exceeds maximum of {self.settings.compositional_max_concepts}."
            )
        if len(negative_concepts) > self.settings.compositional_max_concepts:
            raise ValidationAppError(
                f"negative_concepts exceeds maximum of {self.settings.compositional_max_concepts}."
            )
        if len(spatial_constraints) > self.settings.compositional_max_spatial_constraints:
            raise ValidationAppError(
                "spatial_constraints exceeds maximum of "
                f"{self.settings.compositional_max_spatial_constraints}."
            )

    def _resolve_reference_vector(
        self,
        *,
        model_id: str,
        media_id: str | None,
        region_id: str | None,
        local_image_path: Path | None,
        original_filename: str | None,
        declared_mime: str | None,
        crop_box: tuple[float, float, float, float] | None,
        generate_embedding_if_missing: bool,
    ) -> tuple[np.ndarray | None, str, str | None, str | None, str | None, float, float]:
        """Resolve or encode reference image/region/upload vector without mixing revisions."""
        if media_id is not None:
            t0 = time.perf_counter()
            asset = self.media_repo.get_media_by_id(media_id)
            if asset is None:
                raise NotFoundError("Reference media asset not found.")
            self.emb_service.resolve_media_image_path(asset)
            existing = self.emb_service.repo.get_embedding_by_asset_and_model(asset.id, model_id)
            model_row = existing.model if existing is not None else None
            if (
                existing is not None
                and model_row is not None
                and self.emb_service.is_embedding_valid(existing, asset, model_row)
            ):
                vec = self.emb_service.load_persisted_vector(existing)
                return (
                    vec,
                    "media",
                    asset.id,
                    asset.id,
                    None,
                    (time.perf_counter() - t0) * 1000.0,
                    0.0,
                )
            if not generate_embedding_if_missing:
                raise ValidationAppError(
                    "Reference media asset does not have a valid embedding for the index model."
                )
            lookup_ms = (time.perf_counter() - t0) * 1000.0
            enc = self.emb_service.encode_media_asset(
                asset.id, model_id=model_id, return_vector=True
            )
            assert enc.vector is not None
            return enc.vector, "media", asset.id, asset.id, None, lookup_ms, enc.inference_ms

        if region_id is not None:
            if self.detector_registry is None:
                raise ValidationAppError(
                    "DetectorRegistry is required for region compositional queries."
                )
            t0 = time.perf_counter()
            region_svc = DetectionAndRegionService(
                self.session,
                self.settings,
                self.storage_paths,
                self.detector_registry,
                self.encoder_registry,
            )
            region = region_svc.get_region(region_id)
            asset = region.parent_media_asset
            self.emb_service.resolve_media_image_path(asset)
            existing = region_svc.repo.get_region_embedding_by_region_and_model(region.id, model_id)
            if existing is not None and region_svc.is_region_embedding_valid(
                existing, region, asset, existing.model
            ):
                vec = region_svc.load_persisted_region_vector(existing)
                return (
                    vec,
                    "region",
                    region.id,
                    asset.id,
                    region.id,
                    (time.perf_counter() - t0) * 1000.0,
                    0.0,
                )
            if not generate_embedding_if_missing:
                raise ValidationAppError(
                    "Reference region does not have a valid embedding for the target model."
                )
            lookup_ms = (time.perf_counter() - t0) * 1000.0
            enc = region_svc.encode_region(region.id, model_id=model_id, return_vector=True)
            assert enc.vector is not None
            return enc.vector, "region", region.id, asset.id, region.id, lookup_ms, enc.inference_ms

        if local_image_path is not None:
            validate_image_file(
                local_image_path,
                original_filename=original_filename or local_image_path.name,
                declared_mime=declared_mime,
                max_size_bytes=self.settings.max_upload_size_bytes,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
            )
            encoder, _m = self.emb_service.get_or_load_encoder(model_id=model_id)
            if crop_box is None:
                encoded = encoder.encode_image(local_image_path)
                return (
                    encoded.embedding,
                    "upload",
                    None,
                    None,
                    None,
                    0.0,
                    encoded.inference_ms,
                )
            decoded, _meta = decode_and_verify_image(
                local_image_path,
                max_pixels=self.settings.max_image_pixels,
                max_dimension=self.settings.max_image_dimension,
                apply_exif_transpose=True,
            )
            try:
                try:
                    valid_box = clip_and_validate_box(
                        crop_box[0],
                        crop_box[1],
                        crop_box[2],
                        crop_box[3],
                        image_width=decoded.width,
                        image_height=decoded.height,
                        min_width=float(self.settings.min_region_width),
                        min_height=float(self.settings.min_region_height),
                        min_area=float(self.settings.min_region_area),
                        clip=False,
                    )
                except BoundingBoxValidationError as exc:
                    raise ValidationAppError(f"Invalid query crop coordinates: {exc}") from exc

                extracted = extract_region_from_image(
                    decoded,
                    valid_box,
                    padding_ratio=0.0,
                    min_width=self.settings.min_region_width,
                    min_height=self.settings.min_region_height,
                    rgba_background=self.settings.rgba_background_color,
                )
                try:
                    encoded = encoder.encode_images([extracted.image])[0]
                    return (
                        encoded.embedding,
                        "upload_crop",
                        None,
                        None,
                        None,
                        0.0,
                        encoded.inference_ms,
                    )
                finally:
                    extracted.image.close()
            finally:
                decoded.close()

        return None, "none", None, None, None, 0.0, 0.0

    def _encode_unique_texts(
        self,
        *,
        model_id: str,
        texts: Sequence[str],
        truncate: bool,
    ) -> tuple[dict[str, EncodedTextResult], float]:
        unique_texts: list[str] = []
        for raw in texts:
            cleaned = " ".join(raw.strip().split())
            if cleaned and cleaned not in unique_texts:
                unique_texts.append(cleaned)
        if not unique_texts:
            return {}, 0.0

        encoder, _model = self.emb_service.get_or_load_encoder(model_id=model_id)
        t0 = time.perf_counter()
        encoded_list = encoder.encode_texts(
            unique_texts,
            truncate=truncate,
            max_characters=self.settings.max_text_characters,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mapping = {txt: res for txt, res in zip(unique_texts, encoded_list, strict=True)}
        return mapping, elapsed_ms

    def _execute_compositional(
        self,
        *,
        strategy: str,
        retrieval_domain: str,
        media_id: str | None = None,
        region_id: str | None = None,
        local_image_path: Path | None = None,
        original_filename: str | None = None,
        declared_mime: str | None = None,
        crop_box: tuple[float, float, float, float] | None = None,
        target_text: str | None = None,
        source_description: str | None = None,
        image_weight: float | None = None,
        text_weight: float | None = None,
        text_diff_lambda: float | None = None,
        global_weight: float | None = None,
        region_weight: float | None = None,
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        exclude_class_labels: Sequence[str] = (),
        spatial_constraints: Sequence[SpatialConstraintSpec] = (),
        spatial_bonus_weight: float | None = None,
        require_spatial_satisfaction: bool = False,
        parsed_spatial_query: bool = False,
        parse_limitations: str | None = None,
        image_index_id: str | None = None,
        region_index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        exclude_reference_media: bool = True,
        exclude_query_region: bool = True,
        generate_embedding_if_missing: bool = True,
        truncate: bool = False,
        allow_stale: bool = False,
        candidate_pool_size: int | None = None,
        exact_candidate_scan: bool = False,
        filters: ObjectSearchFilterParams | None = None,
    ) -> CompositionalSearchBundle:
        started_total = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or ObjectSearchFilterParams()

        self._validate_bounds_and_inputs(
            media_id=media_id,
            region_id=region_id,
            local_image_path=local_image_path,
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            spatial_constraints=spatial_constraints,
        )

        # Resolve normalized weights & check finiteness/non-negativity
        alpha = validate_fusion_weight(
            self.settings.default_image_fusion_weight if image_weight is None else image_weight,
            name="image_weight",
        )
        beta = validate_fusion_weight(
            self.settings.default_text_fusion_weight if text_weight is None else text_weight,
            name="text_weight",
        )
        lam = validate_fusion_weight(
            self.settings.default_text_diff_lambda
            if text_diff_lambda is None
            else text_diff_lambda,
            name="text_diff_lambda",
        )
        w_global = validate_fusion_weight(
            self.settings.default_global_context_weight if global_weight is None else global_weight,
            name="global_weight",
        )
        w_region = validate_fusion_weight(
            self.settings.default_region_context_weight if region_weight is None else region_weight,
            name="region_weight",
        )
        w_neg = validate_fusion_weight(
            self.settings.default_negative_concept_weight
            if negative_weight is None
            else negative_weight,
            name="negative_weight",
        )
        w_spatial = validate_fusion_weight(
            self.settings.default_spatial_bonus_weight
            if spatial_bonus_weight is None
            else spatial_bonus_weight,
            name="spatial_bonus_weight",
        )
        pool_limit = (
            self.settings.compositional_candidate_pool_size
            if candidate_pool_size is None
            else int(candidate_pool_size)
        )

        needs_regions = bool(spatial_constraints or negative_concepts or positive_concepts)
        img_idx, reg_idx, limitations = self._resolve_domain_indexes(
            retrieval_domain=retrieval_domain,
            image_index_id=image_index_id,
            region_index_id=region_index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
            needs_regions=needs_regions,
        )
        primary_idx = img_idx or reg_idx
        assert primary_idx is not None

        # Load backends cleanly so corrupted artifacts fail before inference if broken
        img_backend: VectorIndexBackend | None = (
            self.index_service.load_active_backend(img_idx, allow_stale=allow_stale)
            if img_idx is not None
            else None
        )
        reg_backend: VectorIndexBackend | None = (
            self.index_service.load_active_backend(reg_idx, allow_stale=allow_stale)
            if reg_idx is not None
            else None
        )

        ref_vec, ref_type, ref_id, ref_media_id, ref_region_id, ref_lookup_ms, img_enc_ms = (
            self._resolve_reference_vector(
                model_id=primary_idx.model_id,
                media_id=media_id,
                region_id=region_id,
                local_image_path=local_image_path,
                original_filename=original_filename,
                declared_mime=declared_mime,
                crop_box=crop_box,
                generate_embedding_if_missing=generate_embedding_if_missing,
            )
        )

        # Collect and encode all distinct text strings in one batched inference pass
        clean_target = " ".join(target_text.strip().split()) if target_text else None
        clean_source = " ".join(source_description.strip().split()) if source_description else None
        clean_pos = [" ".join(c.strip().split()) for c in positive_concepts if c.strip()]
        clean_neg = [" ".join(c.strip().split()) for c in negative_concepts if c.strip()]

        texts_to_encode: list[str] = []
        if clean_target:
            texts_to_encode.append(clean_target)
        if clean_source:
            texts_to_encode.append(clean_source)
        texts_to_encode.extend(clean_pos)
        texts_to_encode.extend(clean_neg)
        for sc in spatial_constraints:
            texts_to_encode.append(sc.subject)
            texts_to_encode.append(sc.object)

        text_map, text_encode_ms = self._encode_unique_texts(
            model_id=primary_idx.model_id,
            texts=texts_to_encode,
            truncate=truncate,
        )

        target_enc = text_map.get(clean_target) if clean_target else None
        target_vec = target_enc.embedding if target_enc is not None else None
        source_vec = text_map[clean_source].embedding if clean_source else None
        truncation_info = (
            {
                "original_token_count": target_enc.original_token_count,
                "used_token_count": target_enc.used_token_count,
                "max_context_tokens": target_enc.max_context_tokens,
                "was_truncated": target_enc.was_truncated,
            }
            if target_enc is not None
            else None
        )

        # Compose primary search vector cleanly
        t_comp = time.perf_counter()
        formula: str | None = None
        raw_norm: float | None = None
        delta_norm: float | None = None
        score_scaling_factor: float | None = None
        primary_query_vec: np.ndarray | None = None

        if strategy == "text_difference":
            if ref_vec is None or source_vec is None or target_vec is None:
                raise ValidationAppError(
                    "text_difference requires a reference image/region, source_description, "
                    "and target_text."
                )
            comp = compose_text_difference_embedding(
                ref_vec,
                source_vec,
                target_vec,
                lam=lam,
                expected_dim=primary_idx.embedding_dimension,
            )
            primary_query_vec = comp.vector
            formula = comp.formula
            raw_norm = comp.raw_norm
            delta_norm = comp.delta_norm
            limitations.extend(comp.notes)
        elif ref_vec is not None and target_vec is not None:
            comp = compose_weighted_embedding(
                ref_vec,
                target_vec,
                alpha=alpha,
                beta=beta,
                expected_dim=primary_idx.embedding_dimension,
            )
            primary_query_vec = comp.vector
            formula = comp.formula
            raw_norm = comp.raw_norm
            if strategy == "score_fusion":
                formula = "alpha * sim(v, c) + beta * sim(t, c)"
                score_scaling_factor = comp.raw_norm
                limitations.append(
                    "Under L2-normalized vectors and fixed weights on the same candidate set, "
                    "score fusion induces the identical ranking order as weighted embedding fusion "
                    "scaled by ||alpha * v + beta * t||_2."
                )
            else:
                limitations.extend(comp.notes)
        elif ref_vec is not None:
            primary_query_vec = validate_vectors_for_index(
                ref_vec, expected_dim=primary_idx.embedding_dimension, allow_batch=False
            )
            formula = "v (image/region only)"
        elif target_vec is not None:
            primary_query_vec = validate_vectors_for_index(
                target_vec, expected_dim=primary_idx.embedding_dimension, allow_batch=False
            )
            formula = "t (text query)"
        elif clean_pos:
            # Anchor candidate generation on mean normalized positive concept embeddings
            concept_vecs = [text_map[c].embedding for c in clean_pos]
            stacked = np.mean(np.stack(concept_vecs, axis=0), axis=0)
            norm_val = float(np.linalg.norm(stacked))
            if norm_val <= 1e-6:
                raise ValidationAppError("Positive concept embeddings cancelled out near zero.")
            primary_query_vec = np.ascontiguousarray(
                (stacked / norm_val).astype(np.float32), dtype=np.float32
            )
            formula = "normalize(mean(positive_concepts))"
        elif spatial_constraints:
            subj0 = text_map[spatial_constraints[0].subject].embedding
            obj0 = text_map[spatial_constraints[0].object].embedding
            comp = compose_weighted_embedding(subj0, obj0, alpha=0.5, beta=0.5)
            primary_query_vec = comp.vector
            formula = "spatial anchor normalize(0.5 * t_subj + 0.5 * t_obj)"

        assert primary_query_vec is not None
        composition_ms = (time.perf_counter() - t_comp) * 1000.0

        # Exclusions & exact SQLite eligible vector resolution
        excl_media = (
            ref_media_id if (exclude_reference_media and ref_media_id is not None) else None
        )
        if ref_type == "region":
            excl_region = ref_region_id if exclude_query_region else None
        else:
            excl_region = None

        img_eligible_ids: set[int] = set()
        reg_eligible_ids: set[int] = set()

        if img_idx is not None:
            img_eligible_ids = self.index_repo.find_eligible_vector_ids(
                img_idx.id,
                index_dataset_id=img_idx.dataset_id,
                dataset_id=active_filters.dataset_id,
                split=active_filters.split,
                media_type=active_filters.media_type,
                image_format=active_filters.image_format,
                source_type=active_filters.source_type,
                min_width=active_filters.min_width,
                max_width=active_filters.max_width,
                min_height=active_filters.min_height,
                max_height=active_filters.max_height,
                created_after=active_filters.created_after,
                created_before=active_filters.created_before,
                exclude_media_id=excl_media,
            )
        global_search_ms = 0.0

        if reg_idx is not None:
            reg_eligible_ids = self.index_repo.find_eligible_region_vector_ids(
                reg_idx.id,
                index_dataset_id=reg_idx.dataset_id,
                dataset_id=active_filters.dataset_id,
                split=active_filters.split,
                media_type=active_filters.media_type,
                image_format=active_filters.image_format,
                source_type=active_filters.source_type,
                min_width=active_filters.min_width,
                max_width=active_filters.max_width,
                min_height=active_filters.min_height,
                max_height=active_filters.max_height,
                created_after=active_filters.created_after,
                created_before=active_filters.created_before,
                class_label=active_filters.class_label,
                min_confidence=active_filters.min_confidence,
                min_area_pixels=active_filters.min_area_pixels,
                region_type=active_filters.region_type,
                exclude_region_id=excl_region,
                exclude_media_id=excl_media,
            )
        region_search_ms = 0.0

        # Resolve eligible mappings & verified detector-class exclusions
        media_img_map = (
            self.index_repo.map_media_ids_to_image_vectors(img_idx.id, img_eligible_ids)
            if img_idx is not None and img_eligible_ids
            else {}
        )
        media_reg_map = (
            self.index_repo.map_media_ids_to_region_vectors(reg_idx.id, reg_eligible_ids)
            if reg_idx is not None and reg_eligible_ids
            else {}
        )

        clean_excl_classes = sorted({c.strip().lower() for c in exclude_class_labels if c.strip()})

        # Dispatch directly to region-level ranking when retrieval_domain == "region" and
        # no spatial pairing is requested; otherwise perform parent-image context ranking.
        if retrieval_domain == "region" and not spatial_constraints:
            assert reg_idx is not None and reg_backend is not None
            hits_out, candidate_count, used_exact, g_ms, r_ms, m_ms, s_scale = (
                self._rank_region_domain(
                    reg_idx=reg_idx,
                    reg_backend=reg_backend,
                    reg_eligible_ids=reg_eligible_ids,
                    clean_excl_classes=set(clean_excl_classes),
                    strategy=strategy,
                    primary_query_vec=primary_query_vec,
                    ref_vec=ref_vec,
                    target_vec=target_vec,
                    alpha=alpha,
                    beta=beta,
                    pos_concept_vecs={c: text_map[c].embedding for c in clean_pos},
                    neg_concept_vecs={c: text_map[c].embedding for c in clean_neg},
                    w_neg=w_neg,
                    resolved_k=resolved_k,
                    min_score=min_score,
                    pool_limit=pool_limit,
                    exact_candidate_scan=exact_candidate_scan,
                    limitations=limitations,
                )
            )
            global_search_ms = g_ms
            region_search_ms = r_ms
            spatial_eval_ms = 0.0
            metadata_resolve_ms = m_ms
            if s_scale is not None:
                score_scaling_factor = s_scale
        else:
            (
                hits_out,
                candidate_count,
                used_exact,
                g_ms,
                r_ms,
                sp_ms,
                m_ms,
                s_scale,
            ) = self._rank_parent_context_domain(
                retrieval_domain=retrieval_domain,
                img_idx=img_idx,
                img_backend=img_backend,
                img_eligible_ids=img_eligible_ids,
                media_img_map=media_img_map,
                reg_idx=reg_idx,
                reg_backend=reg_backend,
                reg_eligible_ids=reg_eligible_ids,
                media_reg_map=media_reg_map,
                clean_excl_classes=set(clean_excl_classes),
                strategy=strategy,
                primary_query_vec=primary_query_vec,
                ref_vec=ref_vec,
                target_vec=target_vec,
                alpha=alpha,
                beta=beta,
                w_global=w_global,
                w_region=w_region,
                pos_concept_vecs={c: text_map[c].embedding for c in clean_pos},
                neg_concept_vecs={c: text_map[c].embedding for c in clean_neg},
                w_neg=w_neg,
                spatial_constraints=spatial_constraints,
                text_map=text_map,
                w_spatial=w_spatial,
                require_spatial_satisfaction=require_spatial_satisfaction,
                resolved_k=resolved_k,
                min_score=min_score,
                pool_limit=pool_limit,
                exact_candidate_scan=exact_candidate_scan,
                limitations=limitations,
            )
            global_search_ms = g_ms
            region_search_ms = r_ms
            spatial_eval_ms = sp_ms
            metadata_resolve_ms = m_ms
            if s_scale is not None:
                score_scaling_factor = s_scale

        if negative_concepts:
            limitations.append(
                "Soft negative_concepts apply linear CLIP cosine penalties and do NOT guarantee "
                "logical absence or negation understanding."
            )
        if spatial_constraints:
            limitations.append(
                "2D bounding-box geometry evaluates projected image-plane layout only and cannot "
                "establish 3D depth, physical support, or real contact."
            )

        total_ms = (time.perf_counter() - started_total) * 1000.0
        return CompositionalSearchBundle(
            search_strategy=strategy,
            model_id=primary_idx.model_id,
            model_identifier=(primary_idx.model.model_identifier if primary_idx.model else None),
            model_revision=(primary_idx.model.model_revision if primary_idx.model else None),
            retrieval_domain=retrieval_domain,
            image_index=img_idx,
            region_index=reg_idx,
            applied_weights={
                "image_weight": alpha,
                "text_weight": beta,
                "text_diff_lambda": lam,
                "global_weight": w_global,
                "region_weight": w_region,
                "negative_weight": w_neg,
                "spatial_bonus_weight": w_spatial,
            },
            reference_type=ref_type,
            reference_id=ref_id,
            target_text=clean_target,
            source_description=clean_source,
            parsed_spatial_query=parsed_spatial_query,
            spatial_constraints_count=len(spatial_constraints),
            positive_concepts_count=len(clean_pos),
            negative_concepts_count=len(clean_neg),
            excluded_class_labels=clean_excl_classes,
            formula=formula,
            raw_composed_norm=round(raw_norm, 6) if raw_norm is not None else None,
            score_fusion_scaling_factor=(
                round(score_scaling_factor, 6) if score_scaling_factor is not None else None
            ),
            delta_norm=round(delta_norm, 6) if delta_norm is not None else None,
            parse_limitations=parse_limitations,
            requested_top_k=resolved_k,
            candidate_pool_evaluated=candidate_count,
            exact_candidate_scan=used_exact,
            applied_filters=active_filters.as_dict(),
            index_stale=bool(
                (img_idx is not None and img_idx.status == "stale")
                or (reg_idx is not None and reg_idx.status == "stale")
            ),
            truncation_info=truncation_info,
            reference_lookup_ms=round(ref_lookup_ms, 3),
            text_encode_ms=round(text_encode_ms, 3),
            image_encode_ms=round(img_enc_ms, 3),
            composition_ms=round(composition_ms, 3),
            global_search_ms=round(global_search_ms, 3),
            region_search_ms=round(region_search_ms, 3),
            spatial_eval_ms=round(spatial_eval_ms, 3),
            metadata_resolve_ms=round(metadata_resolve_ms, 3),
            total_ms=round(total_ms, 3),
            hits=hits_out,
            limitations=list(dict.fromkeys(limitations)),
        )

    def _rank_region_domain(
        self,
        *,
        reg_idx: VectorIndex,
        reg_backend: VectorIndexBackend,
        reg_eligible_ids: set[int],
        clean_excl_classes: set[str],
        strategy: str,
        primary_query_vec: np.ndarray,
        ref_vec: np.ndarray | None,
        target_vec: np.ndarray | None,
        alpha: float,
        beta: float,
        pos_concept_vecs: dict[str, np.ndarray],
        neg_concept_vecs: dict[str, np.ndarray],
        w_neg: float,
        resolved_k: int,
        min_score: float | None,
        pool_limit: int,
        exact_candidate_scan: bool,
        limitations: list[str],
    ) -> tuple[list[CompositionalHit], int, bool, float, float, float, float | None]:
        t0 = time.perf_counter()
        if not reg_eligible_ids:
            return [], 0, True, 0.0, 0.0, 0.0, None

        used_exact = exact_candidate_scan or len(reg_eligible_ids) <= pool_limit
        if used_exact:
            cand_ids = sorted(reg_eligible_ids)
        else:
            raw_hits = reg_backend.search(
                primary_query_vec,
                pool_limit,
                allowed_vector_ids=reg_eligible_ids,
            )
            cand_ids = [h.vector_id for h in raw_hits]
            limitations.append(
                f"Region candidate pool bounded to {len(cand_ids)} top vectors out of "
                f"{len(reg_eligible_ids)} eligible; results outside pool are excluded."
            )

        vec_map = reg_backend.get_vectors_by_ids(cand_ids)
        r_ms = (time.perf_counter() - t0) * 1000.0

        t_meta = time.perf_counter()
        resolved = self.index_repo.get_region_entries_by_vector_ids(reg_idx.id, cand_ids)
        valid_ids = [
            vid
            for vid in cand_ids
            if vid in resolved
            and vid in vec_map
            and (
                not clean_excl_classes
                or resolved[vid][1].class_label.strip().lower() not in clean_excl_classes
            )
        ]
        if not valid_ids:
            return [], len(cand_ids), used_exact, 0.0, r_ms, 0.0, None

        c_mat = np.ascontiguousarray(
            np.stack([vec_map[vid] for vid in valid_ids], axis=0), dtype=np.float32
        )
        img_sims = (
            np.clip(np.matmul(c_mat, ref_vec), -1.0, 1.0).astype(np.float32)
            if ref_vec is not None
            else None
        )
        txt_sims = (
            np.clip(np.matmul(c_mat, target_vec), -1.0, 1.0).astype(np.float32)
            if target_vec is not None
            else None
        )

        scaling_factor: float | None = None
        if strategy == "score_fusion" and (ref_vec is not None or target_vec is not None):
            base_scores, _, _, s_val = compute_score_level_fusion(
                ref_vec,
                target_vec,
                c_mat,
                alpha=alpha if ref_vec is not None else 0.0,
                beta=beta if target_vec is not None else 0.0,
                expected_dim=reg_idx.embedding_dimension,
            )
            scaling_factor = s_val
        else:
            base_scores = np.clip(np.matmul(c_mat, primary_query_vec), -1.0, 1.0).astype(np.float32)

        media_ids = list({resolved[vid][2].id for vid in valid_ids})
        memberships_map = self.index_repo.fetch_dataset_memberships_map(media_ids)

        scored: list[CompositionalHit] = []
        for idx_i, vid in enumerate(valid_ids):
            _entry, region, asset, _reg_emb = resolved[vid]
            reg_vec = vec_map[vid]
            base_val = float(base_scores[idx_i])

            concept_ev: ConceptScoreEvidence | None = None
            pos_adj = 0.0
            neg_pen = 0.0
            if pos_concept_vecs or neg_concept_vecs:
                concept_ev = score_positive_negative_concepts(
                    None,
                    [reg_vec],
                    positive_concepts=pos_concept_vecs,
                    negative_concepts=neg_concept_vecs,
                    global_weight=0.0,
                    region_weight=1.0,
                    negative_weight=w_neg,
                )
                pos_adj = concept_ev.positive_mean
                neg_pen = concept_ev.weighted_negative_penalty

            final_val = round(base_val + pos_adj - neg_pen, 6)
            if min_score is not None and final_val < min_score:
                continue

            i_sim = round(float(img_sims[idx_i]), 6) if img_sims is not None else None
            t_sim = round(float(txt_sims[idx_i]), 6) if txt_sims is not None else None
            r_sim = round(base_val, 6)

            scored.append(
                CompositionalHit(
                    rank=0,
                    parent_media_id=asset.id,
                    region_id=region.id,
                    vector_id=vid,
                    image_similarity=i_sim,
                    text_similarity=t_sim,
                    global_similarity=None,
                    region_similarity=r_sim,
                    positive_concept_score=pos_adj,
                    negative_concept_penalty=neg_pen,
                    spatial_bonus=0.0,
                    final_score=final_val,
                    concepts=concept_ev,
                    spatial_evidence=[],
                    all_spatial_satisfied=True,
                    matched_regions=[
                        {
                            "region_id": region.id,
                            "class_label": region.class_label,
                            "detector_confidence": region.confidence,
                            "bbox_xyxy": [region.x1, region.y1, region.x2, region.y2],
                            "normalized_bbox_xyxy": [
                                region.normalized_x1,
                                region.normalized_y1,
                                region.normalized_x2,
                                region.normalized_y2,
                            ],
                            "similarity_score": r_sim,
                        }
                    ],
                    asset=asset,
                    dataset_memberships=memberships_map.get(asset.id, []),
                )
            )

        scored.sort(key=lambda h: (-h.final_score, str(h.region_id or ""), h.parent_media_id))
        ranked = [
            CompositionalHit(**{**h.__dict__, "rank": rank_idx})
            for rank_idx, h in enumerate(scored[:resolved_k], start=1)
        ]
        m_ms = (time.perf_counter() - t_meta) * 1000.0
        return ranked, len(valid_ids), used_exact, 0.0, r_ms, m_ms, scaling_factor

    def _rank_parent_context_domain(
        self,
        *,
        retrieval_domain: str,
        img_idx: VectorIndex | None,
        img_backend: VectorIndexBackend | None,
        img_eligible_ids: set[int],
        media_img_map: dict[str, tuple[int, MediaAsset, Any]],
        reg_idx: VectorIndex | None,
        reg_backend: VectorIndexBackend | None,
        reg_eligible_ids: set[int],
        media_reg_map: dict[str, list[tuple[int, MediaRegion, MediaAsset, Any]]],
        clean_excl_classes: set[str],
        strategy: str,
        primary_query_vec: np.ndarray,
        ref_vec: np.ndarray | None,
        target_vec: np.ndarray | None,
        alpha: float,
        beta: float,
        w_global: float,
        w_region: float,
        pos_concept_vecs: dict[str, np.ndarray],
        neg_concept_vecs: dict[str, np.ndarray],
        w_neg: float,
        spatial_constraints: Sequence[SpatialConstraintSpec],
        text_map: dict[str, EncodedTextResult],
        w_spatial: float,
        require_spatial_satisfaction: bool,
        resolved_k: int,
        min_score: float | None,
        pool_limit: int,
        exact_candidate_scan: bool,
        limitations: list[str],
    ) -> tuple[list[CompositionalHit], int, bool, float, float, float, float, float | None]:
        # Candidate parent media determination
        if retrieval_domain == "image":
            all_parent_ids = set(media_img_map.keys())
        else:
            all_parent_ids = set(media_reg_map.keys()) | set(media_img_map.keys())

        if not all_parent_ids:
            return [], 0, True, 0.0, 0.0, 0.0, 0.0, None

        t_g = time.perf_counter()
        g_ms = 0.0
        r_ms = 0.0

        used_exact = exact_candidate_scan or len(all_parent_ids) <= pool_limit
        if used_exact:
            candidate_parents = sorted(all_parent_ids)
        else:
            cand_set: set[str] = set()
            if img_backend is not None and img_eligible_ids:
                g_hits = img_backend.search(
                    primary_query_vec, pool_limit, allowed_vector_ids=img_eligible_ids
                )
                g_map_rev = {vid: mid for mid, (vid, _a, _e) in media_img_map.items()}
                cand_set.update(g_map_rev[h.vector_id] for h in g_hits if h.vector_id in g_map_rev)
            g_ms = (time.perf_counter() - t_g) * 1000.0

            t_r = time.perf_counter()
            if retrieval_domain == "context" and reg_backend is not None and reg_eligible_ids:
                r_hits = reg_backend.search(
                    primary_query_vec, pool_limit * 2, allowed_vector_ids=reg_eligible_ids
                )
                r_map_rev = {item[0]: mid for mid, items in media_reg_map.items() for item in items}
                cand_set.update(r_map_rev[h.vector_id] for h in r_hits if h.vector_id in r_map_rev)
            r_ms = (time.perf_counter() - t_r) * 1000.0
            candidate_parents = sorted(cand_set)
            limitations.append(
                f"Candidate pool union limited evaluation to {len(candidate_parents)} unique "
                f"parent assets out of {len(all_parent_ids)} eligible; "
                "exact_candidate_scan=true disables bounding."
            )

        # Apply verified detector-class exclusions cleanly separated from soft negative concepts
        if clean_excl_classes and candidate_parents:
            excluded_parents = self.index_repo.find_media_ids_with_excluded_classes(
                candidate_parents, clean_excl_classes
            )
            if excluded_parents:
                candidate_parents = [m for m in candidate_parents if m not in excluded_parents]

        if not candidate_parents:
            return [], 0, used_exact, g_ms, r_ms, 0.0, 0.0, None

        t_g2 = time.perf_counter()
        g_vids = [media_img_map[mid][0] for mid in candidate_parents if mid in media_img_map]
        g_vecs = img_backend.get_vectors_by_ids(g_vids) if (img_backend and g_vids) else {}
        g_ms += (time.perf_counter() - t_g2) * 1000.0

        t_r2 = time.perf_counter()
        r_vids = [item[0] for mid in candidate_parents for item in media_reg_map.get(mid, [])]
        r_vecs = reg_backend.get_vectors_by_ids(r_vids) if (reg_backend and r_vids) else {}
        r_ms += (time.perf_counter() - t_r2) * 1000.0

        scaling_factor: float | None = None
        if strategy == "score_fusion" and ref_vec is not None and target_vec is not None:
            raw_norm_q = float(
                np.linalg.norm(
                    alpha * ref_vec.astype(np.float64) + beta * target_vec.astype(np.float64)
                )
            )
            scaling_factor = raw_norm_q if raw_norm_q > 0 else None

        memberships_map = self.index_repo.fetch_dataset_memberships_map(candidate_parents)
        thresholds = self._spatial_thresholds()
        spatial_eval_ms = 0.0
        t_meta = time.perf_counter()

        scored_hits: list[CompositionalHit] = []
        for mid in candidate_parents:
            asset: MediaAsset | None = None
            g_vec: np.ndarray | None = None
            g_vid: int | None = None
            if mid in media_img_map:
                vid, a_row, _emb = media_img_map[mid]
                if vid in g_vecs:
                    g_vid = vid
                    asset = a_row
                    g_vec = g_vecs[vid]

            reg_items: list[tuple[int, MediaRegion, np.ndarray]] = []
            for vid, reg_row, a_row, _reg_emb in media_reg_map.get(mid, []):
                if vid in r_vecs:
                    if asset is None:
                        asset = a_row
                    reg_items.append((vid, reg_row, r_vecs[vid]))

            if asset is None or (g_vec is None and not reg_items):
                continue

            # Base global & region scores + separate reference/text component diagnostics
            global_score: float | None = None
            img_sim: float | None = None
            txt_sim: float | None = None
            if g_vec is not None:
                if strategy == "score_fusion" and (ref_vec is not None or target_vec is not None):
                    fused_g, g_i_arr, g_t_arr, _ = compute_score_level_fusion(
                        ref_vec,
                        target_vec,
                        g_vec.reshape(1, -1),
                        alpha=alpha if ref_vec is not None else 0.0,
                        beta=beta if target_vec is not None else 0.0,
                    )
                    global_score = float(fused_g[0])
                    img_sim = round(float(g_i_arr[0]), 6) if g_i_arr is not None else None
                    txt_sim = round(float(g_t_arr[0]), 6) if g_t_arr is not None else None
                else:
                    global_score = float(np.clip(np.dot(g_vec, primary_query_vec), -1.0, 1.0))
                    if ref_vec is not None:
                        img_sim = round(float(np.clip(np.dot(g_vec, ref_vec), -1.0, 1.0)), 6)
                    if target_vec is not None:
                        txt_sim = round(float(np.clip(np.dot(g_vec, target_vec), -1.0, 1.0)), 6)

            region_score: float | None = None
            matched_regions_meta: list[dict[str, Any]] = []
            if reg_items:
                reg_scores_all: list[tuple[float, MediaRegion, float | None, float | None]] = []
                for _vid, reg_row, rv in reg_items:
                    if strategy == "score_fusion" and (
                        ref_vec is not None or target_vec is not None
                    ):
                        rs = float(
                            (alpha * float(np.dot(rv, ref_vec)) if ref_vec is not None else 0.0)
                            + (
                                beta * float(np.dot(rv, target_vec))
                                if target_vec is not None
                                else 0.0
                            )
                        )
                    else:
                        rs = float(np.clip(np.dot(rv, primary_query_vec), -1.0, 1.0))
                    ri = (
                        round(float(np.clip(np.dot(rv, ref_vec), -1.0, 1.0)), 6)
                        if ref_vec is not None
                        else None
                    )
                    rt = (
                        round(float(np.clip(np.dot(rv, target_vec), -1.0, 1.0)), 6)
                        if target_vec is not None
                        else None
                    )
                    reg_scores_all.append((rs, reg_row, ri, rt))

                reg_scores_all.sort(key=lambda item: (-item[0], item[1].id))
                best_rs, _best_reg, best_ri, best_rt = reg_scores_all[0]
                region_score = best_rs
                if img_sim is None and best_ri is not None:
                    img_sim = best_ri
                if txt_sim is None and best_rt is not None:
                    txt_sim = best_rt
                matched_regions_meta = [
                    {
                        "region_id": r_row.id,
                        "class_label": r_row.class_label,
                        "detector_confidence": r_row.confidence,
                        "bbox_xyxy": [r_row.x1, r_row.y1, r_row.x2, r_row.y2],
                        "normalized_bbox_xyxy": [
                            r_row.normalized_x1,
                            r_row.normalized_y1,
                            r_row.normalized_x2,
                            r_row.normalized_y2,
                        ],
                        "similarity_score": round(r_sc, 6),
                    }
                    for r_sc, r_row, _ri, _rt in reg_scores_all[:5]
                ]

            if retrieval_domain == "image":
                base_score = global_score if global_score is not None else 0.0
            elif global_score is not None and region_score is not None:
                denom = w_global + w_region
                base_score = (
                    (w_global * global_score + w_region * region_score) / denom
                    if denom > 0.0
                    else max(global_score, region_score)
                )
            elif global_score is not None:
                base_score = global_score
            else:
                base_score = region_score if region_score is not None else 0.0

            # Concept breakdown
            concept_ev: ConceptScoreEvidence | None = None
            pos_adj = 0.0
            neg_pen = 0.0
            if pos_concept_vecs or neg_concept_vecs:
                concept_ev = score_positive_negative_concepts(
                    g_vec,
                    [item[2] for item in reg_items],
                    positive_concepts=pos_concept_vecs,
                    negative_concepts=neg_concept_vecs,
                    global_weight=w_global,
                    region_weight=w_region,
                    negative_weight=w_neg,
                )
                pos_adj = concept_ev.positive_mean
                neg_pen = concept_ev.weighted_negative_penalty

            # Explicit spatial geometry evaluation across distinct candidate regions
            spatial_ev: list[SpatialPairResult] = []
            spatial_bonus = 0.0
            all_spatial_ok = True
            if spatial_constraints:
                t_sp = time.perf_counter()
                candidates_for_spatial = [
                    SpatialRegionCandidate(
                        region_id=r_row.id,
                        class_label=r_row.class_label,
                        detector_confidence=r_row.confidence,
                        normalized_bbox_xyxy=(
                            r_row.normalized_x1,
                            r_row.normalized_y1,
                            r_row.normalized_x2,
                            r_row.normalized_y2,
                        ),
                        embedding=rv,
                    )
                    for _vid, r_row, rv in reg_items
                ]
                satisfied_scores: list[float] = []
                for sc in spatial_constraints:
                    subj_clean = " ".join(sc.subject.strip().split())
                    obj_clean = " ".join(sc.object.strip().split())
                    pair_res = evaluate_spatial_constraint_on_regions(
                        candidates_for_spatial,
                        subject_query=subj_clean,
                        object_query=obj_clean,
                        relationship=sc.relationship,
                        subject_vector=text_map[subj_clean].embedding,
                        object_vector=text_map[obj_clean].embedding,
                        subject_class_filter=sc.subject_class_label,
                        object_class_filter=sc.object_class_label,
                        subject_class_hint=resolve_coco_label_hint(subj_clean),
                        object_class_hint=resolve_coco_label_hint(obj_clean),
                        require_exact_class_match=sc.require_exact_class_match,
                        min_role_clip_similarity=sc.min_role_similarity,
                        thresholds=thresholds,
                    )
                    spatial_ev.append(pair_res)
                    if pair_res.satisfied:
                        satisfied_scores.append(pair_res.pair_score)
                    else:
                        all_spatial_ok = False
                spatial_eval_ms += (time.perf_counter() - t_sp) * 1000.0

                if require_spatial_satisfaction and not all_spatial_ok:
                    continue
                if satisfied_scores:
                    spatial_bonus = round(
                        w_spatial * (sum(satisfied_scores) / float(len(spatial_constraints))),
                        6,
                    )

            final_score = round(base_score + pos_adj - neg_pen + spatial_bonus, 6)
            if min_score is not None and final_score < min_score:
                continue

            scored_hits.append(
                CompositionalHit(
                    rank=0,
                    parent_media_id=asset.id,
                    region_id=(
                        matched_regions_meta[0]["region_id"] if matched_regions_meta else None
                    ),
                    vector_id=g_vid,
                    image_similarity=img_sim,
                    text_similarity=txt_sim,
                    global_similarity=round(global_score, 6) if global_score is not None else None,
                    region_similarity=round(region_score, 6) if region_score is not None else None,
                    positive_concept_score=pos_adj,
                    negative_concept_penalty=neg_pen,
                    spatial_bonus=spatial_bonus,
                    final_score=final_score,
                    concepts=concept_ev,
                    spatial_evidence=spatial_ev,
                    all_spatial_satisfied=all_spatial_ok,
                    matched_regions=matched_regions_meta,
                    asset=asset,
                    dataset_memberships=memberships_map.get(asset.id, []),
                )
            )

        scored_hits.sort(
            key=lambda h: (
                -h.final_score,
                -(1 if h.all_spatial_satisfied else 0),
                h.parent_media_id,
            )
        )
        ranked = [
            CompositionalHit(**{**h.__dict__, "rank": rank_idx})
            for rank_idx, h in enumerate(scored_hits[:resolved_k], start=1)
        ]
        m_ms = (time.perf_counter() - t_meta) * 1000.0
        return (
            ranked,
            len(candidate_parents),
            used_exact,
            g_ms,
            r_ms,
            spatial_eval_ms,
            m_ms,
            scaling_factor,
        )

    # ------------------------------------------------------------------
    # Public Typed Entrypoints
    # ------------------------------------------------------------------
    def search_image_plus_text(
        self,
        *,
        media_id: str,
        target_text: str | None = None,
        source_description: str | None = None,
        strategy: str = "weighted_embedding",
        retrieval_domain: str = "image",
        image_weight: float | None = None,
        text_weight: float | None = None,
        text_diff_lambda: float | None = None,
        global_weight: float | None = None,
        region_weight: float | None = None,
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        exclude_class_labels: Sequence[str] = (),
        spatial_constraints: Sequence[SpatialConstraintSpec] = (),
        spatial_bonus_weight: float | None = None,
        require_spatial_satisfaction: bool = False,
        image_index_id: str | None = None,
        region_index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        exclude_reference_media: bool = True,
        generate_embedding_if_missing: bool = True,
        truncate: bool = False,
        allow_stale: bool = False,
        candidate_pool_size: int | None = None,
        exact_candidate_scan: bool = False,
        filters: ObjectSearchFilterParams | None = None,
    ) -> CompositionalSearchBundle:
        """Compose reference MediaAsset + target text / concepts / constraints."""
        return self._execute_compositional(
            strategy=strategy,
            retrieval_domain=retrieval_domain,
            media_id=media_id,
            target_text=target_text,
            source_description=source_description,
            image_weight=image_weight,
            text_weight=text_weight,
            text_diff_lambda=text_diff_lambda,
            global_weight=global_weight,
            region_weight=region_weight,
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            negative_weight=negative_weight,
            exclude_class_labels=exclude_class_labels,
            spatial_constraints=spatial_constraints,
            spatial_bonus_weight=spatial_bonus_weight,
            require_spatial_satisfaction=require_spatial_satisfaction,
            image_index_id=image_index_id,
            region_index_id=region_index_id,
            top_k=top_k,
            min_score=min_score,
            exclude_reference_media=exclude_reference_media,
            generate_embedding_if_missing=generate_embedding_if_missing,
            truncate=truncate,
            allow_stale=allow_stale,
            candidate_pool_size=candidate_pool_size,
            exact_candidate_scan=exact_candidate_scan,
            filters=filters,
        )

    def search_region_plus_text(
        self,
        *,
        region_id: str,
        target_text: str | None = None,
        source_description: str | None = None,
        strategy: str = "weighted_embedding",
        retrieval_domain: str = "region",
        image_weight: float | None = None,
        text_weight: float | None = None,
        text_diff_lambda: float | None = None,
        global_weight: float | None = None,
        region_weight: float | None = None,
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        exclude_class_labels: Sequence[str] = (),
        spatial_constraints: Sequence[SpatialConstraintSpec] = (),
        spatial_bonus_weight: float | None = None,
        require_spatial_satisfaction: bool = False,
        image_index_id: str | None = None,
        region_index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        exclude_query_region: bool = True,
        exclude_parent_media: bool = False,
        generate_embedding_if_missing: bool = True,
        truncate: bool = False,
        allow_stale: bool = False,
        candidate_pool_size: int | None = None,
        exact_candidate_scan: bool = False,
        filters: ObjectSearchFilterParams | None = None,
    ) -> CompositionalSearchBundle:
        """Compose reference MediaRegion + text modification across region or context domains."""
        return self._execute_compositional(
            strategy=strategy,
            retrieval_domain=retrieval_domain,
            region_id=region_id,
            target_text=target_text,
            source_description=source_description,
            image_weight=image_weight,
            text_weight=text_weight,
            text_diff_lambda=text_diff_lambda,
            global_weight=global_weight,
            region_weight=region_weight,
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            negative_weight=negative_weight,
            exclude_class_labels=exclude_class_labels,
            spatial_constraints=spatial_constraints,
            spatial_bonus_weight=spatial_bonus_weight,
            require_spatial_satisfaction=require_spatial_satisfaction,
            image_index_id=image_index_id,
            region_index_id=region_index_id,
            top_k=top_k,
            min_score=min_score,
            exclude_reference_media=exclude_parent_media,
            exclude_query_region=exclude_query_region,
            generate_embedding_if_missing=generate_embedding_if_missing,
            truncate=truncate,
            allow_stale=allow_stale,
            candidate_pool_size=candidate_pool_size,
            exact_candidate_scan=exact_candidate_scan,
            filters=filters,
        )

    def search_uploaded_image_plus_text(
        self,
        *,
        image_path: Path,
        original_filename: str,
        declared_mime: str | None = None,
        crop_box: tuple[float, float, float, float] | None = None,
        target_text: str | None = None,
        source_description: str | None = None,
        strategy: str = "weighted_embedding",
        retrieval_domain: str = "image",
        image_weight: float | None = None,
        text_weight: float | None = None,
        text_diff_lambda: float | None = None,
        global_weight: float | None = None,
        region_weight: float | None = None,
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        exclude_class_labels: Sequence[str] = (),
        spatial_constraints: Sequence[SpatialConstraintSpec] = (),
        spatial_bonus_weight: float | None = None,
        require_spatial_satisfaction: bool = False,
        image_index_id: str | None = None,
        region_index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        truncate: bool = False,
        allow_stale: bool = False,
        candidate_pool_size: int | None = None,
        exact_candidate_scan: bool = False,
        filters: ObjectSearchFilterParams | None = None,
    ) -> CompositionalSearchBundle:
        """Compose temporary uploaded query image (or crop) with text without DB persistence."""
        return self._execute_compositional(
            strategy=strategy,
            retrieval_domain=retrieval_domain,
            local_image_path=image_path,
            original_filename=original_filename,
            declared_mime=declared_mime,
            crop_box=crop_box,
            target_text=target_text,
            source_description=source_description,
            image_weight=image_weight,
            text_weight=text_weight,
            text_diff_lambda=text_diff_lambda,
            global_weight=global_weight,
            region_weight=region_weight,
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            negative_weight=negative_weight,
            exclude_class_labels=exclude_class_labels,
            spatial_constraints=spatial_constraints,
            spatial_bonus_weight=spatial_bonus_weight,
            require_spatial_satisfaction=require_spatial_satisfaction,
            image_index_id=image_index_id,
            region_index_id=region_index_id,
            top_k=top_k,
            min_score=min_score,
            truncate=truncate,
            allow_stale=allow_stale,
            candidate_pool_size=candidate_pool_size,
            exact_candidate_scan=exact_candidate_scan,
            filters=filters,
        )

    def search_concepts(
        self,
        *,
        query: str | None = None,
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        exclude_class_labels: Sequence[str] = (),
        retrieval_domain: str = "context",
        global_weight: float | None = None,
        region_weight: float | None = None,
        spatial_constraints: Sequence[SpatialConstraintSpec] = (),
        spatial_bonus_weight: float | None = None,
        require_spatial_satisfaction: bool = False,
        image_index_id: str | None = None,
        region_index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        truncate: bool = False,
        allow_stale: bool = False,
        candidate_pool_size: int | None = None,
        exact_candidate_scan: bool = False,
        filters: ObjectSearchFilterParams | None = None,
    ) -> CompositionalSearchBundle:
        """Multi-concept positive/negative and context-aware global+region ranking."""
        return self._execute_compositional(
            strategy="context_aware",
            retrieval_domain=retrieval_domain,
            target_text=query,
            global_weight=global_weight,
            region_weight=region_weight,
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            negative_weight=negative_weight,
            exclude_class_labels=exclude_class_labels,
            spatial_constraints=spatial_constraints,
            spatial_bonus_weight=spatial_bonus_weight,
            require_spatial_satisfaction=require_spatial_satisfaction,
            image_index_id=image_index_id,
            region_index_id=region_index_id,
            top_k=top_k,
            min_score=min_score,
            truncate=truncate,
            allow_stale=allow_stale,
            candidate_pool_size=candidate_pool_size,
            exact_candidate_scan=exact_candidate_scan,
            filters=filters,
        )

    def search_spatial(
        self,
        *,
        query: str | None = None,
        constraints: Sequence[SpatialConstraintSpec] = (),
        auto_parse_query: bool = True,
        retrieval_domain: str = "context",
        positive_concepts: Sequence[str] = (),
        negative_concepts: Sequence[str] = (),
        negative_weight: float | None = None,
        exclude_class_labels: Sequence[str] = (),
        global_weight: float | None = None,
        region_weight: float | None = None,
        spatial_bonus_weight: float | None = None,
        require_spatial_satisfaction: bool = False,
        image_index_id: str | None = None,
        region_index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        truncate: bool = False,
        allow_stale: bool = False,
        candidate_pool_size: int | None = None,
        exact_candidate_scan: bool = False,
        filters: ObjectSearchFilterParams | None = None,
    ) -> CompositionalSearchBundle:
        """Evaluate explicit or deterministically parsed 2D spatial relationships over regions."""
        resolved_constraints = list(constraints)
        parsed_ok = False
        parse_msg: str | None = None

        if not resolved_constraints and query and auto_parse_query:
            parsed = parse_spatial_query(query)
            parsed_ok = parsed.parsed
            parse_msg = parsed.limitations
            if parsed.parsed:
                resolved_constraints = [
                    SpatialConstraintSpec(
                        subject=c.subject,
                        relationship=c.relationship,
                        object=c.object,
                        subject_class_label=c.subject_class_hint,
                        object_class_label=c.object_class_hint,
                    )
                    for c in parsed.constraints
                ]
        elif query and not resolved_constraints and not auto_parse_query:
            parse_msg = (
                "Automatic spatial NL parsing disabled; executing semantic retrieval without "
                "fabricated geometric constraints."
            )

        return self._execute_compositional(
            strategy="spatial" if resolved_constraints else "context_aware",
            retrieval_domain=retrieval_domain,
            target_text=query,
            global_weight=global_weight,
            region_weight=region_weight,
            positive_concepts=positive_concepts,
            negative_concepts=negative_concepts,
            negative_weight=negative_weight,
            exclude_class_labels=exclude_class_labels,
            spatial_constraints=resolved_constraints,
            spatial_bonus_weight=spatial_bonus_weight,
            require_spatial_satisfaction=require_spatial_satisfaction,
            parsed_spatial_query=parsed_ok,
            parse_limitations=parse_msg,
            image_index_id=image_index_id,
            region_index_id=region_index_id,
            top_k=top_k,
            min_score=min_score,
            truncate=truncate,
            allow_stale=allow_stale,
            candidate_pool_size=candidate_pool_size,
            exact_candidate_scan=exact_candidate_scan,
            filters=filters,
        )
