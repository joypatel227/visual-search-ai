"""Semantic visual search workflows: text-to-image, image-to-image, and query upload."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import IndexNotReadyError, NotFoundError, ValidationAppError
from backend.app.core.storage import StoragePaths
from backend.app.database.models import VectorIndex
from backend.app.modules.detection.service import DetectionAndRegionService
from backend.app.modules.embeddings.service import EmbeddingService
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.media.storage_service import AsyncReadableUpload, LocalMediaStorageService
from backend.app.modules.media.validation import validate_image_file, validate_precheck_metadata
from backend.app.modules.search.index_service import VectorIndexService
from backend.app.modules.search.repository import IndexRepository
from ml.detection.boxes import BoundingBoxValidationError, clip_and_validate_box
from ml.detection.regions import extract_region_from_image
from ml.detection.registry import DetectorRegistry
from ml.encoders.registry import EncoderRegistry
from ml.preprocessing.image import decode_and_verify_image
from ml.retrieval.base import VectorHit
from ml.retrieval.factory import LoadedIndexRegistry
from ml.retrieval.validation import validate_vectors_for_index


@dataclass(frozen=True)
class SearchFilterParams:
    """Validated metadata filter criteria for exact vector search."""

    dataset_id: str | None = None
    split: str | None = None
    media_type: str | None = None
    image_format: str | None = None
    source_type: str | None = None
    min_width: int | None = None
    max_width: int | None = None
    min_height: int | None = None
    max_height: int | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None

    def has_any(self) -> bool:
        return any(
            getattr(self, field_name) is not None
            for field_name in (
                "dataset_id",
                "split",
                "media_type",
                "image_format",
                "source_type",
                "min_width",
                "max_width",
                "min_height",
                "max_height",
                "created_after",
                "created_before",
            )
        )

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for field_name in (
            "dataset_id",
            "split",
            "media_type",
            "image_format",
            "source_type",
            "min_width",
            "max_width",
            "min_height",
            "max_height",
            "created_after",
            "created_before",
        ):
            val = getattr(self, field_name)
            if val is not None:
                out[field_name] = val.isoformat() if isinstance(val, datetime) else val
        return out


@dataclass(frozen=True)
class SearchHitItem:
    """Ranked semantic search hit enriched with safe media metadata."""

    rank: int
    vector_id: int
    media_id: str
    embedding_id: str
    similarity_score: float
    width: int
    height: int
    mime_type: str
    file_extension: str
    original_filename: str
    source_type: str
    content_url: str
    thumbnail_url: str | None
    dataset_memberships: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class SearchResultBundle:
    """Complete ranked search response with model, index, truncation, and timing metadata."""

    query_type: str
    index: VectorIndex
    hits: list[SearchHitItem]
    requested_top_k: int
    applied_filters: dict[str, Any]
    exact_filtering: bool
    index_stale: bool
    truncation_info: dict[str, Any] | None
    query_encode_ms: float
    vector_search_ms: float
    metadata_resolve_ms: float
    total_ms: float


@dataclass(frozen=True)
class ObjectSearchFilterParams(SearchFilterParams):
    """Metadata filters spanning both object-region attributes and parent media metadata."""

    class_label: str | None = None
    min_confidence: float | None = None
    min_area_pixels: float | None = None
    region_type: str | None = None

    def has_any(self) -> bool:
        return super().has_any() or any(
            getattr(self, field_name) is not None
            for field_name in ("class_label", "min_confidence", "min_area_pixels", "region_type")
        )

    def as_dict(self) -> dict[str, Any]:
        out = super().as_dict()
        for field_name in ("class_label", "min_confidence", "min_area_pixels", "region_type"):
            val = getattr(self, field_name)
            if val is not None:
                out[field_name] = val
        return out


@dataclass(frozen=True)
class ObjectSearchHitItem:
    """Single ranked object-region semantic search match."""

    rank: int
    vector_id: int
    region_id: str
    parent_media_id: str
    embedding_id: str
    region_type: str
    class_id: int | None
    class_label: str
    detector_confidence: float | None
    bbox_xyxy: tuple[float, float, float, float]
    normalized_bbox_xyxy: tuple[float, float, float, float]
    area_pixels: float
    source_width: int
    source_height: int
    similarity_score: float
    mime_type: str
    file_extension: str
    original_filename: str
    content_url: str
    thumbnail_url: str | None
    dataset_memberships: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class GroupedParentImageHit:
    """Parent image aggregated from matching regions ranked by highest region similarity."""

    rank: int
    parent_media_id: str
    max_similarity_score: float
    matched_region_count: int
    best_region: ObjectSearchHitItem
    matched_regions: list[ObjectSearchHitItem]
    source_width: int
    source_height: int
    mime_type: str
    file_extension: str
    original_filename: str
    content_url: str
    thumbnail_url: str | None
    dataset_memberships: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class ObjectSearchResultBundle:
    """Structured object-level search output supporting region or parent-grouped modes."""

    query_type: str
    index: VectorIndex
    grouping_mode: str
    top_k_target: str
    requested_top_k: int
    region_hits: list[ObjectSearchHitItem]
    grouped_hits: list[GroupedParentImageHit]
    applied_filters: dict[str, Any]
    exact_filtering: bool
    index_stale: bool
    truncation_info: dict[str, Any] | None
    query_encode_ms: float
    vector_search_ms: float
    metadata_resolve_ms: float
    total_ms: float


class SemanticSearchService:
    """Coordinates query encoding, exact nearest-neighbor retrieval, and metadata resolution."""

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
        self.media_storage = LocalMediaStorageService(storage_paths)

    def _validate_top_k_and_threshold(
        self,
        top_k: int | None,
        min_score: float | None,
    ) -> int:
        resolved_k = self.settings.default_top_k if top_k is None else top_k
        if resolved_k < 1 or resolved_k > self.settings.max_top_k:
            raise ValidationAppError(f"top_k must be between 1 and {self.settings.max_top_k}.")
        if min_score is not None and (min_score < -1.0 or min_score > 1.0):
            raise ValidationAppError("min_score must be within [-1.0, 1.0].")
        return resolved_k

    def _resolve_target_index(
        self,
        *,
        index_domain: str = "image",
        index_id: str | None = None,
        dataset_id: str | None = None,
        allow_stale: bool = False,
    ) -> VectorIndex:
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
                raise IndexNotReadyError(
                    f"No '{index_domain}' vector index has been created yet. "
                    "Create and build a compatible index first."
                )
            ready_candidates = [c for c in candidates if c.status == "ready"]
            if ready_candidates:
                row = ready_candidates[0]
            elif allow_stale:
                stale_candidates = [c for c in candidates if c.status == "stale"]
                row = stale_candidates[0] if stale_candidates else candidates[0]
            else:
                row = candidates[0]

        if row.status == "stale" and not allow_stale:
            raise IndexNotReadyError(
                f"Vector index '{row.index_name}' is stale; run sync or rebuild first.",
                details={"index_id": row.id, "status": row.status},
            )
        if row.status not in {"ready", "stale"}:
            raise IndexNotReadyError(
                f"Vector index '{row.index_name}' is not ready (status='{row.status}').",
                details={"index_id": row.id, "status": row.status},
            )
        return row

    def _execute_vector_search(
        self,
        *,
        query_type: str,
        query_vector: np.ndarray,
        index_row: VectorIndex,
        top_k: int,
        min_score: float | None,
        filters: SearchFilterParams,
        exclude_media_id: str | None,
        allow_stale: bool,
        truncation_info: dict[str, Any] | None,
        query_encode_ms: float,
        started_total: float,
    ) -> SearchResultBundle:
        backend = self.index_service.load_active_backend(index_row, allow_stale=allow_stale)
        validated_query = validate_vectors_for_index(
            query_vector,
            expected_dim=index_row.embedding_dimension,
            allow_batch=False,
        )

        # Always compute exact eligible IDs when filtering, excluding query media,
        # dataset-scoped, or querying a stale index so deleted/invalid rows never leak.
        use_eligible_set = (
            filters.has_any()
            or exclude_media_id is not None
            or index_row.dataset_id is not None
            or index_row.status == "stale"
        )

        t_search_start = time.perf_counter()
        if use_eligible_set:
            eligible_ids = self.index_repo.find_eligible_vector_ids(
                index_row.id,
                index_dataset_id=index_row.dataset_id,
                dataset_id=filters.dataset_id,
                split=filters.split,
                media_type=filters.media_type,
                image_format=filters.image_format,
                source_type=filters.source_type,
                min_width=filters.min_width,
                max_width=filters.max_width,
                min_height=filters.min_height,
                max_height=filters.max_height,
                created_after=filters.created_after,
                created_before=filters.created_before,
                exclude_media_id=exclude_media_id,
            )
            raw_hits: list[VectorHit] = backend.search(
                validated_query,
                top_k,
                allowed_vector_ids=eligible_ids,
                min_score=min_score,
            )
        else:
            raw_hits = backend.search(
                validated_query,
                top_k,
                min_score=min_score,
            )
        vector_search_ms = round((time.perf_counter() - t_search_start) * 1000.0, 3)

        t_meta_start = time.perf_counter()
        hit_ids = [h.vector_id for h in raw_hits]
        resolved_map = self.index_repo.get_entries_by_vector_ids(index_row.id, hit_ids)
        media_ids = [
            resolved_map[h.vector_id][1].id for h in raw_hits if h.vector_id in resolved_map
        ]
        memberships_map = self.index_repo.fetch_dataset_memberships_map(media_ids)

        hits: list[SearchHitItem] = []
        for hit in raw_hits:
            resolved = resolved_map.get(hit.vector_id)
            if resolved is None:
                continue
            _entry, asset, emb = resolved
            if exclude_media_id is not None and asset.id == exclude_media_id:
                continue
            hits.append(
                SearchHitItem(
                    rank=len(hits) + 1,
                    vector_id=hit.vector_id,
                    media_id=asset.id,
                    embedding_id=emb.id,
                    similarity_score=round(hit.score, 6),
                    width=asset.width,
                    height=asset.height,
                    mime_type=asset.mime_type,
                    file_extension=asset.file_extension,
                    original_filename=asset.original_filename,
                    source_type=asset.source_type,
                    content_url=f"/v1/media/{asset.id}/content",
                    thumbnail_url=(
                        f"/v1/media/{asset.id}/thumbnail" if asset.thumbnail_path else None
                    ),
                    dataset_memberships=memberships_map.get(asset.id, []),
                )
            )

        metadata_resolve_ms = round((time.perf_counter() - t_meta_start) * 1000.0, 3)
        total_ms = round((time.perf_counter() - started_total) * 1000.0, 3)

        return SearchResultBundle(
            query_type=query_type,
            index=index_row,
            hits=hits,
            requested_top_k=top_k,
            applied_filters=filters.as_dict(),
            exact_filtering=True,
            index_stale=(index_row.status == "stale"),
            truncation_info=truncation_info,
            query_encode_ms=round(query_encode_ms, 3),
            vector_search_ms=vector_search_ms,
            metadata_resolve_ms=metadata_resolve_ms,
            total_ms=total_ms,
        )

    def search_by_text(
        self,
        *,
        query: str,
        index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        truncate: bool = False,
        filters: SearchFilterParams | None = None,
        allow_stale: bool = False,
    ) -> SearchResultBundle:
        """Encode natural language query via index's model and retrieve Top-K matches."""
        started = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or SearchFilterParams()
        index_row = self._resolve_target_index(
            index_id=index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
        )

        encoder, _model = self.emb_service.get_or_load_encoder(model_id=index_row.model_id)
        encoded = encoder.encode_text(
            query,
            truncate=truncate,
            max_characters=self.settings.max_text_characters,
        )
        truncation_info = {
            "original_token_count": encoded.original_token_count,
            "used_token_count": encoded.used_token_count,
            "max_context_tokens": encoded.max_context_tokens,
            "was_truncated": encoded.was_truncated,
        }

        return self._execute_vector_search(
            query_type="text_to_image",
            query_vector=encoded.embedding,
            index_row=index_row,
            top_k=resolved_k,
            min_score=min_score,
            filters=active_filters,
            exclude_media_id=None,
            allow_stale=allow_stale,
            truncation_info=truncation_info,
            query_encode_ms=encoded.inference_ms,
            started_total=started,
        )

    def search_by_media_id(
        self,
        *,
        media_id: str,
        index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        exclude_query_media: bool = True,
        generate_embedding_if_missing: bool = True,
        filters: SearchFilterParams | None = None,
        allow_stale: bool = False,
    ) -> SearchResultBundle:
        """Retrieve visually/semantically similar images for an existing MediaAsset."""
        started = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or SearchFilterParams()

        asset = self.media_repo.get_media_by_id(media_id)
        if asset is None:
            raise NotFoundError("Query media asset not found.")
        self.emb_service.resolve_media_image_path(asset)

        index_row = self._resolve_target_index(
            index_id=index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
        )

        existing = self.emb_service.repo.get_embedding_by_asset_and_model(
            asset.id,
            index_row.model_id,
        )
        if existing is not None and self.emb_service.is_embedding_valid(
            existing, asset, index_row.model
        ):
            t_vec = time.perf_counter()
            query_vec = self.emb_service.load_persisted_vector(existing)
            encode_ms = (time.perf_counter() - t_vec) * 1000.0
        elif generate_embedding_if_missing:
            enc_res = self.emb_service.encode_media_asset(
                asset.id,
                model_id=index_row.model_id,
                return_vector=True,
            )
            assert enc_res.vector is not None
            query_vec = enc_res.vector
            encode_ms = enc_res.inference_ms
        else:
            raise ValidationAppError(
                "Query media asset does not have a valid embedding for the target index model."
            )

        return self._execute_vector_search(
            query_type="image_to_image",
            query_vector=query_vec,
            index_row=index_row,
            top_k=resolved_k,
            min_score=min_score,
            filters=active_filters,
            exclude_media_id=asset.id if exclude_query_media else None,
            allow_stale=allow_stale,
            truncation_info=None,
            query_encode_ms=encode_ms,
            started_total=started,
        )

    def search_by_local_query_image(
        self,
        *,
        image_path: Path,
        original_filename: str,
        declared_mime: str | None = None,
        index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        filters: SearchFilterParams | None = None,
        allow_stale: bool = False,
    ) -> SearchResultBundle:
        """Validate and search using a temporary local query image without saving to library."""
        started = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or SearchFilterParams()

        validate_image_file(
            image_path,
            original_filename=original_filename,
            declared_mime=declared_mime,
            max_size_bytes=self.settings.max_upload_size_bytes,
            max_pixels=self.settings.max_image_pixels,
            max_dimension=self.settings.max_image_dimension,
        )

        index_row = self._resolve_target_index(
            index_id=index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
        )
        encoder, _model = self.emb_service.get_or_load_encoder(model_id=index_row.model_id)
        encoded = encoder.encode_image(image_path)

        return self._execute_vector_search(
            query_type="upload_image_search",
            query_vector=encoded.embedding,
            index_row=index_row,
            top_k=resolved_k,
            min_score=min_score,
            filters=active_filters,
            exclude_media_id=None,
            allow_stale=allow_stale,
            truncation_info=None,
            query_encode_ms=encoded.inference_ms,
            started_total=started,
        )

    async def stage_uploaded_query_image(
        self,
        upload_file: AsyncReadableUpload,
        *,
        filename: str | None,
        content_type: str | None,
    ) -> tuple[Path, str]:
        """Validate upload prechecks and stream temporary query image safely."""
        safe_name, _ext, _fmt = validate_precheck_metadata(filename, declared_mime=content_type)
        temp_path, _sha, _size = await self.media_storage.stream_upload_to_temp(
            upload_file,
            max_bytes=self.settings.max_upload_size_bytes,
            chunk_size=self.settings.upload_stream_chunk_bytes,
        )
        return temp_path, safe_name

    # ------------------------------------------------------------------
    # Object-Level & Region-Level Semantic Retrieval (Phase 05)
    # ------------------------------------------------------------------
    def _execute_region_search(
        self,
        *,
        query_type: str,
        query_vector: np.ndarray,
        index_row: VectorIndex,
        top_k: int,
        min_score: float | None,
        filters: ObjectSearchFilterParams,
        group_by_parent_image: bool,
        exclude_region_id: str | None,
        exclude_media_id: str | None,
        allow_stale: bool,
        truncation_info: dict[str, Any] | None,
        query_encode_ms: float,
        started_total: float,
    ) -> ObjectSearchResultBundle:
        backend = self.index_service.load_active_backend(index_row, allow_stale=allow_stale)
        validated_query = validate_vectors_for_index(
            query_vector,
            expected_dim=index_row.embedding_dimension,
            allow_batch=False,
        )

        # Always compute exact eligible IDs when filtering, grouping by parent image,
        # excluding query region/media, dataset-scoped, or querying a stale index.
        use_eligible_set = (
            filters.has_any()
            or group_by_parent_image
            or exclude_region_id is not None
            or exclude_media_id is not None
            or index_row.dataset_id is not None
            or index_row.status == "stale"
        )

        t_search_start = time.perf_counter()
        if use_eligible_set:
            eligible_ids = self.index_repo.find_eligible_region_vector_ids(
                index_row.id,
                index_dataset_id=index_row.dataset_id,
                dataset_id=filters.dataset_id,
                split=filters.split,
                media_type=filters.media_type,
                image_format=filters.image_format,
                source_type=filters.source_type,
                min_width=filters.min_width,
                max_width=filters.max_width,
                min_height=filters.min_height,
                max_height=filters.max_height,
                created_after=filters.created_after,
                created_before=filters.created_before,
                class_label=filters.class_label,
                min_confidence=filters.min_confidence,
                min_area_pixels=filters.min_area_pixels,
                region_type=filters.region_type,
                exclude_region_id=exclude_region_id,
                exclude_media_id=exclude_media_id,
            )
            # When grouping by parent image, evaluate all eligible candidates so Top-K
            # counts unique parent images cleanly without discarding later parent matches.
            search_k = max(len(eligible_ids), top_k) if group_by_parent_image else top_k
            raw_hits: list[VectorHit] = backend.search(
                validated_query,
                search_k,
                allowed_vector_ids=eligible_ids,
                min_score=min_score,
            )
        else:
            raw_hits = backend.search(
                validated_query,
                top_k,
                min_score=min_score,
            )
        vector_search_ms = round((time.perf_counter() - t_search_start) * 1000.0, 3)

        t_meta_start = time.perf_counter()
        hit_ids = [h.vector_id for h in raw_hits]
        resolved_map = self.index_repo.get_region_entries_by_vector_ids(index_row.id, hit_ids)
        media_ids = [
            resolved_map[h.vector_id][2].id for h in raw_hits if h.vector_id in resolved_map
        ]
        memberships_map = self.index_repo.fetch_dataset_memberships_map(media_ids)

        region_hits: list[ObjectSearchHitItem] = []
        for hit in raw_hits:
            resolved = resolved_map.get(hit.vector_id)
            if resolved is None:
                continue
            _entry, region, asset, reg_emb = resolved
            if exclude_region_id is not None and region.id == exclude_region_id:
                continue
            if exclude_media_id is not None and asset.id == exclude_media_id:
                continue
            region_hits.append(
                ObjectSearchHitItem(
                    rank=len(region_hits) + 1,
                    vector_id=hit.vector_id,
                    region_id=region.id,
                    parent_media_id=asset.id,
                    embedding_id=reg_emb.id,
                    region_type=region.region_type,
                    class_id=region.class_id,
                    class_label=region.class_label,
                    detector_confidence=(
                        round(float(region.confidence), 6)
                        if region.confidence is not None
                        else None
                    ),
                    bbox_xyxy=(region.x1, region.y1, region.x2, region.y2),
                    normalized_bbox_xyxy=(
                        region.normalized_x1,
                        region.normalized_y1,
                        region.normalized_x2,
                        region.normalized_y2,
                    ),
                    area_pixels=region.area_pixels,
                    source_width=region.source_width,
                    source_height=region.source_height,
                    similarity_score=round(hit.score, 6),
                    mime_type=asset.mime_type,
                    file_extension=asset.file_extension,
                    original_filename=asset.original_filename,
                    content_url=f"/v1/media/{asset.id}/content",
                    thumbnail_url=(
                        f"/v1/media/{asset.id}/thumbnail" if asset.thumbnail_path else None
                    ),
                    dataset_memberships=memberships_map.get(asset.id, []),
                )
            )

        grouped_hits: list[GroupedParentImageHit] = []
        if group_by_parent_image:
            by_parent: dict[str, list[ObjectSearchHitItem]] = {}
            for item in region_hits:
                by_parent.setdefault(item.parent_media_id, []).append(item)

            ranked_parents = sorted(
                by_parent.items(),
                key=lambda kv: (
                    -kv[1][0].similarity_score,
                    -len(kv[1]),
                    kv[0],
                ),
            )[:top_k]

            for rank_idx, (parent_id, items) in enumerate(ranked_parents, start=1):
                best = items[0]
                grouped_hits.append(
                    GroupedParentImageHit(
                        rank=rank_idx,
                        parent_media_id=parent_id,
                        max_similarity_score=best.similarity_score,
                        matched_region_count=len(items),
                        best_region=best,
                        matched_regions=items,
                        source_width=best.source_width,
                        source_height=best.source_height,
                        mime_type=best.mime_type,
                        file_extension=best.file_extension,
                        original_filename=best.original_filename,
                        content_url=best.content_url,
                        thumbnail_url=best.thumbnail_url,
                        dataset_memberships=best.dataset_memberships,
                    )
                )
            region_hits_out: list[ObjectSearchHitItem] = []
        else:
            region_hits_out = region_hits[:top_k]

        metadata_resolve_ms = round((time.perf_counter() - t_meta_start) * 1000.0, 3)
        total_ms = round((time.perf_counter() - started_total) * 1000.0, 3)

        return ObjectSearchResultBundle(
            query_type=query_type,
            index=index_row,
            grouping_mode="parent_image" if group_by_parent_image else "region",
            top_k_target="parent_images" if group_by_parent_image else "regions",
            requested_top_k=top_k,
            region_hits=region_hits_out,
            grouped_hits=grouped_hits,
            applied_filters=filters.as_dict(),
            exact_filtering=True,
            index_stale=(index_row.status == "stale"),
            truncation_info=truncation_info,
            query_encode_ms=round(query_encode_ms, 3),
            vector_search_ms=vector_search_ms,
            metadata_resolve_ms=metadata_resolve_ms,
            total_ms=total_ms,
        )

    def search_objects_by_text(
        self,
        *,
        query: str,
        index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        truncate: bool = False,
        group_by_parent_image: bool = False,
        filters: ObjectSearchFilterParams | None = None,
        allow_stale: bool = False,
    ) -> ObjectSearchResultBundle:
        """Encode natural-language object query and retrieve matching regions or parent images."""
        started = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or ObjectSearchFilterParams()
        index_row = self._resolve_target_index(
            index_domain="region",
            index_id=index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
        )

        encoder, _model = self.emb_service.get_or_load_encoder(model_id=index_row.model_id)
        encoded = encoder.encode_text(
            query,
            truncate=truncate,
            max_characters=self.settings.max_text_characters,
        )
        truncation_info = {
            "original_token_count": encoded.original_token_count,
            "used_token_count": encoded.used_token_count,
            "max_context_tokens": encoded.max_context_tokens,
            "was_truncated": encoded.was_truncated,
        }
        return self._execute_region_search(
            query_type="text_to_object_region",
            query_vector=encoded.embedding,
            index_row=index_row,
            top_k=resolved_k,
            min_score=min_score,
            filters=active_filters,
            group_by_parent_image=group_by_parent_image,
            exclude_region_id=None,
            exclude_media_id=None,
            allow_stale=allow_stale,
            truncation_info=truncation_info,
            query_encode_ms=encoded.inference_ms,
            started_total=started,
        )

    def search_objects_by_region_id(
        self,
        *,
        region_id: str,
        index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        group_by_parent_image: bool = False,
        exclude_query_region: bool = True,
        exclude_parent_media: bool = False,
        generate_embedding_if_missing: bool = True,
        filters: ObjectSearchFilterParams | None = None,
        allow_stale: bool = False,
    ) -> ObjectSearchResultBundle:
        """Retrieve semantically similar regions using an existing MediaRegion as query."""
        started = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or ObjectSearchFilterParams()

        if self.detector_registry is None:
            raise ValidationAppError("DetectorRegistry is required for region query encoding.")

        region_service = DetectionAndRegionService(
            self.session,
            self.settings,
            self.storage_paths,
            self.detector_registry,
            self.encoder_registry,
        )
        region = region_service.get_region(region_id)
        asset = region.parent_media_asset
        self.emb_service.resolve_media_image_path(asset)

        index_row = self._resolve_target_index(
            index_domain="region",
            index_id=index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
        )

        existing = region_service.repo.get_region_embedding_by_region_and_model(
            region.id,
            index_row.model_id,
        )
        if existing is not None and region_service.is_region_embedding_valid(
            existing, region, asset, index_row.model
        ):
            t_vec = time.perf_counter()
            query_vec = region_service.load_persisted_region_vector(existing)
            encode_ms = (time.perf_counter() - t_vec) * 1000.0
        elif generate_embedding_if_missing:
            enc_res = region_service.encode_region(
                region.id,
                model_id=index_row.model_id,
                return_vector=True,
            )
            assert enc_res.vector is not None
            query_vec = enc_res.vector
            encode_ms = enc_res.inference_ms
        else:
            raise ValidationAppError(
                "Query region does not have a valid embedding for the target region index model."
            )

        return self._execute_region_search(
            query_type="region_to_region",
            query_vector=query_vec,
            index_row=index_row,
            top_k=resolved_k,
            min_score=min_score,
            filters=active_filters,
            group_by_parent_image=group_by_parent_image,
            exclude_region_id=region.id if exclude_query_region else None,
            exclude_media_id=asset.id if exclude_parent_media else None,
            allow_stale=allow_stale,
            truncation_info=None,
            query_encode_ms=encode_ms,
            started_total=started,
        )

    def search_objects_by_local_query_image(
        self,
        *,
        image_path: Path,
        original_filename: str,
        declared_mime: str | None = None,
        crop_box: tuple[float, float, float, float] | None = None,
        index_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        group_by_parent_image: bool = False,
        filters: ObjectSearchFilterParams | None = None,
        allow_stale: bool = False,
    ) -> ObjectSearchResultBundle:
        """Search object-region index using an uploaded image or explicit pixel crop."""
        started = time.perf_counter()
        resolved_k = self._validate_top_k_and_threshold(top_k, min_score)
        active_filters = filters or ObjectSearchFilterParams()

        validate_image_file(
            image_path,
            original_filename=original_filename,
            declared_mime=declared_mime,
            max_size_bytes=self.settings.max_upload_size_bytes,
            max_pixels=self.settings.max_image_pixels,
            max_dimension=self.settings.max_image_dimension,
        )

        index_row = self._resolve_target_index(
            index_domain="region",
            index_id=index_id,
            dataset_id=active_filters.dataset_id,
            allow_stale=allow_stale,
        )
        encoder, _model = self.emb_service.get_or_load_encoder(model_id=index_row.model_id)

        if crop_box is None:
            encoded = encoder.encode_image(image_path)
            query_vec = encoded.embedding
            encode_ms = encoded.inference_ms
        else:
            decoded, _meta = decode_and_verify_image(
                image_path,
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
                    query_vec = encoded.embedding
                    encode_ms = encoded.inference_ms
                finally:
                    extracted.image.close()
            finally:
                decoded.close()

        return self._execute_region_search(
            query_type="upload_crop_object_search"
            if crop_box is not None
            else "upload_image_object_search",
            query_vector=query_vec,
            index_row=index_row,
            top_k=resolved_k,
            min_score=min_score,
            filters=active_filters,
            group_by_parent_image=group_by_parent_image,
            exclude_region_id=None,
            exclude_media_id=None,
            allow_stale=allow_stale,
            truncation_info=None,
            query_encode_ms=encode_ms,
            started_total=started,
        )
