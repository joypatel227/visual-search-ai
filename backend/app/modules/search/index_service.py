"""Vector index lifecycle management, generation activation, sync, and verification."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConflictError,
    IndexCorruptionError,
    IndexNotReadyError,
    NotFoundError,
    ValidationAppError,
)
from backend.app.core.storage import StoragePaths, ensure_within_directory
from backend.app.database.models import (
    MediaAsset,
    MediaEmbedding,
    MLModel,
    ProcessingJob,
    RegionEmbedding,
    VectorIndex,
    VectorIndexEntry,
    VideoFrameEmbedding,
    VideoSegmentEmbedding,
)
from backend.app.modules.embeddings.repository import EmbeddingRepository
from backend.app.modules.media.repository import MediaRepository
from backend.app.modules.search.repository import IndexRepository
from ml.embeddings.storage import EmbeddingStorageError, load_embedding_npy
from ml.retrieval.base import VectorIndexBackend
from ml.retrieval.factory import (
    LoadedIndexRegistry,
    create_vector_backend,
    resolve_backend_type,
)
from ml.retrieval.validation import compute_file_sha256, validate_vectors_for_index


def estimate_index_memory_bytes(vector_count: int, dimension: int) -> int:
    """Estimate RAM footprint for in-memory Float32 vectors plus int64 ID map."""
    return max(0, vector_count) * (max(0, dimension) * 4 + 16)


@dataclass(frozen=True)
class _EligibleVectorRecord:
    """Domain-normalized reference to an image, region, frame, or segment embedding."""

    embedding_id: str
    region_id: str | None
    video_frame_id: str | None
    video_segment_id: str | None
    asset: MediaAsset
    embedding: MediaEmbedding | RegionEmbedding | VideoFrameEmbedding | VideoSegmentEmbedding


@dataclass
class IndexOperationSummary:
    """Outcome of building, syncing, rebuilding, or verifying a vector index."""

    index: VectorIndex
    job: ProcessingJob | None = None
    added_count: int = 0
    updated_count: int = 0
    removed_count: int = 0
    skipped_invalid_count: int = 0
    errors: list[str] = field(default_factory=list)
    estimated_memory_bytes: int = 0
    artifact_size_bytes: int = 0
    integrity_ok: bool = True


class VectorIndexService:
    """Manages local FAISS/NumPy index creation, generation builds, sync, and recovery."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        index_registry: LoadedIndexRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage_paths = storage_paths
        self.index_registry = index_registry
        self.repo = IndexRepository(session)
        self.emb_repo = EmbeddingRepository(session)
        self.media_repo = MediaRepository(session)

    def _artifact_filename(self, backend_type: str) -> str:
        return "index.faiss" if backend_type == "faiss" else "index.npz"

    def _index_root_dir(self, index_id: str) -> Path:
        return ensure_within_directory(
            self.storage_paths.indexes_dir / index_id,
            self.storage_paths.indexes_dir,
        )

    def _generation_dir(self, index_id: str, generation_id: str) -> Path:
        root = self._index_root_dir(index_id)
        return ensure_within_directory(root / generation_id, root)

    def _resolve_relative_index_path(self, relative_path: str) -> Path:
        return ensure_within_directory(
            self.storage_paths.storage_dir / relative_path,
            self.storage_paths.indexes_dir,
        )

    def _prune_old_generations(self, index_id: str, keep_generation: str) -> None:
        root = self._index_root_dir(index_id)
        if not root.is_dir():
            return
        generations = sorted(
            [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".tmp_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        kept = 0
        for gen_dir in generations:
            if gen_dir.name == keep_generation:
                kept += 1
                continue
            if kept < self.settings.retained_index_generations:
                kept += 1
                continue
            shutil.rmtree(gen_dir, ignore_errors=True)

    def _write_generation_artifacts(
        self,
        *,
        index_row: VectorIndex,
        model: MLModel,
        backend: VectorIndexBackend,
        generation_id: str,
        next_version: int,
    ) -> tuple[str, str, str, int]:
        """Serialize index artifact and manifest atomically into a new generation folder."""
        gen_dir = self._generation_dir(index_row.id, generation_id)
        gen_dir.mkdir(parents=True, exist_ok=True)
        artifact_name = self._artifact_filename(index_row.backend_type)
        artifact_path = gen_dir / artifact_name
        manifest_path = gen_dir / "manifest.json"
        temp_manifest = gen_dir / f".tmp_manifest_{os.getpid()}.json"

        try:
            index_checksum = backend.save(artifact_path)
            info = backend.get_index_info()
            manifest_payload = {
                "index_id": index_row.id,
                "index_name": index_row.index_name,
                "generation_id": generation_id,
                "index_version": next_version,
                "model_id": model.id,
                "model_identifier": model.model_identifier,
                "model_revision": model.model_revision,
                "preprocessing_fingerprint": model.preprocessing_fingerprint,
                "scope_type": index_row.scope_type,
                "index_domain": index_row.index_domain,
                "dataset_id": index_row.dataset_id,
                "backend_type": info.backend_type,
                "backend_version": info.backend_version,
                "index_type": info.index_type,
                "similarity_metric": info.similarity_metric,
                "embedding_dimension": info.dimension,
                "vector_count": info.vector_count,
                "artifact_filename": artifact_name,
                "index_checksum": index_checksum,
                "built_at": datetime.now(UTC).isoformat(),
            }
            with temp_manifest.open("w", encoding="utf-8") as handle:
                json.dump(manifest_payload, handle, indent=2, sort_keys=True)
            os.replace(temp_manifest, manifest_path)
            manifest_checksum = compute_file_sha256(manifest_path)

            rel_path = artifact_path.relative_to(self.storage_paths.storage_dir).as_posix()
            artifact_size = artifact_path.stat().st_size
            return rel_path, index_checksum, manifest_checksum, artifact_size
        except Exception:
            if temp_manifest.exists():
                temp_manifest.unlink(missing_ok=True)
            shutil.rmtree(gen_dir, ignore_errors=True)
            raise

    # ------------------------------------------------------------------
    # CRUD & Registration
    # ------------------------------------------------------------------
    def create_index(
        self,
        *,
        index_name: str,
        model_id: str | None = None,
        index_domain: str = "image",
        scope_type: str = "global",
        dataset_id: str | None = None,
        backend_preference: str | None = None,
    ) -> VectorIndex:
        """Create a deterministic local vector index configuration."""
        cleaned_name = index_name.strip()
        if not cleaned_name:
            raise ValidationAppError("index_name must not be empty.")
        if self.repo.get_index_by_name(cleaned_name) is not None:
            raise ConflictError(
                f"Vector index '{cleaned_name}' already exists.",
                error_code="duplicate_index_name",
            )

        resolved_domain = index_domain.strip().lower()
        if resolved_domain not in {"image", "region", "video_frame", "video_segment"}:
            raise ValidationAppError(
                "index_domain must be 'image', 'region', 'video_frame', or 'video_segment'."
            )

        resolved_scope = scope_type.strip().lower()
        if resolved_scope == "global" and dataset_id is not None:
            raise ValidationAppError("Global index cannot bind to a dataset_id.")
        if resolved_scope == "dataset":
            if dataset_id is None:
                raise ValidationAppError("Dataset-scoped index requires dataset_id.")
            if self.media_repo.get_dataset_by_id(dataset_id) is None:
                raise NotFoundError("Target dataset not found.")

        model: MLModel | None = None
        if model_id is not None:
            model = self.emb_repo.get_model_by_id(model_id)
            if model is None:
                raise NotFoundError("Target MLModel not found in registry.")
        else:
            models = self.emb_repo.list_models()
            for item in models:
                if (
                    item.model_identifier == self.settings.default_model_id
                    and item.model_revision == self.settings.default_model_revision
                ):
                    model = item
                    break
            if model is None and len(models) == 1:
                model = models[0]
            if model is None:
                raise NotFoundError(
                    "No registered MLModel found. Generate at least one embedding "
                    "or specify model_id."
                )

        backend_type = resolve_backend_type(
            backend_preference or self.settings.default_vector_backend
        )
        existing_scope = self.repo.get_index_by_scope(
            model_id=model.id,
            index_domain=resolved_domain,
            scope_type=resolved_scope,
            dataset_id=dataset_id,
            backend_type=backend_type,
        )
        if existing_scope is not None:
            raise ConflictError(
                "An index already exists for this model, domain, scope, and backend.",
                error_code="duplicate_index_scope",
                details={"existing_index_id": existing_scope.id},
            )

        probe_backend = create_vector_backend(backend_type, dimension=model.embedding_dimension)
        row = VectorIndex(
            id=str(uuid.uuid4()),
            model_id=model.id,
            index_name=cleaned_name,
            index_domain=resolved_domain,
            scope_type=resolved_scope,
            dataset_id=dataset_id,
            backend_type=backend_type,
            index_type=probe_backend.index_type,
            similarity_metric=probe_backend.similarity_metric,
            embedding_dimension=model.embedding_dimension,
            status="unbuilt",
        )
        self.repo.create_index(row)
        self.session.commit()
        return self.get_index(row.id)

    def get_index(self, index_id: str) -> VectorIndex:
        row = self.repo.get_index_by_id(index_id)
        if row is None:
            raise NotFoundError("Vector index not found.")
        return row

    def list_indexes(
        self,
        *,
        model_id: str | None = None,
        index_domain: str | None = None,
        dataset_id: str | None = None,
        status: str | None = None,
    ) -> list[VectorIndex]:
        return self.repo.list_indexes(
            model_id=model_id,
            index_domain=index_domain,
            dataset_id=dataset_id,
            status=status,
        )

    def delete_index(self, index_id: str) -> str:
        row = self.get_index(index_id)
        lock = self.index_registry.get_index_lock(index_id)
        with lock:
            self.index_registry.evict(index_id)
            root_dir = self._index_root_dir(index_id)
            self.repo.delete_index(row)
            self.session.commit()
            if root_dir.is_dir():
                shutil.rmtree(root_dir, ignore_errors=True)
        return index_id

    # ------------------------------------------------------------------
    # Loading, Verification & Recovery
    # ------------------------------------------------------------------
    def load_active_backend(
        self,
        index_row: VectorIndex,
        *,
        allow_stale: bool = False,
    ) -> VectorIndexBackend:
        """Verify state/checksums and return a ready cached or freshly loaded backend."""
        if index_row.status == "stale" and not allow_stale:
            raise IndexNotReadyError(
                f"Vector index '{index_row.index_name}' is stale; run sync or rebuild first.",
                details={"index_id": index_row.id, "status": index_row.status},
            )
        if index_row.status not in {"ready", "stale"}:
            raise IndexNotReadyError(
                f"Vector index '{index_row.index_name}' is not ready "
                f"(status='{index_row.status}').",
                details={"index_id": index_row.id, "status": index_row.status},
            )
        if not index_row.active_generation or not index_row.relative_index_path:
            raise IndexNotReadyError("Vector index has no active serialized generation.")

        cached = self.index_registry.get(index_row.id, index_row.active_generation)
        if cached is not None:
            return cached

        lock = self.index_registry.get_index_lock(index_row.id)
        with lock:
            cached = self.index_registry.get(index_row.id, index_row.active_generation)
            if cached is not None:
                return cached

            artifact_path = self._resolve_relative_index_path(index_row.relative_index_path)
            manifest_path = artifact_path.parent / "manifest.json"
            self._validate_manifest(index_row, manifest_path)

            backend = create_vector_backend(index_row.backend_type)
            backend.load(
                artifact_path,
                expected_checksum=index_row.index_checksum,
                expected_dimension=index_row.embedding_dimension,
                expected_count=index_row.vector_count,
            )
            self.index_registry.put(index_row.id, index_row.active_generation, backend)
            return backend

    def _validate_manifest(self, index_row: VectorIndex, manifest_path: Path) -> dict[str, Any]:
        if not manifest_path.is_file():
            raise IndexCorruptionError("Index generation manifest.json is missing.")
        if index_row.manifest_checksum:
            actual_manifest_sha = compute_file_sha256(manifest_path)
            if actual_manifest_sha != index_row.manifest_checksum:
                raise IndexCorruptionError(
                    "Index manifest.json failed SHA-256 checksum verification."
                )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexCorruptionError("Index manifest.json is unreadable.") from exc

        if manifest.get("model_id") != index_row.model_id:
            raise IndexCorruptionError("Index manifest model_id mismatch.")
        if manifest.get("index_domain", "image") != index_row.index_domain:
            raise IndexCorruptionError("Index manifest index_domain mismatch.")
        if int(manifest.get("embedding_dimension", -1)) != index_row.embedding_dimension:
            raise IndexCorruptionError("Index manifest embedding_dimension mismatch.")
        if manifest.get("backend_type") != index_row.backend_type:
            raise IndexCorruptionError("Index manifest backend_type mismatch.")
        return manifest

    def verify_index(
        self,
        index_id: str,
        *,
        mark_corrupted_on_failure: bool = True,
    ) -> IndexOperationSummary:
        """Verify manifest checksum, index artifact checksum, dimensions, and DB mapping."""
        index_row = self.get_index(index_id)
        if not index_row.active_generation or not index_row.relative_index_path:
            raise IndexNotReadyError("Vector index has not been built yet.")

        lock = self.index_registry.get_index_lock(index_id)
        with lock:
            try:
                artifact_path = self._resolve_relative_index_path(index_row.relative_index_path)
                manifest_path = artifact_path.parent / "manifest.json"
                self._validate_manifest(index_row, manifest_path)

                backend = create_vector_backend(index_row.backend_type)
                backend.load(
                    artifact_path,
                    expected_checksum=index_row.index_checksum,
                    expected_dimension=index_row.embedding_dimension,
                    expected_count=index_row.vector_count,
                )
                entries = self.repo.list_entries(index_id)
                synced_entries = [e for e in entries if e.sync_state == "synced"]
                if len(synced_entries) != backend.get_vector_count():
                    raise IndexCorruptionError(
                        "DB vector_index_entries count mismatches loaded index vector_count."
                    )

                index_row.last_verified_at = datetime.now(UTC)
                index_row.error_summary = None
                self.session.commit()
                self.index_registry.put(index_id, index_row.active_generation, backend)

                return IndexOperationSummary(
                    index=index_row,
                    estimated_memory_bytes=estimate_index_memory_bytes(
                        index_row.vector_count,
                        index_row.embedding_dimension,
                    ),
                    artifact_size_bytes=artifact_path.stat().st_size,
                    integrity_ok=True,
                )
            except Exception as exc:
                self.index_registry.evict(index_id)
                if mark_corrupted_on_failure:
                    index_row.status = "corrupted"
                    index_row.error_summary = str(exc)[:1000]
                    self.session.commit()
                raise

    # ------------------------------------------------------------------
    # Building, Rebuilding & Incremental Synchronization
    # ------------------------------------------------------------------
    def _load_validated_vector_record(
        self,
        record: _EligibleVectorRecord,
        model: MLModel,
    ) -> np.ndarray:
        embedding = record.embedding
        asset = record.asset
        if embedding.model_id != model.id:
            raise ValidationAppError("Embedding belongs to an incompatible MLModel.")
        if embedding.preprocessing_fingerprint != model.preprocessing_fingerprint:
            raise ValidationAppError("Embedding preprocessing fingerprint mismatches model.")
        source_sha = getattr(embedding, "source_sha256_hash", None)
        if source_sha is not None and source_sha != asset.sha256_hash:
            raise ValidationAppError("Embedding source SHA-256 is stale relative to media asset.")
        if embedding.embedding_dimension != model.embedding_dimension:
            raise ValidationAppError("Embedding dimension mismatches model.")

        abs_path = ensure_within_directory(
            self.storage_paths.storage_dir / embedding.relative_embedding_path,
            self.storage_paths.embeddings_dir,
        )
        try:
            vec = load_embedding_npy(
                abs_path,
                expected_dim=model.embedding_dimension,
                expected_checksum=embedding.embedding_checksum,
            )
        except EmbeddingStorageError as exc:
            raise ValidationAppError(str(exc), error_code="corrupted_embedding") from exc
        return validate_vectors_for_index(
            vec,
            expected_dim=model.embedding_dimension,
            allow_batch=False,
        )

    def _entry_target_id(self, entry: VectorIndexEntry, index_domain: str) -> str | None:
        if index_domain == "image":
            return entry.media_embedding_id
        if index_domain == "region":
            return entry.region_embedding_id
        if index_domain == "video_frame":
            return entry.video_frame_embedding_id
        if index_domain == "video_segment":
            return entry.video_segment_embedding_id
        return None

    def _create_entry_row(
        self,
        index_id: str,
        index_domain: str,
        rec: _EligibleVectorRecord,
    ) -> VectorIndexEntry:
        return VectorIndexEntry(
            index_id=index_id,
            media_embedding_id=rec.embedding_id if index_domain == "image" else None,
            region_embedding_id=rec.embedding_id if index_domain == "region" else None,
            region_id=rec.region_id if index_domain == "region" else None,
            video_frame_embedding_id=(rec.embedding_id if index_domain == "video_frame" else None),
            video_frame_id=rec.video_frame_id if index_domain == "video_frame" else None,
            video_segment_embedding_id=(
                rec.embedding_id if index_domain == "video_segment" else None
            ),
            video_segment_id=rec.video_segment_id if index_domain == "video_segment" else None,
            media_asset_id=rec.asset.id,
            embedding_checksum=rec.embedding.embedding_checksum,
            sync_state="synced",
        )

    def _iter_all_eligible_vectors(
        self,
        *,
        model_id: str,
        index_domain: str,
        dataset_id: str | None,
        limit: int | None = None,
    ) -> list[_EligibleVectorRecord]:
        """Page eligible embeddings for any supported retrieval domain in bounded batches."""
        batch_size = self.settings.index_build_batch_size
        collected: list[_EligibleVectorRecord] = []
        after_created: datetime | None = None
        after_id: str | None = None

        while True:
            remaining = None if limit is None else max(0, limit - len(collected))
            if remaining == 0:
                break
            page_limit = batch_size if remaining is None else min(batch_size, remaining)
            if index_domain == "region":
                batch_reg = self.repo.fetch_eligible_region_embeddings_batch(
                    model_id=model_id,
                    dataset_id=dataset_id,
                    batch_size=page_limit,
                    after_created_at=after_created,
                    after_id=after_id,
                )
                if not batch_reg:
                    break
                for reg_emb, reg, asset in batch_reg:
                    collected.append(
                        _EligibleVectorRecord(
                            embedding_id=reg_emb.id,
                            region_id=reg.id,
                            video_frame_id=None,
                            video_segment_id=None,
                            asset=asset,
                            embedding=reg_emb,
                        )
                    )
                after_created = batch_reg[-1][0].created_at
                after_id = batch_reg[-1][0].id
            elif index_domain == "video_frame":
                batch_vf = self.repo.fetch_eligible_video_frame_embeddings_batch(
                    model_id=model_id,
                    dataset_id=dataset_id,
                    batch_size=page_limit,
                    after_created_at=after_created,
                    after_id=after_id,
                )
                if not batch_vf:
                    break
                for vf_emb, vf, asset in batch_vf:
                    collected.append(
                        _EligibleVectorRecord(
                            embedding_id=vf_emb.id,
                            region_id=None,
                            video_frame_id=vf.id,
                            video_segment_id=None,
                            asset=asset,
                            embedding=vf_emb,
                        )
                    )
                after_created = batch_vf[-1][0].created_at
                after_id = batch_vf[-1][0].id
            elif index_domain == "video_segment":
                batch_vs = self.repo.fetch_eligible_video_segment_embeddings_batch(
                    model_id=model_id,
                    dataset_id=dataset_id,
                    batch_size=page_limit,
                    after_created_at=after_created,
                    after_id=after_id,
                )
                if not batch_vs:
                    break
                for vs_emb, vs, asset in batch_vs:
                    collected.append(
                        _EligibleVectorRecord(
                            embedding_id=vs_emb.id,
                            region_id=None,
                            video_frame_id=None,
                            video_segment_id=vs.id,
                            asset=asset,
                            embedding=vs_emb,
                        )
                    )
                after_created = batch_vs[-1][0].created_at
                after_id = batch_vs[-1][0].id
            else:
                batch_img = self.repo.fetch_eligible_embeddings_batch(
                    model_id=model_id,
                    dataset_id=dataset_id,
                    batch_size=page_limit,
                    after_created_at=after_created,
                    after_id=after_id,
                )
                if not batch_img:
                    break
                for emb, asset in batch_img:
                    collected.append(
                        _EligibleVectorRecord(
                            embedding_id=emb.id,
                            region_id=None,
                            video_frame_id=None,
                            video_segment_id=None,
                            asset=asset,
                            embedding=emb,
                        )
                    )
                after_created = batch_img[-1][0].created_at
                after_id = batch_img[-1][0].id
        return collected

    def build_or_rebuild_index(
        self,
        index_id: str,
        *,
        rebuild: bool = False,
        limit: int | None = None,
    ) -> IndexOperationSummary:
        """Build or rebuild a persistent generation from eligible ready embeddings."""
        index_row = self.get_index(index_id)
        model = index_row.model
        lock = self.index_registry.get_index_lock(index_id)

        with lock:
            previous_status = index_row.status
            previous_gen = index_row.active_generation
            job = self.media_repo.create_job(
                "index_rebuild" if rebuild else "index_build",
                total_items=0,
            )
            index_row.status = "building"
            index_row.error_summary = None
            self.session.commit()

            errors: list[str] = []
            skipped_invalid = 0
            added_count = 0

            try:
                eligible = self._iter_all_eligible_vectors(
                    model_id=model.id,
                    index_domain=index_row.index_domain,
                    dataset_id=index_row.dataset_id,
                    limit=limit,
                )
                job.total_items = len(eligible)

                # Reuse existing stable vector_id mappings matching index_domain
                existing_entries: dict[str, VectorIndexEntry] = {}
                for e in self.repo.list_entries(index_row.id):
                    tid = self._entry_target_id(e, index_row.index_domain)
                    if tid is not None:
                        existing_entries[tid] = e
                    else:
                        self.session.delete(e)

                eligible_emb_ids = {rec.embedding_id for rec in eligible}

                # Remove obsolete entries (deleted or ineligible assets/regions)
                for emb_id, old_entry in list(existing_entries.items()):
                    if emb_id not in eligible_emb_ids:
                        self.session.delete(old_entry)
                self.session.flush()

                backend = create_vector_backend(
                    index_row.backend_type,
                    dimension=index_row.embedding_dimension,
                )

                # Process in bounded batches so we never accumulate invalid tensors
                batch_size = self.settings.index_build_batch_size
                for start in range(0, len(eligible), batch_size):
                    chunk = eligible[start : start + batch_size]
                    batch_ids: list[int] = []
                    batch_vecs: list[np.ndarray] = []

                    for rec in chunk:
                        job.processed_items += 1
                        try:
                            vec = self._load_validated_vector_record(rec, model)
                        except Exception as exc:
                            skipped_invalid += 1
                            job.failed_items += 1
                            errors.append(f"{rec.embedding_id}: {exc}")
                            continue

                        entry = existing_entries.get(rec.embedding_id)
                        if entry is None:
                            entry = self._create_entry_row(
                                index_row.id,
                                index_row.index_domain,
                                rec,
                            )
                            self.session.add(entry)
                            self.session.flush()
                            existing_entries[rec.embedding_id] = entry
                        else:
                            entry.embedding_checksum = rec.embedding.embedding_checksum
                            entry.sync_state = "synced"
                            self.session.flush()

                        batch_ids.append(int(entry.vector_id))
                        batch_vecs.append(vec)
                        job.successful_items += 1
                        added_count += 1

                    if batch_ids:
                        backend.add(
                            np.asarray(batch_ids, dtype=np.int64),
                            np.ascontiguousarray(np.stack(batch_vecs, axis=0), dtype=np.float32),
                        )

                next_version = (
                    index_row.index_version + 1
                    if previous_gen is not None
                    else index_row.index_version
                )
                generation_id = f"gen_{next_version:04d}_{uuid.uuid4().hex[:8]}"
                rel_path, idx_sha, man_sha, artifact_size = self._write_generation_artifacts(
                    index_row=index_row,
                    model=model,
                    backend=backend,
                    generation_id=generation_id,
                    next_version=next_version,
                )

                now = datetime.now(UTC)
                index_row.index_version = next_version
                index_row.active_generation = generation_id
                index_row.vector_count = backend.get_vector_count()
                index_row.relative_index_path = rel_path
                index_row.index_checksum = idx_sha
                index_row.manifest_checksum = man_sha
                index_row.status = "ready"
                index_row.last_built_at = now
                index_row.last_verified_at = now
                index_row.error_summary = (
                    json.dumps(errors[:50], ensure_ascii=False) if errors else None
                )

                job.completed_at = now
                job.status = "completed_with_errors" if errors else "completed"
                if errors:
                    job.error_summary = json.dumps(errors[:50], ensure_ascii=False)

                self.session.commit()
                self.session.refresh(index_row)
                self.session.refresh(job)

                self.index_registry.put(index_row.id, generation_id, backend)
                self._prune_old_generations(index_row.id, generation_id)

                return IndexOperationSummary(
                    index=index_row,
                    job=job,
                    added_count=added_count,
                    skipped_invalid_count=skipped_invalid,
                    errors=errors,
                    estimated_memory_bytes=estimate_index_memory_bytes(
                        index_row.vector_count,
                        index_row.embedding_dimension,
                    ),
                    artifact_size_bytes=artifact_size,
                    integrity_ok=True,
                )
            except Exception as exc:
                self.session.rollback()
                # Preserve prior valid generation if one existed; otherwise mark failed.
                row_after = self.get_index(index_id)
                row_after.status = (
                    previous_status if previous_gen and previous_status == "ready" else "failed"
                )
                row_after.error_summary = str(exc)[:1000]
                self.session.commit()
                raise

    def sync_index(self, index_id: str) -> IndexOperationSummary:
        """Incrementally reconcile new, changed, and deleted embeddings with stable IDs."""
        index_row = self.get_index(index_id)
        if not index_row.active_generation or not index_row.relative_index_path:
            return self.build_or_rebuild_index(index_id, rebuild=False)

        model = index_row.model
        lock = self.index_registry.get_index_lock(index_id)

        with lock:
            # Load current active generation to mutate incrementally into a new generation
            try:
                backend = self.load_active_backend(index_row, allow_stale=True)
                # Clone vectors by reloading fresh instance from disk before mutating
                working_backend = create_vector_backend(index_row.backend_type)
                working_backend.load(
                    self._resolve_relative_index_path(index_row.relative_index_path),
                    expected_checksum=index_row.index_checksum,
                    expected_dimension=index_row.embedding_dimension,
                    expected_count=index_row.vector_count,
                )
                _ = backend
            except IndexCorruptionError:
                return self.build_or_rebuild_index(index_id, rebuild=True)

            job = self.media_repo.create_job("index_sync", total_items=0)
            eligible = self._iter_all_eligible_vectors(
                model_id=model.id,
                index_domain=index_row.index_domain,
                dataset_id=index_row.dataset_id,
            )
            eligible_map = {rec.embedding_id: rec for rec in eligible}
            existing_entries = self.repo.list_entries(index_row.id)
            existing_by_emb: dict[str, VectorIndexEntry] = {}

            to_remove_ids: list[int] = []
            to_update: list[tuple[VectorIndexEntry, _EligibleVectorRecord]] = []
            to_add: list[_EligibleVectorRecord] = []

            for entry in existing_entries:
                tid = self._entry_target_id(entry, index_row.index_domain)
                if tid is not None:
                    existing_by_emb[tid] = entry
                pair = eligible_map.get(tid) if tid is not None else None
                if pair is None:
                    to_remove_ids.append(int(entry.vector_id))
                    self.session.delete(entry)
                else:
                    if (
                        entry.embedding_checksum != pair.embedding.embedding_checksum
                        or entry.sync_state != "synced"
                    ):
                        to_update.append((entry, pair))

            for emb_id, rec in eligible_map.items():
                if emb_id not in existing_by_emb:
                    to_add.append(rec)

            # Include vectors orphaned from DB rows deleted via SQLite ON DELETE CASCADE
            db_known_ids = {int(e.vector_id) for e in existing_entries}
            backend_ids = {int(vid) for vid in working_backend.get_vector_ids().tolist()}
            for orphan_vid in sorted(backend_ids - db_known_ids):
                to_remove_ids.append(orphan_vid)
            to_remove_ids = sorted(set(to_remove_ids))

            job.total_items = len(to_remove_ids) + len(to_update) + len(to_add)
            if job.total_items == 0 and index_row.status == "ready":
                job.status = "completed"
                job.completed_at = datetime.now(UTC)
                self.session.commit()
                return IndexOperationSummary(
                    index=index_row,
                    job=job,
                    estimated_memory_bytes=estimate_index_memory_bytes(
                        index_row.vector_count,
                        index_row.embedding_dimension,
                    ),
                    artifact_size_bytes=self._resolve_relative_index_path(
                        index_row.relative_index_path
                    )
                    .stat()
                    .st_size,
                )

            errors: list[str] = []
            removed_count = 0
            updated_count = 0
            added_count = 0
            skipped_invalid = 0

            if to_remove_ids:
                removed_count = working_backend.remove(np.asarray(to_remove_ids, dtype=np.int64))
                job.processed_items += len(to_remove_ids)
                job.successful_items += len(to_remove_ids)

            if to_update:
                update_ids = np.asarray([int(e.vector_id) for e, _ in to_update], dtype=np.int64)
                working_backend.remove(update_ids)
                readd_ids: list[int] = []
                readd_vecs: list[np.ndarray] = []
                for entry, rec in to_update:
                    job.processed_items += 1
                    try:
                        vec = self._load_validated_vector_record(rec, model)
                        entry.embedding_checksum = rec.embedding.embedding_checksum
                        entry.sync_state = "synced"
                        readd_ids.append(int(entry.vector_id))
                        readd_vecs.append(vec)
                        updated_count += 1
                        job.successful_items += 1
                    except Exception as exc:
                        skipped_invalid += 1
                        job.failed_items += 1
                        errors.append(f"{rec.embedding_id}: {exc}")
                        self.session.delete(entry)
                if readd_ids:
                    working_backend.add(
                        np.asarray(readd_ids, dtype=np.int64),
                        np.ascontiguousarray(np.stack(readd_vecs, axis=0), dtype=np.float32),
                    )

            if to_add:
                add_ids: list[int] = []
                add_vecs: list[np.ndarray] = []
                for rec in to_add:
                    job.processed_items += 1
                    try:
                        vec = self._load_validated_vector_record(rec, model)
                        new_entry = self._create_entry_row(
                            index_row.id,
                            index_row.index_domain,
                            rec,
                        )
                        self.session.add(new_entry)
                        self.session.flush()
                        add_ids.append(int(new_entry.vector_id))
                        add_vecs.append(vec)
                        added_count += 1
                        job.successful_items += 1
                    except Exception as exc:
                        skipped_invalid += 1
                        job.failed_items += 1
                        errors.append(f"{rec.embedding_id}: {exc}")
                if add_ids:
                    working_backend.add(
                        np.asarray(add_ids, dtype=np.int64),
                        np.ascontiguousarray(np.stack(add_vecs, axis=0), dtype=np.float32),
                    )

            next_version = index_row.index_version + 1
            generation_id = f"gen_{next_version:04d}_{uuid.uuid4().hex[:8]}"
            rel_path, idx_sha, man_sha, artifact_size = self._write_generation_artifacts(
                index_row=index_row,
                model=model,
                backend=working_backend,
                generation_id=generation_id,
                next_version=next_version,
            )

            now = datetime.now(UTC)
            index_row.index_version = next_version
            index_row.active_generation = generation_id
            index_row.vector_count = working_backend.get_vector_count()
            index_row.relative_index_path = rel_path
            index_row.index_checksum = idx_sha
            index_row.manifest_checksum = man_sha
            index_row.status = "ready"
            index_row.last_built_at = now
            index_row.last_verified_at = now
            index_row.error_summary = (
                json.dumps(errors[:50], ensure_ascii=False) if errors else None
            )

            job.completed_at = now
            job.status = "completed_with_errors" if errors else "completed"
            if errors:
                job.error_summary = json.dumps(errors[:50], ensure_ascii=False)

            self.session.commit()
            self.session.refresh(index_row)
            self.session.refresh(job)

            self.index_registry.put(index_row.id, generation_id, working_backend)
            self._prune_old_generations(index_row.id, generation_id)

            return IndexOperationSummary(
                index=index_row,
                job=job,
                added_count=added_count,
                updated_count=updated_count,
                removed_count=removed_count,
                skipped_invalid_count=skipped_invalid,
                errors=errors,
                estimated_memory_bytes=estimate_index_memory_bytes(
                    index_row.vector_count,
                    index_row.embedding_dimension,
                ),
                artifact_size_bytes=artifact_size,
                integrity_ok=True,
            )
