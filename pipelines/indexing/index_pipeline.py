"""Reusable vector index build, sync, rebuild, and verification pipeline."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.storage import StoragePaths
from backend.app.database.models import VectorIndex
from backend.app.modules.search.index_service import IndexOperationSummary, VectorIndexService
from ml.retrieval.factory import LoadedIndexRegistry


class VectorIndexPipeline:
    """Thin pipeline facade over VectorIndexService for CLI and batch workflows."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage_paths: StoragePaths,
        index_registry: LoadedIndexRegistry,
    ) -> None:
        self.service = VectorIndexService(session, settings, storage_paths, index_registry)

    def create_and_build(
        self,
        *,
        index_name: str,
        model_id: str | None = None,
        index_domain: str = "image",
        scope_type: str = "global",
        dataset_id: str | None = None,
        backend_preference: str | None = None,
        limit: int | None = None,
    ) -> IndexOperationSummary:
        row = self.service.create_index(
            index_name=index_name,
            model_id=model_id,
            index_domain=index_domain,
            scope_type=scope_type,
            dataset_id=dataset_id,
            backend_preference=backend_preference,
        )
        return self.service.build_or_rebuild_index(row.id, rebuild=False, limit=limit)

    def build(self, index_id: str, *, limit: int | None = None) -> IndexOperationSummary:
        return self.service.build_or_rebuild_index(index_id, rebuild=False, limit=limit)

    def sync(self, index_id: str) -> IndexOperationSummary:
        return self.service.sync_index(index_id)

    def rebuild(self, index_id: str, *, limit: int | None = None) -> IndexOperationSummary:
        return self.service.build_or_rebuild_index(index_id, rebuild=True, limit=limit)

    def verify(self, index_id: str) -> IndexOperationSummary:
        return self.service.verify_index(index_id)

    def get_by_name_or_id(self, ref: str) -> VectorIndex:
        row = self.service.repo.get_index_by_id(ref)
        if row is None:
            row = self.service.repo.get_index_by_name(ref)
        if row is None:
            return self.service.get_index(ref)
        return row
