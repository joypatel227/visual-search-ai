"""SQLite and SQLAlchemy database layer."""

from backend.app.database.base import Base
from backend.app.database.models import (
    Dataset,
    DatasetAsset,
    DetectionRun,
    DetectorModel,
    MediaAsset,
    MediaCaption,
    MediaEmbedding,
    MediaRegion,
    MLModel,
    ProcessingJob,
    RegionEmbedding,
    VectorIndex,
    VectorIndexEntry,
)
from backend.app.database.session import DatabaseManager, DatabaseStatus, get_db_session

__all__ = [
    "Base",
    "DatabaseManager",
    "DatabaseStatus",
    "Dataset",
    "DatasetAsset",
    "DetectionRun",
    "DetectorModel",
    "MLModel",
    "MediaAsset",
    "MediaCaption",
    "MediaEmbedding",
    "MediaRegion",
    "ProcessingJob",
    "RegionEmbedding",
    "VectorIndex",
    "VectorIndexEntry",
    "get_db_session",
]
