"""Vector index backends, validation, and lifecycle management."""

from ml.retrieval.base import VectorHit, VectorIndexBackend, VectorIndexInfo
from ml.retrieval.composition import (
    ComposedEmbeddingResult,
    CompositionStrategyType,
    ConceptScoreEvidence,
    compose_text_difference_embedding,
    compose_weighted_embedding,
    compute_score_level_fusion,
    score_positive_negative_concepts,
    validate_fusion_weight,
)
from ml.retrieval.factory import (
    LoadedIndexRegistry,
    create_vector_backend,
    resolve_backend_type,
)
from ml.retrieval.faiss_backend import FaissFlatIPIndex, is_faiss_available
from ml.retrieval.numpy_backend import NumpyExactIndex
from ml.retrieval.spatial import (
    ParsedSpatialConstraint,
    ParsedSpatialQuery,
    SpatialGeometryMetrics,
    SpatialPairResult,
    SpatialRegionCandidate,
    SpatialRelationshipType,
    SpatialThresholds,
    evaluate_box_relationship,
    evaluate_spatial_constraint_on_regions,
    parse_spatial_query,
    resolve_coco_label_hint,
)
from ml.retrieval.validation import (
    compute_file_sha256,
    validate_vector_ids,
    validate_vectors_for_index,
)

__all__ = [
    "ComposedEmbeddingResult",
    "CompositionStrategyType",
    "ConceptScoreEvidence",
    "FaissFlatIPIndex",
    "LoadedIndexRegistry",
    "NumpyExactIndex",
    "ParsedSpatialConstraint",
    "ParsedSpatialQuery",
    "SpatialGeometryMetrics",
    "SpatialPairResult",
    "SpatialRegionCandidate",
    "SpatialRelationshipType",
    "SpatialThresholds",
    "VectorHit",
    "VectorIndexBackend",
    "VectorIndexInfo",
    "compose_text_difference_embedding",
    "compose_weighted_embedding",
    "compute_file_sha256",
    "compute_score_level_fusion",
    "create_vector_backend",
    "evaluate_box_relationship",
    "evaluate_spatial_constraint_on_regions",
    "is_faiss_available",
    "parse_spatial_query",
    "resolve_backend_type",
    "resolve_coco_label_hint",
    "score_positive_negative_concepts",
    "validate_fusion_weight",
    "validate_vector_ids",
    "validate_vectors_for_index",
]
