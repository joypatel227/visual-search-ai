"""Evaluation dataset manifest, validation, and leakage-safe split utilities."""

from ml.evaluation.datasets.manifest import (
    AnnotationOriginType,
    EvalBoxAnnotation,
    EvalIntervalAnnotation,
    EvalMediaRecord,
    EvalQueryRecord,
    EvaluationDatasetManifest,
    ManifestValidationReport,
    SplitName,
    generate_annotation_template,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from ml.evaluation.datasets.splits import (
    SplitProtocolType,
    compute_tiny_visual_signature,
    create_reproducible_splits,
    find_near_duplicate_media_pairs,
    validate_split_leakage,
)

__all__ = [
    "AnnotationOriginType",
    "EvalBoxAnnotation",
    "EvalIntervalAnnotation",
    "EvalMediaRecord",
    "EvalQueryRecord",
    "EvaluationDatasetManifest",
    "ManifestValidationReport",
    "SplitName",
    "SplitProtocolType",
    "compute_tiny_visual_signature",
    "create_reproducible_splits",
    "find_near_duplicate_media_pairs",
    "generate_annotation_template",
    "load_manifest",
    "save_manifest",
    "validate_manifest",
    "validate_split_leakage",
]
