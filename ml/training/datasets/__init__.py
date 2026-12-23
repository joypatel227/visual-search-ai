"""Phase 10 training manifests, pair preparation, leakage audits, and templates."""

from ml.training.datasets.manifest import (
    PreparedTrainingPair,
    TrainingDatasetManifest,
    TrainingManifestValidationReport,
    TrainingSampleRecord,
    compute_training_dataset_stats,
    create_unseen_media_training_splits,
    generate_training_annotation_template,
    load_training_manifest,
    normalize_caption,
    prepare_training_pairs,
    save_training_manifest,
    validate_training_manifest,
    validate_training_split_leakage,
)

__all__ = [
    "PreparedTrainingPair",
    "TrainingDatasetManifest",
    "TrainingManifestValidationReport",
    "TrainingSampleRecord",
    "compute_training_dataset_stats",
    "create_unseen_media_training_splits",
    "generate_training_annotation_template",
    "load_training_manifest",
    "normalize_caption",
    "prepare_training_pairs",
    "save_training_manifest",
    "validate_training_manifest",
    "validate_training_split_leakage",
]
