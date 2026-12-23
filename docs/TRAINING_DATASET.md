# Training Dataset Specification & Leakage Prevention

## 1. Versioned Training Manifest Contract

Implemented in `ml/training/datasets/manifest.py`, the Phase 10 `TrainingDatasetManifest` supports deterministic serialization in both `.json` and `.jsonl` formats alongside canonical SHA-256 dataset fingerprinting (`dataset_fingerprint()`).

Each `TrainingSampleRecord` tracks:
- **Media identity**: `sample_id`, `image_id`, optional `region_id`, safe `relative_image_path` (path-traversal guarded), and `image_sha256` (exact 64-hex digest).
- **Positive & negative supervision**: `positive_caption`, `alternative_positive_captions`, `negative_captions`, `hard_negative_image_ids`, `hard_negative_captions`, optional `object_annotations`, and finite `relevance_grade`.
- **Provenance & status**: `source_provenance`, `usage_permission`, and `annotation_status` strictly constrained to `"human_verified"`, `"auto_candidate"`, or `"synthetic_fixture"`. Detector outputs (`"detector_prediction"`) and placeholder captions (`"REPLACE_WITH_HUMAN..."`) are rejected automatically by `validate_training_manifest()` and `prepare_training_pairs()`.
- **Grouping & isolation metadata**: `split` (`train`, `val`, `test`, `unspecified`), `duplicate_group`, `semantic_group`, and `source_collection`.

## 2. Multi-Positive Pair Preparation

`prepare_training_pairs()` expands each verified record across `[positive_caption, *alternative_positive_captions]`, normalizes whitespace (`normalize_caption`), excludes unreviewed `"auto_candidate"` records unless explicitly opted in, excludes placeholder templates, and deduplicates exact `(image_sha256, normalized_caption)` pairs.

## 3. Unseen-Media Leakage Prevention

Fine-tuning evaluation uses strict **`unseen_media_split`** partitioning (`create_unseen_media_training_splits()`), unlike fixed-corpus retrieval benchmarks where query splits share one corpus. Using Union-Find connected clustering over:
1. Exact `image_sha256` checksums and `image_id`
2. Explicit `duplicate_group`
3. Shared `semantic_group`
4. Shared `source_collection`
5. `16x16` low-resolution visual near-duplicate signatures (`cosine >= 0.985`)

All coupled media remain within the exact same partition, and any `hard_negative_image_ids` crossing split boundaries are stripped cleanly. `validate_training_split_leakage()` audits all five channels plus cross-split hard-negative links prior to training.

## 4. Current Local Workspace Status & Annotation Template

Re-auditing the approved non-sensitive local staging assets (`datasets/processed/phase09_workspace_manifest.json`) confirms:
- `unique_images = 32` valid clean staged images (`33` unique non-sensitive workspace images prior to benchmark staging), `total_samples = 31` queries (`27` filename heuristics, `4` synthetic video queries), **`human_verified_samples = 0`**, and `split_protocol = "fixed_corpus_query_split"`.
- A non-sensitive blank human annotation template was generated cleanly at `datasets/processed/phase10_training_template.json` (`32` deduplicated local images, `human_verified_samples = 0`, all captions tagged `REPLACE_WITH_HUMAN_VERIFIED_TRAINING_CAPTION`) without exposing any private workspace folders.

Because both image volume (`32 < 100`) and verified labels (`0 < 100`) sit below pilot minimums, real domain fine-tuning remains cleanly blocked until human-verified multi-image domain collections are curated.

