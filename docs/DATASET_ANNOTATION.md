# Dataset Specification, Inventory & Human Annotation Workflow

## 1. Versioned Dataset Manifest Schema

Evaluation datasets are serialized as reproducible `.json` or `.jsonl` files validated by `ml.evaluation.datasets.manifest.validate_manifest`.

Each manifest declares:
- Top-level provenance: `dataset_id`, `version`, `description`, `created_at_utc`, `split_protocol`, `notes`, and deterministic `manifest_checksum()` (SHA-256 of canonical compact JSON).
- Media records (`EvalMediaRecord`): `media_id`, sandbox-safe `relative_path`, `sha256_hash`, `media_type` (`image` | `video`), `source_provenance`, `license_or_permission`, `collection_group`, `width`, `height`, `duration_ms`, and `split`.
- Query records (`EvalQueryRecord`): `query_id`, `query_text`, `category`, `split`, `reference_media_id`, `reference_region_id`, `paraphrase_group`, `relevant_media_ids`, `graded_relevance`, `relevant_boxes` (`EvalBoxAnnotation` with `ignore`), `relevant_intervals` (`EvalIntervalAnnotation`), `hard_negative_media_ids`, `exclude_class_labels`, `positive_concepts`, `negative_concepts`, `is_no_match`, `media_type_filter`, explicit `annotation_origin` (`human_verified` | `curated_filename_heuristic` | `synthetic_fixture`), and `annotation_notes`.

### Integrity Checks Enforced
`validate_manifest` rejects:
- Duplicate `media_id` or `query_id` entries.
- Missing files on disk, path traversal (`..` / absolute paths / symlink escapes), or SHA-256 checksum mismatches.
- Non-positive image dimensions (`width`/`height`) or video `duration_ms`.
- Overlap between `relevant_media_ids` and `hard_negative_media_ids`.
- `is_no_match=True` queries defining positive media/box/interval targets.
- Non-finite/negative `graded_relevance`, inverted/out-of-bounds bounding boxes, or invalid/out-of-duration timestamp intervals.

## 2. Authorized Local Media Inventory (Phase 09 Audit)

Scanning strictly authorized non-sensitive local directories (`D:\Shriyu\website\dist\assets`, `D:\Shriyu\videos`) while excluding all private/client folders (`PostGuard`, `rakshana-app`, `Aakash bhai`):
- **Valid unique non-sensitive images**: `33` (`32` ingested from `website/dist/assets` into `datasets/processed/phase09_staging`).
- **Valid unique local videos**: `3` (`hero-tablet-video.mp4` + `webm` + desktop clip).
- **Codec/Extension Mismatches Rejected**: `5` files (`postguard-hud.png` and `avatar-1.webp`..`avatar-4.webp`, which contain JPEG bitstreams under `.png`/`.webp` extensions and are rejected safely by `backend/app/modules/media/validation.py`).

| Target Dimension | Phase 09 Generalization Target | Workspace Measured Count | Status |
| :--- | :--- | :--- | :--- |
| Clean unique real images | 100–300 | 33 (`32` staged) | Incomplete (below target) |
| Clean unique real videos | 10–20 | 3 (`1` staged + `2` FFmpeg synthetic fixtures) | Incomplete (below target) |
| Manually reviewed queries | 100–200 | 31 (`curated_filename_heuristic` + `synthetic_fixture`) | Incomplete (benchmark-framework ready) |
| Explicit no-match OOD queries | >= 20 | 8 (`dev=3`, `val=3`, `test=2`) | Incomplete (`calibration` blocked cleanly) |

## 3. Expanding Datasets Manually Without Fabricating Judgments

To scale cleanly toward generalization targets:
1. Run the template scanner on an authorized local media directory:
   ```powershell
   vsa-eval generate-template --source-dir D:\path\to\authorized_images --output datasets\processed\human_manifest.json
   ```
   A starter unannotated template has been written to `datasets/processed/annotation_template_sample.json`.
2. Replace `REPLACE_WITH_HUMAN_WRITTEN_SEARCH_QUERY` entries with authentic human queries, explicit `relevant_media_ids`, `graded_relevance` (`2.0` primary match, `1.0` partial), `hard_negative_media_ids`, and `is_no_match: true` queries, keeping `annotation_origin: "human_verified"`.
3. Validate integrity and apply deterministic leakage-guarded splits:
   ```powershell
   vsa-eval split-manifest datasets\processed\human_manifest.json --protocol unseen_media_split --output datasets\processed\human_split.json
   vsa-eval validate-manifest datasets\processed\human_split.json --media-root D:\path\to\authorized_images --verify-files --verify-checksums
   ```

