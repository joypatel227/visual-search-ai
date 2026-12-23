# Model Versioning & Isolated Index Spaces

## 1. Database Schema Extension (`0007_phase10_model_adaptation`)

Migration `0007_phase10_model_adaptation` extends SQLite cleanly while leaving all Phase 02–09 tables unaltered:
- **`training_runs`**: Audits every training or blocked run (`id`, `run_name`, `adaptation_level`, `adapter_type`, `base_model_id` FK -> `ml_models.id`, `base_model_identifier`, `base_model_revision`, `dataset_id`, `dataset_version`, `dataset_checksum`, `status`, `readiness_status`, `trainable_params`, `frozen_params`, `best_epoch`, `best_step`, `best_val_metric`, `best_checkpoint_path`, `checkpoint_checksum`, `config_json`, `metrics_json`, `random_seed`, `error_summary`).
- **`adapted_model_versions`**: Links an isolated adapted `MLModel` (`ml_model_id` unique FK -> `ml_models.id`) to its frozen baseline parent (`parent_ml_model_id` FK `ON DELETE RESTRICT`) and `training_run_id` (`ON DELETE SET NULL`), tracking `adaptation_level`, `adapter_type`, `lifecycle_status` (`experimental`, `validated`, `promoted`, `rejected`, `rolled_back`), `adapter_checksum`, `checkpoint_relative_path`, `dataset_version`, `validation_metrics_json`, `resource_requirements_json`, and a SQLite partial unique index **`ix_uq_adapted_model_versions_single_promoted`** enforcing at most one active promoted version (`is_active_promoted = 1`) at any instant.

## 2. Vector Space & Embedding Isolation

`ModelAdaptationLifecycleService.register_adapted_model()` explicitly forbids registering an adapted version with the parent baseline's `(model_identifier, model_revision)` tuple.

When an `AdaptedMultimodalEncoder` generates embeddings (`EmbeddingService.encode_media_asset`), SQLite and `.npy` storage place them strictly under the adapted `MLModel.id`, and `VectorIndexService.create_index()` / `build_or_rebuild_index()` creates a dedicated `VectorIndex` (`smoke_adapted_residual_image_v1`) completely isolated from `smoke_base_clip_image_v1`. Mixing embeddings across pretrained and adapted vector spaces is impossible.

## 3. CLI Inspection

- `python -m pipelines.training.cli register-model` lists all adapted versions and the currently resolved active model (`resolve_active_model()`).
- `python -m pipelines.training.cli compare` summarizes persisted `training_runs` and `adapted_model_versions`.

