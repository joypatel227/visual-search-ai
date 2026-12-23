# Offline Model Lifecycle & Runtime Safety

## 1. Offline-First & Lazy Model Guarantee

- Automatic weight downloads are strictly disabled during FastAPI startup, runtime API calls, and tests (`offline_mode=True`, `local_files_only=True`).
- Heavyweight PyTorch weights (**CLIP ViT-B/32** `openai/clip-vit-base-patch32` revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, ~`608.86 MB`; **RT-DETR R18vd** `PekingU/rtdetr_r18vd` revision `ac77a11ff0170a41b771c03264987f8ce2b0d753`, ~`80.91 MB`) remain unloaded at server startup (`idle RSS ~278.8 MB`).
- Lightweight dashboard/readiness inspections (`GET /v1/dashboard/summary`, `GET /v1/models/status`, `GET /v1/training/readiness`, `GET /v1/search/capabilities`) inspect SQLite tables and local directory manifests without importing or loading neural tensors into RAM.

## 2. Read-Only Model Endpoints

- `GET /v1/models`: Lists registered and approved embedding models alongside offline artifact verification (`available`, `missing_files`, `storage_root` relative info without leaking host paths).
- `GET /v1/models/status`: Reports offline artifact availability for default CLIP and RT-DETR models, loaded state of `EncoderRegistry` & `DetectorRegistry` slots, selected compute device (`cpu` under current CPU-only `torch 2.13.0+cpu`), and `faiss_available` (`false`).
- `GET /v1/models/default`: Exposes `ModelAdaptationLifecycleService.resolve_active_model()` showing whether active retrieval uses `"pretrained_baseline"` (`openai/clip-vit-base-patch32`) or an explicitly promoted adapted checkpoint.
- `GET /v1/models/adaptations`: Lists versioned adapted projection/LoRA registrations in `adapted_model_versions`, including explicit rejection reasons (`smoke_test_ineligible`, metric regressions) and active/archived lifecycle status.
- `GET /v1/models/{model_id:path}`: Inspects a specific registered model record or identifier.

## 3. Model-to-Index Compatibility & Training Execution Boundary

- **Index Isolation**: Vector indexes track `model_id`, `model_identifier`, `model_revision`, and `preprocessing_fingerprint`. Unified search rejects mismatched `model_id` queries (`422 model_index_mismatch`) and never mixes baseline CLIP vectors with adapted checkpoint vectors inside the same vector index.
- **Training Boundary (`vsa-train`)**: Model training and promotion do **not** run via HTTP API requests. `GET /v1/training/readiness` and `GET /v1/training/experiments` strictly inspect persisted Phase 10 readiness gates (`blocked_insufficient_data` when `< 100` unique verified images / `< 100` verified captions; `blocked_incompatible_runtime` for full LoRA/backbone training on CPU-only PyTorch) and sanitized experiment logs. Actual training runs stay confined to the offline `vsa-train` CLI under bounded memory limits.

