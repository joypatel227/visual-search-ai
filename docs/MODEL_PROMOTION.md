# Model Promotion Policy & Rollback Governance

## 1. Evidence-Based Promotion Criteria

Implemented in `ml/training/validation/registry_lifecycle.py:evaluate_promotion_eligibility()`, the pretrained zero-shot CLIP ViT-B/32 model remains the system's active default unless a candidate `AdaptedModelVersion` satisfies **all** configured gates (`configs/training/phase10_baseline.json`):

1. **Non-Smoke Provenance**: `is_smoke_test` must be `False`. Synthetic fixture or smoke-test runs are **never** eligible for promotion.
2. **Validation Gain**: `val_delta_mrr >= 0.015` strictly over unseen-media validation queries.
3. **Unseen-Media Test Gain**: `test_delta_mrr >= 0.005` on untouched held-out unseen media.
4. **No Category Regression**: Worst per-category MRR drop `<= 0.05`.
5. **No-Match Safety**: OOD false-positive rate delta `<= 0.05`.
6. **Inference Latency Budget**: Latency multiplier `<= 1.35x`.
7. **Memory Budget**: Additional RSS overhead `<= 250.0 MB`.
8. **Index Isolation & Determinism**: Isolated `VectorIndex` built/verified AND seed-reproducible training metrics confirmed.

If any single criterion fails, `promote_version()` records `lifecycle_status = "rejected"` with `is_active_promoted = False`, keeping `resolve_active_model()["source"] == "pretrained_baseline"`.

## 2. Single-Promoted DB Constraint & Instant Rollback

- SQLite enforces `ix_uq_adapted_model_versions_single_promoted` on `adapted_model_versions(is_active_promoted) WHERE is_active_promoted = 1`. Promoting a verified candidate transactionally demotes any previously active candidate before promoting the target.
- Calling `ModelAdaptationLifecycleService.rollback_to_parent()` (or `vsa-train rollback-model`) sets `is_active_promoted = False`, `lifecycle_status = "rolled_back"`, and restores `resolve_active_model()` cleanly to the intact parent CLIP baseline.

## 3. Observed Smoke Gate Verdict

When evaluated on `phase10_synthetic_smoke_v1`, `evaluate_promotion_eligibility()` returned **`status = "rejected"`** (`eligible = False`) citing all three violations (`is_smoke_test=True`, `val_delta_mrr = -0.083333 < 0.015`, `test_delta_mrr = 0.0 < 0.005`), confirming the gate protects baseline retrieval against small-sample overfitting.

