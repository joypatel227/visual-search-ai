# Phase 10 Evaluation & Smoke Verification Report

> **Important Scope Notice:** This report documents verified Phase 10 training infrastructure, resource safety gating, and **synthetic smoke-test mechanics** (`datasets/benchmarks/phase10_smoke_and_readiness.json`). Real domain fine-tuning was **NOT** executed and remains **blocked** (`blocked_insufficient_data`) pending expanded human-verified datasets.

## 1. Real-Domain Training Readiness Audit (`vsa-train check-readiness`)

Evaluating the current workspace catalog (`phase09_workspace_eval` + `phase10_training_template.json`):
- **Verdict**: **`blocked_insufficient_data`** (`real_training_eligible = false`, `smoke_test_eligible = true`)
- **Measured Gaps**:
  - Clean unique non-sensitive images: **`32`** (`min_images = 100`)
  - Human-verified queries/captions: **`0`** (`min_queries = 100`; existing `27` web items are `curated_filename_heuristic` and `4` are `synthetic_fixture`)
  - Unseen-media split sizes: `val = 9 < 20`, `test = 9 < 20`, `split_protocol = "fixed_corpus_query_split"` (`unseen_media_split` required)
  - LoRA / Partial / Full fine-tuning real runs: **`blocked_incompatible_runtime`** (`torch_cuda_available = False`, no `peft`, limited host RAM `1.44–2.47 GiB` available)

## 2. Offline CLIP ViT-B/32 Smoke Run Results (`phase10_synthetic_smoke_v1`)

Executed completely offline on CPU FP32 over `12` unseen-media-split geometric PNG fixtures (`train=6`, `val=3`, `test=3`; `24` normalized multi-positive pairs) with `ResidualProjectionAdapter` (`525,313` trainable params vs `151,277,313` frozen CLIP params; `batch_size=4`, `grad_accum=2`, `epochs=4`, `AdamW lr=0.005`, `anchor_reg_weight=0.10`):

| Epoch | Step | LR | Train Batch Loss | Val Loss | Val Recall@1 | Val MRR@5 | Val Pos-Neg Margin |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | `0.004752` | `0.867685` | `1.283545` | `0.833333` | `0.916667` | `+0.093585` |
| 2 | 4 | `0.003056` | `0.595626` | `1.224318` | `0.833333` | `0.916667` | `+0.109228` |
| 3 | 6 | `0.000941` | `0.425051` | `1.247843` | `0.833333` | `0.916667` | `+0.112168` |
| 4 | 8 | `0.000250` | `1.178406` | `1.265089` | `0.833333` | `0.916667` | `+0.110785` |

### Before vs. After Smoke Metrics

| Split | Metric | Frozen CLIP Baseline | Adapted Residual Head | Delta |
|---|---|---:|---:|---:|
| Validation (`3` imgs, `6` pairs) | Contrastive Loss | `1.355099` | `1.283545` | `-0.071554` |
| Validation (`3` imgs, `6` pairs) | `Recall@1` | `1.000000` | `0.833333` | `-0.166667` |
| Validation (`3` imgs, `6` pairs) | `MRR@5` | `1.000000` | `0.916667` | `-0.083333` |
| Validation (`3` imgs, `6` pairs) | Pos-Neg Cosine Margin | `+0.078500` | `+0.093585` | `+0.015085` |
| Unseen Test (`3` imgs, `6` pairs) | Contrastive Loss | `1.466445` | `1.438563` | `-0.027882` |
| Unseen Test (`3` imgs, `6` pairs) | `MRR@5` | `0.750000` | `0.750000` | `0.000000` |
| Unseen Test (`3` imgs, `6` pairs) | Pos-Neg Cosine Margin | `+0.048738` | `+0.055243` | `+0.006505` |

### Integrity, Isolation & LoRA Verification Outcomes
- `base_clip_weights_unchanged`: **`True`** (all `151,277,313` parameters SHA-256 unchanged)
- `reproducible_exact_match`: **`True`** (identical history across repeated seed `42` runs)
- `interrupt_resume_verified`: **`True`** (paused cleanly after epoch `2`, resumed to epoch `4`)
- `corrupt_checkpoint_rejected`: **`True`** (1-byte `.safetensors` tamper immediately failed SHA-256 check)
- `train_only_mining_verified`: **`True`** (`10` train-only `auto_candidate` links; zero val/test leakage)
- `isolated_adapted_index_verified`: **`True`** (distinct `MLModel` & `VectorIndex` built and searched cleanly)
- `lora_probe`: `48` CLIP `q_proj`/`v_proj` layers detected; last-vision-block probe injected `12,288` LoRA params over `2,362,368` frozen weights (`probe_loss = 0.717137`, `lora_grad_norm = 1.228032`, `4` Safetensors tensors roundtripped)
- `promotion_decision`: **`rejected`** (baseline CLIP retained cleanly; separate rollback transition verified)
- Persisted experiment artifacts & labeled curves (`loss_curve.png`, `val_metrics_curve.png`): stored under `storage/experiments/20261223T053321Z_749ce81e/`.

