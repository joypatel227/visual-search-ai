# Phase 10 Training Architecture

## 1. Purpose & Engineering Stance

Phase 10 introduces a complete, reproducible, resource-aware model adaptation and fine-tuning framework under `ml/training/`, `pipelines/training/`, `configs/training/`, and Alembic migration `0007_phase10_model_adaptation`.

Its primary engineering rule is **scientific validity and resource safety first**:
- Pretrained zero-shot CLIP (`openai/clip-vit-base-patch32`, rev `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) remains untouched as the immutable baseline.
- Domain fine-tuning cannot run unless the **13-point Training Readiness Gate** (`ml/training/readiness.py`) approves both dataset quality/size and local host runtime headroom.
- On the current development workstation (`32` clean non-sensitive workspace images, `0` human-verified training captions, CPU-only `torch 2.13.0+cpu`), real domain fine-tuning is **programmatically blocked (`blocked_insufficient_data`)**, while pipeline mechanics are exercised cleanly through a bounded synthetic **smoke-test mode (`ready_for_smoke_test_only`)**.

## 2. Adaptation Hierarchy

| Level | Module(s) | Trainable Scope | CPU Practicality | Current Gate Status |
|---|---|---|---|---|
| 0. Baseline Frozen | `IdentityProjectionAdapter` | 0 params | Always ready | Active production baseline |
| 1. Projection Head | `LinearProjectionAdapter`, `ResidualProjectionAdapter`, `MLPProjectionAdapter` | 524,288–525,313 params over frozen 512-d embeddings | Yes (~0.65 GiB peak est.) | Infrastructure verified; real training `blocked_insufficient_data` |
| 2. Native PyTorch LoRA | `LoRALinear`, `inject_lora_adapters` | Low-rank `A/B` deltas on `q_proj`, `v_proj` | Probe only; full run requires CUDA/RAM headroom | Single-block CLIP probe verified; real training `blocked_incompatible_runtime` |
| 3. Partial / Full Fine-Tuning | Gated in readiness & config | Transformer blocks / all 151.3M params | No (requires CUDA + 4+ GiB free RAM) | `blocked_incompatible_runtime` |

## 3. Package & Module Layout

```text
ml/training/
├── readiness.py                 # Host resource probe, estimation, & 13-point Training Readiness Gate
├── datasets/manifest.py         # Versioned JSON/JSONL training manifests, pair prep, & unseen-media splits
├── mining/hard_negatives.py     # Offline train-only mining with false-negative protection & auto_candidate tags
├── losses/contrastive.py        # Symmetric InfoNCE, multi-positive mask, anchor preservation, triplet/margin
├── adapters/
│   ├── projections.py           # Identity / Linear / Residual / MLP heads + AdaptedMultimodalEncoder
│   └── lora.py                  # Native pure-PyTorch LoRALinear injection & Safetensors export/load
├── checkpoints/manager.py       # Atomic Safetensors weights + dual SHA-256 + pruning + safe resume
├── optimization/
│   ├── batches.py               # Deterministic seedable pair sampler & cross-microbatch caveat
│   └── engine.py                # TrainingEngine (AdamW/SGD, Cosine/Linear warmup, grad accum, interrupt/resume)
└── validation/
    ├── registry_lifecycle.py    # Isolated MLModel/AdaptedModelVersion tracking, promotion gate, & rollback
    └── tracking.py              # Reproducible JSON/CSV/JSONL experiments & labeled PNG training curves

pipelines/training/
├── runner.py                    # Readiness audit, guarded training entry, & end-to-end CLIP smoke runner
└── cli.py                       # `vsa-train` CLI with 18 subcommands
```

## 4. Mandatory Training Readiness Gate

Before any real optimization runs, `evaluate_training_readiness()` audits 13 explicit dimensions and emits one of 7 mutually explicit verdicts:
- `ready_for_training`
- `ready_for_smoke_test_only`
- `blocked_insufficient_data`
- `blocked_insufficient_memory`
- `blocked_insufficient_storage`
- `blocked_incompatible_runtime`
- `blocked_missing_annotations`

Default pilot minimums configured in `configs/training/phase10_baseline.json`:
- `min_unique_images = 100` (target range `100–300`)
- `min_verified_queries = 100` (target range `100–200`)
- `min_val_queries = 20`, `min_test_queries = 20`, `min_hard_negative_links = 20`
- `require_unseen_media_split = true`, `require_human_verified_labels = true`

## 5. Isolation From Operational Search

Adapted models never overwrite `openai/clip-vit-base-patch32` `MLModel` records, `.npy` embeddings, or vector indexes. Every adapted adapter registers a distinct `(model_identifier, model_revision)` pair linked cleanly via `parent_ml_model_id` and operates inside its own `MLModel` -> `MediaEmbedding` -> `VectorIndex` space.

