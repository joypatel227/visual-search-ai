# Checkpoint Management & Safe Resume

## 1. Local Checkpoint Layout (`storage/checkpoints/` on `D:\`)

Managed by `ml/training/checkpoints/manager.py`, every training run isolates artifacts under `storage/checkpoints/<run_id>/`:

```text
storage/checkpoints/<run_id>/
├── epoch_001/
│   ├── adapter_weights.safetensors   # Float32 CPU contiguous adapter tensors
│   ├── checkpoint_metadata.json      # Provenance, hyperparameters, metrics, & SHA-256 checksums
│   └── trainer_state.pt              # Optional optimizer/scheduler state loaded via weights_only=True
├── ...
├── best/                             # Atomic protected copy of best-validation checkpoint
└── interrupted/                      # Atomic protected snapshot written cleanly on interruption
```

## 2. Integrity Verification & Safe Deserialization

- **Dual Checksum Guarantee**: Every checkpoint records both `weights_sha256` (exact SHA-256 of `adapter_weights.safetensors`) and `checkpoint_checksum` (SHA-256 over canonical serialized `checkpoint_metadata.json` + `weights_sha256`).
- **Atomic Writes**: Tensors and JSON serialize into `.tmp_<name>_<uuid>` before atomic `os.replace()` promotion into place, preventing torn files on crash or interrupt.
- **No Blind Pickle Execution**: Adapter tensors use Safetensors exclusively; optional resume optimizer/scheduler tensors load strictly with `torch.load(..., map_location="cpu", weights_only=True)`.
- **Bounded Pruning**: `_prune_checkpoints()` removes older rotating epoch folders beyond `retain_last_k` (`2–3`) while permanently protecting `best/` and `interrupted/`.
- **Incompatibility & Corruption Rejection**: `load_training_checkpoint()` rejects checksum tampering (`error_code="corrupted_checkpoint"`) and base-model, revision, or adapter architecture mismatches (`error_code="incompatible_checkpoint"`) before returning weights.

## 3. Verification Outcomes

- Unit tests and the offline CLIP smoke test verified exact resume continuation from `epoch_002` `interrupted/` through `epoch_004`, preserved `best/` discovery via `list_training_checkpoints()`, immediate rejection upon 1-byte `.safetensors` mutation (`corrupt_checkpoint_rejected: true`), and rejection of incompatible `base_model_identifier` loads.

