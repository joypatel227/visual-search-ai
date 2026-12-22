# Local Model Management & Offline Execution

## 1. Approved Baseline Model Provenance

| Attribute | Value |
| --------- | ----- |
| **Model Identifier** | `openai/clip-vit-base-patch32` |
| **Pinned Revision** | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| **Provider / Origin** | Hugging Face Hub / OpenAI CLIP (Radford et al., 2021) |
| **Architecture** | `CLIPModel` (ViT-B/32 vision + Transformer text, `512`-d shared projection) |
| **License** | MIT |
| **Weight Format** | `pytorch_bin` (`pytorch_model.bin`, loaded securely with `weights_only=True` and `mmap=True` under PyTorch `2.13.0+cpu` + Transformers `5.14.1`; `safetensors` preferred whenever present) |
| **Artifact Footprint** | `608,864,465` bytes (`~580.66 MiB`) across 8 files |
| **Local Storage Path** | `storage/models/openai--clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/` |

## 2. Cache Isolation & Security Controls

Implemented in [model_manager.py](file:///d:/Shriyu/visual-search-ai/ml/encoders/model_manager.py):
- **Cache Redirection**: `configure_hf_environment()` sets `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`, and `TORCH_HOME` inside `storage/models/.hf_cache` on `D:\` before importing `huggingface_hub` or `transformers`, keeping the space-constrained `C:\` drive untouched (`0.91 GB` free).
- **Zero Duplicate Weight Copies**: `download_approved_model()` uses `snapshot_download(..., local_dir=..., allow_patterns=...)` filtering out redundant Flax (`.msgpack`) and TensorFlow (`.h5`) checkpoints (`~1.21 GB` saved).
- **No Arbitrary Code Execution**: `trust_remote_code=False` is enforced everywhere by default (`ALLOW_TRUST_REMOTE_CODE=false`).
- **Offline Enforcement**: FastAPI startup and API requests never trigger automatic downloads. Inference sets `local_files_only=True` and fails with HTTP `503 model_artifacts_missing` and an actionable CLI download command if artifacts are absent.

## 3. Hardware & Precision Policy

Implemented in [hardware.py](file:///d:/Shriyu/visual-search-ai/backend/app/core/hardware.py) (`resolve_inference_execution()`):
- Distinguishes physical NVIDIA GPU presence (`RTX 4050 Laptop GPU`) from PyTorch CUDA support (`torch 2.13.0+cpu` -> `torch.cuda.is_available() == False`).
- Defaults to `cpu` + `fp32` when CUDA is unavailable in PyTorch and logs explicit decision notes.
- Permits `fp16` strictly on verified CUDA devices (`strict_precision=True` rejects `fp16` on CPU with an explicit validation error).

## 4. Model Management Commands

```powershell
# Inspect dependencies, hardware, and default model config
python -m pipelines.indexing.cli check-env

# Explicitly download pinned CLIP ViT-B/32 into storage/models/
python -m pipelines.indexing.cli download-model

# Verify offline artifact availability and fingerprints
python -m pipelines.indexing.cli check-model
```

