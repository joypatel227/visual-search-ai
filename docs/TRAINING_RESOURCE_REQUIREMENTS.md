# Training Resource Requirements & Hardware Assessment

## 1. Live Environment Measurements (2026-12-23)

Measured via `ml/training/readiness.py:inspect_training_host_resources()` prior to and during smoke execution (`datasets/benchmarks/phase10_smoke_and_readiness.json`):

| Resource Dimension | Measured Value |
|---|---|
| Operating System | `Windows-11-10.0.26300-SP0` |
| Python Runtime | Global `C:\Python313\python.exe` (`3.13.7`, no virtualenv) |
| CPU Cores | `12` logical (`Intel Core i5-13420H`) |
| `C:\` Free Storage | `2.280 GiB` |
| `D:\` Free Storage | `9.789–9.880 GiB` |
| Physical RAM | `15.701 GiB` total / `1.435–2.465 GiB` available |
| Windows Commit Memory | `29.130 GiB` total / `2.370–3.736 GiB` available |
| PyTorch Build | `2.13.0+cpu` (`torch_cuda_available = False`) |
| Physical GPU | NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM, unused by CPU PyTorch) |
| Installed ML Packages | `torch 2.13.0`, `transformers 5.14.1`, `safetensors 0.8.0` |
| Uninstalled Optional Packages | `peft`, `accelerate`, `bitsandbytes`, `faiss-cpu`, `torchvision`, `mlflow` |
| Cached Base CLIP Artifact | `openai/clip-vit-base-patch32` (`608,864,465` bytes on `D:\`) |

## 2. Per-Level Estimates (`vsa-train estimate-resources`)

| Adaptation Level | Est. Trainable Params | Est. Peak RAM | Min Free RAM Gate | Single Checkpoint | Storage w/ Temp | CPU Practical |
|---|---:|---:|---:|---:|---:|---|
| `baseline_frozen` | `0` | `0.45 GiB` | `0.40 GiB` | `0.50 MB` | `22.28 MB` | Yes |
| `projection` | `524,288` | `0.65 GiB` | `0.40 GiB` | `6.50 MB` | `40.28 MB` | Yes |
| `lora` (`rank=4`) | `196,608` | `3.59 GiB` | `2.00 GiB` | `4.25 MB` | `112.75 MB` | Blocked on CPU/low-RAM |
| `partial_finetune` | `35,000,000` | `6.60 GiB` | `4.00 GiB` | `400.54 MB` | `1,451.62 MB` | Blocked (needs CUDA) |
| `full_finetune` | `151,000,000` | `6.60 GiB` | `4.00 GiB` | `1,728.06 MB` | `5,434.18 MB` | Blocked (needs CUDA) |

## 3. Actual Smoke Execution Telemetry

During single-process sequential offline CLIP ViT-B/32 smoke verification:
- Process RSS before CLIP load: **`235.29 MB`**
- CLIP ViT-B/32 cold load time: **`11,171.03 ms`**
- 4-epoch `ResidualProjectionAdapter` optimization loop duration: **`0.204 s`** (`525,313` trainable / `151,277,313` frozen params)
- Process RSS after end-to-end CLIP load + projection smoke run + LoRA single-block probe + isolated vector indexing: **`1,085.77 MB`**

