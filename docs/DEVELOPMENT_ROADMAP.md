# Development Roadmap

| Phase | Scope | Status |
| ----- | ----- | ------ |
| 01 | Local project foundation | Completed |
| 02 | Dataset preparation and media processing | Completed |
| 03 | Multimodal models and embedding engine | Completed |
| 04 | Vector indexing and semantic search | Completed |
| 05 | Object-level retrieval | Completed |
| 06 | Compositional image-text retrieval | Completed |
| 07 | Video semantic search | Completed |
| 08 | Hybrid retrieval and re-ranking | Completed |
| 09 | Model comparison and ML evaluation | Completed |
| 10 | Fine-tuning infrastructure & smoke verification | Infrastructure & smoke verification completed; real domain fine-tuning gated (`blocked_insufficient_data` / CPU runtime) |
| 11 | Backend API completion | Completed |
| 12 | Professional frontend (Next.js + TypeScript) | Completed |
| 13 | Local verification, optimization & documentation | Completed |

## Hardware-Informed Planning Notes for Upcoming Phases

Based on Phase 01 environment inspection (`RTX 4050 Laptop GPU 6 GB VRAM`, `15.70 GB RAM`, `i5-13420H`, `~9.58 GB` free on `D:\`, `~1.02 GB` free on `C:\`):
- **Model Selection**: Favor compact/medium backbones initially (e.g., `ViT-B-32` / `ViT-B-16` CLIP, `SigLIP-base`, `YOLOv8n/s`) that fit comfortably within 6 GB VRAM and constrained system RAM/disk.
- **PyTorch Runtime**: Before Phase 03/10 GPU execution, evaluate freeing disk space (`~3+ GB`) to replace the global CPU-only PyTorch wheel (`2.13.0+cpu`) with a CUDA-enabled wheel, or run smaller batches on CPU.
- **Cache Location**: Direct `HF_HOME`, `TORCH_HOME`, and model artifacts into `storage/models/` (on `D:\`) rather than `C:\Users\<user>\.cache` due to low free space on `C:\`.

