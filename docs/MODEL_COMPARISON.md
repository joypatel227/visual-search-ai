# Multimodal Model & Object Detector Comparison

## 1. Environment & Resource Safety Gate Verdict

Measured host resources on `D:\Shriyu\visual-search-ai`:
- **Disk**: `C:\` free `8.952 GiB`, `D:\` free `9.929 GiB`.
- **Host Memory**: `15.701 GiB` physical RAM with tight headroom (`~0.41–0.56 GiB` free physical RAM; `~3.39 GiB` available Windows commit memory during benchmarks).
- **Compute**: `Python 3.13.7` (global), `torch 2.13.0+cpu` (`cuda.is_available() == False`), Intel Core i5-13420H (`12` logical cores), RTX 4050 Laptop GPU (`6141 MiB` VRAM, unused under CPU PyTorch).
- **Blocked Dependencies / Downloads**: Zero external downloads executed (`no_automatic_downloads`); `torchvision`, `faiss-cpu`, and `mlflow` remain absent; alternative weights stay marked `blocked_uncached_resource_gate`.

## 2. Multimodal Encoders Comparison Matrix

| Model ID | Family & Objective | Dim / Res / Context | Approx Weights | Offline Runtime Status | Measured / Expected CPU Suitability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `openai/clip-vit-base-patch32` | CLIP ViT-B/32 (WIT-400M InfoNCE) | 512-d / 224 / 77 tok | 608.86 MB (`.bin`) | **`available_offline`** | **Verified**: `10.72 ms` warm text, `67.50 ms` warm image (`14.82 img/s`), `465.79 MB` RSS |
| `openai/clip-vit-base-patch16` | CLIP ViT-B/16 (WIT-400M InfoNCE) | 512-d / 224 / 77 tok | ~599 MB | `blocked_uncached_resource_gate` | *Documented theoretical*: ~3.5–4x slower vision forward pass on CPU vs ViT-B/32 |
| `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | OpenCLIP ViT-B/32 (LAION-2B) | 512-d / 224 / 77 tok | ~605 MB | `blocked_uncached_resource_gate` | *Documented theoretical*: Similar CPU cost to OpenAI ViT-B/32; separate index space |
| `google/siglip-base-patch16-224` | SigLIP ViT-B/16 (Sigmoid pairwise) | 768-d / 224 / 64 tok | ~813 MB | `blocked_uncached_resource_gate` | *Documented theoretical*: Higher memory & 50% larger vectors; better calibration potential |
| `google/siglip2-base-patch16-224` | SigLIP 2 (Sigmoid + captioning/distill) | 768-d / 224 / 64 tok | ~860 MB | `blocked_uncached_resource_gate` | *Documented theoretical*: Recommended for GPU execution; too heavy under 0.56 GiB free RAM |

*Note*: Benchmark metrics exist **strictly** for `openai/clip-vit-base-patch32`; uncached entries reflect documented architecture specs only (`build_model_inventory_matrix`), and `CLIPMultimodalEncoder` supports `AutoModel`/`AutoProcessor` (`padding="max_length"`) for SigLIP once approved weights are cached.

## 3. Object Detectors Comparison Matrix

| Detector ID | Family & License | Vocabulary / NMS | Approx Weights | Offline Runtime Status | Measured / Expected Profile |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PekingU/rtdetr_r18vd` | RT-DETR ResNet-18d (`Apache-2.0`) | 80 COCO / NMS-free | 80.91 MB (Safetensors) | **`available_offline`** | **Verified**: `360.60 ms` mean CPU latency; zero `torchvision`; emits false positives on abstract UI mockups |
| `hustvl/yolos-tiny` | YOLOS ViT-Tiny (`Apache-2.0`) | 80 COCO / Hungarian set | ~26 MB | `blocked_uncached_resource_gate` | *Documented theoretical*: Pure-PIL processor compatible; untested locally |
| `IDEA-Research/grounding-dino-tiny` | Grounding DINO Swin-T (`Apache-2.0`) | Open-vocabulary phrase grounding | ~690 MB | `blocked_uncached_resource_gate` | *Documented theoretical*: High CPU latency + ~1.5 GB extra memory; suited to batch GPU phase |

