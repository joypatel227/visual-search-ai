# Object Detection Architecture (Phase 05)

## 1. Resource Safety Gate & Detector Selection

Prior to installing Phase 05 dependencies or downloading weights, the actual local environment was inspected (`2026-12-22`):

- **CPU & RAM**: `13th Gen Intel(R) Core(TM) i5-13420H` (`8` physical / `12` logical cores), `15.7 GiB` physical RAM (`~1.4 GiB` available), `2.66 GiB` Windows commit headroom free (`28.84 GiB` limit).
- **GPU**: NVIDIA RTX 4050 Laptop GPU (`6141 MiB` VRAM), with CPU-only `torch 2.13.0+cpu` (`CUDA available: False`).
- **Disk Space**: `C:\` had only **`0.237 GiB` (`~243 MB`) free**, while `D:\` had **`9.958 GiB` free**.
- **Already Installed Packages**: `transformers 5.14.1` (including pure-PIL `RTDetrImageProcessorPil` and `YolosImageProcessorPil`), `huggingface-hub 1.27.0`, `safetensors 0.8.0`, `scipy 1.16.1`, `pillow 11.3.0`, `numpy 2.2.6`. `torchvision` (`0.29.2` requires `torch>=2.14.0`), `ultralytics` (`AGPL-3.0`), and `faiss-cpu` are **not** installed.

### Candidate Evaluation

| Candidate | Architecture | Weights Format & Size | License | Deps Required on `C:` | Selection Verdict |
| --- | --- | --- | --- | --- | --- |
| **`PekingU/rtdetr_r18vd`** | `RTDetrForObjectDetection` | Safetensors, `80.91 MB` (`80,911,185 B`) | **Apache-2.0** | **None (`0 B`)** via `RTDetrImageProcessorPil` | **Selected Primary Baseline** |
| `hustvl/yolos-tiny` | `YolosForObjectDetection` | Safetensors, `25.98 MB` | Apache-2.0 | None (`0 B`) via `YolosImageProcessorPil` | Approved lightweight fallback |
| `torchvision` SSD/FasterRCNN | `ssd300_vgg16` / MobileNet | `.pth` pickle | BSD-3 | Blocked (`C:` `0.24 GiB`, needs `torch>=2.14`) | Rejected |
| `ultralytics` YOLOv8n | `YOLOv8n` | `.pt` | **AGPL-3.0** | Blocked (`C:` space + copyleft license) | Rejected |
| `IDEA-Research/grounding-dino-tiny` | Open-vocabulary Swin-T | Safetensors, `689.36 MB` | Apache-2.0 | High CPU RAM/latency | Documented for Phase 06+ |

## 2. Selected Detector Provenance & Security Policy

- **Model Identifier**: `PekingU/rtdetr_r18vd`
- **Pinned Revision**: `ac77a11ff0170a41b771c03264987f8ce2b0d753`
- **License**: `Apache-2.0`
- **Weight Artifact**: `model.safetensors` (`80,911,185` bytes, no arbitrary pickle deserialization)
- **Verified Weight SHA-256**: `fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093`
- **Preprocessing Fingerprint**: `2ca7c13652ff0e272ee5153f8bebe5b1058a1706344d76d8376c099f3a3bd8c5`
- **Local Artifact Directory**: `storage/models/PekingU--rtdetr_r18vd/ac77a11ff0170a41b771c03264987f8ce2b0d753/`
- **Execution Policy**: `local_files_only=True`, `trust_remote_code=False`, `model.eval()`, `torch.inference_mode()`, lazy loading (never loaded on FastAPI startup).
- **Post-Processing**: Native NMS-free set prediction (`requires_nms=False`); outputs filtered by `confidence_threshold` (default `0.45`), `max_detections_per_image` (default `25`), and minimum pixel dimensions (`12x12` px, area `>= 144` px^2). Optional `apply_class_aware_nms` is applied only when `requires_nms=True` (e.g., YOLOS).

## 3. Modular Detection Package (`ml/detection/`)

- [base.py](file:///D:/Shriyu/visual-search-ai/ml/detection/base.py): `ObjectDetector` contract, canonical `BoundingBox`, `DetectedObject`, `ImageDetectionResult`, and `DetectorModelInfo`.
- [model_manager.py](file:///D:/Shriyu/visual-search-ai/ml/detection/model_manager.py): `APPROVED_DETECTORS`, explicit CLI download helper, local Safetensors + config validation, and SHA-256 preprocessing fingerprinting.
- [hf_detector.py](file:///D:/Shriyu/visual-search-ai/ml/detection/hf_detector.py): `HFObjectDetector` supporting `RTDetrForObjectDetection` and `YolosForObjectDetection` cleanly in FP32 on CPU (`cuda` / `fp16` guarded via `resolve_inference_execution`).
- [registry.py](file:///D:/Shriyu/visual-search-ai/ml/detection/registry.py): Thread-safe lazy `DetectorRegistry` with clean shutdown unloading.
- [boxes.py](file:///D:/Shriyu/visual-search-ai/ml/detection/boxes.py): Canonical XYXY geometry, `xywh_to_xyxy`, `normalized_to_pixel_xyxy`, `map_resized_box_to_original`, `map_box_after_exif_orientation` (orientations `1..8`), `clip_and_validate_box`, pairwise `compute_iou_matrix`, `apply_class_aware_nms`, and `validate_detection_outputs`.

## 4. Coordinate Normalization & Honest Limitations

- **Canonical Coordinates**: Every stored `MediaRegion` uses original EXIF-corrected image pixels (`x1, y1, x2, y2`) alongside normalized `[0.0, 1.0]` ratios and exact `source_width x source_height` bounds, preventing accidental coordinate drift across resized detector inputs (`640x640`).
- **Closed-Vocabulary Limitation**: `PekingU/rtdetr_r18vd` recognizes strictly the **80 COCO object categories**. Arbitrary unindexed categories (e.g., specific logos, specialized tools, non-COCO signage) are not proposed unless an open-vocabulary detector (such as Grounding DINO) is added in a future phase. Detector confidence scores reflect closed-vocabulary COCO box likelihood and are not calibrated probabilities of semantic relevance.

