# Frozen-Encoder Projection Adaptation

## 1. Architecture (`ml/training/adapters/projections.py`)

When fine-tuning full dual-encoder backbones is unsafe or overparameterized relative to dataset size (`100–300` images, CPU runtime), Phase 10 freezes CLIP ViT-B/32 (`151,277,313` parameters untouched) and trains compact projection heads directly over cached unit-norm 512-d Float32 embeddings:

| Adapter Class | Mechanism | Behavior at Step 0 | Parameter Count (Shared `d=512`) |
|---|---|---|---|
| `IdentityProjectionAdapter` | $x / \|x\|_2$ | Exact frozen CLIP baseline | 0 |
| `LinearProjectionAdapter` | $\text{norm}(Wx + b)$ | Initialized $W = I, b = 0$ (exact identity when square) | 262,656 |
| `ResidualProjectionAdapter` | $\text{norm}(x + \alpha \cdot W_2\,\text{GELU}(W_1 x))$ | Near-zero $W_2 \sim \mathcal{N}(0, 10^{-3})$, learnable $\alpha$ (`0.25`) | 525,313 |
| `MLPProjectionAdapter` | $\text{norm}(\text{Linear}(\text{GELU}(\text{LayerNorm}(\text{Linear}(x)))))$ | Non-linear bottleneck mapping | 526,336 |

`MultimodalProjectionHead` supports either weight-tied shared geometry (`shared_weights=True`, preserving a single symmetric embedding manifold) or separate modality branches (`image_proj` vs `text_proj`).

## 2. Drop-In MultimodalEncoder Compatibility (`AdaptedMultimodalEncoder`)

`AdaptedMultimodalEncoder` implements the exact Phase 03 `MultimodalEncoder` contract (`load`, `unload`, `encode_image`, `encode_images`, `encode_text`, `encode_texts`, `get_model_info`, `get_embedding_dimension`, `get_preprocessing_config`, `get_device_info`) by delegating raw feature extraction to the frozen base encoder and mapping Float32 vectors through the Safetensors projection head inside `torch.inference_mode()`.

Every adapted encoder emits a distinct `EncoderModelInfo` (`provider="local_adapter"`, `architecture="CLIP+residual"`, parent model provenance in `model_configuration`), registering a cleanly isolated `MLModel` row in SQLite without disturbing baseline CLIP artifacts or indexes.

## 3. Verification Under Offline CLIP Smoke Execution

During `vsa-train smoke-test`:
- All `151,277,313` frozen CLIP ViT-B/32 weights matched exact SHA-256 tensor digests before and after 4-epoch projection optimization (`base_clip_weights_unchanged: true`).
- `AdaptedMultimodalEncoder` encoded all 12 fixture assets into an isolated `MLModel` (`smoke_adapted_residual_image_v1`) and served top-$K$ queries independently of baseline CLIP.

