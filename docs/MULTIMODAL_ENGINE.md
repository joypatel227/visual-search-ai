# Multimodal AI Engine

## 1. CLIP Architecture & Conceptual Foundations

`visual-search-ai` uses **OpenAI CLIP (`openai/clip-vit-base-patch32`)** as its local multimodal baseline (`512`-dimensional shared semantic embedding space):

- **Vision Transformer (ViT-B/32) Image Encoder**:
  - Accepts `224 x 224` RGB images split into non-overlapping `32 x 32` pixel patches (`(224/32)^2 = 49` patch tokens + 1 `[CLS]` token = 50 sequence tokens).
  - Applies learned linear patch projection, positional embeddings, and a 12-layer Transformer encoder (`768` hidden width).
  - Extracts `pooler_output` and applies the learned linear **visual projection** (`768 -> 512`) into the shared multimodal space.
- **Transformer Text Encoder**:
  - Uses byte-level BPE tokenization (`CLIPTokenizer`, vocabulary size `49,408`) with `[CLS]`/`[SOS]` and `[EOS]` tokens and a maximum context window of **`77` tokens**.
  - Runs a causal 12-layer Transformer (`512` hidden width) and projects the `[EOS]` pooled representation (`text_projection`: `512 -> 512`) into the same shared space.
- **Contrastive Pretraining Objective**:
  - CLIP is trained contrastively (InfoNCE / symmetric cross-entropy over `N x N` image-text cosine similarity matrices scaled by learned temperature) to pull matched `(image, text)` pairs together and push mismatched pairs apart.
- **Transformers 5.x Output Handling**:
  - In `transformers 5.14.1`, `CLIPModel.get_image_features()` and `get_text_features()` return `BaseModelOutputWithPooling` (with the projected `512`-d tensor in `.pooler_output`) rather than a raw `torch.Tensor`. `extract_projected_tensor()` in [clip_encoder.py](file:///d:/Shriyu/visual-search-ai/ml/encoders/clip_encoder.py) handles both Transformers 5.x `BaseModelOutputWithPooling` and raw `torch.Tensor` outputs uniformly.

## 2. Shared Encoder Contract (`ml/encoders/`)

Implemented in [base.py](file:///d:/Shriyu/visual-search-ai/ml/encoders/base.py) (`MultimodalEncoder`) and [registry.py](file:///d:/Shriyu/visual-search-ai/ml/encoders/registry.py) (`EncoderRegistry`):
- Operations: `load()`, `unload()`, `encode_image()`, `encode_images()`, `encode_text()`, `encode_texts()`, `get_model_info()`, `get_embedding_dimension()`, `get_preprocessing_config()`, and `get_device_info()`.
- Designed cleanly so future encoders (such as `SigLIP`) plug into the same contract without altering persistence or API schemas.
- **Lazy Loading & Concurrency**: FastAPI keeps encoders unloaded at startup (`~89.7 MB` RSS). Synchronous inference routes execute in Starlette's worker threadpool while an `RLock` inside `CLIPMultimodalEncoder` serializes forward passes to bound memory on 16 GB hosts.

## 3. Image & Text Encoding Pipelines

### Image Encoding
1. Verifies `MediaAsset.processing_status == "ready"` and resolves original file under `storage/images/` (never uses thumbnails).
2. Decodes and applies EXIF orientation correction + RGBA/grayscale-to-RGB compositing via Phase 02 [image.py](file:///d:/Shriyu/visual-search-ai/ml/preprocessing/image.py) without modifying originals.
3. Passes the RGB Pillow image to the model's `CLIPProcessor` (`224x224` resize/center crop, `1/255` rescale, CLIP `mean`/`std` normalization applied exactly once).
4. Runs `model.eval()` + `torch.inference_mode()`, converts projected features to `Float32`, validates finiteness/non-zero norm, and L2-normalizes.

### Text Encoding & Tokenization Policy
- **Characters vs. Words vs. Tokens**: BPE subword tokenization splits punctuation, rare words, and compound identifiers into subword tokens (`~1.2–1.5x` word count on average).
- **Explicit Context Policy**: `encode_texts()` first tokenizes with `truncation=False` to count exact tokens against `max_context_tokens` (`77`). If exceeded and `truncate=False`, it returns `422 text_context_exceeded`. When `truncate=True`, it records `was_truncated=True`, `original_token_count`, and `used_token_count=77`—never silently truncating.

## 4. Model Limitations

- English-centric pretraining distribution (`openai/clip-vit-base-patch32`, MIT license).
- Strict `77`-token text context ceiling.
- Low-resolution `224x224` center-cropped vision input struggles with tiny text (OCR), fine-grained counting, and spatial edge details.
- Cosine similarity is an uncalibrated geometric angle in `[-1, 1]` and must not be presented as a calibrated probability or confidence percentage.

