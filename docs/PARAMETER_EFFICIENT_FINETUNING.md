# Parameter-Efficient Fine-Tuning (Native PyTorch LoRA)

## 1. Environment Compatibility & Package Constraints

At Phase 10 environment inspection (`2026-12-23`):
- Global Python `3.13.7`, PyTorch `2.13.0+cpu`, Transformers `5.14.1`, Safetensors `0.8.0`.
- Optional Hugging Face `peft`, `accelerate`, and `bitsandbytes` are **`NOT_INSTALLED`**.
- Available host RAM (`~1.44–2.47 GiB`) and CPU-only PyTorch preclude full-backbone LoRA runs over large image batches without risk of memory exhaustion or excessive CPU step latency (`~3.59 GiB` estimated peak RAM).

## 2. Native PyTorch `LoRALinear` Implementation (`ml/training/adapters/lora.py`)

To avoid external `peft` dependency installation while keeping clean architectural parity:
- `LoRALinear(base_linear, config=LoRAConfig(rank=4, alpha=8.0, dropout=0.05, target_modules=("q_proj", "v_proj")))` wraps each matched `nn.Linear` with `base_linear.requires_grad_(False)`, Kaiming-initialized $A \in \mathbb{R}^{r \times d_{\text{in}}}$, and zero-initialized $B \in \mathbb{R}^{d_{\text{out}} \times r}$ so $\Delta W = \frac{\alpha}{r} B A \equiv 0$ at initialization.
- Read-only `.weight` and `.bias` properties expose frozen base tensors safely to downstream inspection routines without mutating `state_dict()`.
- `save_lora_weights()` and `load_lora_weights()` serialize strictly `lora_A` / `lora_B` Float32 tensors into Safetensors (`weight_format="safetensors"`).

## 3. Verified Real CLIP Submodule Coverage & Gating

- Inspecting offline `openai/clip-vit-base-patch32` (`inspect_lora_compatibility`) identified **`48`** matching `q_proj`/`v_proj` linear layers spanning all text and vision transformer encoder layers.
- Executing a memory-bounded single-step forward/backward probe on a cloned copy of CLIP's final vision self-attention block (`layers[-1].self_attn`) produced:
  - Trainable LoRA parameters: **`12,288`** (`lora_A`/`lora_B` on `q_proj` & `v_proj`) vs **`2,362,368`** frozen block parameters.
  - Non-zero finite gradient norm: **`1.228032`** (`probe_loss = 0.717137`) and verified **`4`**-tensor Safetensors save/load roundtrip.
- Real domain LoRA training via `vsa-train train-lora` remains explicitly gated (`blocked_insufficient_data` or `blocked_incompatible_runtime` without CUDA & verified pilot data) rather than claiming full-backbone LoRA training succeeded on CPU.

