# Installation Guide (Local Workstation)

This guide covers reproducible installation using your system's **global Python environment** (no virtual environment created per repository convention), local **FFmpeg**, and **Node.js**.

> **Clean-Machine Verification Scope**: End-to-end build, database migrations, integrity checks, and full-stack execution were verified on Windows 11 AMD64 (`Python 3.13.7`, `Node.js v22.14.0`, `npm 11.5.2`, `FFmpeg 9.0.1`) against isolated SQLite/storage workspaces and cached local weights. A separate fresh-OS virtual machine install has not been executed.

## 1. Prerequisites

| Tool | Required Version | Verified Local Version |
|---|---|---|
| Python | `>= 3.11` | `3.13.7` (global installation) |
| Node.js / npm | `>= 20.x` / `>= 10.x` | `v22.14.0` / `11.5.2` |
| FFmpeg & FFprobe | Recent build on `PATH` | `9.0.1-full_build` |
| Git | Local CLI | Installed |

## 2. Backend Installation (`pyproject.toml`)

Clone or open `visual-search-ai`, ensure `.env` is configured from `.env.example` if overriding defaults, and install in editable mode in the global Python environment:

```powershell
cd D:\Shriyu\visual-search-ai

# Editable package registration (with dependencies already present, or remove --no-deps on a new Python host)
python -m pip install -e ".[dev]"
```

If dependencies from `pyproject.toml` are already satisfied globally:

```powershell
python -m pip install --no-deps --no-build-isolation -e .
```

### Core vs. Optional Dependencies

- **Core (`pyproject.toml`)**: `fastapi`, `pydantic`, `pydantic-settings`, `sqlalchemy`, `alembic`, `uvicorn`, `python-multipart`, `python-dotenv`, `psutil`, `pillow`, `numpy`, `torch`, `transformers`, `huggingface-hub`, `safetensors`, `tokenizers`.
- **Verification / Analysis Packages Used in Repo**: `pytest`, `httpx`, `ruff`, `pandas`, `scikit-learn`, `matplotlib`, `plotly`, `opencv-python`.
- **Optional / Blocked on Current Resource-Constrained Host**:
  - `faiss-cpu`: **Not installed** (guarded behind C-drive disk safety check; retrieval executes cleanly via exact normalized `NumpyExactIndex`).
  - `torchvision`, `mlflow`, `peft`: **Not installed** (`ml/evaluation/experiments/tracker.py` provides zero-dependency JSON/CSV/Matplotlib tracking; `ml/training/adapters/lora.py` implements native PyTorch LoRA cleanly without `peft`).
  - **CUDA PyTorch (`torch+cu*`)**: **Not installed** (`torch 2.13.0+cpu` active; physical NVIDIA RTX 4050 GPU is unused without explicit CUDA wheel upgrade and sufficient disk headroom).

## 3. Database Initialization (SQLite + Alembic)

Create local runtime directories and migrate SQLite to `0008_phase11_job_orchestration`:

```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
alembic upgrade head
```

Verify current revision and schema/storage integrity non-destructively:

```powershell
alembic current
python scripts\verify_integrity.py
```

## 4. Pretrained Model Download & Offline Cache

Models cache explicitly under `storage/models/` (`HF_HOME` / project storage paths) — never inside `C:\Users\<user>\.cache`. Initial downloads require internet access once; subsequent execution works offline (`OFFLINE_MODE=true`).

```powershell
# Default CLIP multimodal encoder (~608.86 MB total directory; pinned revision)
python -m pipelines.indexing.cli download-model `
  --model-id openai/clip-vit-base-patch32 `
  --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268

# Default RT-DETR R18vd object detector (~80.91 MB total directory; pinned revision)
python -m pipelines.indexing.object_cli download-detector `
  --model-id PekingU/rtdetr_r18vd `
  --revision ac77a11ff0170a41b771c03264987f8ce2b0d753
```

If model files are missing, endpoints return HTTP `503` (`model_artifacts_missing`) with the exact CLI recovery command instead of silently downloading weights during API requests.

## 5. Frontend Installation & Build (`frontend/`)

Dependencies lock cleanly via `frontend/package-lock.json` (`next@16.5.3`, `react@19.2.4`, `typescript@5.9.3`, self-hosted `@fontsource/inter` & `@fontsource/jetbrains-mono`):

```powershell
cd D:\Shriyu\visual-search-ai\frontend
Copy-Item .env.example .env.local -ErrorAction SilentlyContinue
npm ci --cache D:\Temp\npm-cache --no-audit --no-fund
npm run build
```

