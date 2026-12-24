# Visual Search AI

**Search beyond words.**

A local-first **Multimodal Visual Intelligence & Semantic Search Engine** built with Python, FastAPI, PyTorch, CLIP, RT-DETR, SQLite FTS5, FFmpeg, and Next.js + TypeScript. Everything — AI inference, object detection, video frame sampling, vector indexing, and search — runs **100% locally on your machine** with zero cloud APIs or external vector databases.

---

## What This Project Does & Why It Exists

Traditional file search only matches filenames or manual tags. If you have hundreds of photos or videos without captions, keyword search fails — and naive embedding-only search often misses exact keywords, small objects inside busy scenes, or spatial relationships between objects.

**Visual Search AI** solves this by combining neural vision-language understanding, object-level detection, lexical keyword search, and temporal video indexing in one unified local workspace:

- **Natural-Language & Visual Similarity Search:** Find images by describing scenes in plain English or by attaching/dropping a reference image or image URL (`openai/clip-vit-base-patch32`, 512-d normalized embeddings).
- **Object-Level Retrieval:** Detect individual objects (`PekingU/rtdetr_r18vd`, 80 COCO classes), index their cropped regions independently, and inspect exact bounding boxes on results.
- **Compositional & 2D Spatial Search:** Combine a reference image with text instructions, boost or penalize semantic concepts, or search 2D bounding-box relationships (`left_of`, `right_of`, `above`, `below`, `near`, `overlapping`, `inside`).
- **Temporal Video Search:** Sample video keyframes and temporal segments with local FFmpeg/FFprobe, search moments by text or image, and jump straight to the matching timestamp in HTML5 playback.
- **Hybrid Fusion & Re-Ranking:** Automatically route queries across dense vector similarity (`NumpyExactIndex`), SQLite FTS5 BM25 keyword search, and explainable feature-based re-ranking.
- **Durable Background Processing:** Upload, deduplicate (SHA-256), and process images, videos, and datasets through a SQLite-backed job queue with live progress, cancellation, and retries.

---

## How to Start the Project

### Daily Startup (After First-Time Setup)

Open **two terminals** in `D:\Shriyu\visual-search-ai`:

**Terminal 1 — Start the FastAPI Backend (`http://127.0.0.1:8000`)**
```powershell
cd D:\Shriyu\visual-search-ai
powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
```
*(Or directly: `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`)*

**Terminal 2 — Start the Next.js Frontend (`http://127.0.0.1:3000`)**
```powershell
cd D:\Shriyu\visual-search-ai
powershell -ExecutionPolicy Bypass -File scripts\start_frontend.ps1
```
*(Or for development mode inside `frontend/`: `npm run dev`)*

Then open **`http://127.0.0.1:3000`** in your browser.
Backend interactive API docs are available at **`http://127.0.0.1:8000/docs`**.

---

### First-Time Setup (Fresh Machine)

> **Prerequisites:** Python 3.11+ (tested on global Python `3.13.7` — no virtual environment required), Node.js `22+` & npm, and local `ffmpeg` / `ffprobe` on `PATH`.

1. **Install Python dependencies & apply SQLite migrations:**
   ```powershell
   cd D:\Shriyu\visual-search-ai
   python -m pip install --no-deps --no-build-isolation -e .
   Copy-Item .env.example .env -ErrorAction SilentlyContinue
   alembic upgrade head
   ```

2. **Download pinned offline model weights into `storage/models/`** *(one-time download; runs offline afterward)*:
   ```powershell
   python -m pipelines.indexing.cli download-model --model-id openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
   python -m pipelines.indexing.object_cli download-detector --model-id PekingU/rtdetr_r18vd --revision ac77a11ff0170a41b771c03264987f8ce2b0d753
   ```
   *(Verify the exact RT-DETR revision if needed in `ml/detection/registry.py` or `docs/INSTALLATION.md`.)*

3. **Install & build the frontend:**
   ```powershell
   cd D:\Shriyu\visual-search-ai\frontend
   Copy-Item .env.example .env.local -ErrorAction SilentlyContinue
   npm ci --cache D:\Temp\npm-cache --no-audit --no-fund
   npm run build
   ```

4. **Verify system integrity (optional):**
   ```powershell
   cd D:\Shriyu\visual-search-ai
   powershell -ExecutionPolicy Bypass -File scripts\verify_system.ps1
   ```

---

## Typical Workflow

1. **Add Media:** Upload images/videos in **Media Library** (`http://127.0.0.1:3000/library`), or bulk-ingest a local folder into a dataset:
   ```powershell
   python -m pipelines.ingestion.cli ingest-folder --dataset-name my_dataset --path datasets\raw\my_dataset --max-samples 150
   ```
2. **Process & Index:** Open **Datasets** or **Media Library** and run processing (generates CLIP embeddings, RT-DETR object regions, video frames/segments, and synchronizes vector + FTS5 indexes). Track live progress under **Processing Jobs**.
3. **Search:** Open **Search** (`http://127.0.0.1:3000`) and choose a mode (`Auto`, `Semantic`, `Lexical`, `Hybrid`, `Object`, `Compositional`, `Spatial`, or `Video`) and target domain (`Full Images`, `Object Regions`, `Videos (Grouped)`, `Video Frames`, `Video Segments`, or `All Domains`).

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Next.js 16 + TypeScript UI (127.0.0.1:3000)"] -->|"HTTP JSON / Multipart / Range 206"| API["FastAPI Backend (127.0.0.1:8000)"]
    API -->|"UnifiedSearchService + Auto Router"| ENG["Hybrid Fusion & Feature Re-Ranker"]
    ENG -->|"ml_inference_lock"| CLIP["CLIP ViT-B/32 (512d Float32)"]
    ENG -->|"COCO 80-Class Crops"| DET["RT-DETR R18vd"]
    ENG -->|"Exact Cosine IP"| VEC["NumpyExactIndex (image, region, frame, segment)"]
    ENG -->|"Column-Weighted BM25"| FTS["SQLite WAL + FTS5 + Alembic"]
    API -->|"SQLite Worker Queue (max_workers=1)"| FF["Local FFmpeg Video Frame & Segment Pipeline"]
```

### Technology Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python `3.13.7`, FastAPI, Pydantic v2, SQLAlchemy, Alembic, Uvicorn |
| **AI & Vision** | PyTorch (`cpu`), Hugging Face `transformers`, `safetensors`, Pillow, OpenCV |
| **Local Models** | `openai/clip-vit-base-patch32` (MIT), `PekingU/rtdetr_r18vd` (Apache-2.0) |
| **Search & Storage** | Exact Float32 `NumpyExactIndex`, SQLite (`WAL` + `FTS5`), local `.npy` / `.npz` indexes |
| **Video Processing** | Local `ffmpeg` & `ffprobe` (`shell=False`, local file protocol only) |
| **Frontend** | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS, Motion, Radix UI, TanStack Query, Zustand |
| **Testing & Quality** | Pytest, Ruff, Vitest, React Testing Library, ESLint |

---

## Project Structure

```text
visual-search-ai/
├── backend/       # FastAPI routers, services, SQLAlchemy models, Alembic migrations, API tests
├── frontend/      # Next.js 16 TypeScript workspace, UI components, Vitest suite
├── ml/            # CLIP encoders, RT-DETR detection, video sampling, retrieval, evaluation, training
├── pipelines/     # CLI entrypoints for ingestion, indexing, object search, compositional & evaluation
├── datasets/      # Local raw, processed, and benchmark manifests
├── storage/       # SQLite DB, media files, thumbnails, cached models, embeddings, vector indexes, logs
├── scripts/       # Local startup scripts, integrity checks, benchmarks, demo corpus generator
├── configs/       # Evaluation and experiment configurations
└── docs/          # Architecture diagrams, API reference, installation, benchmarks, known limitations
```

---

## Verification & Tests

```powershell
# Backend quality, integrity & test suite
ruff format --check .; ruff check .; alembic current; python scripts\verify_integrity.py
python -m pytest -v

# Frontend checks & unit tests
cd frontend
npm run typecheck; npm run lint; npm test
```

---

## Known Limitations & Documentation

- Runs on **CPU-only PyTorch** and **exact NumPy inner-product search** (`faiss-cpu` is optional and gated when disk headroom is constrained).
- Object detection is closed-vocabulary (80 COCO classes via RT-DETR), spatial rules evaluate 2D bounding boxes (no 3D depth), and video search uses uniform keyframe/segment sampling (no motion CNN, OCR, or ASR).
- Similarity scores are uncalibrated ranking signals rather than probabilities.

For deeper technical details, see:
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System & database diagrams
- [`docs/INSTALLATION.md`](docs/INSTALLATION.md) & [`docs/QUICKSTART.md`](docs/QUICKSTART.md) — Detailed setup & usage
- [`docs/FINAL_BENCHMARKS.md`](docs/FINAL_BENCHMARKS.md) — Retrieval quality & latency benchmarks
- [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) — Full list of technical boundaries
- [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) — Dependency & model licenses
