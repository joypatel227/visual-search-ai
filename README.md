# visual-search-ai

**Local-First Multimodal Visual Intelligence & Semantic Search Engine**

`visual-search-ai` is an end-to-end, research-driven multimodal retrieval system designed to run completely locally on a developer workstation without cloud infrastructure, hosted vector databases, external AI inference APIs, or container orchestration.

> **Current Status:** Phase 03 — Multimodal AI Engine, Model Inference & Embedding Generation (Implemented / Verified)

## Project Objectives

Build a local multimodal retrieval platform capable of indexing and retrieving images, detected object regions, and video segments via:
- Natural language-to-image semantic retrieval
- Image-to-image visual similarity search
- Object-level and region-level retrieval
- Compositional image-text retrieval
- Timestamp-based semantic video search
- Hybrid retrieval, cross-modal re-ranking, benchmarking, and domain fine-tuning

Phases **01 (Local Project Foundation)**, **02 (Dataset Preparation, Media Ingestion & Preprocessing)**, and **03 (Multimodal AI Engine, Model Inference & Embedding Generation)** are implemented and verified.

## Local Architecture Overview

- **Backend (`backend/`)**: FastAPI + Pydantic v2 + SQLAlchemy 2.0 + Alembic migrations (`0002_phase03_models_and_embeddings`), bound locally to `127.0.0.1:8000`.
- **Frontend (`frontend/`)**: Planned for Phase 12 using Next.js, TypeScript, and Tailwind CSS on `http://localhost:3000`.
- **AI/ML Core (`ml/`)**: Preprocessing & thumbnails (`ml/preprocessing/`), Float32 embedding math & `.npy` storage (`ml/embeddings/`), and local `CLIPModel` ViT-B/32 encoder & model manager (`ml/encoders/`).
- **Pipelines (`pipelines/`)**: Dataset ingestion (`pipelines/ingestion/`, `vsa-ingest` CLI) and bounded batch embedding generation, benchmarks, semantic alignment checks, and integrity verification (`pipelines/indexing/`, `vsa-embed` CLI).
- **Storage (`storage/`, `datasets/`)**: Cross-platform `pathlib` resolution with automatic directory initialization and `.gitignore` exclusions for datasets, media, SQLite databases, model weights, embeddings, and FAISS indexes.

## Repository Structure

```text
visual-search-ai/
├── backend/
│   ├── app/
│   │   ├── core/          # Settings, local storage, hardware detection, logging, errors, middleware
│   │   ├── database/      # SQLAlchemy base, SQLite engine & session lifecycle
│   │   ├── modules/       # Health (/health/*) and versioned system (/v1/system/*) routers
│   │   ├── schemas/       # Uniform response envelopes and system schemas
│   │   └── main.py        # FastAPI app factory, lifespan, and local runner
│   └── tests/             # Unit and API integration tests
├── frontend/              # Planned Next.js + TypeScript UI (Phase 12)
├── ml/                    # Multimodal AI/ML packages (Phases 03–10)
├── pipelines/             # Media ingestion, indexing, and video pipelines
├── datasets/              # Local raw, processed, and benchmark datasets (git-ignored)
├── storage/               # Local database, media, models, embeddings, indexes, experiments, logs
├── notebooks/             # Research notebooks
├── scripts/               # Local CLI utilities
├── configs/               # Pipeline and model configuration files
├── tests/                 # Repository-level structural tests
├── docs/                  # Architecture, roadmap, setup, decisions, and engineering journal
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## Quick Start (Local Execution)

This repository uses the workstation's **global Python environment** (no virtual environment per project preference).

1. Install the local package in editable mode without pulling extra dependencies:
   ```powershell
   python -m pip install --no-deps --no-build-isolation -e .
   ```
2. Optionally copy `.env.example` to `.env` to customize local settings.
3. Apply local SQLite migrations:
   ```powershell
   alembic upgrade head
   ```
4. Run quality checks and tests:
   ```powershell
   ruff check .
   ruff format --check .
   pytest
   ```
5. Start the local FastAPI server (binds strictly to `127.0.0.1:8000`):
   ```powershell
   uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
6. Verify local endpoints:
   - Liveness: `http://127.0.0.1:8000/health/live`
   - Readiness: `http://127.0.0.1:8000/health/ready`
   - System Info: `http://127.0.0.1:8000/v1/system/info`
   - Media & Datasets API: `/v1/media/*`, `/v1/datasets/*`, `/v1/processing/jobs/*`
   - Models & Embeddings API: `/v1/models*`, `/v1/embeddings/*`
   - OpenAPI Docs: `http://127.0.0.1:8000/docs`

## Known Limitations (Phase 03)

- FAISS vector indexing, full-dataset ranked retrieval, object detection, compositional search, video processing, fine-tuning, and frontend UI belong to Phases 04–12.
- System Python is **3.13.7** and global PyTorch (`2.13.0+cpu`) is CPU-only despite the onboard **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)**; CLIP inference currently executes on CPU in FP32.
- `C:\` free space (`~0.91 GB`) and host commit headroom (`~2.67 GB` free) require single-process model execution and keeping HF caches strictly inside `storage/models/.hf_cache` on `D:\`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Environment Setup](docs/ENVIRONMENT_SETUP.md)
- [Database Schema](docs/DATABASE_SCHEMA.md)
- [Media Pipeline](docs/MEDIA_PIPELINE.md)
- [Dataset Format](docs/DATASET_FORMAT.md)
- [Multimodal Engine](docs/MULTIMODAL_ENGINE.md)
- [Model Management](docs/MODEL_MANAGEMENT.md)
- [Embedding Architecture](docs/EMBEDDING_ARCHITECTURE.md)
- [Inference Benchmarks](docs/INFERENCE_BENCHMARKS.md)
- [Engineering Journal](docs/ENGINEERING_JOURNAL.md)
- [Architectural Decisions](docs/DECISIONS.md)
