# visual-search-ai

**Local-First Multimodal Visual Intelligence & Semantic Search Engine**

`visual-search-ai` is an end-to-end, research-driven multimodal retrieval system designed to run completely locally on a developer workstation without cloud infrastructure, hosted vector databases, external AI inference APIs, or container orchestration.

> **Current Status:** Phase 02 — Dataset Preparation, Media Ingestion & Preprocessing (Implemented / Verified)

## Project Objectives

Build a local multimodal retrieval platform capable of indexing and retrieving images, detected object regions, and video segments via:
- Natural language-to-image semantic retrieval
- Image-to-image visual similarity search
- Object-level and region-level retrieval
- Compositional image-text retrieval
- Timestamp-based semantic video search
- Hybrid retrieval, cross-modal re-ranking, benchmarking, and domain fine-tuning

Only **Phase 01 (Local Project Foundation)** and **Phase 02 (Dataset Preparation, Media Ingestion & Preprocessing)** are implemented right now.

## Local Architecture Overview

- **Backend (`backend/`)**: FastAPI + Pydantic v2 + SQLAlchemy 2.0 + Alembic migrations (SQLite with `PRAGMA foreign_keys = ON` and WAL mode), bound locally to `127.0.0.1:8000`.
- **Frontend (`frontend/`)**: Planned for Phase 12 using Next.js, TypeScript, and Tailwind CSS on `http://localhost:3000`.
- **AI/ML Core (`ml/`)**: Image preprocessing and thumbnail generation (`ml/preprocessing/`) implemented in Phase 02; encoders, detection, retrieval, reranking, training, and evaluation planned for Phases 03–10.
- **Pipelines (`pipelines/`)**: Local folder and caption manifest dataset ingestion (`pipelines/ingestion/` + `vsa-ingest` CLI) implemented in Phase 02; indexing and video pipelines planned for Phases 04 & 07.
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
   - OpenAPI Docs: `http://127.0.0.1:8000/docs`

## Known Limitations (Phase 02)

- Model inference, CLIP/SigLIP embeddings, FAISS vector indexing, object detection, semantic search, video processing, and frontend UI belong to Phases 03–12.
- System Python is **3.13.7** (roadmap originally targeted 3.11) and global PyTorch (`2.13.0+cpu`) is currently CPU-only despite an onboard **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)**.
- Local disk space (`~0.94 GB` free on `C:\`, `~10.02 GB` free on `D:\`) and available RAM (`~2.73 GB` free of `15.70 GB`) require keeping development datasets bounded before later phases.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Environment Setup](docs/ENVIRONMENT_SETUP.md)
- [Database Schema](docs/DATABASE_SCHEMA.md)
- [Media Pipeline](docs/MEDIA_PIPELINE.md)
- [Dataset Format](docs/DATASET_FORMAT.md)
- [Engineering Journal](docs/ENGINEERING_JOURNAL.md)
- [Architectural Decisions](docs/DECISIONS.md)
