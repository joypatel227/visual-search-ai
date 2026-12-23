# visual-search-ai

**Local-First Multimodal Visual Intelligence & Semantic Search Engine**

`visual-search-ai` is an end-to-end, research-driven multimodal retrieval system designed to run completely locally on a developer workstation without cloud infrastructure, hosted vector databases, external AI inference APIs, or container orchestration.

> **Current Status:** Phase 10 — Domain-Specific Model Adaptation, Fine-Tuning & Training Infrastructure (Infrastructure Verified / Offline CLIP Projection & LoRA Smoke-Test Verified; Real Domain Fine-Tuning Blocked Behind Readiness Gate [`blocked_insufficient_data`: `32 < 100` unique images, `0 < 100` human-verified captions] and CPU-only PyTorch runtime for LoRA/full runs)

## Project Objectives

Build a local multimodal retrieval platform capable of indexing and retrieving images, detected object regions, and video segments via:
- Natural language-to-image semantic retrieval
- Image-to-image visual similarity search
- Object-level and region-level retrieval
- Compositional image-text retrieval
- Timestamp-based semantic video search
- Hybrid retrieval, cross-modal re-ranking, scientific ML evaluation, and domain fine-tuning

Phases **01 (Local Project Foundation)** through **10 (Model Adaptation & Training Infrastructure)** are implemented locally, with Phase 10 real domain fine-tuning strictly gated until pilot dataset and runtime requirements are satisfied.

## Local Architecture Overview

- **Backend (`backend/`)**: FastAPI + Pydantic v2 + SQLAlchemy 2.0 + Alembic migrations (`0007_phase10_model_adaptation`), bound locally to `127.0.0.1:8000`.
- **Frontend (`frontend/`)**: Planned for Phase 12 using Next.js, TypeScript, and Tailwind CSS on `http://localhost:3000`.
- **AI/ML Core (`ml/`)**: Preprocessing & thumbnails (`ml/preprocessing/`), Float32 embedding math & `.npy` storage (`ml/embeddings/`), local `CLIPModel`/`AutoModel` dual encoders (`ml/encoders/`), pure-PIL `RT-DETR R18vd` object detection, canonical XYXY geometry & on-demand region cropping (`ml/detection/`), exact inner-product vector retrieval backends (`ml/retrieval/`: `FaissFlatIPIndex`, `NumpyExactIndex`, weighted/delta fusion, 2D spatial reasoning, `query_analysis/`, `hybrid/`, and `reranking/`), safe local FFmpeg/FFprobe video processing (`ml/video/`), scientific evaluation/statistics/calibration/error-analysis/tracking (`ml/evaluation/`), and Phase 10 readiness/contrastive/projection/native-LoRA/checkpoint/lifecycle infrastructure (`ml/training/`).
- **Pipelines (`pipelines/`)**: Dataset ingestion (`vsa-ingest`), batch embedding generation (`vsa-embed`), image vector indexing & semantic search (`vsa-search`), object detection & region search (`vsa-objects`), compositional/concept/spatial retrieval (`vsa-compose`), video ingestion/processing/search/benchmarks (`vsa-video`), hybrid search & ablation (`vsa-hybrid`), Phase 09 evaluation/sweeps/benchmarks (`vsa-eval`), and Phase 10 readiness/smoke/training CLI (`vsa-train` / `python -m pipelines.training.cli`).
- **Storage (`storage/`, `datasets/`)**: Cross-platform `pathlib` resolution with automatic directory initialization and `.gitignore` exclusions for datasets, media, SQLite databases, model weights, embeddings, indexes, checkpoints, and experiments.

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
   - Indexes & Semantic Search API: `/v1/indexes*`, `/v1/search/text`, `/v1/search/image/{media_id}`, `/v1/search/image/upload`
   - Object Detection & Region Search API: `/v1/detectors`, `/v1/media/{media_id}/detect`, `/v1/media/detect/batch`, `/v1/media/{media_id}/regions`, `/v1/regions/*`, `/v1/search/objects/*`
   - Compositional & Spatial Search API: `/v1/search/compositional/image`, `/v1/search/compositional/region`, `/v1/search/compositional/upload`, `/v1/search/compositional/concepts`, `/v1/search/compositional/spatial`
   - Video Ingestion, Processing & Search API: `/v1/media/video/upload`, `/v1/media/{media_id}/video/*`, `/v1/video/frames/*`, `/v1/search/video/text`, `/v1/search/video/image`, `/v1/search/video/image/upload`, `/v1/search/video/frame/{frame_id}`, `/v1/search/video/compositional`, `/v1/search/video/compositional/upload` (plus HTTP `Range` byte serving on `/v1/media/{media_id}/content`)
   - Hybrid Retrieval & Sparse FTS5 API: `/v1/search/hybrid/profiles`, `/v1/search/hybrid/text`, `/v1/search/hybrid/image`, `/v1/search/hybrid/compositional`, `/v1/search/hybrid/video`, `/v1/search/hybrid/compare`, `/v1/search/lexical/status`, `/v1/search/lexical/rebuild`, `/v1/search/lexical/verify`
   - OpenAPI Docs: `http://127.0.0.1:8000/docs`

## Known Limitations & Active Gates (Phase 10)

- Real domain fine-tuning is **blocked (`blocked_insufficient_data`)**: clean authorized non-sensitive local media totals `32` staged unique images (`min_unique_images = 100`) and `0` human-verified captions (`min_verified_queries = 100`); `phase10_training_template.json` holds `32` unannotated image templates awaiting manual labeling.
- Real full-backbone LoRA / partial / full fine-tuning is **blocked (`blocked_incompatible_runtime`)** under CPU-only `torch 2.13.0+cpu` and constrained host RAM (`~1.44–2.47 GiB` available, `peft` uninstalled); only projection-head adaptation and single-block LoRA probes ran in smoke verification.
- Probability calibration (`LogisticRegression` & `IsotonicRegression`) remains blocked until validation splits provide `>= 15` positive and `>= 15` negative match/no-match pairs; `faiss-cpu`, `torchvision`, `mlflow`, and alternative uncached models remain blocked/uninstalled.
- Backend API completion and Next.js frontend belong to Phases 11–13.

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
- [Vector Indexing](docs/VECTOR_INDEXING.md)
- [Semantic Search](docs/SEMANTIC_SEARCH.md)
- [Retrieval Architecture](docs/RETRIEVAL_ARCHITECTURE.md)
- [Retrieval Benchmarks](docs/RETRIEVAL_BENCHMARKS.md)
- [Retrieval Evaluation](docs/RETRIEVAL_EVALUATION.md)
- [Object Detection](docs/OBJECT_DETECTION.md)
- [Region Embeddings](docs/REGION_EMBEDDINGS.md)
- [Object Retrieval](docs/OBJECT_RETRIEVAL.md)
- [Object Evaluation](docs/OBJECT_EVALUATION.md)
- [Object Benchmarks](docs/OBJECT_BENCHMARKS.md)
- [Compositional Retrieval](docs/COMPOSITIONAL_RETRIEVAL.md)
- [Spatial Reasoning](docs/SPATIAL_REASONING.md)
- [Compositional Evaluation](docs/COMPOSITIONAL_EVALUATION.md)
- [Compositional Benchmarks](docs/COMPOSITIONAL_BENCHMARKS.md)
- [Video Processing](docs/VIDEO_PROCESSING.md)
- [Video Frame Embeddings](docs/VIDEO_FRAME_EMBEDDINGS.md)
- [Video Retrieval](docs/VIDEO_RETRIEVAL.md)
- [Temporal Localization](docs/TEMPORAL_LOCALIZATION.md)
- [Video Evaluation](docs/VIDEO_EVALUATION.md)
- [Video Benchmarks](docs/VIDEO_BENCHMARKS.md)
- [Hybrid Retrieval](docs/HYBRID_RETRIEVAL.md)
- [Lexical Search](docs/LEXICAL_SEARCH.md)
- [Rank Fusion](docs/RANK_FUSION.md)
- [Re-Ranking & MMR](docs/RERANKING.md)
- [Query Analysis](docs/QUERY_ANALYSIS.md)
- [Retrieval Explainability](docs/RETRIEVAL_EXPLAINABILITY.md)
- [Hybrid Evaluation](docs/HYBRID_EVALUATION.md)
- [Hybrid Benchmarks](docs/HYBRID_BENCHMARKS.md)
- [Evaluation Architecture](docs/EVALUATION_ARCHITECTURE.md)
- [Dataset Annotation](docs/DATASET_ANNOTATION.md)
- [Evaluation Protocol](docs/EVALUATION_PROTOCOL.md)
- [Model Comparison](docs/MODEL_COMPARISON.md)
- [Retrieval Metrics](docs/RETRIEVAL_METRICS.md)
- [Detection Evaluation](docs/DETECTION_EVALUATION.md)
- [Robustness Evaluation](docs/ROBUSTNESS_EVALUATION.md)
- [Confidence Calibration](docs/CONFIDENCE_CALIBRATION.md)
- [Experiment Tracking](docs/EXPERIMENT_TRACKING.md)
- [Error Analysis](docs/ERROR_ANALYSIS.md)
- [Model Selection](docs/MODEL_SELECTION.md)
- [Phase 09 Benchmarks](docs/PHASE09_BENCHMARKS.md)
- [Training Architecture](docs/TRAINING_ARCHITECTURE.md)
- [Training Dataset](docs/TRAINING_DATASET.md)
- [Contrastive Learning](docs/CONTRASTIVE_LEARNING.md)
- [Hard Negative Mining](docs/HARD_NEGATIVE_MINING.md)
- [Projection Adaptation](docs/PROJECTION_ADAPTATION.md)
- [Parameter-Efficient Fine-Tuning](docs/PARAMETER_EFFICIENT_FINETUNING.md)
- [Checkpoint Management](docs/CHECKPOINT_MANAGEMENT.md)
- [Model Versioning](docs/MODEL_VERSIONING.md)
- [Training Resource Requirements](docs/TRAINING_RESOURCE_REQUIREMENTS.md)
- [Model Promotion](docs/MODEL_PROMOTION.md)
- [Phase 10 Evaluation](docs/PHASE10_EVALUATION.md)
- [Engineering Journal](docs/ENGINEERING_JOURNAL.md)
- [Architectural Decisions](docs/DECISIONS.md)
