# Visual Search AI

**Search beyond words.**

A local-first multimodal visual intelligence and semantic search engine built with Python, FastAPI, PyTorch, CLIP, RT-DETR, SQLite FTS5, FFmpeg, and Next.js + TypeScript — executing completely offline on a single workstation with zero cloud APIs or external vector servers.

> **Project Status (Phases 01–13 Complete):** Full-stack local search engine (`91` OpenAPI paths / `98` operations, `12` Next.js App Router pages, Alembic `0008_phase11_job_orchestration`, live browser workflows `A–K` verified). Real domain fine-tuning remains intentionally gated (`blocked_insufficient_data`), `faiss-cpu` remains disk-gated (`NumpyExactIndex` exact search active), and PyTorch executes cleanly on CPU (`torch 2.13.0+cpu`).

---

## 1. Problem & Key Capabilities

Keyword-only search misses untagged visual media, whereas naive zero-shot embedding lookup suffers from domain vocabulary mismatch, lost small-object localization, and discarded spatial co-occurrence. **Visual Search AI** combines neural vision-language understanding, object-region indexing, sparse metadata search, deterministic query routing, and scientific evaluation inside one local application:

- **Natural-Language & Visual Similarity Search**: Normalized `512`-dimensional `openai/clip-vit-base-patch32` text and image embeddings over exact Float32 `NumPy` inner-product indexes (`faiss_available=false` clearly disclosed).
- **Object-Level Localization & Retrieval**: Closed-vocabulary (`80` COCO classes) `PekingU/rtdetr_r18vd` detection cropped on EXIF-canonical coordinates into an isolated `region` vector index, plus `<svg viewBox>` inspection overlays.
- **Compositional & 2D Spatial Search**: Weighted image+text embedding fusion, independent score fusion, text-difference arithmetic, positive/negative semantic preferences, and explicit 2D bounding-box rules (`left_of`, `right_of`, `above`, `below`, `near`, `overlapping`, `inside`).
- **Temporal Video Search & HTTP `Range` Playback**: Safe local FFmpeg/FFprobe uniform frame sampling (`2000 ms`, capped at `300` frames) and mean-pooled temporal segments routed directly to HTML5 `<video>` timestamp seeking.
- **Hybrid Fusion & Explainable Re-Ranking**: Deterministic query analyzer routing text, visual, spatial, and video inputs across weighted RRF (`k=60`), SQLite FTS5 BM25 (with pure-Python fallback), and feature-based re-ranking with honest non-probabilistic score breakdowns.
- **Durable SQLite Jobs & Read-Only Research Governance**: Single-worker background queue (`LocalJobManager`) with SHA-256 deduplication, stage-boundary cancellation, crash recovery, Recharts strategy evaluations, and a 13-point model adaptation gate blocking ungrounded promotion.

---

## 2. Application Screenshots

![Main Search Workspace](docs/screenshots/01_search_workspace.png)

````carousel
![Auto Hybrid Natural-Language Search Results](docs/screenshots/02_semantic_search_results.png)
<!-- slide -->
![Canonical SVG Object Detection Bounding Boxes](docs/screenshots/03_object_detection_bboxes.png)
<!-- slide -->
![Visual Reference Similarity Search](docs/screenshots/04_visual_reference_search.png)
<!-- slide -->
![Video Segment Search & HTML5 Timestamp Seeking](docs/screenshots/05_video_search_playback.png)
<!-- slide -->
![Empirical Retrieval Strategy Comparison Dashboard](docs/screenshots/06_evaluation_dashboard.png)
````

---

## 3. System Architecture & AI Pipeline

```mermaid
flowchart LR
    UI["Next.js 16 + TypeScript UI (127.0.0.1:3000)"] -->|"HTTP JSON / Multipart / Range 206"| API["FastAPI Backend (127.0.0.1:8000)"]
    API -->|"UnifiedSearchService + Auto Router"| ENG["Hybrid Fusion & Feature Re-Ranker"]
    ENG -->|"ml_inference_lock"| CLIP["CLIP ViT-B/32 (512d Float32)"]
    ENG -->|"COCO 80-Class Crops"| DET["RT-DETR R18vd"]
    ENG -->|"Exact Cosine IP"| VEC["NumpyExactIndex (image, region, frame, segment)"]
    ENG -->|"Column-Weighted BM25"| FTS["SQLite WAL + FTS5 + Alembic (0008)"]
    API -->|"SQLite Worker Queue (max_workers=1)"| FF["Local FFmpeg Video Frame & Segment Pipeline"]
```

For all **7 detailed architecture, pipeline, job-lifecycle, and database ER diagrams**, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 4. Technology Stack

| Layer | Verified Implementation |
|---|---|
| **Backend** | Python `3.13.7` (global runtime), FastAPI `0.141.1`, Pydantic v2 `2.12.3`, SQLAlchemy `2.0.51`, Alembic `1.20.1`, Uvicorn `0.52.1` |
| **Deep Learning & Vision** | PyTorch `2.13.0+cpu`, Hugging Face `transformers` `5.14.1`, `safetensors` `0.8.0`, Pillow `11.3.0`, OpenCV `4.12.0.88` |
| **Models (Cached Offline)** | `openai/clip-vit-base-patch32` (`MIT`), `PekingU/rtdetr_r18vd` (`Apache-2.0`) |
| **Retrieval & Persistence** | `NumpyExactIndex` (`numpy 2.2.6`, `FlatIP`), SQLite (`PRAGMA foreign_keys=ON`, `WAL`, FTS5 `unicode61`), local `.npy` / `.npz` checksum storage (`faiss-cpu` disabled behind disk gate) |
| **Media Processing** | Local `ffmpeg` & `ffprobe` `9.0.1` (`shell=False`, `-protocol_whitelist file`) |
| **Frontend** | Next.js `16.5.3` (App Router), React `19.2.4`, TypeScript `5.9.3`, Tailwind CSS `4.1.18`, Radix UI, TanStack Query `5.90.5`, Zustand `5.0.11`, Recharts `3.7.0`, self-hosted `@fontsource/inter` & `@fontsource/jetbrains-mono` |
| **Quality & Testing** | Pytest `8.4.2`, Ruff `0.17.8`, Vitest `3.2.7`, React Testing Library, ESLint `9.39.0` |

---

## 5. Quick Start (Local Windows PowerShell)

Full instructions, optional packages, and model cache details live in [`docs/INSTALLATION.md`](docs/INSTALLATION.md) and [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

1. **Install local editable package & apply SQLite migrations** (global Python, no virtual environment):
   ```powershell
   cd D:\Shriyu\visual-search-ai
   python -m pip install --no-deps --no-build-isolation -e .
   Copy-Item .env.example .env -ErrorAction SilentlyContinue
   alembic upgrade head
   ```
2. **Download pinned offline weights once into `storage/models/`**:
   ```powershell
   python -m pipelines.indexing.cli download-model --model-id openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
   python -m pipelines.indexing.object_cli download-detector --model-id PekingU/rtdetr_r18vd --revision ac77a11ff0170a41b771c03264987f8ce2b0d753
   ```
3. **Install & build frontend dependencies** (`frontend/`):
   ```powershell
   cd D:\Shriyu\visual-search-ai\frontend
   Copy-Item .env.example .env.local -ErrorAction SilentlyContinue
   npm ci --cache D:\Temp\npm-cache --no-audit --no-fund
   npm run build
   ```
4. **Verify system integrity & start servers cleanly**:
   ```powershell
   cd D:\Shriyu\visual-search-ai
   powershell -ExecutionPolicy Bypass -File scripts\verify_system.ps1
   powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1    # Terminal 1 (127.0.0.1:8000)
   powershell -ExecutionPolicy Bypass -File scripts\start_frontend.ps1   # Terminal 2 (127.0.0.1:3000)
   ```
5. **Generate copyright-free synthetic demo fixtures (optional offline test pack)**:
   ```powershell
   python scripts\prepare_demo_corpus.py
   ```

---

## 6. Example Search Modes & API Overview

| Mode | Example Query / Input | Target | Behavior |
|---|---|---|---|
| **Auto -> Hybrid** | `"engineering team collaborating around laptop"` | `image` | Routes to `phase09_validated_hybrid` (`balanced_hybrid` weighted RRF + re-ranking) when FTS5 index is active |
| **Semantic (Visual Ref)** | Attached image (`Similar` button) | `image` | Exact inner product over `512d` unit vectors (`dense_numpy`) |
| **Object Retrieval** | `"person"` / `"laptop"` | `region` | Searches RT-DETR crop embeddings with `<svg viewBox>` localization |
| **Compositional** | Ref image + `"darker minimalist workspace"` | `image` | Weighted fusion, concept boosts/soft penalties, or explicit vector delta |
| **2D Spatial** | `subject="mouse"`, `relationship="near"`, `object="keyboard"` | `image` | Bounding-box Euclidean edge-gap & parent-context scoring |
| **Video Moments** | `"solid red frame"` | `video_segment` | Uniform keyframe / pooled segment matching + HTML5 `206` playback seek |

Backend exposes `91` route paths / `98` operations ([`docs/openapi.json`](docs/openapi.json), Swagger UI at `http://127.0.0.1:8000/docs`), plus read-only `/v1/dashboard/summary`, `/v1/models/*`, `/v1/evaluation/*`, and `/v1/training/*` insights.

---

## 7. Evaluation & Benchmark Results (Measured Locally)

Measurements reflect CPU-only execution (`Intel Core i5-13420H`, `15.701 GiB` RAM, `torch 2.13.0+cpu`, `NumpyExactIndex`):

- **Phase 09 Real-Workspace Evaluation** (`32` clean staged images, `3` videos, `31` Union-Find leakage-audited queries across `dev/val/test`):
  - `dense_only`: `Hit@5 0.5217`, `MRR@5 0.4174` (`0.4571` held-out)
  - `sparse_only` (SQLite FTS5): `Hit@5 0.5217`, `MRR@5 0.5217`
  - `weighted_rrf`: `Hit@5 0.9130`, `MRR@5 0.6645`
  - **`hybrid_rerank`**: `Hit@5 1.0000`, `MRR@5 0.8949`, `nDCG@5 0.8488` (`0.9286` held-out)
  - **`phase09_tuned` (`detector_label_weight=0.0`)**: **`Hit@5 1.0000`, `MRR@5 0.8986`, `nDCG@5 0.8496` (`0.9286` held-out)**
- **Runtime Latency (`scripts/benchmark_phase11_backend.py`)**:
  - FastAPI idle boot: `1,674.92 ms` (`278.80 MB` RSS, zero ML loaded)
  - CLIP warm text: `11.06 ms` p50 | CLIP warm image: `55.00–97.09 ms` p50 | RT-DETR CPU detect: `362.42 ms` p50
  - Unified warm search p50: `17.22 ms` semantic, `3.14 ms` lexical FTS5, `20.48 ms` hybrid (`107.05 ms` under 2-worker concurrent `6`-query burst, `0` lock errors)
  - Peak combined CLIP + detector RSS: `~1.01 GB` | Next.js build static bundle: `2.84 MB` (`338–390 ms` server boot)

Full tables, sample counts, cold vs. warm splits, and synthetic vector benchmarks live in [`docs/FINAL_BENCHMARKS.md`](docs/FINAL_BENCHMARKS.md).

---

## 8. Key Engineering Challenges Solved & Known Limitations

- **Empirical Failures Solved**: Disabling noisy COCO detector false-positive pollution in FTS5 (`detector_label_weight=0.0`), fixing `bm25()` column-0 weight misalignment, adding `balanced_hybrid` alias resolution in `UnifiedSearchService`, handling rational FFprobe FPS strings (`"4/1"`), aligning OpenAPI `dataset_type` enums, and configuring Next.js 16 `workerThreads` for Windows. Deep dive in [`docs/PROJECT_CASE_STUDY.md`](docs/PROJECT_CASE_STUDY.md).
- **Honest Known Limitations ([`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md))**:
  - CPU-only PyTorch (`CUDA` unused) and exact `NumpyExactIndex` retrieval (`faiss-cpu` not installed behind `C:` disk limits) — not intended as production high-QPS infrastructure.
  - Closed-vocabulary 80-class RT-DETR, 2D bounding-box geometry only, static keyframe/segment video inference (no motion CNN/ASR/OCR), and uncalibrated decimal ranking signals (Platt/Isotonic calibration blocked behind `>= 15` negative pairs).
  - Real domain fine-tuning remains **blocked (`blocked_insufficient_data`: `32 < 100` images, `0 < 100` captions)**, and synthetic smoke projection training (`phase10_smoke_test_residual_projection`) was **rejected** cleanly for dropping validation MRR (`1.0 -> 0.9167`).

---

## 9. Testing, Repository Layout & Documentation

```powershell
# Quality & integrity
ruff format --check .; ruff check .; alembic current; python scripts\verify_integrity.py

# Full backend & frontend suites
python -m pytest -v
cd frontend; npm run typecheck; npm run lint; npm test; npm run build
```

- **Structure**: `backend/` (FastAPI API & SQLite orchestration), `frontend/` (Next.js 16 app & Vitest suite), `ml/` (encoders, preprocessing, embeddings, detection, retrieval, video, evaluation, training), `pipelines/` (`9` CLI packages), `scripts/` (startup, integrity audit, synthetic demo & benchmarks), `docs/` (`ARCHITECTURE.md`, `PROJECT_CASE_STUDY.md`, `INTERVIEW_GUIDE.md`, `DEMO_GUIDE.md`, `FINAL_BENCHMARKS.md`, `FINAL_VERIFICATION.md`, `KNOWN_LIMITATIONS.md`, `THIRD_PARTY_NOTICES.md`, `openapi.json`, `ENGINEERING_JOURNAL.md`, `DECISIONS.md`).
- **License & Attribution**: Repository dependencies, bundled `SIL OFL-1.1` fonts, `MIT` CLIP, and `Apache-2.0` RT-DETR attributions are recorded in [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md). An explicit open-source `LICENSE` for original project source files remains intentionally pending selection by the repository owner.
