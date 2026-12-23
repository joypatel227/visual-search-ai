# Quickstart Guide (Windows PowerShell)

Follow these steps to run **Visual Search AI** completely locally after completing [`docs/INSTALLATION.md`](INSTALLATION.md).

## 1. Pre-Flight Environment & Integrity Check

```powershell
cd D:\Shriyu\visual-search-ai
powershell -ExecutionPolicy Bypass -File scripts\verify_system.ps1
```

Confirm:
- `Alembic: 0008_phase11_job_orchestration (head)`
- `Visual Search AI Integrity Audit: PASS`
- `clip.available = true` & `detector.checksum_verified = true`

## 2. Generate Offline Synthetic Demo Dataset (Optional)

If you have not ingested your own photos/videos yet, generate the copyright-free `[SYNTHETIC DEMO]` fixture pack (`6` PNG scenes + `1` 6-second H.264 MP4 clip) into git-ignored `datasets/processed/demo_corpus/`:

```powershell
python scripts\prepare_demo_corpus.py
```

Ingest its caption manifest via CLI (`vsa-ingest` / `pipelines.ingestion.cli`):

```powershell
python -m pipelines.ingestion.cli ingest-manifest `
  --dataset-name visual_search_ai_synthetic_demo `
  --manifest datasets\processed\demo_corpus\demo_manifest.json
```

## 3. Start Backend & Frontend Servers

Open **Terminal 1** (FastAPI strictly on `127.0.0.1:8000`):

```powershell
cd D:\Shriyu\visual-search-ai
powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
```

Open **Terminal 2** (Next.js strictly on `127.0.0.1:3000`):

```powershell
cd D:\Shriyu\visual-search-ai
powershell -ExecutionPolicy Bypass -File scripts\start_frontend.ps1 -Mode prod
# Use `-Mode dev` when actively editing frontend source files
```

Verify both services safely:
- Web UI: `http://127.0.0.1:3000`
- Backend health: `http://127.0.0.1:8000/health/ready`
- Swagger OpenAPI docs: `http://127.0.0.1:8000/docs`

## 4. Try First Multimodal Search Workflows

1. Open `/library` -> upload an image or click an ingested asset -> click **Process Asset** (`RT-DETR` + `Region Embeddings` + `Sync`) -> monitor progress on `/processing`.
2. Return to `/` (`Search Workspace`) and test:
   - **Auto / Hybrid**: `"minimalist dark workstation"`
   - **Semantic Visual Reference**: Click **Similar** on any result hit (`dense_numpy`)
   - **Object Retrieval**: Switch tab to `Object`, target `Object Regions`, query `"person"` or `"laptop"`
   - **Video Temporal Search**: Upload `datasets\processed\demo_corpus\videos\demo_rgb_scenes.mp4`, process frames/segments, switch tab to `Video`, target `Video Segments`, and search `"solid red frame"` -> click **Inspect** to seek HTML5 `<video>` directly to the matching moment.

## 5. Graceful Shutdown

Press `Ctrl+C` in both Terminal 1 and Terminal 2. Any background jobs cleanly checkpoint or transition to `interrupted` on next backend startup so interrupted work can be retried safely via `/processing` (`POST /v1/jobs/{job_id}/retry`).

