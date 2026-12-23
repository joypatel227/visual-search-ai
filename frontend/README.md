# Visual Search AI — Frontend

**Search beyond words.**

Local-first Next.js + TypeScript web interface for the `visual-search-ai` multimodal retrieval engine. Connects strictly over loopback HTTP (`http://127.0.0.1:3000` -> `http://127.0.0.1:8000`) with zero external runtime font, media, telemetry, or cloud dependencies.

## 1. Local Prerequisites & Environment

- **Node.js / npm**: Verified on `Node.js v22.14.0` and `npm 11.5.2` (no virtual environment modifications).
- **Backend Server**: FastAPI running on `http://127.0.0.1:8000` (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`).
- **Configuration**: Copy `.env.example` to `.env.local` if overriding `NEXT_PUBLIC_API_BASE_URL` (restricted by `isLocalApiBaseUrl()` to loopback origins `127.0.0.1`, `localhost`, or `::1`).

## 2. Commands

Run inside `D:\Shriyu\visual-search-ai\frontend`:

```powershell
# Development server (loopback only)
npm run dev

# Production typecheck, lint, unit tests, and build
npm run typecheck
npm run lint
npm test
npm run build
npm run start
```

> **Windows Note:** `next.config.ts` enables `experimental.turbopackPluginRuntimeStrategy: "workerThreads"` to avoid child-process PostCSS loopback socket permission errors (`EACCES`) on Windows hosts. All telemetry is disabled (`NEXT_TELEMETRY_DISABLED=1`).

## 3. Application Routes (`12` App Router Pages)

| Route | Purpose |
|---|---|
| `/` | Unified Multimodal Search Workbench (mode tabs, visual upload/crop, compositional concepts, 2D spatial relations, video timestamp results, detail drawer) |
| `/library` | Paginated & filtered Media Library grid/list + batch image & video upload modal |
| `/library/[id]` | Media inspection, EXIF-canonical SVG bounding boxes, HTML5 video player + keyframe/segment seek, manual captions, background processing launcher, & safe delete |
| `/datasets` | Local dataset registration (`custom`, `local_folder`, `caption_manifest`, `mixed`), statistics, & non-destructive dataset deletion |
| `/datasets/[id]` | Dataset split statistics, cross-split leak indicator, split filtering, media attach/detach, batch dataset processing, & scoped dataset search link |
| `/processing` | SQLite worker queue monitor (`max_workers=1`), adaptive polling, stage/progress bar, cooperative cancel, & linked retry |
| `/indexes` | Domain vector indexes (`image`, `region`, `video_frame`, `video_segment`) + SQLite FTS5 lexical index sync, rebuild, verify, create, & delete |
| `/models` | Offline CLIP ViT-B/32 & RT-DETR R18vd status, memory residency, hardware device, & `adapted_model_versions` provenance |
| `/evaluation` | Persisted Phase 08–10 Recharts metric comparisons (`Hit@5`, `MRR@5`, `nDCG@5`, `MAP@5`), provenance badges, detection/temporal metrics, & per-query diagnostics |
| `/training` | Read-only 13-point Phase 10 domain fine-tuning gate (`blocked_insufficient_data`) & synthetic smoke-test loss/rejection inspection |
| `/system` | Host CPU/RAM/GPU headroom, PyTorch runtime (`cpu`), SQLite FK connectivity, worker limits, & storage breakdown |
| `/settings` | Persistent `localStorage` preferences (dark/light theme, default layout, default Top-K, & loopback API URL override) |

