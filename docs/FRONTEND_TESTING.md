# Frontend Testing & Browser Verification

## 1. Automated Frontend Test Suite (`Vitest + React Testing Library`)

Configuration: [`frontend/vitest.config.ts`](../frontend/vitest.config.ts) (`jsdom`, React plugin, Next path alias `@/` -> `./src`, global test cleanup in `tests/setup.ts`).

| Test File | Coverage |
|---|---|
| [`tests/apiClientAndErrors.test.ts`](../frontend/tests/apiClientAndErrors.test.ts) | Loopback URL validation (`127.0.0.1` / `localhost` vs rejected external hosts), relative media path resolution, structured `ErrorEnvelope` + `X-Request-ID` + hint extraction, offline `network_offline` errors, MIME/size upload checks, and technical formatters |
| [`tests/searchAndCompatibility.test.tsx`](../frontend/tests/searchAndCompatibility.test.tsx) | `(mode, target, reference)` compatibility rules, no search-on-type guarantee, explicit `Enter`/submit triggering, and automatic invalid-target correction on mode switch |
| [`tests/resultsOverlayVideoAndJobs.test.tsx`](../frontend/tests/resultsOverlayVideoAndJobs.test.tsx) | `computeScaledBox` boundary clamping, interactive `<svg viewBox>` bbox click selection, metadata-gated HTML5 `<video>` seeking, non-probabilistic score display (zero `%` fabrication), adaptive polling stop rules, Zustand theme toggling, empty/error alerts, `formatFrameRate` rational parsing, and `createDatasetSchema` enum validation |

Run tests locally:
```powershell
cd D:\Shriyu\visual-search-ai\frontend
npm run typecheck
npm run lint
npm test
```

## 2. Live Full-Stack Headless Browser Verification (Workflows A–K)

Executed against production Next.js build (`127.0.0.1:3000`) connected to live FastAPI (`127.0.0.1:8000`) over an isolated temporary workspace with real offline CLIP ViT-B/32, RT-DETR R18vd, FFmpeg, SQLite FTS5, and NumPy retrieval:
- Captured `0` browser console errors, `0` uncaught page exceptions, and `0` external network requests (`127.0.0.1` / `data:` / `blob:` only).
- Verified responsive rendering with zero horizontal overflow (`scrollWidth === innerWidth`) across all `7` viewport sizes (`360x780`, `390x844`, `768x1024`, `1024x768`, `1280x800`, `1440x900`, `1920x1080`).
- Visual screenshot inspection across Dark & Light themes led directly to two code fixes caught during live execution:
  1. Adding [`formatFrameRate()`](../frontend/src/lib/formatting/format.ts) for FFprobe rational strings (`"4/1"`) on `/library/[id]`.
  2. Aligning `DatasetCreateRequest.dataset_type` to OpenAPI (`custom | local_folder | caption_manifest | mixed`), plus high-contrast dark scrim backing on `/library` thumbnail badges and top-aligned Recharts bar legends.

