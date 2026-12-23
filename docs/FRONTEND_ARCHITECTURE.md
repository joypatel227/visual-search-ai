# Frontend Architecture (`frontend/`)

## 1. Stack & Dependency Footprint

Built for Next.js `16.5.3` (App Router, Turbopack), TypeScript strict mode (`5.9.3`), React `19.2.4`, and Tailwind CSS `v4.1.18`:
- **Server State & Caching**: `@tanstack/react-query` (`5.90.5`) with explicit abort signals, adaptive job polling, and targeted invalidation across media/index/dataset/job mutations.
- **UI & Client State**: `zustand` (`5.0.11`) managing transient search composer inputs, visual reference `File`/`blob:` lifecycle (`URL.revokeObjectURL`), recent search history, theme (`dark`/`light`), and sidebar collapse.
- **Accessible Primitives & Icons**: `@radix-ui/react-{dialog,select,switch,tabs,tooltip}` and `lucide-react` (`0.560.0`), plus `motion` (`12.23.24`) wrapped globally in `<MotionConfig reducedMotion="user">`.
- **Charts & Validation**: `recharts` (`3.7.0`) for persisted ML strategy/training visualizations and `zod` (`4.1.12`) for client-side form/upload checks matching backend limits.
- **Offline Typography**: Self-hosted `@fontsource/inter` and `@fontsource/jetbrains-mono` weights imported directly in `src/app/globals.css` — zero runtime requests to external CDNs.

Measured production `.next` static bundle size: `2.84 MB` (`70.57 MB` total `.next` directory including server artifacts).

## 2. Directory Organization

```text
frontend/src/
├── app/
│   ├── globals.css & styles/tokens.css     # Fontsource imports, CSS tokens (dark/light)
│   ├── layout.tsx & page.tsx               # AppShell + Multimodal Search Workbench (/)
│   ├── library/{page.tsx,[id]/page.tsx}    # Asset management, SVG boxes, HTML5 video seek
│   ├── datasets/{page.tsx,[id]/page.tsx}   # Collections, splits, attach/detach, batch processing
│   ├── processing/page.tsx                 # Durable SQLite queue monitor + cancel/retry
│   ├── indexes/page.tsx                    # 4 vector index domains + SQLite FTS5 maintenance
│   ├── models/page.tsx                     # CLIP/RT-DETR metadata, RAM residency, adaptations
│   ├── evaluation/page.tsx                 # Phase 08–10 empirical strategy & per-query tables
│   ├── training/page.tsx                   # Read-only readiness gates & smoke loss charts
│   ├── system/page.tsx                     # Local CPU/RAM/GPU/storage/SQLite telemetry
│   └── settings/page.tsx                   # Local preferences & loopback backend validator
├── components/
│   ├── layout/{Providers.tsx,AppShell.tsx} # QueryClient, MotionConfig, nav shell, offline banner
│   ├── search/{SearchComposer.tsx,SearchResultCard.tsx,ResultDetailDrawer.tsx}
│   ├── visualization/{BoundingBoxOverlay.tsx,MetricsCharts.tsx}
│   ├── video/VideoPlayerModal.tsx          # Range-capable HTML5 video + metadata-ready seeking
│   ├── media/{UploadModal.tsx,ProcessMediaDialog.tsx}
│   └── ui/{primitives.tsx,states.tsx}      # Radix wrappers, StatusPill, SkeletonBlock, ErrorBanner
├── features/search/compatibility.ts        # Mode x Target matrix & pre-flight client validator
├── hooks/useAdaptivePolling.ts             # Active/terminal job interval resolver
├── lib/{api/,errors/,formatting/,validation/,utils.ts}
├── stores/workspaceStore.ts                # Search composer & theme/preferences store
└── types/api.ts                            # Strict interfaces matching docs/openapi.json
```

## 3. Data Flow & Model-Safety Discipline

1. **Zero Eager ML Weight Loading**: Mounting `/`, `/system`, `/models`, `/evaluation`, or `/training` only queries zero-load FastAPI metadata routes (`/v1/search/capabilities`, `/v1/search/profiles`, `/v1/dashboard/summary`, `/v1/models/status`). Heavyweight CLIP (`~608.86 MB`) and RT-DETR (`~80.91 MB`) weights remain unloaded until explicit search or processing actions execute.
2. **Search Isolation vs. Typing**: Search queries never fire automatically on keystrokes; requests trigger strictly on explicit submit (`Enter` or Submit button) and wire `AbortController` so users can cancel slow CPU inferences cleanly.
3. **Adaptive Job Polling**: `getJobPollIntervalMs()` polls `/v1/jobs` every `1,200 ms` solely while jobs exist in `{pending, queued, running, cancel_requested}` and automatically halts (`false`) once all active jobs finish.
4. **Resilience to Backend Restart / Offline State**: `AppShell` monitors `GET /health/ready` (`15s` interval) and surfaces a non-blocking offline reconnect bar plus structured `network_offline` errors without clearing Zustand composer inputs or library filters.

