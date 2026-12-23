# Frontend Design System & Brand Tokens

## 1. Visual Direction

- **Product Identity**: **Visual Search AI** — *"Search beyond words."*
- **Tone**: Technical research workstation and retrieval workbench — flat high-clarity hierarchy, dense tabular telemetry where precision matters (`tabular-nums`), zero decorative gradients, zero SaaS marketing blocks, zero emoji navigation icons, and explicit status badges instead of opaque icons.

## 2. Color Tokens (`frontend/src/styles/tokens.css`)

| Semantic Token | Dark Default | Light Mode | Usage |
|---|---|---|---|
| `--bg-app` | `#101114` | `#F7F8FA` | Page background canvas |
| `--bg-sidebar` | `#141519` | `#EEF0F4` | Left navigation rail & table headers |
| `--bg-surface` | `#191B20` | `#FFFFFF` | Primary cards, composer, drawers |
| `--bg-elevated` | `#22252B` | `#F1F3F7` | Hover states, active pills, secondary buttons |
| `--border-subtle` | `#2B2E35` | `#DDE2EA` | Hairline container & separator borders |
| `--border-strong` | `#3C404A` | `#C3CBD8` | Focused controls & elevated outlines |
| `--text-primary` | `#F4F5F7` | `#111318` | Primary labels, metrics, titles |
| `--text-secondary` | `#A1A1AA` | `#464D5C` | Metadata captions, explanatory notices |
| `--text-muted` | `#71717A` | `#687082` | Micro labels, timestamps |
| `--accent` | `#A0BBFF` | `#2B5CD9` | Interactive focus, active filters, primary CTAs |
| `--success` | `#5BAF89` | `#1D7B52` | Ready indexes, verified checks, selected region boxes |
| `--warning` | `#D8AD68` | `#9A6510` | Stale indexes, CPU limitations, smoke provenance |
| `--error` | `#E27C7C` | `#C23B3B` | Failed jobs, corrupted indexes, offline/blocked gates |

## 3. Typography & Layout Rules

- **Interface Font**: Bundled `@fontsource/inter` (`400`, `500`, `600`, `700`).
- **Technical Mono Font**: Bundled `@fontsource/jetbrains-mono` (`400`, `500`, `600`) applied to similarity scores, dimensions, durations, frame rates, checksums, request IDs, and API routes alongside `.tabular-nums`.
- **Responsive Shell (`AppShell.tsx`)**:
  - Collapsible desktop sidebar (`w-56` / `w-14`) + sticky `h-14` header bar.
  - Mobile drawer navigation (`md:hidden`) closing cleanly on link click or `Escape`.
  - Accessible skip-to-content link (`#main-content`) and visible `2px` `--accent` `:focus-visible` outlines.
  - Recharts tooltips and axes reference CSS custom properties so dark and light themes remain equally legible.

