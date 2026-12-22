# Inference Benchmarks & Semantic Alignment Observations

All measurements below were executed locally in **offline mode** (`local_files_only=True`) using actual downloaded `openai/clip-vit-base-patch32` weights (`revision: 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, `pytorch_bin`). No results are fabricated.

---

## 1. Execution Environment & Methodology

- **Hardware**: Intel Core i5-13420H (8 physical / 12 logical cores), 15.70 GB RAM (`RTX 4050` present, PyTorch `2.13.0+cpu` CPU-only)
- **Device / Precision**: `cpu` / `fp32`
- **Sample Set**: 4 real local images (`about-hero-architecture.webp`, `about-hero-team.webp`, `case-logistics-dispatch.webp`, `postguard-mobile-showcase.jpg`) and 4 matching descriptive captions
- **Methodology**: Unloaded encoder before measuring cold load via `time.perf_counter()`; separated cold first image/text inference from `3` warm timed iterations after `1` warm-up pass; measured batch throughput at `batch_size=4`; recorded process RSS via `psutil`.

## 2. Measured Inference Performance (CPU FP32)

| Metric | Measured Value |
| ------ | -------------- |
| Cold Model Load Latency (`CLIPModel` + `CLIPProcessor`) | `11,871.43 ms` (`~11.87 s`) |
| Cold First Image Inference | `252.85 ms` |
| Cold First Text Inference | `49.37 ms` |
| Warm Image Latency (mean, `n=3`) | `98.94 ms` |
| Warm Text Latency (mean, `n=3`) | `16.66 ms` |
| Batch Image Latency (`batch_size=4`) | `324.50 ms` |
| Batch Throughput | `12.33 images/sec` |
| Process RSS Before Load | `86.49 MB` |
| Process RSS After Load | `449.42 MB` |
| Process RSS After Inference | `959.62 MB` |
| Live FastAPI Idle RSS -> After Batch CLIP Load | `89.70 MB` -> `816.88 MB` |
| Persisted Embedding Storage (`4` × `512` `float32` `.npy`) | `8,704` bytes (`2,176` bytes/vector) |

## 3. Real Semantic Alignment Smoke Results

### 4×4 Image-to-Text Cosine Similarity Matrix
| Image \ Caption | `architecture_diagram` | `engineering_team` | `logistics_map` | `mobile_ui` |
| ----------------- | ---------------------- | ------------------ | --------------- | ----------- |
| `architecture_diagram` | **0.2909** | 0.1666 | 0.2383 | 0.1912 |
| `engineering_team` | 0.1791 | **0.2586** | 0.1251 | 0.1698 |
| `logistics_map` | 0.2125 | 0.1460 | **0.3292** | 0.1566 |
| `mobile_ui` | 0.1679 | 0.1008 | 0.1581 | **0.2378** |

- **Matching Pair Mean Cosine**: `0.2791`
- **Non-Matching Pair Mean Cosine**: `0.1677`
- **Mean Separation Margin**: `+0.1115`
- **Top-1 Alignment (4-way smoke check)**: `4/4` Image-to-Text and `4/4` Text-to-Image

### Attribute-Focused & Negative Probes
- `"dark user interface with glowing yellow world map routes"`: `logistics_map (0.2642)` > `architecture_diagram (0.2545)` > `mobile_ui (0.1875)` > `engineering_team (0.1512)`. *Observation*: `architecture_diagram` scored only `0.0097` below `logistics_map` because both images share dark-mode glowing UI lines—showing why small margins on visual-style overlaps can cause ranking ambiguity in larger galleries.
- `"two women and two men in a bright office looking at code"`: `engineering_team (0.2925)` > `architecture_diagram (0.2026)` > `mobile_ui (0.1706)` > `logistics_map (0.1660)`.
- Unrelated negative (`"a golden retriever dog running on a sandy beach"`): `[0.0500, 0.0361, 0.0255, 0.0154]`.

> **Disclaimer**: A 4-image smoke check verifies model pipeline wiring and semantic polarity only; it does not represent large-scale benchmark retrieval accuracy (deferred to Phase 09).

