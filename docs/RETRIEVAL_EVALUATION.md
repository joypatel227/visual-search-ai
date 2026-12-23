# Preliminary Real-Image Retrieval Evaluation

> **Scope Caveat**: This evaluation measures end-to-end offline retrieval wiring and behavior over a small **12-image manually verified local collection** from the workspace web assets (`D:\Shriyu\website\dist\assets\`). It is **not** a large-scale benchmark (MS COCO / Flickr30k) and must not be reported as production-wide benchmark accuracy.

## 1. Metric Definitions

Computed at cutoff $K = 5$ in `pipelines/indexing/retrieval_eval.py`:
- **Hit Rate@K**: $1.0$ if at least one relevant image appears in the top-$K$ ranked results, else $0.0$.
- **Precision@K**: $\frac{|\text{Top}_K \cap R|}{K}$ (naturally capped at $|R|/K$ when fewer than $K$ relevant images exist in the gallery).
- **Recall@K**: $\frac{|\text{Top}_K \cap R|}{|R|}$.
- **MRR@K (Mean Reciprocal Rank)**: $\frac{1}{\text{rank}_1}$ where $\text{rank}_1$ is the 1-indexed rank of the highest-ranked relevant item in Top-$K$ ($0.0$ if absent).
- **nDCG@K**: $\frac{\text{DCG@K}}{\text{IDCG@K}}$ using binary relevance $r_i \in \{0, 1\}$, $\text{DCG@K} = \sum_{i=1}^{K} \frac{r_i}{\log_2(i+1)}$, and $\text{IDCG@K} = \sum_{i=1}^{\min(K, |R|)} \frac{1}{\log_2(i+1)}$.

### Zero-Relevant / Negative Query Policy
Out-of-collection queries ($|R| = 0$) are **excluded from positive retrieval denominators** so they neither divide by zero nor distort Precision/Recall/MRR/nDCG. They are tracked separately via raw cosine top-1 similarity scores. Cosine similarity **is not** a calibrated out-of-distribution probability detector.

## 2. Evaluation Collection (`12` Real Images) & Query Suite (`10` Queries)

Corpus spans dark UI telemetry/ledger/logistics dashboards, isometric architecture diagrams, team/security photography, smartphone mockups, and pastel SaaS illustrations (`train` / `validation` / `test` splits), encoded offline with `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) and indexed into `NumpyExactIndex` (`vector_count = 12`).

| Query ID | Category | Prompt | Relevant Target(s) (`|R|`) | Top-1 Returned (`Score`) | Hit@5 | P@5 | R@5 | MRR@5 | nDCG@5 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `q01` | `easy` | engineers working together on a laptop at a wooden desk in front of a whiteboard | `about-hero-team.webp` (`1`) | `about-hero-team.webp` (`0.249581`) | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 |
| `q02` | `easy` | three mobile phones showing a security and wallet smartphone app interface | `postguard-mobile-showcase.jpg` (`1`) | `postguard-mobile-showcase.jpg` (`0.249167`) | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 |
| `q03` | `easy` | security guards standing outdoors in front of a black SUV and modern building | `rakshak-web-showcase.jpg` (`1`) | `rakshak-web-showcase.jpg` (`0.207580`) | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 |
| `q04` | `easy` | operator in a dark surveillance control room watching a wall of security monitors | `postguard-web.jpg` (`1`) | `postguard-web.jpg` (`0.330212`) | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 |
| `q05` | `attribute_distractor` | dark world map dashboard showing global logistics dispatch routes and shipments | `case-logistics-dispatch.webp` (`1`) | `case-logistics-dispatch.webp` (`0.328269`) | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 |
| `q06` | `attribute_distractor` | dark desktop monitor on a desk showing financial treasury ledger and currency liquidity | `case-fintech-ledger.webp` (`1`) | `case-fintech-ledger.webp` (`0.299182`) | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 |
| `q07` | `multi_relevant` | dark isometric cloud and data infrastructure system architecture diagram | `about-hero-architecture.webp`, `architecture-blueprint.webp` (`2`) | `architecture-blueprint.webp` (`0.327844`), #2 `about-hero-architecture.webp` (`0.270373`) | 1.0 | 0.4 | 1.0 | 1.0 | 1.0 |
| `q08` | `multi_relevant` | minimalist cream illustration of a person working at a laptop with blue cloud or gear graphics | `something-new.webp`, `something-better.webp` (`2`) | `something-better.webp` (`0.327377`), #2 `something-new.webp` (`0.304065`) | 1.0 | 0.4 | 1.0 | 1.0 | 1.0 |
| `q09` | `unrelated` | a golden retriever dog running through green grass in a sunny park | *None (`0`)* | `architecture-blueprint.webp` (`0.091913`) | — | — | — | — | — |
| `q10` | `unrelated` | fresh pepperoni pizza with melted cheese on a wooden plate | *None (`0`)* | `something-new.webp` (`0.118753`) | — | — | — | — | — |

## 3. Macro Summary

- **Positive Queries (`8` queries across `easy`, `attribute_distractor`, `multi_relevant`)**:
  - `Hit Rate@5`: **`1.000`**
  - `Precision@5`: **`0.250`** (exact theoretical maximum here given six `|R|=1` queries and two `|R|=2` queries at cutoff `K=5`: $(6\times0.2 + 2\times0.4)/8 = 0.25$)
  - `Recall@5`: **`1.000`**
  - `MRR@5`: **`1.000`**
  - `nDCG@5`: **`1.000`**
- **Visual Distractor Separation (`q05`, `q06`)**: CLIP ViT-B/32 separated the world-map logistics UI (`0.328269`) from two visually similar dark UI monitors (`hero-dashboard.webp` at `0.288594` and `case-fintech-ledger.webp` at `0.258282`), and conversely ranked `case-fintech-ledger.webp` (`0.299182`) #1 over `hero-dashboard.webp` (`0.272563`) for the treasury query.
- **Zero-Relevant Negative Queries (`2` queries)**:
  - Maximum top-1 similarity: **`0.118753`**, Mean top-1 similarity: **`0.105333`** (vs. `0.207580–0.330212` for positive queries). Even on unrelated prompts, dense inner-product search returns the highest-scoring items unless bounded or interpreted cautiously; score thresholding alone does not yield calibrated confidence.

