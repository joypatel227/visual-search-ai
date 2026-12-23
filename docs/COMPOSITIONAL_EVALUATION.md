# Compositional & Spatial Retrieval Evaluation (Phase 06)

## 1. Methodology & Safeguards (`pipelines/indexing/compositional_eval.py`)

Evaluated locally offline over **8 real workspace multi-object images** (`48+` to `88` RT-DETR regions; exact collection run used the 8-image Phase 05 evaluation gallery in `verify_phase06_live_and_eval.py`) with **exact candidate evaluation** (`exact_candidate_scan=True`), **`cutoff_k = 5`**, and fixed a-priori baseline weights (`alpha = 0.5`, `beta = 0.5`, `text_diff_lambda = 1.0`, `global_weight = 0.4`, `region_weight = 0.6`, `spatial_bonus_weight = 0.2`) **not fitted on the evaluation set**.

Query suite (`10` queries across `attribute_modification`, `reference_modification`, `spatial_relation_regression` [`cq04` = Phase 05 `oq04`], `spatial_relation`, `negative_concept`, `hard_negative_theme`, and `2` zero-relevant `negative_ood` queries excluded from ranking denominators):
- **Subset Scoping**: `text_only`, `context_aware`, and `spatial_context` cover all `8` positive queries (`cq01..cq08`) + `2` OOD queries; `image_only`, `weighted_embedding`, and `text_difference` evaluate the `4` reference-anchored queries (`cq01, cq02, cq03, cq08`).
- **Larger Future Benchmarks**: Standard public compositional benchmarks **CIRR** (subset hard negatives) and **FashionIQ** (relative attribute captions across dress/shirt/toptee) are documented as future large-scale evaluations without automatic downloads.

> [!IMPORTANT]
> Small-collection offline metrics verify Phase 06 algorithmic behavior and failure modes rather than claiming population-scale benchmark accuracy.

## 2. Observed 6-Strategy Comparison (`cutoff_k = 5`)

### Full 8-Positive Query Set (`cq01..cq08`)

| Strategy | Pos Queries | Hit@5 | P@5 | R@5 | MRR@5 | nDCG@5 | Hard-Neg Top-1 Rate | Spatial Top-1 Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `text_only` | `8` | `1.0` | `0.325` | `1.0` | `0.812500` | `0.867188` | `0.25` | `—` |
| `context_aware` | `8` | `1.0` | `0.325` | `1.0` | **`0.875000`** | `0.885879` | `0.25` | `—` |
| **`spatial_context`** | `8` | `1.0` | `0.325` | `1.0` | **`0.875000`** | **`0.896130`** | `0.25` | **`1.0`** (`3/3`) |

### Reference-Anchored Subset (`cq01, cq02, cq03, cq08`, Self-Match Excluded)

| Strategy | Pos Queries | MRR@5 | nDCG@5 | Hard-Neg Top-1 Rate | Self-Match Count |
| --- | --- | --- | --- | --- | --- |
| `image_only` | `4` | `0.875000` | `0.870319` | `0.25` | `0` |
| **`weighted_embedding`** (`alpha=0.5, beta=0.5`) | `4` | **`1.000000`** | **`0.969304`** | **`0.00`** | `0` |
| `text_difference` (`lambda=1.0`) | `4` | `0.750000` | `0.784769` | **`0.50`** | `0` |

(Verified independently: disabling reference self-exclusion (`exclude_reference_media=False`) reproduced rank-1 reference self-match cleanly with score `0.936862`.)

## 3. Re-Evaluation of Phase 05 Mouse-and-Keyboard Regression (`cq04`)

Query: **`"a computer mouse next to a keyboard"`**
- **Phase 05 Region-Grouped Search (`oq04`)**: **Rank 3 (`MRR 0.3333`)** because cropped boxes lost spatial co-occurrence.
- **Phase 06 `spatial_context` (`/v1/search/compositional/spatial`)**:
  - **Rank 1**: `case-fintech-ledger.webp` (`final_score = 0.595594`, `spatial_bonus = 0.108014`, `all_spatial_satisfied = true`, `edge_distance = 0.060479`, `geometry_score = 0.806467`)
  - **Rank 2**: `about-founding-conviction.webp` (`0.576731`)
  - **Rank 4**: `postguard-web.jpg` (`0.568143`, `edge_distance = 0.0`, `geometry_score = 1.0`)
  - **Metrics (`cq04`)**: **`MRR@5 = 1.000000`**, **`nDCG@5 = 0.967468`** (vs `0.885460` in `context_aware` without spatial bonus and `0.618289` in Phase 05 region search!).

## 4. Query-Level Wins, Regressions & Honest Failure Analysis

- **Wins (`cq05`, `cq06`, `cq01..cq03`, `cq08`)**:
  - `cq05` (`"a laptop left of a coffee cup on a desk"`): improved from `text_only` Rank 2 (`MRR 0.5`) to `spatial_context` **Rank 1 (`MRR 1.0`)** via parsed `left_of` constraint (`edge_distance`/`geometry` bonus `+0.093717`).
  - `cq06` (`"a potted plant above a seated person..."`): improved from `text_only` Rank 2 (`MRR 0.5`) to `spatial_context` **Rank 1 (`MRR 1.0`)**.
  - `weighted_embedding` lifted `cq03` from `image_only` Rank 2 (`0.5`) back to Rank 1 (`1.0`).
- **Observed Failures & Regressions**:
  1. **`text_difference` Degradation (`cq02`, `cq03`)**: Subtracting `(t_target - t_source)` in linear CLIP space suffered `0.50` hard-negative intrusion at Rank 1 (`MRR@5 = 0.75`), performing worse than both `image_only` (`0.875`) and `weighted_embedding` (`1.0`).
  2. **Logical Negation Failure (`cq07`)**: On `"computer keyboard and mouse setup without people"`, soft penalty reduced `about-founding-conviction.webp` by `-0.098734` vs `-0.080061` for `case-fintech-ledger.webp`, yet high positive scene score kept the people-containing image at Rank 1 (`0.445458` vs `0.440073`, `MRR 0.5`). Using explicit `exclude_class_labels` cleanly drops unwanted detected classes, proving why verified class exclusion is strictly stronger than soft negation penalties.
  3. **`cq03` Context Weight Shift**: Under fixed `w_global=0.4, w_region=0.6`, region similarity shifted `cq03` from Rank 1 (`weighted_embedding`, `image` domain) to Rank 2 (`context_aware`) behind multi-person `about-hero-team.webp`.
  4. **Negative OOD (`cq09`, `cq10`)**: `text_only` OOD max top-1 cosine similarity was `0.168721` (mean `0.132730`), vs `context_aware`/`spatial_context` `0.198695` (mean `0.179389`).

