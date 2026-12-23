# Rank Fusion & Score Normalization

## 1. Why Multiple Fusion Methods Exist

Dense CLIP cosine similarity typically falls within `[0.15, 0.45]` for text-to-image queries and `[0.55, 0.99]` for image-to-image queries, whereas negated SQLite FTS5 `bm25()` scores scale unboundedly (e.g., `1.5` to `25.0+`) depending on IDF and term matches. Directly adding unnormalized raw scores would let one channel dominate arbitrarily.

Phase 08 implements both **rank-based fusion** (`rrf`, `weighted_rrf`) and **normalized score-based fusion** (`weighted_score`) in [`ml/retrieval/hybrid/fusion.py`](file:///D:/Shriyu/visual-search-ai/ml/retrieval/hybrid/fusion.py).

## 2. Implemented Formulations

### Reciprocal Rank Fusion (`rrf` & `weighted_rrf`)

For 1-based rank $\text{rank}_i(d)$ of parent media item $d$ in channel $i$:

$$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}$$

$$\text{WeightedRRF}(d) = \sum_{i} \frac{w_i}{k + \text{rank}_i(d)}$$

- Default smoothing constant: `k = 60` (`Settings.default_rrf_k`).
- Handles missing channels cleanly (absent channel contributes `0`), duplicate sub-items via best parent representative, and deterministic tie-breaking (`(-fused_score, best_min_rank, parent_media_id)`).
- Scale-invariant across cosine similarities and BM25 scores without sensitivity to monotonic distribution shifts.

### Weighted Score Fusion (`weighted_score`)

$$\text{Score}(d) = \sum_{i} w_i \cdot \hat{s}_i(d)$$

Supported normalizations (`normalize_channel_scores`):
1. `minmax`: $(s - s_{\min}) / (s_{\max} - s_{\min})$, mapping constant non-empty channels deterministically to `1.0` rather than `0.0` or `NaN`.
2. `rank`: linear percentile spacing $1.0 - \text{idx} / (N - 1)$ across channel order.
3. `zscore`: standardized $z = (s - \mu)/\sigma$ squashed cleanly via $\sigma(z) = 1 / (1 + \exp(-z))$ (bounded in `(0, 1)`; `0.5` on zero variance).

## 3. Comparison Summary

| Property | `rrf` / `weighted_rrf` | `weighted_score` |
| -------- | ---------------------- | ---------------- |
| Needs calibration across cosine & BM25? | No (uses 1-based ordinals) | Yes (`minmax` / `rank` / `zscore`) |
| Sensitive to score outliers? | Low (bounded by $w_i / (k+1)$) | Higher (`minmax` compresses normal range if one top score spikes) |
| Preserves margin magnitude between top hits? | Compresses large gaps cleanly | Yes within a single query pool |
| Default Phase 08 Choice | Primary (`weighted_rrf`, `k=60`) | Selectable explicitly & in `compare` |

*Disclaimer*: Neither RRF values nor normalized channel scores represent statistical probabilities.

