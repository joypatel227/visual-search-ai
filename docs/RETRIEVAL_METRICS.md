# Retrieval Metrics Specification & Exact Formulas

`ml/evaluation/metrics/retrieval.py` implements exact reproducible Information Retrieval evaluation at arbitrary cutoffs `K in {1, 3, 5, 10, 20}`.

## 1. Exact Mathematical Definitions

Let $R$ be the relevant media ID set for a positive query (`len(R) > 0`), and $\pi_K = (d_1, \dots, d_m)$ be up to `K` returned media IDs (`m = min(len(ranked), K)`):

- **Hit@K**: $\mathbb{I}[\exists i \in \{1..m\} : d_i \in R]$ (`1.0` or `0.0`).
- **Precision@K**: $\frac{1}{K} \sum_{i=1}^{m} \mathbb{I}[d_i \in R]$. Divides strictly by `K` per TREC convention, even when `K > corpus_size` (for example `K = 20` on 12 items cannot reach `1.0` unless `20` relevant items exist).
- **Recall@K**: $\frac{1}{|R|} \sum_{i=1}^{m} \mathbb{I}[d_i \in R]$.
- **MRR@K**: $\frac{1}{r_1}$ if the first relevant item appears at 1-based rank $r_1 \le K$, else $0.0$.
- **MAP@K**: $\frac{1}{\min(|R|, K)} \sum_{i=1}^{m} \mathbb{I}[d_i \in R] \cdot \text{Precision}@i$.
- **DCG@K & nDCG@K**:
  - When `graded_relevance` is supplied: gain $g(d_i) = 2^{y(d_i)} - 1$ (`0` if unjudged/irrelevant).
  - Binary mode: $g(d_i) = 1.0$ if $d_i \in R$ else $0.0$.
  - $\text{DCG}@K = \sum_{i=1}^{m} \frac{g(d_i)}{\log_2(i + 1)}$, normalized by $\text{IDCG}@K = \sum_{j=1}^{\min(|R|, K)} \frac{g^*_j}{\log_2(j + 1)}$.
- **Candidate Recall@Pool**: $\frac{|\text{Pool} \cap R|}{|R|}$ measuring upper-bound recall before second-stage re-ranking.
- **Duplicate Rate@K**: Fraction of excess identical IDs / SHA-256 checksums within $\pi_K$.
- **Hard-Negative Rates**: Top-1 intrusion rate and Top-K mean fraction against annotated `hard_negative_media_ids`.

## 2. Zero-Relevant & No-Match Denominator Discipline

Queries with `len(R) == 0` (`is_no_match=True`) return `None` for `Hit@K`, `Precision@K`, `Recall@K`, `MRR@K`, `MAP@K`, and `nDCG@K` so macro-averages strictly divide by `positive_queries` rather than treating missing targets as `0.0` failures:
- `no_match_false_positive_rate`: Fraction of `is_no_match=True` queries where search returned results without triggering `no_match_triggered`.
- `no_match_false_negative_rate`: Fraction of positive queries falsely suppressed by `no_match_triggered`.

## 3. Measured Phase 09 Multi-Cutoff & Cross-Strategy Results

### All Queries (`31` total = `23` positive, `8` no-match, `16` hard-negative queries) at `K = 5`

| Strategy | Hit@5 | P@5 | R@5 | MRR@5 | MAP@5 | nDCG@5 | Cand Recall | Mean Lat (ms) | p95 Lat (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 0.5217 | 0.1391 | 0.3825 | 0.4174 | 0.3081 | 0.3346 | 0.9441 | 33.88 | 40.81 |
| `sparse_only` | 0.5217 | 0.1391 | 0.5093 | 0.5217 | 0.5217 | 0.5042 | 0.5217 | 3.49 | 6.20 |
| `weighted_score` | 0.9130 | 0.2696 | 0.8033 | 0.7710 | 0.7084 | 0.7349 | 0.9565 | 35.57 | 43.90 |
| `rrf` | 0.9130 | 0.2783 | 0.8087 | 0.6739 | 0.6229 | 0.6760 | 0.9420 | 34.52 | 43.29 |
| `weighted_rrf` | 0.9130 | 0.2783 | 0.8087 | 0.6645 | 0.6210 | 0.6732 | 0.9565 | 34.82 | 44.42 |
| `hybrid_rerank` | 1.0000 | 0.3217 | 0.8646 | 0.8949 | 0.8454 | 0.8488 | 0.9710 | 33.57 | 40.44 |
| `hybrid_rerank_mmr` | 1.0000 | 0.3130 | 0.8584 | 0.9058 | 0.8425 | 0.8471 | 0.9565 | 41.41 | 53.17 |
| **`phase09_tuned`** | **1.0000** | **0.3217** | **0.8646** | **0.8986** | **0.8466** | **0.8496** | **0.9710** | **37.26** | **44.83** |

### Held-Out Test Split (`9` queries = `7` positive, `2` no-match, `5` paraphrase clusters)

- `dense_only`: `Hit@5 = 0.5714`, `MRR@5 = 0.4571`, `nDCG@5 = 0.3202`, `MAP@5 = 0.2905`.
- `sparse_only`: `Hit@5 = 0.4286`, `MRR@5 = 0.4286`, `nDCG@5 = 0.4286`, `MAP@5 = 0.4286`.
- `hybrid_rerank`: `Hit@5 = 1.0000`, `MRR@5 = 0.9286`, `nDCG@5 = 0.8628`, `MAP@5 = 0.8500`.
- `phase09_tuned`: `Hit@5 = 1.0000`, `MRR@5 = 0.9286`, `nDCG@5 = 0.8568`, `MAP@5 = 0.8500`.

### Multi-Cutoff Curve (`phase09_tuned`, All `23` Positive Queries)

| Cutoff | Hit@K | P@K | R@K | MRR@K | MAP@K | nDCG@K |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `K = 1` | 0.8261 | 0.8261 | 0.6918 | 0.8261 | 0.8261 | 0.7391 |
| `K = 3` | 1.0000 | 0.4203 | 0.7927 | 0.8986 | 0.8321 | 0.8201 |
| `K = 5` | 1.0000 | 0.3217 | 0.8646 | 0.8986 | 0.8466 | 0.8496 |
| `K = 10` | 1.0000 | 0.1870 | 0.9159 | 0.8986 | 0.8388 | 0.8568 |
| `K = 20` | 1.0000 | 0.1000 | 0.9420 | 0.8986 | 0.8490 | 0.8660 |

*Note*: Paired cluster bootstrap (`hybrid_rerank` vs `dense_only`, `seed=42`, `1000` resamples) confirms `+0.4775` `MRR@5` (`95% CI [0.1958, 0.6370]`, `16` clusters) across all queries and `+0.4714` (`95% CI [0.0500, 0.8003]`, `5` clusters) on `test`, while `phase09_tuned` vs `hybrid_rerank` shows a near-zero delta (`+0.0036` full, `0.0000` `test`), with both CIs explicitly marked exploratory due to `n_clusters < 25`.

