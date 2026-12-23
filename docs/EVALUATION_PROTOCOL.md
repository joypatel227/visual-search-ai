# Phase 09 Evaluation Protocol & Leakage Prevention

## 1. Two Distinct Split Protocols

`ml/evaluation/datasets/splits.py` explicitly separates two evaluation settings that must never be conflated:

1. **`fixed_corpus_query_split`** (used in `phase09_workspace_manifest.json`):
   - **Use case**: Benchmarking retrieval strategies (`dense_only`, `sparse_only`, hybrid fusion, re-ranking, no-match thresholds) over a shared fixed corpus where only `32` real workspace images exist.
   - **Guarantee**: Queries are partitioned strictly by `paraphrase_group` across `dev` (`40%`), `val` (`30%`), and `test` (`30%`), so semantically reworded paraphrases never appear in both `val` tuning and frozen `test` evaluation.
   - **Limitation**: Shared indexed corpus means unseen-image generalization cannot be claimed from this split alone.

2. **`unseen_media_split`**:
   - **Use case**: True unseen-corpus generalization when sufficient authorized local collections exist (`>= 100-300` images, `>= 10-20` videos).
   - **Guarantee**: Union-Find groups all media assets linked by exact SHA-256 checksum, `16x16` grayscale visual near-duplicate cosine (`>= 0.985`), or shared `collection_group`, assigning whole connected components into `dev`, `val`, or `test` and binding queries strictly to their target media split.

## 2. Leakage Auditing (`validate_split_leakage`)

Every run audits the active manifest automatically:
- No `paraphrase_group` spans more than one split.
- Under `unseen_media_split`, no identical SHA-256 hash, detected `16x16` near-duplicate image pair, shared `collection_group`, or cross-split query target reference exists.

## 3. Freeze Discipline for Validation Tuning vs. Held-Out Test

- Validation hyperparameter sweep (`val_hyperparameter_sweep`: `18` combinations of `detector_label_weight in {0.0, 0.5, 1.8}`, `sparse_channel_weight in {0.30, 0.55, 0.85}`, `rrf_k in {20, 60}`) inspected **only** the `val` split (`n=9` queries).
- Held-out `test` split (`n=9`: `7` positive queries, `2` no-match queries, `5` paraphrase clusters) remained untouched during parameter selection and threshold choice.
- Phase 09 Workspace Manifest Split Counts: `dev=13` (`3` no-match), `val=9` (`3` no-match), `test=9` (`2` no-match); total `31` queries (`manifest_checksum: 46e32809a9013bd595a19da1e7052f0cbe75f0130cbdee5e0865fbf4f07588b4`).

## 4. Statistical Uncertainty & Honest Denominators

- Positive ranking metrics (`Hit@K`, `P@K`, `R@K`, `MRR@K`, `MAP@K`, `nDCG@K`) average strictly over queries with `>= 1` relevant item (`positive_queries = 23` across full corpus; `7` on `test`). Zero-relevant queries return `None` in positive metrics and are scored exclusively via `no_match_false_positive_rate`.
- Paired comparisons (`paired_cluster_bootstrap`, `seed=42`, `1000` resamples by `paraphrase_group`) emit explicit `small_sample_warning` when `n_clusters < 25` (both full corpus `16` clusters and `test` `5` clusters fall below `25`, making CIs exploratory).

