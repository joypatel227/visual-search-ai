# Offline Hard-Negative Candidate Mining

## 1. Strict Partition & False-Negative Safeguards

Implemented in `ml/training/mining/hard_negatives.py` via `mine_hard_negatives_offline()`, hard-negative candidate discovery is subject to four mandatory correctness rules:

1. **Train-Partition Isolation**: Only `split == "train"` samples are allowed in either the anchor set or the candidate pool. Validation and unseen-media test assets are **never** scanned during mining, eliminating evaluation leakage.
2. **Structural False-Negative Filtering**: For each anchor image/query pair, candidates are excluded if they share any of:
   - Identical `image_id` or `image_sha256`
   - Identical `duplicate_group`
   - Identical `semantic_group`
   - Identical normalized positive or alternative caption text
3. **Semi-Hard Similarity Band Protection (`strategy="semi_hard_band"`)**: Candidates with cosine similarity below `min_similarity` (`0.15`) are trivial negatives; candidates above `max_similarity` (`0.92`) or exceeding `(anchor_positive_sim - exclude_positive_similarity_margin)` when anchor text vectors are supplied are filtered out because near-ceiling matches frequently indicate unlabeled true positives (paraphrases or visually equivalent scenes).
4. **Candidate-Only Labeling (`auto_candidate`)**: Every emitted `HardNegativeCandidate` carries `annotation_status = "auto_candidate"` and `requires_manual_review = True`. Automatically mined pairs are **never** written into training manifests as `"human_verified"` truth.

## 2. Verification Summary

- Unit tests (`test_offline_hard_negative_mining_train_only_and_false_negative_guard`) proved `img_03` (`split="test"`) is never emitted despite high cosine similarity (`0.95`), and `img_01` (same `semantic_group="dogs"`, `0.99`) is excluded while legitimate hard negative `img_02` (`semantic_group="cars"`, `0.80`) is flagged as `"auto_candidate"`.
- During the real offline CLIP smoke test (`phase10_synthetic_smoke_v1`), semi-hard mining emitted `10` train-only `auto_candidate` records with zero validation or test items entering the pool.

