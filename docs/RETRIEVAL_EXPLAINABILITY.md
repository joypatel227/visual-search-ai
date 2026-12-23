# Retrieval Explainability & Honest Limitations

## 1. Transparent Per-Hit Audit Trail

When `explain=true` (enabled by default), every hit returned by `/v1/search/hybrid/*` exposes full provenance from candidate generation through final ranking:

```json
{
  "rank": 1,
  "initial_rank": 3,
  "rank_delta": 2,
  "final_score": 0.8742,
  "matched_channels": ["dense_image", "sparse_lexical"],
  "channel_ranks": {"dense_image": 3, "sparse_lexical": 1},
  "channel_raw_scores": {"dense_image": 0.2814, "sparse_lexical": 5.9134},
  "explanation": {
    "ranking_strategy": "heuristic_feature_based_reranker",
    "applied_constraints": ["media_type=image"],
    "fusion_strategy": "weighted_rrf",
    "feature_contributions": {
      "fused_base": {"available": true, "raw_value": 0.94, "weight": 0.5, "weighted_contribution": 0.47},
      "exact_filename_match": {"available": true, "raw_value": 1.0, "weight": 0.6, "weighted_contribution": 0.6},
      "caption_phrase_match": {"available": false, "raw_value": null, "weight": 0.4, "weighted_contribution": 0.0}
    }
  }
}
```

## 2. Explicit Principles of Honest Explainability

1. **Missing Feature Masking**: Unavailable features remain `available: false, raw_value: null, weighted_contribution: 0.0` so UI/evaluators can distinguish genuine zero matches (`available: true, raw_value: 0.0`) from absent data (e.g., an image with no captions or no detected COCO regions).
2. **Score Calibration Disclaimer**: `channel_raw_scores`, `fused_score`, `final_score`, and `confidence_signals` (`max_semantic_similarity`, `top1_top2_margin`, `max_channel_agreement`) are explicitly labeled as **heuristic uncalibrated ranking signals**, never statistical match probabilities.
3. **Hard vs. Soft Separation**: `applied_constraints` records strict exclusions enforced prior to fusion/re-ranking (`exclude_class_labels`, metadata filters, `require_spatial_satisfaction`), whereas soft positive/negative CLIP concepts and heuristic feature weights remain visible inside `explanation.feature_contributions`.
4. **Candidate Pool Accounting**: `candidate_pool_stats` reports `dense_channel_raw_counts`, `sparse_lexical_candidates`, `pre_constraint_unique_candidates`, `post_constraint_unique_candidates`, `fused_pool_count`, `exact_duplicates_suppressed`, `near_duplicates_suppressed`, and `returned_count` on every response.

