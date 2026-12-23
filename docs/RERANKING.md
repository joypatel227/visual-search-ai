# Second-Stage Re-Ranking, Duplicate Suppression & MMR Diversification

## 1. Feature-Based Explainable Re-Ranker (`ml/retrieval/reranking/`)

Unlike black-box neural cross-encoders or untrained random MLPs, Phase 08 implements an explicit heuristic linear feature combiner (`FeatureBasedReranker`) operating solely over bounded Stage-1 candidates that have ALREADY passed all hard metadata/class/spatial constraints.

### Candidate Features & Availability Masks
[`extract_candidate_features`](file:///D:/Shriyu/visual-search-ai/ml/retrieval/reranking/features.py) captures:
- `normalized_initial_score` (from Stage-1 fusion)
- `global_semantic` (direct CLIP dot product on parent image, if available)
- `best_region_semantic` (top matching crop cosine, if region index exists)
- `video_frame_similarity` & `video_segment_similarity`
- `temporal_consistency` (multi-frame cluster density, `None` for singletons/images)
- `lexical_relevance` (normalized sparse BM25 score)
- `exact_filename_match` & `caption_phrase_match`
- `detector_confidence` (COCO box confidence ONLY when query object class hints match verified region labels)
- `spatial_satisfaction` & `positive_concept_score` / `negative_concept_penalty`

Crucially, unavailable signals are tracked via `available_features: frozenset[str]` and emit `"available": false, "raw_value": null, "weighted_contribution": 0.0` in explanations rather than inventing `0.0` raw defaults.

## 2. Duplicate & Near-Duplicate Suppression

Implemented in [`dedup.py`](file:///D:/Shriyu/visual-search-ai/ml/retrieval/reranking/dedup.py):
- **Exact SHA-256 Suppression** (always active): collapses identical asset IDs or identical `sha256_hash` items cleanly into `collapsed_duplicate_ids`.
- **Cosine Near-Duplicate Suppression** (opt-in via `enable_near_duplicate_suppression=True`, default threshold `0.97`): prevents near-identical resaved/cropped variants from flooding Top-K while allowing visually similar distinct scenes by default.

## 3. Optional Maximal Marginal Relevance (`apply_mmr_diversification`)

Implemented in [`diversity.py`](file:///D:/Shriyu/visual-search-ai/ml/retrieval/reranking/diversity.py):

$$\text{MMR}(d) = \lambda \cdot \tilde{r}(d) - (1 - \lambda) \cdot \max_{s \in S} \text{cosine}(e_d, e_s)$$

- Controlled via `enable_diversity=True` and `mmr_lambda` (`[0.0, 1.0]`, default `0.75`).
- Candidates lacking compatible embeddings log `has_embedding=False` and receive `0.0` redundancy penalty cleanly rather than failing.

## 4. Confidence Signals & Optional No-Match Gate

[`evaluate_retrieval_confidence`](file:///D:/Shriyu/visual-search-ai/ml/retrieval/reranking/confidence.py) computes `max_semantic_similarity`, `top1_top2_margin`, `max_channel_agreement`, and optional heuristic `no_match_triggered` (`enable_no_match_threshold=True`). High-confidence exact filename or caption matches (`>= 0.9`) protect lexical hits from accidental dense-threshold rejection.

