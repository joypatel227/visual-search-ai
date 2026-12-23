# Phase 09 Evaluation Architecture

## 1. Design Goals

The Phase 09 evaluation architecture isolates scientific model/retrieval measurement from the runtime FastAPI HTTP server while reusing the verified `ml/` and `backend/` domain services cleanly. Every evaluation run executes offline on local hardware using versioned manifests, deterministic random seeds, leakage-guarded dataset partitions, and self-contained local experiment artifacts under `storage/experiments/`.

## 2. Package Layout

### Core Evaluation Packages (`ml/evaluation/`)
- `ml/evaluation/metrics/`:
  - `retrieval.py`: `RetrievalQueryJudgments`, `QueryRetrievalScorecard`, `evaluate_single_query_metrics`, `aggregate_retrieval_scorecards`, and `evaluate_multi_cutoff_metrics` across `K` in `{1, 3, 5, 10, 20}` supporting binary and graded exponential DCG/nDCG, denominator isolation (`positive_queries` vs `no_match_queries`), candidate pool recall, duplicate rate, and hard-negative intrusion rates.
  - `detection.py`: `ExtendedGroundTruthBox`, `evaluate_detection_extended` computing `Precision`, `Recall`, `F1`, `AP@0.50`, `AP@0.75`, and `mAP@0.50:0.95` with COCO `ignore` exclusion handling.
  - `temporal.py`: `TemporalSpanAnnotation`, `ExtendedTemporalOutcome`, `evaluate_temporal_spans_extended`, and `summarize_temporal_outcomes` reporting `mean_max_tiou`, `tIoU` recall at `{0.3, 0.5, 0.7}`, and decomposed `start_boundary_mae_ms`, `end_boundary_mae_ms`, and `mean_boundary_mae_ms`.
- `ml/evaluation/datasets/`:
  - `manifest.py`: `EvalMediaRecord`, `EvalBoxAnnotation`, `EvalIntervalAnnotation`, `EvalQueryRecord`, `EvaluationDatasetManifest`, JSON/JSONL persistence (`save_manifest`, `load_manifest`), strict integrity checks (`validate_manifest`), and blank human annotation template generation (`generate_annotation_template`).
  - `splits.py`: `compute_tiny_visual_signature`, `find_near_duplicate_media_pairs`, Union-Find group allocation (`create_reproducible_splits` supporting `fixed_corpus_query_split` and `unseen_media_split`), and `validate_split_leakage`.
- `ml/evaluation/statistics/`:
  - `summary.py`: `summarize_distribution` (`n`, `mean`, `median`, `std`, `min`, `max`, `p50`, `p90`, `p95`, `p99`) and deterministic `paired_cluster_bootstrap` over query groups (`paraphrase_group`) with explicit `small_sample_warning` whenever `n_clusters < 25`.
- `ml/evaluation/calibration/`:
  - `nomatch.py`: `NoMatchObservation`, `evaluate_nomatch_threshold_sweep` (validation selection evaluated strictly on held-out `test`, with ROC-AUC and PR-AUC), and `evaluate_gated_probability_calibration` (fits Logistic/Platt and Isotonic regression only when positive >= 15 and negative >= 15).
- `ml/evaluation/error_analysis/`:
  - `analyzer.py`: `QueryFailureTrace`, `build_query_failure_trace`, and `analyze_embedding_alignment` (cosine margins, distribution overlap, and exploratory 2D PCA projection).
  - `robustness.py`: `generate_query_perturbations`, `compute_topk_jaccard`, `evaluate_query_robustness`, `generate_synthetic_image_perturbations`, and `evaluate_image_embedding_stability`.
- `ml/evaluation/experiments/`:
  - `tracker.py`: `ExperimentMetadata`, `save_experiment_run`, `render_evaluation_charts`, `list_experiments`, `load_experiment`, and `compare_experiments`.
  - `model_comparison.py`: `ModelComparisonSpec` and `build_model_inventory_matrix` auditing cached offline encoders/detectors vs resource-gated uncached alternatives and Pareto tiers.

### Pipeline Runners & CLI (`pipelines/evaluation/` & `configs/evaluation/`)
- `configs/evaluation/phase09_baseline.json`: Pinned seeds, cutoffs, validation grid bounds, video sampling grid, no-match thresholds, calibration gates, and synthetic scaling specs.
- `pipelines/evaluation/runner.py`: Workspace media inventory, manifest generation, Phase 08 baseline/denominator verification, regression forensics, validation hyperparameter sweep, 8-strategy comparison, cluster bootstrap, alignment, robustness, temporal video evaluation, and artifact saving.
- `pipelines/evaluation/benchmarks.py`: Sequential real CPU model/FFmpeg/index/search latency + RSS/commit headroom measurements (`run_phase09_comprehensive_benchmarks`), separated explicitly from synthetic random-vector scaling (`run_synthetic_scaling_benchmark`).
- `pipelines/evaluation/cli.py` (`vsa-eval`): CLI subcommands (`inventory-datasets`, `generate-template`, `build-manifest`, `validate-manifest`, `split-manifest`, `model-inventory`, `run-eval`, `benchmark`, `list-experiments`, `compare-experiments`).

## 3. Model & Hybrid Search Hook Integrity

- `ml/encoders/model_manager.py`: Added `model_family` on `ApprovedModelSpec`, SentencePiece tokenizer filenames, and resource-gated specs for `openai/clip-vit-base-patch16`, `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, `google/siglip-base-patch16-224`, and `google/siglip2-base-patch16-224`.
- `ml/encoders/clip_encoder.py`: Added `AutoModel`/`AutoProcessor` and `padding="max_length"` support for SigLIP/SigLIP 2 families while preserving CLIP behavior unchanged.
- `ml/detection/model_manager.py`: Added `IDEA-Research/grounding-dino-tiny` (`closed_vocabulary=False`) to `APPROVED_DETECTORS` as an explicitly gated future open-vocabulary candidate.
- `backend/app/modules/search/hybrid_service.py`: Added `lexical_field_weights: dict[str, float] | None` to `HybridCommonOptions` forwarding cleanly to `LexicalIndexService.search_lexical(..., field_weights_override=...)` without breaking Phase 08 API compatibility.

