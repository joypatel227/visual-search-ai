# Local Experiment Tracking & Reproducibility

## 1. Design Decision (Local JSON/JSONL/CSV vs. MLflow Server)

Inspection verified `mlflow` is not installed in the global Python `3.13.7` environment, and constrained `C:\` disk space plus zero-install policy prohibit heavy tracking server dependencies. Instead, `ml/evaluation/experiments/tracker.py` implements zero-dependency atomic local persistence directly on `D:\` under `storage/experiments/`.

## 2. Artifact Layout

Latest recorded Phase 09 experiment directory: `storage/experiments/20261223T041500Z_b3318be1/`

- `metadata.json`: Complete run provenance (`experiment_id`, `experiment_name`, `experiment_type`, `created_at_utc`, `git_commit`, `dataset_id`, `dataset_version`, `dataset_checksum`, `model_identifier`, `model_revision`, `model_artifact_checksum`, `preprocessing_fingerprint`, `retrieval_config`, `random_seed`, `runtime_environment`, `metric_definitions`, `status`, `limitations`).
- `metrics.json`: Full structured report across splits, cutoffs, bootstrap CIs, regression forensics, alignment, robustness, and temporal video strategies.
- `per_query.json`: Detailed per-query scorecards, ranks, matched channels, channel raw scores, candidate pool stats, and JSON-serialized `NoMatchObservation` records.
- `summary.csv`: Spreadsheet-ready strategy comparison rows.
- `charts/`: Sample-gated `120 DPI` Matplotlib visualizations:
  - `strategy_comparison.png` (`MRR@5` and `nDCG@5` across strategies)
  - `nomatch_threshold_sweep.png` (Match F1 vs OOD leak FPR across thresholds `0.15–0.35`)
  - `similarity_distributions.png` (Positive vs Negative CLIP cosine histogram)
  - `latency_distribution.png` (`p50`/`p95` query latency histogram)
- `storage/experiments/registry.jsonl`: Append-only line-delimited experiment index.

## 3. CLI Operations (`vsa-eval`)

```powershell
vsa-eval run-eval --config configs\evaluation\phase09_baseline.json
vsa-eval list-experiments
vsa-eval compare-experiments <exp_id_a> <exp_id_b>
```
`compare_experiments` automatically flags whether two compared runs share identical `dataset_checksum`, `model_identifier`, and `model_revision` before comparing metric deltas.

