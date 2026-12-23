# No-Match Threshold Evaluation & Sample-Gated Calibration

## 1. Fundamental Calibration Disclaimer

Raw CLIP ViT-B/32 cosine similarities, reciprocal-rank fusion scores, `FeatureBasedReranker` composite weights, and RT-DETR detection confidences are **uncalibrated heuristic ranking signals — never statistical probabilities**.

## 2. Validation-Selected Threshold Sweep (`dev + val`, `n = 22`)

Using `evaluate_nomatch_threshold_sweep` (`ml/evaluation/calibration/nomatch.py`) strictly over `dev + val` (`16` positive match queries, `6` no-match OOD queries) with lexical exact-match bypass enabled:

| Cosine Threshold | TP | TN | FP (OOD Leaked) | FN (Valid Rejected) | Precision | Recall | F1 | OOD Leak FPR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.15` | 16 | 0 | 6 | 0 | 0.7273 | 1.0000 | 0.8421 | 1.0000 |
| `0.18` | 16 | 0 | 6 | 0 | 0.7273 | 1.0000 | 0.8421 | 1.0000 |
| `0.20` (Phase 08 default) | 16 | 0 | 6 | 0 | 0.7273 | 1.0000 | 0.8421 | **1.0000** |
| `0.22` | 16 | 0 | 6 | 0 | 0.7273 | 1.0000 | 0.8421 | 1.0000 |
| `0.25` | 15 | 5 | 1 | 1 | 0.9375 | 0.9375 | 0.9375 | 0.1667 |
| **`0.28` (Selected)** | **15** | **6** | **0** | **1** | **1.0000** | **0.9375** | **0.9677** | **0.0000** |
| `0.30` | 11 | 6 | 0 | 5 | 1.0000 | 0.6875 | 0.8148 | 0.0000 |
| `0.35` | 11 | 6 | 0 | 5 | 1.0000 | 0.6875 | 0.8148 | 0.0000 |

- Selection (`dev + val`): `ROC-AUC = 0.937500`, `PR-AUC = 0.978612`.
- Raising threshold from Phase 08's `0.20` to `0.28` eliminated all `6` `dev+val` OOD leaks (`FPR: 1.00 -> 0.00`), at the cost of rejecting `1/16` borderline match (`FNR = 0.0625`).

## 3. Held-Out Test Verification (`n = 9`)

Applying frozen threshold `0.28` to the untouched `test` split (`7` positive, `2` no-match):
- `TP = 6`, `TN = 1`, `FP = 1`, `FN = 1`
- `Precision = 0.857143`, `Recall = 0.857143`, `F1 = 0.857143`
- `FPR (no-match leaked) = 0.500000`, `FNR (valid rejected) = 0.142857`
- `ROC-AUC = 1.000000`, `PR-AUC = 1.000000`

Because raw CLIP distributions shift across query types (`pos mean = 0.2383`, `neg mean = 0.1893`, `std = 0.031–0.050`), single global cosine thresholds exhibit trade-offs near `0.25–0.28` and are not tuned for high-stakes rejection.

## 4. Sample-Gated Probability Calibration Verdict

`evaluate_gated_probability_calibration` enforces minimum class counts (`min_positive_samples = 15`, `min_negative_samples = 15`) before fitting `LogisticRegression` (Platt scaling) or `IsotonicRegression`:
- **Measured Status**: **`blocked_insufficient_labeled_samples`** (`train_positive_count = 16`, **`train_negative_count = 6 < 15`**).
- Logistic/isotonic probability fitting was intentionally refused so uncalibrated thresholds are never disguised as calibrated probabilities. Unit tests independently verify both the `< 15+15` blocker and `>= 15+15` Brier/log-loss fitting path.

