# Robustness & Perturbation Sensitivity Evaluation

`ml/evaluation/error_analysis/robustness.py` measures retrieval stability under deterministic textual query perturbations and clearly labeled synthetic visual transforms.

## 1. Textual Query Perturbation Results (`phase09_tuned`, `6` Base Queries)

| Perturbation Variant | Runs | Mean Top-5 Jaccard | Top-1 Preservation Rate | Mean Top-1 Score \|Δ\| |
| :--- | ---: | ---: | ---: | ---: |
| `uppercase` | 6 | 1.000000 | 1.000000 | 0.000000 |
| `punctuation` (`?!`) | 6 | 1.000000 | 1.000000 | 0.136483 |
| `expanded_description` | 6 | 0.849206 | 1.000000 | 0.126600 |
| `reordered_words` | 6 | 0.793651 | 1.000000 | 0.142620 |
| `singular_plural_toggle` | 6 | 0.777778 | 0.500000 | 0.228740 |
| `minor_spelling_typo` | 6 | 0.708334 | 1.000000 | 0.190829 |
| `shortened_keywords` (2 words) | 6 | 0.395503 | 0.333333 | 0.385835 |

### Behavioral Analysis
- **Casing & Punctuation**: SQLite FTS5 `unicode61` normalization plus BPE tokenization yield exact ranking invariance (`Jaccard = 1.0`).
- **Typos & Singular/Plural**: When exact token spelling breaks FTS5 `unicode61` match, dense CLIP retains Top-1 identity (`1.0` on 1-char transposition typo, `0.5` on plural toggling) while raw hybrid score shifts cleanly (`|Δ| = 0.19–0.23`) as Stage-2 lexical exact bonuses drop out.
- **Keyword Truncation**: Dropping descriptive tokens reduces query intent specificity sharply (`shortened_keywords` Jaccard `0.3955`).

## 2. Synthetic Image Embedding Stability (`synthetic_robustness_fixture`)

Seven non-destructive visual transforms were applied to a baseline workspace PNG/WebP image without touching stored originals (`mean_cosine_to_original = 0.982301`, `min = 0.953398`, `top1_matched = True` across all `7` variants):
- `partial_occlusion_tl25`: cosine `0.999555`
- `brightness_0.75`: cosine `0.991250`
- `brightness_1.25`: cosine `0.989590`
- `jpeg_q55`: cosine `0.978030`
- `center_crop_85pct`: cosine `0.964913`
- `rotate_8deg`: cosine `0.953398` (lowest similarity retention)
- `resize_0.75x`: included in the `7`-variant aggregate (`mean = 0.982301`, `top1_matched = True`).

*Disclaimer*: Synthetic transforms measure ViT-B/32 embedding sensitivity to controlled image distortions and must not be equated with independent real-world out-of-distribution generalization.

