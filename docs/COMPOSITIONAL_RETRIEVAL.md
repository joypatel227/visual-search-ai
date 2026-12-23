# Compositional Multimodal Search & Context-Aware Architecture (Phase 06)

## 1. Paradigms Contrasted

| Approach | Mechanism | Learned Weights? | Capabilities & Honest Limits |
| --- | --- | --- | --- |
| **1. Zero-shot embedding fusion** | `q = normalize(alpha * v + beta * t)` | No | Blends reference image & text directions in frozen CLIP space; easy to control, but dual-encoder space lacks syntactic compositionality. |
| **2. Score-level ranking** | `S(c) = alpha * dot(v, c) + beta * dot(t, c)` | No | Provably equivalent in rank order to Strategy 1 on unit vectors (`S(c) = Z * dot(q, c)` where `Z = ||alpha*v + beta*t||_2`). |
| **3. Explicit 2D geometric reasoning** | Evaluates distinct pairs `(r_s, r_o)` over canonical bounding boxes | No (uses frozen RT-DETR + CLIP) | Enforces measurable 2D relationships (`near`, `left_of`, `above`, `inside`) and parent-image aggregation cleanly. |
| **4. Learned CIR (`Combiner`, `Pic2Word`)** | Trained multimodal fusion / pseudo-token mapping networks | Yes (future Phases 08/10) | Deferred; Phase 06 establishes reproducible training-free baselines without un-trained neural heads. |

## 2. Mathematical Formulations (`ml/retrieval/composition.py`)

### A. Normalized Weighted Embedding Fusion
For unit-norm Float32 embeddings `v` (image/region) and `t` (target text) and finite non-negative weights `alpha, beta >= 0` (`alpha + beta > 0`):
```text
q = (alpha * v + beta * t) / ||alpha * v + beta * t||_2
```
- **Near-Zero Cancellation Guard**: Rejects pairs with `||raw||_2 <= 1e-6` (`near_zero_composed_norm`) so opposing embeddings cannot amplify floating-point noise.
- **Boundary Conditions**: `(alpha > 0, beta = 0)` reproduces `v` within `1e-6`; `(alpha = 0, beta > 0)` reproduces `t` within `1e-6`.

### B. Score-Level Fusion Equivalence
For normalized candidate vectors `c` (`||c||_2 = 1`), score-level fusion:
```text
S_score(c) = alpha * dot(v, c) + beta * dot(t, c) = ||alpha * v + beta * t||_2 * dot(q, c)
```
Since `Z = ||alpha * v + beta * t||_2 > 0` depends solely on `(v, t, alpha, beta)`, both methods induce the **identical ranking permutation** over any fixed candidate set (verified experimentally in live Phase 06 runs with `Z = 0.801677` and identical hit IDs).

### C. Experimental Text-Difference Composition
When explicit `source_description` (`t_source`) and `target_text` (`t_target`) are given:
```text
q_diff = normalize(v + lambda * (t_target - t_source))
```
Because frozen dual-encoder representations are entangled across scene style and background context, offset arithmetic does not guarantee clean isolated attribute editing.

### D. Context-Aware Aggregation & Soft vs. Verified Exclusion
Parent-image scoring keeps all terms additive and inspectable:
```text
base_context = (w_global * global_sim + w_region * max_region_sim) / (w_global + w_region)
final_score  = base_context + positive_concept_mean - negative_weight * mean(max(0, neg_sim_j)) + spatial_bonus
```
- **Soft `negative_concepts`**: Subtracts weighted CLIP similarity; low similarity **never proves** object absence because CLIP does not perform logical negation.
- **Verified `exclude_class_labels`**: Excludes parent assets directly via stored `MediaRegion.class_label` detections cleanly separated from soft CLIP penalties.

## 3. Stateless Backend Design & API Routes
Phase 06 reuses Phase 01–05 SQLite tables (`MediaAsset`, `MediaRegion`, `MediaEmbedding`, `RegionEmbedding`, `VectorIndex`) with **zero schema changes**:
- `POST /v1/search/compositional/image`: Reference `MediaAsset` + target text / delta / concepts / constraints.
- `POST /v1/search/compositional/region`: Reference `MediaRegion` + target text / exclusion controls.
- `POST /v1/search/compositional/upload`: Multipart temporary image + optional all-or-none pixel crop + text modification (no DB persistence; cleaned in `finally:`).
- `POST /v1/search/compositional/concepts`: Context-aware global + region concept & negative exclusion ranking.
- `POST /v1/search/compositional/spatial`: Structured or deterministically parsed 2D spatial relationship search.

All composite and similarity scores reflect uncalibrated geometric alignment, never calibrated probabilities.

