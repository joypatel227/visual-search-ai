# Model Selection, Pareto Configurations & Phase 10 Justification

## 1. Validation Hyperparameter Sweep Findings (`val`, `n = 9`)

Sweeping `18` bounded configurations on `val` (`detector_label_weight in {0.0, 0.5, 1.8}`, `sparse_channel_weight in {0.30, 0.55, 0.85}`, `rrf_k in {20, 60}`):
- **Selected Config**: `detector_label_weight = 0.0`, `sparse_channel_weight = 0.30`, `rrf_k = 60` (`val Hit@5 = 1.0`, `val MRR@5 = 1.0`, `val nDCG@5 = 0.932639`).
- **Held-Out Test Delta (`phase09_tuned` vs `hybrid_rerank`)**: Zero MRR change on `test` (`0.928571 -> 0.928571`; `mean_delta = +0.003623` on full `23` queries with `95% CI [0.0000, 0.0078]`). Suppressing noisy RT-DETR lexical labels matches or marginally outperforms unpruned weights without touching test during tuning.

## 2. Recommended Pareto Configurations

1. **`lightweight_cpu` (Verified Operational)**
   - *Stack*: `openai/clip-vit-base-patch32` + SQLite FTS5 BM25 + `FeatureBasedReranker` (`detector_label_weight = 0.0`, skip runtime RT-DETR for pure-text queries).
   - *Profile*: Lowest interactive search memory (`465.79 MB` RSS after CLIP load) and fastest hybrid query latency (`28.62 ms` mean, `34.94 QPS`).
2. **`balanced_local` (Verified Operational — Default System Recommendation)**
   - *Stack*: `openai/clip-vit-base-patch32` + `PekingU/rtdetr_r18vd` (offline batch indexing, unloaded after ingestion) + 4-domain `NumpyExactIndex` + SQLite FTS5 + `hybrid_rerank` (`rrf_k=60`, `detector_label_weight=0.0`) + explicit `media_type` routing.
   - *Profile*: `Hit@5 = 1.0`, `MRR@5 = 0.8986` (`0.9286` held-out `test`), `nDCG@5 = 0.8496`, `MAP@5 = 0.8466`.
3. **`quality_focused` (`theoretical_blocked_by_resource_gate`)**
   - *Stack*: `google/siglip-base-patch16-224` or `openai/clip-vit-base-patch16` + optional `IDEA-Research/grounding-dino-tiny` batch detection + calibrated Platt/Isotonic no-match classifier.
   - *Blocker*: Zero local weights cached, host free RAM `0.41–0.56 GiB`, zero `>= 15` no-match calibration pairs.
4. **`future_gpu` (`theoretical_blocked_by_cpu_torch`)**
   - *Stack*: `torch` CUDA wheel on RTX 4050 (`6 GB` VRAM) + `google/siglip2-base-patch16-224` FP16 + `faiss-cpu` / CUDA batching.

## 3. Evidence-Based Phase 10 Fine-Tuning Recommendation

**Verdict: Justified architecturally by dense CLIP weakness, BLOCKED on dataset readiness right now.**

- *Evidence FOR Domain Adaptation / Fine-Tuning*: Zero-shot `CLIP ViT-B/32` achieves only `0.5217 Hit@5` / `0.4174 MRR@5` in `dense_only` mode on local UI/SaaS web assets, with narrow raw similarity margin (`+0.048997`) and `65.50%` positive/negative score overlap. Hybrid lexical fusion currently carries much of the retrieval gain.
- *Why Fine-Tuning Must Wait Until Expanded Data*: Only `33` valid non-sensitive local images and `3` videos currently exist (`16` query clusters < `25`), which is strictly insufficient to train contrastively without severe catastrophic forgetting or overfitting.
- *Recommended Next Actions Before Phase 10 Training*:
  1. Curate `100–300+` real domain images and `100–200+` human-verified queries (`>= 20` OOD negatives) using `vsa-eval generate-template` and `unseen_media_split`.
  2. Evaluate `google/siglip-base-patch16-224` / `openai/clip-vit-base-patch16` once disk/RAM headroom permits before committing to weight updates.
  3. If zero-shot stronger backbones still show overlap, begin Phase 10 with lightweight LoRA / projection-head metric learning (`train` vs `val` vs untouched `unseen_media_split` `test`) rather than full end-to-end ViT unfreezing on CPU.

