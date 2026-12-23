# Known Limitations & Honest Engineering Boundaries

This document explicitly separates **implemented, verified capabilities** from **blocked, unverified, or constrained objectives** under the current local hardware and data baseline.

## 1. Hardware, Runtime & Vector Backend Limitations

| Area | Current State | Impact & Mitigation |
|---|---|---|
| **CPU-Only PyTorch** | `torch 2.13.0+cpu` (`cuda=False`); physical RTX 4050 (`6141 MiB`) unused | Image encoding runs ~`55–99 ms` warm, RT-DETR ~`361 ms`, CLIP cold load ~`5–11 s`; Mitigated via lazy loading, `ml_inference_lock` serialization, sequential model execution, and query `AbortController` cancel button. |
| **FAISS Disabled Behind Disk Gate** | `faiss-cpu` not installed (`C:` free `0.594 GiB`, Python `3.13.7` compatibility/headroom guard) | `FaissFlatIPIndex` adapter is unit-tested cleanly on mock APIs and runtime-gated cleanly; live vector retrieval runs via exact inner-product **`NumpyExactIndex`** (`~0.75 ms` for `1,000` vectors, `< 3.5 ms` for `5,000` vectors) without ever mislabeling NumPy as FAISS. |
| **Single-Worker Background Queue** | `LocalJobManager` capped at `job_max_workers=1`, queue cap `32` | Heavy jobs execute one at a time cleanly to protect `15.70 GB` RAM (`~1.86–2.34 GB` free) from concurrent OOM. |

## 2. Scientific & AI Modeling Limitations

1. **RT-DETR Closed-Vocabulary (`80` COCO Classes Only)**: `PekingU/rtdetr_r18vd` detects only standard 80 COCO labels and can emit false positives on abstract UI mockups (proven in Phase 09 forensics where noisy `"laptop"`/`"stop sign"` detections degraded lexical BM25 until `detector_label_weight=0.0` disabled them in `phase09_validated_hybrid`). Open-vocabulary `Grounding DINO` remains deferred.
2. **Static-Frame Video Semantics (No Temporal Motion CNN/Transformer)**: Video search relies on uniform FFmpeg keyframe sampling (`default 2000 ms`, hard cap `300` frames) plus CLIP encoding and mean-pooled temporal segments. Frame-level CLIP cannot distinguish directional motion actions (e.g., opening vs. closing a door) without dedicated temporal architectures (`VideoCLIP`, `X-CLIP`, `InternVideo`), and speech/OCR transcripts are not extracted unless uploaded manually as captions.
3. **2D Bounding-Box Spatial Reasoning**: `spatial.py` evaluates geometric relationships (`left_of`, `right_of`, `above`, `below`, `near`, `overlapping`, `inside`) strictly over 2D normalized bounding coordinates (`area >= 144 px`), with zero 3D depth estimation, pose estimation, or occlusion modeling.
4. **Training-Free Compositional Arithmetic**: Weighted embedding fusion (`normalize(alpha*v + beta*t)`), score-level fusion, and experimental text-difference (`v + lambda*(t_target - t_source)`) cannot guarantee attribute disentanglement reliably; negative semantic preferences act as soft cosine penalties unless paired with hard `exclude_class_labels`.
5. **Uncalibrated Ranking Signals (Never Probabilities)**: Raw CLIP cosines (`0.18–0.32` range), negated SQLite FTS5 BM25 scores, RRF ranks, and heuristic re-ranking totals are displayed verbatim as decimals alongside `score_semantics` notices. Platt `LogisticRegression` and `IsotonicRegression` calibration remain **`blocked_insufficient_labeled_samples`** (`6` negative queries < `15` minimum required per class).

## 3. Dataset, Evaluation & Fine-Tuning Gates

- **Small Evaluation Corpus (`32` Real Images, `31` Queries)**: Phase 09 metrics measure relative strategy behavior cleanly with zero paraphrase leakage (`Union-Find`), yet independent cluster counts remain tiny (`n_clusters=5` on held-out `test`, `n_clusters=16` overall — below `25` required for narrow cluster-bootstrap CIs), and unseen-media generalization at scale remains unverified.
- **Alternative Models Blocked Offline**: `SigLIP`, `SigLIP2`, `OpenCLIP ViT-B/16`, and `Grounding DINO` artifacts are absent locally offline (`blocked_uncached_resource_gate`).
- **Real Domain Fine-Tuning Blocked (`blocked_insufficient_data` & `blocked_incompatible_runtime`)**: Authorized unique images (`32 < 100`) and human-verified captions (`0 < 100`) fail the 13-point `TrainingReadinessReport` gate; full LoRA / backbone tuning also fails CPU runtime checks (`peft` absent, constrained host RAM).
- **Synthetic Smoke Adaptation Rejected (`rejected`)**: `phase10_smoke_test_residual_projection` (`12` synthetic geometric shapes) improved loss (`1.3551 -> 1.2835`) while degrading validation MRR (`1.0 -> 0.9167`) and keeping unseen test MRR flat (`0.7500 -> 0.7500`). It was **rightfully rejected** by `evaluate_promotion_eligibility()`, leaving pretrained `openai/clip-vit-base-patch32` active cleanly.

## 4. Security & Deployment Boundary

- **Trusted Localhost Only**: Bound strictly to `127.0.0.1:8000` (API) and `127.0.0.1:3000` (UI) with no user authentication, RBAC, TLS termination, multi-tenancy, cloud object store, or Docker deployment configuration. Not designed for exposure on untrusted public networks.

