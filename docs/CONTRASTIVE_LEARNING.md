# Contrastive & Metric Learning Objectives

## 1. Mathematical Formulation (`ml/training/losses/contrastive.py`)

Phase 10 adapts normalized dual-encoder embeddings ($v_i, t_j \in \mathbb{R}^d$, $\|v_i\|_2 = \|t_j\|_2 = 1$) using numerically stabilized objectives rather than inventing unverified architectures:

### Symmetric Multi-Positive InfoNCE (`symmetric_clip_infonce_loss`)
Given L2-normalized image embeddings $V \in \mathbb{R}^{B \times d}$, text embeddings $T \in \mathbb{R}^{B \times d}$, positive temperature $\tau > 0$ (default `0.07`), and a binary/weighted positive indicator matrix $M \in \mathbb{R}^{B \times B}$ (guaranteed $\ge I_B$ on the diagonal):
$$p^{\text{target}}_{i,j} = \frac{M_{i,j}}{\sum_k M_{i,k}}, \qquad \ell_{\text{i2t}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j} p^{\text{target}}_{i,j} \log \frac{\exp(\langle v_i, t_j \rangle / \tau)}{\sum_{c} \exp(\langle v_i, t_c \rangle / \tau)}$$
Computed symmetrically over image-to-text and text-to-image directions using PyTorch `F.log_softmax` (log-sum-exp stabilization).

**Why multi-positive masking matters:** When a batch contains paraphrased captions or semantically grouped images (`semantic_group`), naïve diagonal-only cross-entropy pushes valid positive pairs apart as false negatives. Multi-positive normalization distributes positive probability mass evenly across all valid matches in the batch.

### Explicit Hard-Negative Bank Extension
When explicit `hard_negative_text_embeddings` ($N_{\text{hn}} \times d$) or `hard_negative_image_embeddings` are supplied per batch, they are concatenated cleanly onto the denominator columns (`zeros` in target positive distribution), sharpening discrimination without distorting intra-batch positives.

### Regularization & Metric Objectives
- `embedding_preservation_loss(adapted, base)`: $\frac{1}{B}\sum (1 - \langle \text{sg}(b_i), a_i \rangle)$, penalizing gratuitous drift from frozen zero-shot CLIP geometry (`anchor_reg_weight = 0.10–0.15`) to protect generalization on small datasets.
- `triplet_margin_loss(anchor, pos, neg, margin)`: $\text{mean}(\max(0, d_{\cos}(a,p) - d_{\cos}(a,n) + m))$.
- `pair_margin_ranking_loss(anchor, pos, neg, margin)`: directly enforces $\langle a, p \rangle \ge \langle a, n \rangle + m$.
- `cosine_embedding_target_loss`: wraps `F.cosine_embedding_loss` for explicit $+1/-1$ pair datasets.

## 2. Documented Batch & Contrastive Boundary Condition

Because local CPU execution bounds batch sizes (`batch_size = 4–16`) and gradient accumulation steps optimize parameter updates across $k$ micro-batches, **gradient accumulation does not expand the InfoNCE in-batch negative pool across micro-batches**. Each micro-batch forms its own $B \times B$ logit matrix unless explicit mined hard-negative feature vectors are attached to the batch.

