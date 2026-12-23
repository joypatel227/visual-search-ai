"""Reproducible local PyTorch training engine with validation monitoring & resume."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from ml.training.adapters.projections import MultimodalProjectionHead
from ml.training.checkpoints.manager import load_training_checkpoint, save_training_checkpoint
from ml.training.datasets.manifest import PreparedTrainingPair
from ml.training.losses.contrastive import (
    embedding_preservation_loss,
    pair_margin_ranking_loss,
    symmetric_clip_infonce_loss,
    triplet_margin_loss,
)
from ml.training.optimization.batches import DeterministicPairBatchSampler


@dataclass(frozen=True)
class TrainingConfig:
    """Explicit hyperparameters for bounded projection-head adaptation."""

    run_id: str
    adaptation_level: str = "projection"
    adapter_type: Literal["identity", "linear", "residual", "mlp"] = "residual"
    epochs: int = 8
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    optimizer_type: Literal["adamw", "sgd"] = "adamw"
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    scheduler_type: Literal["cosine", "linear", "none"] = "cosine"
    warmup_fraction: float = 0.1
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 3
    loss_type: Literal["infonce", "triplet", "pair_margin"] = "infonce"
    temperature: float = 0.07
    margin: float = 0.20
    anchor_reg_weight: float = 0.10
    random_seed: int = 42
    retain_last_k_checkpoints: int = 3
    device_preference: Literal["cpu", "cuda", "auto"] = "cpu"


@torch.no_grad()
def evaluate_adapter_on_pairs(
    *,
    head: MultimodalProjectionHead,
    pairs: Sequence[PreparedTrainingPair],
    image_embeddings: Mapping[str, np.ndarray],
    text_embeddings: Mapping[str, np.ndarray],
    temperature: float = 0.07,
    device: torch.device | None = None,
) -> dict[str, float | None]:
    """Evaluate contrastive loss, Recall@1, MRR@5, & pos-neg cosine margin without leakage."""
    dev = device or torch.device("cpu")
    head.eval()
    valid = [p for p in pairs if p.image_id in image_embeddings and p.pair_id in text_embeddings]
    if len(valid) < 2:
        return {
            "loss": None,
            "recall@1": None,
            "mrr@5": None,
            "pos_neg_margin": None,
            "hard_neg_margin": None,
        }

    # Build unique image bank & query list
    unique_imgs: list[str] = []
    img_idx_by_id: dict[str, int] = {}
    for p in valid:
        if p.image_id not in img_idx_by_id:
            img_idx_by_id[p.image_id] = len(unique_imgs)
            unique_imgs.append(p.image_id)

    raw_img_t = torch.from_numpy(
        np.stack([image_embeddings[mid] for mid in unique_imgs], axis=0).astype(np.float32)
    ).to(dev)
    raw_txt_t = torch.from_numpy(
        np.stack([text_embeddings[p.pair_id] for p in valid], axis=0).astype(np.float32)
    ).to(dev)

    ad_imgs = head.encode_image_embeddings(raw_img_t)
    ad_txts = head.encode_text_embeddings(raw_txt_t)

    # Batch pair InfoNCE over valid pairs
    img_for_pair = torch.stack([ad_imgs[img_idx_by_id[p.image_id]] for p in valid], dim=0)
    bsz = len(valid)
    pmask = torch.zeros((bsz, bsz), dtype=torch.float32, device=dev)
    for i in range(bsz):
        for j in range(bsz):
            if (
                valid[i].image_id == valid[j].image_id
                or valid[i].semantic_group == valid[j].semantic_group
            ):
                pmask[i, j] = 1.0
    val_loss = float(
        symmetric_clip_infonce_loss(
            img_for_pair, ad_txts, temperature=temperature, positive_mask=pmask
        ).item()
    )

    sim_matrix = (ad_txts @ ad_imgs.T).cpu().numpy()  # [N_queries, N_unique_imgs]
    r1_hits = 0
    rr_sum = 0.0
    pos_sims: list[float] = []
    neg_sims: list[float] = []
    hn_sims: list[float] = []

    for qi, p in enumerate(valid):
        row = sim_matrix[qi]
        ranked_idx = np.argsort(-row, kind="stable")
        target_sem = p.semantic_group
        matched_set = {
            img_idx_by_id[q.image_id]
            for q in valid
            if q.image_id == p.image_id or (target_sem and q.semantic_group == target_sem)
        }
        hn_idx_set = {img_idx_by_id[h] for h in p.hard_negative_image_ids if h in img_idx_by_id}

        if ranked_idx[0] in matched_set:
            r1_hits += 1
        first_rr = 0.0
        for rank_1b, col_idx in enumerate(ranked_idx[:5].tolist(), start=1):
            if col_idx in matched_set:
                first_rr = 1.0 / float(rank_1b)
                break
        rr_sum += first_rr

        for col_idx in range(len(unique_imgs)):
            val = float(row[col_idx])
            if col_idx in matched_set:
                pos_sims.append(val)
            else:
                neg_sims.append(val)
                if col_idx in hn_idx_set:
                    hn_sims.append(val)

    margin = (
        round((sum(pos_sims) / len(pos_sims)) - (sum(neg_sims) / len(neg_sims)), 6)
        if pos_sims and neg_sims
        else None
    )
    hn_margin = (
        round((sum(pos_sims) / len(pos_sims)) - (sum(hn_sims) / len(hn_sims)), 6)
        if pos_sims and hn_sims
        else None
    )

    return {
        "loss": round(val_loss, 6),
        "recall@1": round(r1_hits / float(bsz), 6),
        "mrr@5": round(rr_sum / float(bsz), 6),
        "pos_neg_margin": margin,
        "hard_neg_margin": hn_margin,
    }


def _resolve_device(pref: str) -> torch.device:
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested for training, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if pref == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TrainingEngine:
    """Deterministic local PyTorch optimization loop for projection adaptation & resume."""

    def __init__(self, *, checkpoints_dir: Path) -> None:
        self.checkpoints_dir = checkpoints_dir

    def fit_projection(
        self,
        *,
        head: MultimodalProjectionHead,
        config: TrainingConfig,
        train_pairs: Sequence[PreparedTrainingPair],
        val_pairs: Sequence[PreparedTrainingPair],
        image_embeddings: Mapping[str, np.ndarray],
        text_embeddings: Mapping[str, np.ndarray],
        base_model_identifier: str,
        base_model_revision: str,
        base_model_artifact_checksum: str,
        dataset_fingerprint: str,
        resume_from_checkpoint: Path | None = None,
        interrupt_after_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Run bounded reproducible training with validation early stopping & Safetensors ckpts."""
        random.seed(config.random_seed)
        np.random.seed(config.random_seed)
        torch.manual_seed(config.random_seed)

        device = _resolve_device(config.device_preference)
        head = head.to(device)
        params = [p for p in head.parameters() if p.requires_grad]

        sampler = DeterministicPairBatchSampler(
            pairs=train_pairs,
            image_embeddings=image_embeddings,
            text_embeddings=text_embeddings,
            batch_size=config.batch_size,
            seed=config.random_seed,
            shuffle=True,
        )
        if len(sampler) == 0:
            raise ValueError("Training sampler has zero valid paired samples.")

        if not params:
            # Identity adapter baseline (0 trainable params): evaluate directly without backward
            val_m = evaluate_adapter_on_pairs(
                head=head,
                pairs=val_pairs,
                image_embeddings=image_embeddings,
                text_embeddings=text_embeddings,
                temperature=config.temperature,
                device=device,
            )
            return {
                "run_id": config.run_id,
                "status": "completed",
                "trainable_params": 0,
                "epochs_completed": 0,
                "best_epoch": 0,
                "best_val_metric": val_m.get("mrr@5"),
                "best_checkpoint_dir": None,
                "history": [],
                "final_val_metrics": val_m,
            }

        optimizer: torch.optim.Optimizer
        if config.optimizer_type == "sgd":
            optimizer = torch.optim.SGD(
                params, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay
            )
        else:
            optimizer = torch.optim.AdamW(
                params, lr=config.learning_rate, weight_decay=config.weight_decay
            )

        steps_per_epoch = max(
            1, math.ceil(len(sampler) / max(1, config.gradient_accumulation_steps))
        )
        total_steps = max(1, steps_per_epoch * config.epochs)
        warmup_steps = round(total_steps * max(0.0, min(0.5, config.warmup_fraction)))

        def _lr_lambda(step_idx: int) -> float:
            if warmup_steps > 0 and step_idx < warmup_steps:
                return float(step_idx + 1) / float(max(1, warmup_steps))
            if config.scheduler_type == "none":
                return 1.0
            progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = max(0.0, min(1.0, progress))
            if config.scheduler_type == "linear":
                return max(0.05, 1.0 - progress)
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        start_epoch = 1
        global_step = 0
        best_val_score = -1.0
        best_epoch = 0
        best_ckpt_dir: Path | None = None
        best_ckpt_sum: str | None = None
        no_improve_epochs = 0
        history: list[dict[str, Any]] = []

        if resume_from_checkpoint is not None:
            loaded = load_training_checkpoint(
                resume_from_checkpoint,
                expected_base_model_identifier=base_model_identifier,
                expected_base_model_revision=base_model_revision,
                expected_adapter_architecture=head.adapter_type,
                load_trainer_state=True,
            )
            head.load_state_dict(loaded["adapter_state_dict"], strict=False)
            tstate = loaded["trainer_state"]
            if tstate is not None:
                optimizer.load_state_dict(tstate["optimizer_state_dict"])
                if tstate.get("scheduler_state_dict") is not None:
                    scheduler.load_state_dict(tstate["scheduler_state_dict"])
                start_epoch = int(tstate["epoch"]) + 1
                global_step = int(tstate["step"])

        t0 = time.perf_counter()
        final_status = "completed"
        grad_nonzero_observed = False

        try:
            for epoch in range(start_epoch, config.epochs + 1):
                head.train()
                optimizer.zero_grad(set_to_none=True)
                ep_losses: list[float] = []
                accum_counter = 0
                accum = max(1, config.gradient_accumulation_steps)

                for b_idx, batch in enumerate(sampler.iter_epoch(epoch=epoch)):
                    iv = batch.image_vectors.to(device)
                    tv = batch.text_vectors.to(device)
                    pm = batch.positive_mask.to(device)
                    hn_t = (
                        batch.hard_negative_image_vectors.to(device)
                        if batch.hard_negative_image_vectors is not None
                        else None
                    )

                    ad_i = head.encode_image_embeddings(iv)
                    ad_t = head.encode_text_embeddings(tv)

                    if config.loss_type == "triplet":
                        neg_v = (
                            hn_t[: iv.shape[0]]
                            if (hn_t is not None and hn_t.shape[0] >= iv.shape[0])
                            else torch.roll(iv, shifts=1, dims=0)
                        )
                        loss = triplet_margin_loss(ad_t, ad_i, neg_v, margin=config.margin)
                    elif config.loss_type == "pair_margin":
                        neg_v = (
                            hn_t[: iv.shape[0]]
                            if (hn_t is not None and hn_t.shape[0] >= iv.shape[0])
                            else torch.roll(iv, shifts=1, dims=0)
                        )
                        loss = pair_margin_ranking_loss(ad_t, ad_i, neg_v, margin=config.margin)
                    else:
                        loss = symmetric_clip_infonce_loss(
                            ad_i,
                            ad_t,
                            temperature=config.temperature,
                            positive_mask=pm,
                            hard_negative_image_embeddings=hn_t,
                        )

                    if config.anchor_reg_weight > 0.0:
                        reg = 0.5 * (
                            embedding_preservation_loss(ad_i, iv)
                            + embedding_preservation_loss(ad_t, tv)
                        )
                        loss = loss + float(config.anchor_reg_weight) * reg

                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite loss encountered at epoch={epoch}, batch={b_idx}: {loss}."
                        )

                    ep_losses.append(float(loss.item()))
                    (loss / float(accum)).backward()
                    accum_counter += 1

                    is_last_in_epoch = (b_idx + 1) == len(sampler)
                    if accum_counter >= accum or is_last_in_epoch:
                        grad_norm = float(
                            nn.utils.clip_grad_norm_(params, max_norm=float(config.grad_clip_norm))
                        )
                        if math.isfinite(grad_norm) and grad_norm > 0.0:
                            grad_nonzero_observed = True
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        accum_counter = 0
                        global_step += 1

                train_m = evaluate_adapter_on_pairs(
                    head=head,
                    pairs=train_pairs,
                    image_embeddings=image_embeddings,
                    text_embeddings=text_embeddings,
                    temperature=config.temperature,
                    device=device,
                )
                val_m = evaluate_adapter_on_pairs(
                    head=head,
                    pairs=val_pairs,
                    image_embeddings=image_embeddings,
                    text_embeddings=text_embeddings,
                    temperature=config.temperature,
                    device=device,
                )
                current_lr = float(optimizer.param_groups[0]["lr"])
                mean_train_loss = round(sum(ep_losses) / len(ep_losses), 6)

                history.append(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "lr": round(current_lr, 8),
                        "train_batch_loss": mean_train_loss,
                        "train_eval_loss": train_m["loss"],
                        "train_mrr@5": train_m["mrr@5"],
                        "val_loss": val_m["loss"],
                        "val_recall@1": val_m["recall@1"],
                        "val_mrr@5": val_m["mrr@5"],
                        "val_pos_neg_margin": val_m["pos_neg_margin"],
                        "val_hard_neg_margin": val_m["hard_neg_margin"],
                    }
                )

                # Select best strictly on validation MRR@5 (tie-break negative val loss)
                val_score = float(val_m["mrr@5"] or 0.0)
                is_best = val_score > best_val_score
                if is_best:
                    best_val_score = val_score
                    best_epoch = epoch
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1

                _c_dir, c_meta = save_training_checkpoint(
                    checkpoints_root=self.checkpoints_dir,
                    run_id=config.run_id,
                    checkpoint_name=f"epoch_{epoch:03d}",
                    adapter_state_dict=head.state_dict(),
                    base_model_identifier=base_model_identifier,
                    base_model_revision=base_model_revision,
                    base_model_artifact_checksum=base_model_artifact_checksum,
                    adapter_architecture=head.adapter_type,
                    adapter_parameter_count=head.trainable_parameter_count(),
                    dataset_fingerprint=dataset_fingerprint,
                    training_config=asdict(config),
                    epoch=epoch,
                    step=global_step,
                    validation_metrics=val_m,
                    random_seed=config.random_seed,
                    status="best" if is_best else "checkpoint",
                    optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict(),
                    retain_last_k=config.retain_last_k_checkpoints,
                    is_best=is_best,
                )
                if is_best or best_ckpt_dir is None:
                    best_ckpt_dir = (self.checkpoints_dir / config.run_id / "best").resolve()
                    best_ckpt_sum = c_meta.checkpoint_checksum

                if interrupt_after_epoch is not None and epoch == interrupt_after_epoch:
                    final_status = "interrupted"
                    save_training_checkpoint(
                        checkpoints_root=self.checkpoints_dir,
                        run_id=config.run_id,
                        checkpoint_name="interrupted",
                        adapter_state_dict=head.state_dict(),
                        base_model_identifier=base_model_identifier,
                        base_model_revision=base_model_revision,
                        base_model_artifact_checksum=base_model_artifact_checksum,
                        adapter_architecture=head.adapter_type,
                        adapter_parameter_count=head.trainable_parameter_count(),
                        dataset_fingerprint=dataset_fingerprint,
                        training_config=asdict(config),
                        epoch=epoch,
                        step=global_step,
                        validation_metrics=val_m,
                        random_seed=config.random_seed,
                        status="interrupted",
                        optimizer_state=optimizer.state_dict(),
                        scheduler_state=scheduler.state_dict(),
                        retain_last_k=config.retain_last_k_checkpoints,
                    )
                    break

                if (
                    config.early_stopping_patience > 0
                    and no_improve_epochs >= config.early_stopping_patience
                ):
                    break
        except KeyboardInterrupt:
            final_status = "interrupted"

        elapsed_s = round(time.perf_counter() - t0, 3)
        return {
            "run_id": config.run_id,
            "status": final_status,
            "device": str(device),
            "trainable_params": head.trainable_parameter_count(),
            "grad_nonzero_observed": grad_nonzero_observed,
            "epochs_completed": len(history),
            "global_steps": global_step,
            "best_epoch": best_epoch,
            "best_val_metric": round(best_val_score, 6) if best_epoch > 0 else None,
            "best_checkpoint_dir": str(best_ckpt_dir) if best_ckpt_dir else None,
            "best_checkpoint_checksum": best_ckpt_sum,
            "elapsed_seconds": elapsed_s,
            "history": history,
        }
