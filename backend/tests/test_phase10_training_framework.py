"""Deterministic Phase 10 unit tests for readiness, datasets, losses, adapters, & lifecycle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationAppError
from backend.app.core.storage import initialize_storage
from backend.app.database.base import Base
from backend.app.database.session import DatabaseManager
from backend.app.modules.embeddings.repository import EmbeddingRepository
from ml.encoders.base import EncoderModelInfo
from ml.training import (
    LoRAConfig,
    ModelAdaptationLifecycleService,
    MultimodalProjectionHead,
    TrainingConfig,
    TrainingDatasetManifest,
    TrainingEngine,
    TrainingSampleRecord,
    compute_training_dataset_stats,
    cosine_embedding_target_loss,
    count_model_parameters,
    create_unseen_media_training_splits,
    embedding_preservation_loss,
    estimate_training_resources,
    evaluate_promotion_eligibility,
    evaluate_training_readiness,
    generate_training_annotation_template,
    inject_lora_adapters,
    inspect_lora_compatibility,
    inspect_training_checkpoint,
    list_training_checkpoints,
    load_lora_weights,
    load_training_checkpoint,
    load_training_manifest,
    mine_hard_negatives_offline,
    multi_positive_contrastive_loss,
    pair_margin_ranking_loss,
    prepare_training_pairs,
    render_training_curves,
    save_lora_weights,
    save_training_checkpoint,
    save_training_experiment,
    save_training_manifest,
    symmetric_clip_infonce_loss,
    triplet_margin_loss,
    validate_training_manifest,
    validate_training_split_leakage,
)
from pipelines.training.cli import main as train_cli_main


def _make_sample_image(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (64, 64), color=color)
    im.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_samples(root: Path, count: int = 8) -> list[TrainingSampleRecord]:
    colors = [
        (220, 40, 40),
        (40, 90, 220),
        (40, 190, 80),
        (230, 180, 40),
        (160, 50, 210),
        (30, 180, 190),
        (190, 70, 130),
        (90, 120, 60),
    ]
    out: list[TrainingSampleRecord] = []
    for i in range(count):
        rel = f"imgs/s_{i:02d}.png"
        sha = _make_sample_image(root / rel, colors[i % len(colors)])
        out.append(
            TrainingSampleRecord(
                sample_id=f"trn_{i:02d}",
                image_id=f"img_{i:02d}",
                relative_image_path=rel,
                image_sha256=sha,
                positive_caption=f"  distinct synthetic color tile number {i}  ",
                alternative_positive_captions=(f"tile pattern variant {i}",),
                negative_captions=(f"wrong color label {i}",),
                hard_negative_image_ids=(f"img_{(i + 1) % count:02d}",),
                annotation_status="synthetic_fixture",
                split="train",
                duplicate_group=f"dup_{i}",
                semantic_group=f"sem_{i}",
                source_collection=f"col_{i}",
                usage_permission="local_synthetic_fixture",
            )
        )
    return out


# ------------------------------------------------------------------
# 1. Manifests, Validation, Normalization, Templates & Leakage Splits
# ------------------------------------------------------------------
def test_training_manifest_roundtrip_validation_and_templates(tmp_path: Path) -> None:
    samples = _build_synthetic_samples(tmp_path, count=6)
    manifest = TrainingDatasetManifest(
        dataset_id="unit_ds",
        version="1.0.0",
        description="Unit manifest",
        samples=samples,
    )

    json_p = tmp_path / "m.json"
    jsonl_p = tmp_path / "m.jsonl"
    save_training_manifest(manifest, json_p)
    save_training_manifest(manifest, jsonl_p)

    m_json = load_training_manifest(json_p)
    m_jsonl = load_training_manifest(jsonl_p)
    assert m_json.dataset_fingerprint() == m_jsonl.dataset_fingerprint()

    rep = validate_training_manifest(
        m_json, media_root=tmp_path, verify_files_exist=True, verify_checksums=True
    )
    assert rep.valid
    assert rep.sample_count == 6

    # Reject disallowed status, self hard-negative, traversal, & wrong checksum
    bad_samples = [
        replace(samples[0], annotation_status="detector_prediction"),  # type: ignore[arg-type]
        replace(samples[1], hard_negative_image_ids=(samples[1].image_id,)),
        replace(samples[2], relative_image_path="../escape.png"),
        replace(samples[3], image_sha256="0" * 64),
        replace(samples[4], negative_captions=(samples[4].positive_caption.strip(),)),
    ]
    bad_rep = validate_training_manifest(
        TrainingDatasetManifest(dataset_id="bad", version="1", description="", samples=bad_samples),
        media_root=tmp_path,
        verify_files_exist=True,
        verify_checksums=True,
    )
    assert not bad_rep.valid
    assert len(bad_rep.errors) >= 5

    # Pair expansion normalizes & excludes template placeholders and auto_candidate by default
    with_auto = TrainingDatasetManifest(
        dataset_id="p",
        version="1",
        description="",
        samples=[
            samples[0],
            replace(samples[1], annotation_status="auto_candidate"),
            replace(samples[2], positive_caption="REPLACE_WITH_HUMAN_VERIFIED"),
        ],
    )
    pairs = prepare_training_pairs(with_auto)
    assert len(pairs) == 2
    assert pairs[0].caption == "distinct synthetic color tile number 0"

    tpl = generate_training_annotation_template(source_dir=tmp_path / "imgs")
    assert len(tpl.samples) == 6
    assert compute_training_dataset_stats(tpl)["human_verified_samples"] == 0


def test_unseen_media_split_and_leakage_guards(tmp_path: Path) -> None:
    samples = _build_synthetic_samples(tmp_path, count=6)
    # Tie samples 0 and 1 via shared semantic_group so they stay in same partition
    samples[1] = replace(samples[1], semantic_group=samples[0].semantic_group)
    manifest = TrainingDatasetManifest(
        dataset_id="sp", version="1", description="", samples=samples
    )
    split_m = create_unseen_media_training_splits(manifest, seed=42, media_root=tmp_path)

    sp0 = next(s.split for s in split_m.samples if s.sample_id == samples[0].sample_id)
    sp1 = next(s.split for s in split_m.samples if s.sample_id == samples[1].sample_id)
    assert sp0 == sp1

    ok, issues = validate_training_split_leakage(split_m, media_root=tmp_path)
    assert ok and not issues

    # Inject intentional semantic leakage & cross-split hard-negative leakage
    other_sp = "val" if sp0 != "val" else "test"
    leaked = replace(
        split_m,
        samples=[
            s if i != 1 else replace(s, split=other_sp) for i, s in enumerate(split_m.samples)
        ],
    )
    ok_bad, bad_issues = validate_training_split_leakage(leaked, media_root=tmp_path)
    assert not ok_bad
    assert any("semantic_group" in msg for msg in bad_issues)


# ------------------------------------------------------------------
# 2. Offline Hard-Negative Mining (Strictly Train-Only)
# ------------------------------------------------------------------
def test_offline_hard_negative_mining_train_only_and_false_negative_guard(tmp_path: Path) -> None:
    samples = _build_synthetic_samples(tmp_path, count=4)
    samples[0] = replace(samples[0], split="train", semantic_group="dogs")
    samples[1] = replace(samples[1], split="train", semantic_group="dogs")  # same sem -> skip!
    samples[2] = replace(samples[2], split="train", semantic_group="cars")  # valid diff -> mine!
    samples[3] = replace(samples[3], split="test", semantic_group="trucks")  # test -> NEVER mine!

    vecs = {
        "img_00": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "img_01": np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32),
        "img_02": np.array([0.80, 0.60, 0.0, 0.0], dtype=np.float32),
        "img_03": np.array([0.95, 0.31, 0.0, 0.0], dtype=np.float32),
    }
    mined = mine_hard_negatives_offline(
        samples=samples,
        image_embeddings_by_id=vecs,
        strategy="top_k_similarity",
        top_k_per_anchor=3,
    )
    assert all(c.candidate_image_id != "img_03" for c in mined)
    assert all(c.annotation_status == "auto_candidate" and c.requires_manual_review for c in mined)
    assert any(c.anchor_image_id == "img_00" and c.candidate_image_id == "img_02" for c in mined)
    assert not any(
        c.anchor_image_id == "img_00" and c.candidate_image_id == "img_01" for c in mined
    )


# ------------------------------------------------------------------
# 3. Contrastive & Metric Losses
# ------------------------------------------------------------------
def test_contrastive_and_metric_losses_math_and_gradients() -> None:
    img_good = torch.eye(4, requires_grad=True)
    txt_good = torch.eye(4, requires_grad=True)
    loss_aligned = symmetric_clip_infonce_loss(img_good, txt_good, temperature=0.07)
    loss_aligned.backward()
    assert torch.isfinite(loss_aligned)
    assert img_good.grad is not None and torch.isfinite(img_good.grad).all()

    img_bad = torch.roll(torch.eye(4), shifts=1, dims=0)
    loss_misaligned = symmetric_clip_infonce_loss(img_bad, torch.eye(4), temperature=0.07)
    assert float(loss_misaligned.detach()) > float(loss_aligned.detach())

    # Explicit multi-positive & hard negative bank check
    mask = torch.eye(4)
    mask[0, 1] = 1.0
    mask[1, 0] = 1.0
    hn_bank = torch.ones((2, 4)) * 0.5
    loss_mp = symmetric_clip_infonce_loss(
        torch.eye(4, requires_grad=True),
        torch.eye(4, requires_grad=True),
        positive_mask=mask,
        hard_negative_image_embeddings=hn_bank,
        hard_negative_text_embeddings=hn_bank,
    )
    assert torch.isfinite(loss_mp)

    loss_asym = multi_positive_contrastive_loss(torch.eye(4), torch.eye(4), mask)
    assert torch.isfinite(loss_asym)

    with pytest.raises(ValueError):
        symmetric_clip_infonce_loss(torch.eye(3), torch.eye(3), temperature=0.0)

    a = torch.tensor([[1.0, 0.0]], requires_grad=True)
    p = torch.tensor([[1.0, 0.0]])
    n = torch.tensor([[-1.0, 0.0]])
    assert float(triplet_margin_loss(a, p, n, margin=0.2).detach()) == 0.0
    assert float(pair_margin_ranking_loss(a, n, p, margin=0.2).detach()) > 0.5
    assert float(embedding_preservation_loss(a, p).detach()) < 1e-6
    assert torch.isfinite(cosine_embedding_target_loss(a, p, torch.tensor([1.0])).detach())


# ------------------------------------------------------------------
# 4. Projection Heads, Native LoRA & Frozen Base Weight Parity
# ------------------------------------------------------------------
def test_projection_heads_and_native_lora_isolation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    for kind in ("identity", "linear", "residual", "mlp"):
        head = MultimodalProjectionHead(
            adapter_type=kind, input_dim=16, output_dim=16, shared_weights=True
        )
        head.eval()
        x = torch.randn(3, 16)
        out = head.encode_image_embeddings(x)
        assert out.shape == (3, 16)
        norms = torch.linalg.vector_norm(out, dim=-1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)

        if kind == "residual":
            wfile = tmp_path / f"{kind}.safetensors"
            head.save_safetensors(wfile)
            head2 = MultimodalProjectionHead(
                adapter_type="residual", input_dim=16, output_dim=16, shared_weights=True
            )
            head2.load_safetensors(wfile)
            head2.eval()
            assert torch.allclose(out, head2.encode_image_embeddings(x), atol=1e-6)

    # LoRA test: injects strictly on matching layers, keeps base weights frozen & unchanged
    class ToyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(16, 16)
            self.k_proj = torch.nn.Linear(16, 16)
            self.v_proj = torch.nn.Linear(16, 16)

    blk = ToyBlock()
    x = torch.randn(2, 16)
    out_before = blk.q_proj(x).detach().clone()
    q_w_before = blk.q_proj.weight.detach().clone()

    compat = inspect_lora_compatibility(blk, target_modules=("q_proj", "v_proj"))
    assert compat["native_pytorch_lora_supported"]
    assert compat["matching_linear_layers_count"] == 2

    inj = inject_lora_adapters(blk, config=LoRAConfig(rank=2, alpha=4.0, dropout=0.0))
    assert inj["injected_layer_count"] == 2
    assert inj["trainable_params"] == 2 * (2 * 16 + 16 * 2)  # q_proj & v_proj A+B
    assert count_model_parameters(blk)["frozen_params"] == 3 * (16 * 16 + 16)

    # At initialization lora_B == 0 -> exact output equality with frozen linear
    assert torch.allclose(blk.q_proj(x), out_before, atol=1e-6)

    opt = torch.optim.SGD([p for p in blk.parameters() if p.requires_grad], lr=0.1)
    loss = ((blk.q_proj(x) - blk.v_proj(x)) ** 2).mean()
    loss.backward()
    opt.step()
    # Frozen base q_proj weights stay bit-for-bit equal
    assert torch.equal(blk.q_proj.base_linear.weight, q_w_before)

    lora_p = tmp_path / "toy_lora.safetensors"
    save_lora_weights(blk, lora_p)
    assert load_lora_weights(blk, lora_p) == 4


# ------------------------------------------------------------------
# 5. All 7 Training Readiness Gate Statuses & Resource Estimation
# ------------------------------------------------------------------
def test_readiness_gate_covers_all_seven_statuses(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    storage_dir = tmp_path / "storage"
    # Mock CLIP artifact paths or pass host_resources_override directly for readiness tests
    base_host = {
        "disk_c_free_gib": 5.0,
        "disk_d_free_gib": 10.0,
        "ram_total_gib": 16.0,
        "ram_available_gib": 6.0,
        "torch_cuda_available": False,
        "peft_installed": False,
        "base_model_available_offline": True,
    }
    good_stats = {
        "unique_images": 150,
        "total_samples": 150,
        "human_verified_samples": 140,
        "val_samples": 25,
        "test_samples": 25,
        "hard_negative_links": 40,
        "semantic_group_count": 30,
        "leakage_audit_passed": True,
        "split_protocol": "unseen_media_split",
        "license_compatible": True,
    }

    assert (
        evaluate_training_readiness(
            dataset_stats=good_stats,
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="projection",
            mode="real_training",
            host_resources_override=base_host,
        ).status
        == "ready_for_training"
    )
    assert (
        evaluate_training_readiness(
            dataset_stats={**good_stats, "unique_images": 33, "total_samples": 31},
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="projection",
            mode="smoke_test",
            host_resources_override=base_host,
        ).status
        == "ready_for_smoke_test_only"
    )
    assert (
        evaluate_training_readiness(
            dataset_stats={
                **good_stats,
                "unique_images": 33,
                "total_samples": 31,
                "human_verified_samples": 0,
            },
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="projection",
            mode="real_training",
            host_resources_override=base_host,
        ).status
        == "blocked_insufficient_data"
    )
    assert (
        evaluate_training_readiness(
            dataset_stats={**good_stats, "human_verified_samples": 5},
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="projection",
            mode="real_training",
            host_resources_override=base_host,
        ).status
        == "blocked_missing_annotations"
    )
    assert (
        evaluate_training_readiness(
            dataset_stats=good_stats,
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="projection",
            mode="real_training",
            host_resources_override={**base_host, "ram_available_gib": 0.10},
        ).status
        == "blocked_insufficient_memory"
    )
    assert (
        evaluate_training_readiness(
            dataset_stats=good_stats,
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="projection",
            mode="real_training",
            host_resources_override={**base_host, "disk_d_free_gib": 0.2},
        ).status
        == "blocked_insufficient_storage"
    )
    assert (
        evaluate_training_readiness(
            dataset_stats=good_stats,
            models_dir=models_dir,
            storage_root=storage_dir,
            adaptation_level="full_finetune",
            mode="real_training",
            host_resources_override=base_host,
        ).status
        == "blocked_incompatible_runtime"
    )

    est_p = estimate_training_resources(adaptation_level="projection")
    est_f = estimate_training_resources(adaptation_level="full_finetune")
    assert est_p["estimated_peak_ram_gib"] < est_f["estimated_peak_ram_gib"]


# ------------------------------------------------------------------
# 6. Checkpointing, Engine Loop, Interrupt/Resume & Promotion Lifecycle
# ------------------------------------------------------------------
def test_checkpoints_engine_interrupt_resume_and_lifecycle_db(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    dim = 16
    samples = _build_synthetic_samples(tmp_path / "ds", count=8)
    samples[0] = replace(samples[0], split="train")
    samples[1] = replace(samples[1], split="train")
    samples[2] = replace(samples[2], split="train")
    samples[3] = replace(samples[3], split="train")
    samples[4] = replace(samples[4], split="val")
    samples[5] = replace(samples[5], split="val")
    samples[6] = replace(samples[6], split="test")
    samples[7] = replace(samples[7], split="test")
    manifest = TrainingDatasetManifest(
        dataset_id="unit_fit", version="1.0", description="", samples=samples
    )
    pairs = prepare_training_pairs(manifest)
    train_p = [p for p in pairs if p.split == "train"]
    val_p = [p for p in pairs if p.split == "val"]

    img_vecs: dict[str, np.ndarray] = {}
    txt_vecs: dict[str, np.ndarray] = {}
    for _idx, s in enumerate(samples):
        v = rng.normal(size=dim).astype(np.float32)
        v /= np.linalg.norm(v)
        img_vecs[s.image_id] = v
    for p in pairs:
        noise = rng.normal(scale=0.15, size=dim).astype(np.float32)
        t = img_vecs[p.image_id] + noise
        txt_vecs[p.pair_id] = (t / np.linalg.norm(t)).astype(np.float32)

    ckpt_root = tmp_path / "checkpoints"
    engine = TrainingEngine(checkpoints_dir=ckpt_root)
    head = MultimodalProjectionHead(adapter_type="residual", input_dim=dim, output_dim=dim)
    cfg = TrainingConfig(
        run_id="unit_run_1",
        epochs=4,
        batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=5e-3,
        retain_last_k_checkpoints=2,
        early_stopping_patience=0,
        random_seed=42,
    )

    p1 = engine.fit_projection(
        head=head,
        config=cfg,
        train_pairs=train_p,
        val_pairs=val_p,
        image_embeddings=img_vecs,
        text_embeddings=txt_vecs,
        base_model_identifier="openai/clip-vit-base-patch32",
        base_model_revision="rev1",
        base_model_artifact_checksum="abc123",
        dataset_fingerprint=manifest.dataset_fingerprint(),
        interrupt_after_epoch=2,
    )
    assert p1["status"] == "interrupted" and p1["epochs_completed"] == 2
    assert p1["grad_nonzero_observed"] is True

    p2 = engine.fit_projection(
        head=head,
        config=cfg,
        train_pairs=train_p,
        val_pairs=val_p,
        image_embeddings=img_vecs,
        text_embeddings=txt_vecs,
        base_model_identifier="openai/clip-vit-base-patch32",
        base_model_revision="rev1",
        base_model_artifact_checksum="abc123",
        dataset_fingerprint=manifest.dataset_fingerprint(),
        resume_from_checkpoint=ckpt_root / "unit_run_1" / "interrupted",
    )
    assert p2["status"] == "completed" and p2["epochs_completed"] == 2

    ckpts = list_training_checkpoints(ckpt_root, run_id="unit_run_1")
    assert any(c["directory_name"] == "best" and c["integrity_ok"] for c in ckpts)

    # Incompatible base model & corrupted weight checks
    best_dir = ckpt_root / "unit_run_1" / "best"
    with pytest.raises(ValidationAppError):
        load_training_checkpoint(best_dir, expected_base_model_identifier="other/model")

    (best_dir / "adapter_weights.safetensors").write_bytes(b"corrupted")
    _, ok_corr, issues_corr = inspect_training_checkpoint(best_dir)
    assert not ok_corr and issues_corr

    # DB registry lifecycle, promotion gate, & rollback check
    storage_dir = tmp_path / "app_storage"
    st = Settings(
        storage_dir=storage_dir,
        database_path=storage_dir / "database" / "test.db",
        models_dir=storage_dir / "models",
        experiments_dir=storage_dir / "experiments",
        checkpoints_dir=ckpt_root,
        default_model_id="openai/clip-vit-base-patch32",
        default_model_revision="rev1",
    )
    paths = initialize_storage(st, base_dir=tmp_path)
    db = DatabaseManager(st.database_path)
    Base.metadata.create_all(db.engine)
    try:
        with db.session_scope() as session:
            svc = ModelAdaptationLifecycleService(session, st, paths)
            # Create base parent MLModel cleanly via EmbeddingRepository
            base_info = EncoderModelInfo(
                provider="huggingface_clip",
                model_identifier="openai/clip-vit-base-patch32",
                model_revision="rev1",
                architecture="CLIP",
                embedding_dimension=dim,
                max_context_tokens=77,
                image_input_size=224,
                patch_size=32,
                preprocessing_fingerprint="pp",
                tokenizer_fingerprint="tk",
                weight_format="safetensors",
                artifact_bytes=100,
                relative_artifact_ref="models/base",
                loaded=True,
                device="cpu",
                precision="fp32",
            )
            base_row = EmbeddingRepository(session).get_or_create_model(base_info)
            session.commit()
            session.refresh(base_row)

            # Save dummy clean checkpoint for registration
            clean_dir, cmeta = save_training_checkpoint(
                checkpoints_root=ckpt_root,
                run_id="reg_run",
                checkpoint_name="best",
                adapter_state_dict=head.state_dict(),
                base_model_identifier="openai/clip-vit-base-patch32",
                base_model_revision="rev1",
                base_model_artifact_checksum="abc123",
                adapter_architecture="residual",
                adapter_parameter_count=head.trainable_parameter_count(),
                dataset_fingerprint="fp1",
                training_config={},
                epoch=4,
                step=8,
                validation_metrics={"mrr@5": 0.9},
                random_seed=42,
            )

            ad_info = EncoderModelInfo(
                provider="local_adapter",
                model_identifier="openai/clip-vit-base-patch32-adapted",
                model_revision="v1",
                architecture="CLIP+residual",
                embedding_dimension=dim,
                max_context_tokens=77,
                image_input_size=224,
                patch_size=32,
                preprocessing_fingerprint="pp",
                tokenizer_fingerprint="tk",
                weight_format="safetensors",
                artifact_bytes=100,
                relative_artifact_ref="checkpoints/reg_run/best",
                loaded=True,
                device="cpu",
                precision="fp32",
            )
            run_row = svc.record_training_run(
                run_name="unit_reg",
                adaptation_level="projection",
                adapter_type="residual",
                base_model_id=base_row.id,
                base_model_identifier=base_row.model_identifier,
                base_model_revision=base_row.model_revision,
                dataset_id="unit_fit",
                dataset_version="1.0",
                dataset_checksum="fp1",
                status="completed",
                readiness_status="ready_for_training",
            )
            ver = svc.register_adapted_model(
                info=ad_info,
                parent_ml_model_id=base_row.id,
                training_run_id=run_row.id,
                adaptation_level="projection",
                adapter_type="residual",
                adapter_checksum=cmeta.checkpoint_checksum,
                checkpoint_path=clean_dir,
                dataset_version="1.0",
            )
            assert svc.resolve_active_model()["source"] == "pretrained_baseline"

            # Reject smoke model
            dec_rej = evaluate_promotion_eligibility(
                val_delta_mrr=0.2, test_delta_mrr=0.2, is_smoke_test=True
            )
            assert not dec_rej.eligible
            svc.promote_version(ver.id, dec_rej)
            assert svc.resolve_active_model()["source"] == "pretrained_baseline"

            # Promote valid model -> verify single active -> rollback to parent
            dec_ok = evaluate_promotion_eligibility(
                val_delta_mrr=0.05, test_delta_mrr=0.04, index_compatible=True, reproducible=True
            )
            assert dec_ok.eligible
            svc.promote_version(ver.id, dec_ok)
            assert svc.resolve_active_model()["source"] == "adapted_promoted"

            rb = svc.rollback_to_parent()
            assert ver.id in rb["rolled_back_version_ids"]
            assert svc.resolve_active_model()["source"] == "pretrained_baseline"

        # Experiment tracking & curve PNG rendering
        full_history = p1["history"] + p2["history"]
        exp_dir = save_training_experiment(
            experiments_dir=st.experiments_dir,
            experiment_name="unit_exp",
            experiment_type="unit_test",
            dataset_id="unit_fit",
            dataset_version="1.0",
            dataset_checksum="fp1",
            model_identifier="openai/clip-vit-base-patch32",
            model_revision="rev1",
            model_artifact_checksum="abc123",
            preprocessing_fingerprint="pp",
            training_config={},
            metrics={"test": 1},
            history=full_history,
        )
        pngs = render_training_curves(
            charts_dir=exp_dir / "charts",
            run_name="unit_exp",
            model_identifier="clip",
            history=full_history,
            dataset_label="Unit Fixture",
        )
        assert len(pngs) == 2 and all(p.is_file() for p in pngs)
        assert (st.experiments_dir / "registry.jsonl").is_file()
    finally:
        db.dispose()


# ------------------------------------------------------------------
# 7. CLI Readiness, Estimation, and Guarded Refusal Verification
# ------------------------------------------------------------------
def test_vsa_train_cli_readiness_and_blocked_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = train_cli_main(["estimate-resources", "--level", "lora", "--num-samples", "200"])
    assert rc == 0
    out_est = json.loads(capsys.readouterr().out)
    assert out_est["adaptation_level"] == "lora"

    # Train-lora against workspace manifest must stay cleanly blocked
    rc2 = train_cli_main(["train-lora"])
    assert rc2 == 0
    out_blk = json.loads(capsys.readouterr().out)
    assert out_blk["real_training_executed"] is False
    assert out_blk["status"].startswith("blocked_")

    rc3 = train_cli_main(["list-checkpoints", "--checkpoints-dir", str(tmp_path)])
    assert rc3 == 0
    assert json.loads(capsys.readouterr().out)["checkpoints"] == []
