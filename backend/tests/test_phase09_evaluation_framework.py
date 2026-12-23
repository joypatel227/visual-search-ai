"""Deterministic Phase 09 unit tests for metrics, manifests, splits, calibration, & CLI."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.core.config import get_settings
from ml.detection.model_manager import APPROVED_DETECTORS, inspect_local_detector_artifacts
from ml.encoders.model_manager import APPROVED_MODELS, inspect_local_artifacts
from ml.evaluation.calibration.nomatch import (
    NoMatchObservation,
    evaluate_gated_probability_calibration,
    evaluate_nomatch_threshold_sweep,
)
from ml.evaluation.datasets.manifest import (
    EvalBoxAnnotation,
    EvalIntervalAnnotation,
    EvalMediaRecord,
    EvalQueryRecord,
    EvaluationDatasetManifest,
    generate_annotation_template,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from ml.evaluation.datasets.splits import (
    create_reproducible_splits,
    find_near_duplicate_media_pairs,
    validate_split_leakage,
)
from ml.evaluation.error_analysis.analyzer import (
    analyze_embedding_alignment,
    build_query_failure_trace,
)
from ml.evaluation.error_analysis.robustness import (
    compute_topk_jaccard,
    evaluate_image_embedding_stability,
    evaluate_query_robustness,
    generate_query_perturbations,
    generate_synthetic_image_perturbations,
)
from ml.evaluation.experiments.model_comparison import build_model_inventory_matrix
from ml.evaluation.experiments.tracker import (
    compare_experiments,
    list_experiments,
    load_experiment,
    render_evaluation_charts,
    save_experiment_run,
)
from ml.evaluation.metrics.detection import (
    ExtendedGroundTruthBox,
    PredictedBox,
    evaluate_detection_extended,
)
from ml.evaluation.metrics.retrieval import (
    RetrievalQueryJudgments,
    aggregate_retrieval_scorecards,
    evaluate_multi_cutoff_metrics,
    evaluate_single_query_metrics,
)
from ml.evaluation.metrics.temporal import (
    TemporalSpanAnnotation,
    evaluate_temporal_spans_extended,
    summarize_temporal_outcomes,
)
from ml.evaluation.statistics.summary import paired_cluster_bootstrap, summarize_distribution
from pipelines.evaluation.benchmarks import run_synthetic_scaling_benchmark
from pipelines.evaluation.cli import main as eval_cli_main


def _make_sample_image(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48)
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_json_jsonl_roundtrip_and_validation_rejections(tmp_path: Path) -> None:
    s1 = _make_sample_image(tmp_path / "img1.png", (10, 20, 30), size=(100, 80))
    s2 = _make_sample_image(tmp_path / "img2.png", (200, 120, 50), size=(100, 80))

    manifest = EvaluationDatasetManifest(
        dataset_id="unit_eval",
        version="1.0.0",
        description="Unit manifest test",
        media=[
            EvalMediaRecord(
                media_id="m1",
                relative_path="img1.png",
                sha256_hash=s1,
                media_type="image",
                source_provenance="unit_test",
                license_or_permission="mit",
                width=100,
                height=80,
            ),
            EvalMediaRecord(
                media_id="m2",
                relative_path="img2.png",
                sha256_hash=s2,
                media_type="image",
                source_provenance="unit_test",
                license_or_permission="mit",
                width=100,
                height=80,
            ),
        ],
        queries=[
            EvalQueryRecord(
                query_id="q1",
                query_text="blue box",
                category="semantic",
                relevant_media_ids=("m1",),
                graded_relevance={"m1": 2.0},
                hard_negative_media_ids=("m2",),
                relevant_boxes=(EvalBoxAnnotation("m1", "box", (5.0, 5.0, 50.0, 40.0)),),
            ),
            EvalQueryRecord(
                query_id="q_nm",
                query_text="unicorn on mars",
                category="no_match_ood",
                is_no_match=True,
            ),
        ],
    )

    rep = validate_manifest(
        manifest, media_root=tmp_path, verify_files_exist=True, verify_checksums=True
    )
    assert rep.valid is True
    assert rep.errors == ()

    jpath = save_manifest(manifest, tmp_path / "m.json")
    jlpath = save_manifest(manifest, tmp_path / "m.jsonl")
    assert load_manifest(jpath).manifest_checksum() == manifest.manifest_checksum()
    assert load_manifest(jlpath).manifest_checksum() == manifest.manifest_checksum()

    # Corrupt checksum, inverted box, dup query ID, relevant+hard_neg overlap & no-match conflict
    bad = EvaluationDatasetManifest(
        dataset_id="bad",
        version="1.0",
        description="Invalid manifest",
        media=[
            replace(manifest.media[0], sha256_hash="0" * 64),
            EvalMediaRecord(
                media_id="m_missing",
                relative_path="does_not_exist.png",
                sha256_hash=s2,
                media_type="image",
                source_provenance="unit",
                license_or_permission="mit",
                duration_ms=-5,
            ),
        ],
        queries=[
            EvalQueryRecord(
                query_id="dup",
                query_text="bad box and conflict",
                category="semantic",
                relevant_media_ids=("m1",),
                hard_negative_media_ids=("m1",),
                relevant_boxes=(EvalBoxAnnotation("m1", "box", (50.0, 10.0, 20.0, 40.0)),),
                relevant_intervals=(EvalIntervalAnnotation("m1", 500, 100),),
            ),
            EvalQueryRecord(
                query_id="dup",
                query_text="invalid no match",
                category="no_match_ood",
                relevant_media_ids=("m1",),
                is_no_match=True,
            ),
        ],
    )
    bad_rep = validate_manifest(
        bad, media_root=tmp_path, verify_files_exist=True, verify_checksums=True
    )
    assert bad_rep.valid is False
    joined = " | ".join(bad_rep.errors)
    assert "Checksum mismatch" in joined
    assert "missing on disk" in joined
    assert "non-positive duration_ms" in joined
    assert "conflicting media in both relevant and hard_negative" in joined
    assert "Invalid bounding box" in joined
    assert "Invalid timestamp interval" in joined
    assert "Duplicate query_id" in joined


def test_annotation_template_and_leakage_prevention_splits(tmp_path: Path) -> None:
    src = tmp_path / "media_raw"
    _make_sample_image(src / "col_a" / "a1.png", (30, 30, 30))
    _make_sample_image(src / "col_a" / "a1_exact_dup.png", (30, 30, 30))  # exact duplicate
    # Visually near-identical pattern for near-dup detection
    im_base = Image.new("RGB", (64, 64), (10, 40, 200))
    for x in range(32):
        for y in range(64):
            im_base.putpixel((x, y), (220, 220, 220))
    (src / "col_b").mkdir(parents=True, exist_ok=True)
    im_base.save(src / "col_b" / "b1.png", format="PNG")
    im_near = im_base.copy()
    im_near.putpixel((0, 0), (221, 220, 220))
    im_near.save(src / "col_b" / "b2_near.png", format="PNG")
    _make_sample_image(src / "col_c" / "c1.png", (200, 10, 10))
    _make_sample_image(src / "col_d" / "d1.png", (10, 200, 10))

    tpl = generate_annotation_template(source_dir=src, dataset_id="tpl_unit")
    # Deduplicates a1 vs a1_exact_dup by SHA-256 -> 6 created files - 1 dup = 5 unique
    assert len(tpl.media) == 5
    assert tpl.queries[0].query_text == "REPLACE_WITH_HUMAN_WRITTEN_SEARCH_QUERY"

    # Explicit duplicate & near-duplicate pair leakage checks under unseen_media_split
    media_objs = [
        EvalMediaRecord(
            media_id="m_a",
            relative_path="col_b/b1.png",
            sha256_hash=hashlib.sha256((src / "col_b" / "b1.png").read_bytes()).hexdigest(),
            media_type="image",
            source_provenance="test",
            license_or_permission="mit",
            collection_group="grp1",
            split="dev",
        ),
        EvalMediaRecord(
            media_id="m_b",
            relative_path="col_b/b2_near.png",
            sha256_hash=hashlib.sha256((src / "col_b" / "b2_near.png").read_bytes()).hexdigest(),
            media_type="image",
            source_provenance="test",
            license_or_permission="mit",
            collection_group="grp1",
            split="dev",
        ),
        EvalMediaRecord(
            media_id="m_c",
            relative_path="col_c/c1.png",
            sha256_hash=hashlib.sha256((src / "col_c" / "c1.png").read_bytes()).hexdigest(),
            media_type="image",
            source_provenance="test",
            license_or_permission="mit",
            collection_group="grp2",
            split="dev",
        ),
    ]
    nd_pairs = find_near_duplicate_media_pairs(media_objs, media_root=src)
    assert any({a, b} == {"m_a", "m_b"} for a, b, _, _ in nd_pairs)

    m_unseen = EvaluationDatasetManifest(
        dataset_id="unseen",
        version="1.0",
        description="Unseen test",
        media=media_objs,
        queries=[
            EvalQueryRecord(
                query_id="q1",
                query_text="hello",
                category="sem",
                paraphrase_group="pg1",
                relevant_media_ids=("m_a",),
            ),
            EvalQueryRecord(
                query_id="q1_para",
                query_text="hi",
                category="sem",
                paraphrase_group="pg1",
                relevant_media_ids=("m_b",),
            ),
            EvalQueryRecord(
                query_id="q2",
                query_text="red",
                category="sem",
                paraphrase_group="pg2",
                relevant_media_ids=("m_c",),
            ),
        ],
    )
    sp1 = create_reproducible_splits(
        m_unseen, protocol="unseen_media_split", ratios=(0.4, 0.3, 0.3), seed=42, media_root=src
    )
    sp2 = create_reproducible_splits(
        m_unseen, protocol="unseen_media_split", ratios=(0.4, 0.3, 0.3), seed=42, media_root=src
    )
    assert [m.split for m in sp1.media] == [m.split for m in sp2.media]
    ok_clean, issues_clean = validate_split_leakage(sp1, media_root=src)
    assert ok_clean is True, issues_clean

    # Inject forced paraphrase leakage & near-dup split leakage
    leaky = replace(
        sp1,
        queries=[
            replace(sp1.queries[0], split="dev"),
            replace(sp1.queries[1], split="test"),
            sp1.queries[2],
        ],
    )
    ok_leak, issues_leak = validate_split_leakage(leaky, media_root=src)
    assert ok_leak is False
    assert any("Paraphrase group" in msg for msg in issues_leak)


def test_retrieval_metrics_hand_calculated_exact_edge_cases() -> None:
    # Graded relevance example: rel m1=2.0, m3=1.0; ranked = [m2, m1, m3], k=5 (> ranked len 3)
    q = RetrievalQueryJudgments(
        query_id="q_graded",
        query_text="test query",
        relevant_media_ids=("m1", "m3"),
        graded_relevance={"m1": 2.0, "m3": 1.0},
        hard_negative_media_ids=("m2",),
    )
    card = evaluate_single_query_metrics(
        query=q,
        ranked_media_ids=["m2", "m1", "m3"],
        ranked_scores=[0.9, 0.8, 0.6],
        candidate_pool_ids=["m1", "m2", "m3", "m4"],
        k=5,
    )
    assert card.hit_rate_at_k == 1.0
    assert card.precision_at_k == pytest.approx(2.0 / 5.0, abs=1e-6)
    assert card.recall_at_k == pytest.approx(1.0, abs=1e-6)
    assert card.reciprocal_rank_at_k == pytest.approx(0.5, abs=1e-6)
    # AP@5: hits at rank 2 (1/2=0.5) & rank 3 (2/3=0.666667) -> (0.5 + 2/3)/2 = 7/12
    assert card.average_precision_at_k == pytest.approx(7.0 / 12.0, abs=1e-5)
    assert card.hard_negative_top1_intrusion is True
    assert card.candidate_recall_at_pool == pytest.approx(1.0, abs=1e-6)
    # Graded exponential DCG: m1 at rank 2 => (2^2-1)/log2(3), m3 at rank 3 => (2^1-1)/log2(4)
    # Ideal IDCG: m1 at rank 1 => (2^2-1)/log2(2) + m3 at rank 2 => (2^1-1)/log2(3)
    import math

    exp_dcg = (2.0**2 - 1.0) / math.log2(3) + (2.0**1 - 1.0) / math.log2(4)
    exp_idcg = (2.0**2 - 1.0) / math.log2(2) + (2.0**1 - 1.0) / math.log2(3)
    assert card.ndcg_at_k == pytest.approx(exp_dcg / exp_idcg, abs=1e-5)

    # Duplicate handling & empty hits & zero-relevant exclusion
    card_dup = evaluate_single_query_metrics(
        query=q,
        ranked_media_ids=["m1", "m1"],
        media_sha256s=["sha1", "sha1"],
        k=5,
    )
    assert card_dup.duplicate_rate_at_k == pytest.approx(0.5, abs=1e-6)

    q_empty = evaluate_single_query_metrics(query=q, ranked_media_ids=[], k=5)
    assert q_empty.hit_rate_at_k == 0.0
    assert q_empty.reciprocal_rank_at_k == 0.0

    q_nomatch = RetrievalQueryJudgments(
        query_id="nm1", query_text="absent", is_no_match=True, relevant_media_ids=()
    )
    card_nm = evaluate_single_query_metrics(
        query=q_nomatch, ranked_media_ids=["m9"], no_match_triggered=False, k=5
    )
    assert card_nm.reciprocal_rank_at_k is None
    assert card_nm.no_match_false_positive is True

    agg = aggregate_retrieval_scorecards([card, card_nm], k=5)
    assert agg["denominators"]["total_queries"] == 2
    assert agg["denominators"]["positive_queries"] == 1
    assert agg["denominators"]["no_match_queries"] == 1
    assert agg["positive_metrics"]["mrr@5"] == pytest.approx(0.5, abs=1e-6)
    assert agg["safety_and_constraint_metrics"]["no_match_false_positive_rate"] == 1.0

    multi = evaluate_multi_cutoff_metrics(
        [q, q_nomatch], {"q_graded": ["m2", "m1", "m3"]}, cutoffs=(1, 3, 10)
    )
    assert set(multi.keys()) == {1, 3, 10}
    assert multi[1]["positive_metrics"]["mrr@1"] == 0.0
    assert multi[10]["positive_metrics"]["mrr@10"] == pytest.approx(0.5, abs=1e-6)


def test_extended_detection_and_temporal_metrics() -> None:
    gts = [
        ExtendedGroundTruthBox("img1", "laptop", (0.0, 0.0, 100.0, 100.0), ignore=False),
        ExtendedGroundTruthBox("img1", "laptop", (150.0, 0.0, 250.0, 100.0), ignore=True),
    ]
    preds = [
        PredictedBox(
            "img1", "laptop", 0.95, (10.0, 10.0, 95.0, 95.0)
        ),  # IoU ~ 0.7225 -> AP@0.50=1, AP@0.75=0
        PredictedBox(
            "img1", "laptop", 0.80, (152.0, 2.0, 248.0, 98.0)
        ),  # matched ignored box -> filtered!
    ]
    dres = evaluate_detection_extended(gts, preds)
    assert dres["ignored_gt_count"] == 1
    assert dres["predicted_box_count"] == 1
    assert dres["summary_at_iou_0_50"]["mAP@0.50"] == pytest.approx(1.0, abs=1e-6)
    assert dres["mAP@0.75"] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < dres["mAP@0.50:0.95"] < 1.0

    t_out = evaluate_temporal_spans_extended(
        [("v1", 2100, 3800)],
        [TemporalSpanAnnotation("v1", 2000, 4000)],
        query_id="tq1",
        k=5,
    )
    assert t_out.start_boundary_error_ms == pytest.approx(100.0, abs=1e-6)
    assert t_out.end_boundary_error_ms == pytest.approx(200.0, abs=1e-6)
    assert t_out.mean_boundary_error_ms == pytest.approx(150.0, abs=1e-6)
    assert t_out.hit_tiou_0_7 == 1.0
    tsum = summarize_temporal_outcomes([t_out])
    assert tsum["start_boundary_mae_ms"] == pytest.approx(100.0, abs=1e-6)
    assert tsum["end_boundary_mae_ms"] == pytest.approx(200.0, abs=1e-6)


def test_nomatch_threshold_sweep_and_gated_calibration() -> None:
    obs_small = [
        NoMatchObservation("v1", "val", True, 0.32, 0.05, 2, True),
        NoMatchObservation("v2", "val", True, 0.28, 0.03, 1, False),
        NoMatchObservation("n1", "val", False, 0.16, 0.01, 0, False),
        NoMatchObservation("t1", "test", True, 0.30, 0.04, 1, True),
        NoMatchObservation("t2", "test", False, 0.15, 0.01, 0, False),
    ]
    sw = evaluate_nomatch_threshold_sweep(obs_small, thresholds=(0.15, 0.20, 0.25, 0.30))
    assert sw["selection_roc_auc"] == pytest.approx(1.0, abs=1e-6)
    assert sw["heldout_test_evaluation"]["roc_auc"] == pytest.approx(1.0, abs=1e-6)

    # Single-class AUC edge case
    single_cls = [NoMatchObservation("only1", "val", True, 0.30, 0.02, 1, True)]
    sw_sc = evaluate_nomatch_threshold_sweep(single_cls, thresholds=(0.20,))
    assert sw_sc["selection_roc_auc"] is None
    assert sw_sc["selection_auc_note"] is not None

    # Calibration blocked < 15+15
    blocked = evaluate_gated_probability_calibration(obs_small, obs_small)
    assert blocked["calibrated"] is False
    assert blocked["status"] == "blocked_insufficient_labeled_samples"

    # Calibration enabled >= 15+15
    train_big = [
        NoMatchObservation(f"p{i}", "val", True, 0.30 + 0.005 * i, 0.05, 1, False)
        for i in range(16)
    ] + [
        NoMatchObservation(f"n{i}", "val", False, 0.10 + 0.005 * i, 0.01, 0, False)
        for i in range(16)
    ]
    fitted = evaluate_gated_probability_calibration(train_big, train_big[:10] + train_big[-10:])
    assert fitted["calibrated"] is True
    assert "logistic_brier" in fitted
    assert "isotonic_brier" in fitted
    assert fitted["logistic_brier"] < 0.25


def test_model_compatibility_and_blocked_resource_gate() -> None:
    settings = get_settings()
    inv = build_model_inventory_matrix(
        models_dir=settings.models_dir, storage_root=settings.storage_dir
    )
    all_ids = {
        m["model_identifier"]
        for m in inv["available_offline_models"] + inv["blocked_alternative_models"]
    }
    assert "openai/clip-vit-base-patch32" in all_ids
    assert "openai/clip-vit-base-patch16" in all_ids
    assert "laion/CLIP-ViT-B-32-laion2B-s34B-b79K" in all_ids
    assert "google/siglip-base-patch16-224" in all_ids
    assert "google/siglip2-base-patch16-224" in all_ids
    assert "PekingU/rtdetr_r18vd" in all_ids
    assert "IDEA-Research/grounding-dino-tiny" in all_ids

    # Uncached alternative models must report missing offline artifacts cleanly without downloading
    sig_spec = APPROVED_MODELS["google/siglip-base-patch16-224"]
    st = inspect_local_artifacts(
        settings.models_dir, sig_spec.model_identifier, sig_spec.default_revision
    )
    assert st.available is False

    gd_spec = APPROVED_DETECTORS["IDEA-Research/grounding-dino-tiny"]
    dst = inspect_local_detector_artifacts(
        settings.models_dir, gd_spec.model_identifier, gd_spec.default_revision
    )
    assert dst.available is False


def test_statistics_robustness_alignment_tracking_and_cli(tmp_path: Path) -> None:
    dist = summarize_distribution([10.0, 20.0, 30.0, 40.0, 50.0])
    assert dist.n == 5
    assert dist.mean == pytest.approx(30.0, abs=1e-6)
    assert dist.p50 == pytest.approx(30.0, abs=1e-6)

    b1 = paired_cluster_bootstrap(
        [0.4, 0.5, 0.3], [0.8, 0.9, 0.7], cluster_ids=["pg1", "pg1", "pg2"], seed=42
    )
    b2 = paired_cluster_bootstrap(
        [0.4, 0.5, 0.3], [0.8, 0.9, 0.7], cluster_ids=["pg1", "pg1", "pg2"], seed=42
    )
    assert b1 == b2
    assert b1.n_clusters == 2
    assert b1.mean_delta == pytest.approx(0.4, abs=1e-6)
    assert b1.small_sample_warning is not None

    # Query perturbation + jaccard + synthetic image perturbation
    perts = generate_query_perturbations("red laptop on desk")
    assert any(p.variant_name == "uppercase" for p in perts)
    assert compute_topk_jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1.0 / 3.0, abs=1e-5)
    qrob = evaluate_query_robustness(
        [("q1", "red laptop on desk")],
        lambda qt: (["m1", "m2"], [0.9, 0.8]) if "red" in qt.lower() else (["m2"], [0.5]),
    )
    assert qrob["base_query_count"] == 1

    src_img = tmp_path / "src.png"
    _make_sample_image(src_img, (120, 45, 210), size=(80, 60))
    img_vars = generate_synthetic_image_perturbations(src_img, tmp_path / "vars")
    assert len(img_vars) == 7
    assert all(v["origin"] == "synthetic_robustness_fixture" for v in img_vars)
    rng = np.random.default_rng(42)
    v0 = rng.standard_normal(16).astype(np.float32)
    v0 /= np.linalg.norm(v0)
    estab = evaluate_image_embedding_stability(v0, [("id", v0)], expected_media_id="m1")
    assert estab["mean_cosine_to_original"] == pytest.approx(1.0, abs=1e-6)

    # Alignment + Failure trace + Experiment persistence + PNG charts
    align = analyze_embedding_alignment(
        positive_similarities=[0.35, 0.32],
        negative_similarities=[0.18, 0.15],
        hard_negative_similarities=[0.22],
        embeddings_matrix=np.eye(4, dtype=np.float32),
    )
    assert align["positive_minus_negative_mean_margin"] > 0.1
    assert align["pca_exploratory"] is not None

    tr = build_query_failure_trace(
        query_id="q",
        query_text="t",
        category="c",
        query_intent="semantic",
        relevant_media_ids=["m1"],
        dense_top_hits=[],
        sparse_top_hits=[],
        detector_label_hits_in_pool={},
        fused_top_hits=[],
        final_top_hits=[],
        applied_constraints=[],
        root_cause_category="rc",
        root_cause_detail="detail",
        recommended_fix="fix",
    )
    assert tr.root_cause_category == "rc"

    exp_dir1 = save_experiment_run(
        experiments_dir=tmp_path / "exps",
        experiment_name="exp1",
        experiment_type="unit",
        dataset_id="d1",
        dataset_version="1.0",
        dataset_checksum="abc",
        model_identifier="m1",
        model_revision="r1",
        model_artifact_checksum="chk1",
        preprocessing_fingerprint="fp1",
        retrieval_config={"a": 1},
        metrics={"mrr@5": 0.5},
        strategy_summary_rows=[{"strategy": "dense", "mrr_at_k": 0.5, "ndcg_at_k": 0.6}],
        experiment_id="e1",
        project_root=tmp_path,
    )
    exp_dir2 = save_experiment_run(
        experiments_dir=tmp_path / "exps",
        experiment_name="exp2",
        experiment_type="unit",
        dataset_id="d1",
        dataset_version="1.0",
        dataset_checksum="abc",
        model_identifier="m1",
        model_revision="r1",
        model_artifact_checksum="chk1",
        preprocessing_fingerprint="fp1",
        retrieval_config={"a": 2},
        metrics={"mrr@5": 0.8},
        strategy_summary_rows=[
            {"strategy": "dense", "mrr_at_k": 0.5, "ndcg_at_k": 0.6},
            {"strategy": "hybrid", "mrr_at_k": 0.8, "ndcg_at_k": 0.85},
        ],
        experiment_id="e2",
        project_root=tmp_path,
    )
    assert (exp_dir1 / "metadata.json").is_file()
    assert len(list_experiments(tmp_path / "exps")) == 2
    assert load_experiment(tmp_path / "exps", "e1")["metrics"]["mrr@5"] == 0.5
    cmp_out = compare_experiments(tmp_path / "exps", "e1", "e2")
    assert cmp_out["same_dataset_checksum"] is True

    charts = render_evaluation_charts(
        charts_dir=exp_dir2 / "charts",
        experiment_name="exp2",
        model_identifier="m1",
        dataset_count=10,
        strategy_rows=[
            {"strategy": "dense", "mrr_at_k": 0.5, "ndcg_at_k": 0.6},
            {"strategy": "hybrid", "mrr_at_k": 0.8, "ndcg_at_k": 0.85},
        ],
        threshold_sweep=[
            {"threshold": 0.18, "f1": 0.72, "fpr_nomatch_leaked": 0.25},
            {"threshold": 0.22, "f1": 0.84, "fpr_nomatch_leaked": 0.10},
            {"threshold": 0.26, "f1": 0.78, "fpr_nomatch_leaked": 0.05},
        ],
        positive_sims=[0.28, 0.30, 0.33, 0.35, 0.37],
        negative_sims=[0.10, 0.12, 0.14, 0.15, 0.17],
        latencies_ms=[10.0, 12.0, 15.0, 11.0, 13.0],
    )
    assert len(charts) == 4
    assert all(p.is_file() for p in charts)

    # Synthetic scaling separation test
    syn_bench = run_synthetic_scaling_benchmark(
        corpus_sizes=(50,), pool_sizes=(10,), dimension=16, iterations=2
    )
    assert "50" in syn_bench["scaling_matrix"]
    assert syn_bench["origin"] == "synthetic_random_unit_vectors_only"

    # CLI subcommands smoke check
    cli_src = tmp_path / "cli_src"
    _make_sample_image(cli_src / "sample.png", (10, 20, 30))
    assert eval_cli_main(["model-inventory"]) == 0
    assert eval_cli_main(["inventory-datasets"]) == 0
    assert (
        eval_cli_main(
            [
                "generate-template",
                "--source-dir",
                str(cli_src),
                "--output",
                str(tmp_path / "tpl.json"),
            ]
        )
        == 0
    )
    assert (tmp_path / "tpl.json").is_file()
    assert eval_cli_main(["list-experiments", "--experiments-dir", str(tmp_path / "exps")]) == 0
