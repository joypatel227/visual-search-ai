"""Unit tests for Phase 08 query analysis, RRF/score fusion, re-ranking, dedup, MMR & gates."""

from __future__ import annotations

import numpy as np
import pytest

from ml.retrieval.hybrid import (
    ChannelCandidate,
    compute_rrf,
    compute_weighted_score_fusion,
    get_retrieval_profile,
    list_retrieval_profiles,
    normalize_channel_scores,
)
from ml.retrieval.query_analysis import analyze_query
from ml.retrieval.reranking import (
    FeatureBasedReranker,
    apply_mmr_diversification,
    evaluate_retrieval_confidence,
    extract_candidate_features,
    suppress_duplicates,
)


def _unit_vec(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).astype(np.float32)


def test_query_analyzer_routes_intents_and_profiles_deterministically() -> None:
    kw = analyze_query(query_text="hero-tablet-video.mp4")
    assert kw.detected_intent == "exact_keyword"
    assert kw.recommended_profile == "exact_keyword"
    assert "hero-tablet-video.mp4" in kw.exact_filename_tokens

    sp = analyze_query(query_text="a mouse next to a keyboard")
    assert sp.detected_intent == "spatial_relational"
    assert sp.recommended_profile == "spatial"
    assert sp.spatial_parse is not None and sp.spatial_parse.parsed is True
    assert "mouse" in sp.object_class_hints and "keyboard" in sp.object_class_hints

    obj = analyze_query(query_text="red backpack")
    assert obj.detected_intent == "object_centric"
    assert obj.recommended_profile == "object_centric"
    assert "backpack" in obj.object_class_hints
    assert "red" in obj.attribute_terms

    vid = analyze_query(query_text="person walking in the video scene")
    assert vid.detected_intent == "video_scene"
    assert vid.recommended_profile == "video_scene"
    assert vid.has_video_cues is True

    sim = analyze_query(has_reference_image=True)
    assert sim.detected_intent == "visual_similarity"
    assert sim.recommended_profile == "visual_similarity"

    comp = analyze_query(
        query_text="make it black", has_reference_image=True, positive_concepts=("leather",)
    )
    assert comp.detected_intent == "compositional_multimodal"
    assert comp.recommended_profile == "compositional"

    profiles = {p.name for p in list_retrieval_profiles()}
    assert {
        "semantic",
        "exact_keyword",
        "object_centric",
        "spatial",
        "visual_similarity",
        "compositional",
        "video_scene",
        "balanced_hybrid",
    } == profiles
    assert get_retrieval_profile("spatial").fusion_method == "weighted_rrf"


def test_rrf_and_weighted_rrf_prevent_region_and_frame_count_inflation() -> None:
    # Media A has 8 mediocre regions (raw 0.40); Media B has 1 strong region (raw 0.85).
    reg_cands = [
        ChannelCandidate(
            candidate_id=f"regA_{i}",
            parent_media_id="media_A",
            channel="dense_region",
            domain="region",
            rank=i + 2,
            raw_score=0.40,
            region_id=f"rA{i}",
        )
        for i in range(8)
    ] + [
        ChannelCandidate(
            candidate_id="regB_0",
            parent_media_id="media_B",
            channel="dense_region",
            domain="region",
            rank=1,
            raw_score=0.85,
            region_id="rB0",
        )
    ]
    lex_cands = [
        ChannelCandidate(
            candidate_id="lex_A",
            parent_media_id="media_A",
            channel="sparse_lexical",
            domain="lexical",
            rank=1,
            raw_score=10.0,
        ),
        ChannelCandidate(
            candidate_id="lex_C",
            parent_media_id="media_C",
            channel="sparse_lexical",
            domain="lexical",
            rank=2,
            raw_score=5.0,
        ),
    ]

    fused_eq = compute_rrf({"dense_region": reg_cands, "sparse_lexical": lex_cands}, k=60)
    by_id = {f.parent_media_id: f for f in fused_eq}
    # media_A gets rank 2 in dense_region (never 8x sum) + rank 1 in lexical -> still beats B & C
    assert by_id["media_A"].channel_ranks["dense_region"] == 2
    assert by_id["media_B"].channel_ranks["dense_region"] == 1

    # When dense_region has heavy weight 3.0 and lexical 0.2, B beats A decisively!
    fused_w = compute_rrf(
        {"dense_region": reg_cands, "sparse_lexical": lex_cands},
        k=1,
        channel_weights={"dense_region": 3.0, "sparse_lexical": 0.2},
    )
    assert fused_w[0].parent_media_id == "media_B"


def test_score_normalization_handles_constants_negatives_missing_and_non_finite() -> None:
    const_norm = normalize_channel_scores({"a": -0.2, "b": -0.2}, method="minmax")
    assert const_norm == {"a": 1.0, "b": 1.0}

    neg_norm = normalize_channel_scores({"a": -0.5, "b": 0.5, "c": 0.0}, method="minmax")
    assert neg_norm["b"] == pytest.approx(1.0)
    assert neg_norm["c"] == pytest.approx(0.5)
    assert neg_norm["a"] == pytest.approx(0.0)

    rank_norm = normalize_channel_scores({"a": 10.0, "b": 2.0, "c": 5.0}, method="rank")
    assert rank_norm["a"] == pytest.approx(1.0)
    assert rank_norm["c"] == pytest.approx(0.5)
    assert rank_norm["b"] == pytest.approx(0.0)

    z_const = normalize_channel_scores({"a": 3.0, "b": 3.0}, method="zscore")
    assert z_const == {"a": 0.5, "b": 0.5}

    with pytest.raises(ValueError):
        normalize_channel_scores({"a": float("nan")})

    wf = compute_weighted_score_fusion(
        {
            "dense_image": [
                ChannelCandidate("d1", "m1", "dense_image", "image", 1, -0.1),
                ChannelCandidate("d2", "m2", "dense_image", "image", 2, 0.9),
            ],
            "sparse_lexical": [],
        },
        normalization="minmax",
        channel_weights={"dense_image": 1.0, "sparse_lexical": 1.0},
    )
    assert wf[0].parent_media_id == "m2"


def test_reranker_availability_masks_constraints_dedup_mmr_and_confidence() -> None:
    # Feature availability: m1 lacks lexical/caption features -> available=False (contrib 0)
    f1 = extract_candidate_features(
        media_asset_id="m1",
        initial_rank=1,
        initial_score=0.90,
        normalized_initial_score=1.0,
        global_semantic=0.80,
    )
    f2 = extract_candidate_features(
        media_asset_id="m2",
        initial_rank=2,
        initial_score=0.70,
        normalized_initial_score=0.5,
        global_semantic=0.78,
        exact_filename_match=1.0,
        caption_phrase_match=1.0,
    )
    reranker = FeatureBasedReranker(
        fused_base_weight=0.3,
        feature_weights={
            "global_semantic": 0.3,
            "exact_filename_match": 0.6,
            "caption_phrase_match": 0.5,
        },
    )
    ranked = reranker.rerank([f1, f2], applied_constraints=("media_type=image",))
    assert ranked[0].media_asset_id == "m2"
    assert ranked[0].rank_delta == 1
    assert ranked[1].media_asset_id == "m1"
    exp1 = ranked[1].to_explanation_dict()
    assert exp1["feature_contributions"]["exact_filename_match"]["available"] is False
    assert exp1["feature_contributions"]["exact_filename_match"]["raw_value"] is None
    assert exp1["feature_contributions"]["exact_filename_match"]["weighted_contribution"] == 0.0

    # Exact SHA dedup & near-duplicate cosine dedup
    v1 = _unit_vec([1.0, 0.0, 0.0])
    v_near = _unit_vec([0.999, 0.04, 0.0])
    v_diff = _unit_vec([0.0, 1.0, 0.0])
    dedup = suppress_duplicates(
        [
            ("a", 0.9, "sha1"),
            ("a_dup", 0.85, "sha1"),
            ("b_near", 0.8, "sha2"),
            ("c_diff", 0.7, "sha3"),
        ],
        embeddings_by_id={"a": v1, "a_dup": v1, "b_near": v_near, "c_diff": v_diff},
        enable_near_duplicate_suppression=True,
        near_duplicate_threshold=0.97,
    )
    assert [k.media_asset_id for k in dedup.kept] == ["a", "c_diff"]
    assert dedup.exact_duplicates_suppressed == 1
    assert dedup.near_duplicates_suppressed == 1

    # MMR balances relevance vs cosine similarity cleanly; missing embeddings degrade transparently
    mmr_out = apply_mmr_diversification(
        [("a", 0.95), ("b_near", 0.90), ("c_diff", 0.85), ("d_no_emb", 0.50)],
        embeddings_by_id={"a": v1, "b_near": v_near, "c_diff": v_diff},
        top_k=3,
        lambda_param=0.5,
    )
    assert [m.media_asset_id for m in mmr_out[:2]] == ["a", "c_diff"]
    assert mmr_out[1].max_similarity_to_selected is not None
    # Missing embedding still works cleanly
    mmr_all = apply_mmr_diversification(
        [("d_no_emb", 0.99), ("a", 0.5)],
        embeddings_by_id={"a": v1},
        top_k=2,
        lambda_param=0.7,
    )
    assert mmr_all[0].has_embedding is False

    # Confidence no-match gate triggers cleanly on weak semantic matches without exact lexical hit
    conf_no = evaluate_retrieval_confidence(
        final_scores=[0.12, 0.11],
        semantic_scores=[0.12, 0.11],
        channel_agreement_counts=[1, 1],
        min_dense_confidence=0.22,
        has_lexical_exact_match=False,
    )
    assert conf_no.no_match_triggered is True
    # Exact lexical hit protects match cleanly even if dense cosine was below threshold
    conf_yes = evaluate_retrieval_confidence(
        final_scores=[0.8, 0.2],
        semantic_scores=[0.15, 0.10],
        channel_agreement_counts=[2, 1],
        min_dense_confidence=0.22,
        has_lexical_exact_match=True,
    )
    assert conf_yes.no_match_triggered is False
