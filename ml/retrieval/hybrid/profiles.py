"""Configurable query-aware ranking profiles controlling channels, fusion, and diversity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

FusionMethodLiteral = Literal["rrf", "weighted_rrf", "weighted_score"]


@dataclass(frozen=True)
class RetrievalProfileSpec:
    """Explicit retrieval profile configuration without claiming learned weights."""

    name: str
    description: str
    enabled_channels: tuple[str, ...]
    channel_budgets: dict[str, int]
    fusion_method: FusionMethodLiteral
    channel_weights: dict[str, float]
    enable_rerank: bool
    rerank_weights: dict[str, float]
    enable_diversity: bool
    mmr_lambda: float
    limitations: tuple[str, ...] = field(default_factory=tuple)


RETRIEVAL_PROFILES: dict[str, RetrievalProfileSpec] = {
    "semantic": RetrievalProfileSpec(
        name="semantic",
        description="Dense global visual-semantic matching with light lexical reinforcement.",
        enabled_channels=("dense_image", "dense_region", "sparse_lexical"),
        channel_budgets={"dense_image": 80, "dense_region": 60, "sparse_lexical": 40},
        fusion_method="weighted_rrf",
        channel_weights={"dense_image": 1.0, "dense_region": 0.45, "sparse_lexical": 0.35},
        enable_rerank=True,
        rerank_weights={
            "global_semantic": 0.65,
            "best_region_semantic": 0.20,
            "lexical_relevance": 0.15,
            "caption_phrase_match": 0.10,
        },
        enable_diversity=False,
        mmr_lambda=0.80,
        limitations=("Profile weights are fixed heuristics, not learned from click data.",),
    ),
    "exact_keyword": RetrievalProfileSpec(
        name="exact_keyword",
        description="Lexical-first matching for exact filenames, IDs, captions, and phrases.",
        enabled_channels=("sparse_lexical", "dense_image", "dense_region"),
        channel_budgets={"sparse_lexical": 100, "dense_image": 60, "dense_region": 40},
        fusion_method="weighted_rrf",
        channel_weights={"sparse_lexical": 1.5, "dense_image": 0.65, "dense_region": 0.35},
        enable_rerank=True,
        rerank_weights={
            "lexical_relevance": 0.55,
            "exact_filename_match": 0.60,
            "caption_phrase_match": 0.40,
            "global_semantic": 0.35,
        },
        enable_diversity=False,
        mmr_lambda=0.90,
        limitations=(
            "Exact keyword matching only inspects filename, captions, detector labels, "
            "dataset names, and video metadata.",
        ),
    ),
    "object_centric": RetrievalProfileSpec(
        name="object_centric",
        description="Prioritizes detected object crops, COCO labels, and localized concepts.",
        enabled_channels=("dense_region", "dense_image", "sparse_lexical"),
        channel_budgets={"dense_region": 120, "dense_image": 60, "sparse_lexical": 50},
        fusion_method="weighted_rrf",
        channel_weights={"dense_region": 1.2, "dense_image": 0.65, "sparse_lexical": 0.55},
        enable_rerank=True,
        rerank_weights={
            "best_region_semantic": 0.60,
            "global_semantic": 0.30,
            "detector_confidence": 0.25,
            "lexical_relevance": 0.20,
        },
        enable_diversity=False,
        mmr_lambda=0.75,
        limitations=("Closed-vocabulary detector confidence applies only to 80 COCO classes.",),
    ),
    "spatial": RetrievalProfileSpec(
        name="spatial",
        description="Combines object crops, parent scene context, lexical terms, and 2D geometry.",
        enabled_channels=("dense_region", "dense_image", "sparse_lexical"),
        channel_budgets={"dense_region": 140, "dense_image": 80, "sparse_lexical": 50},
        fusion_method="weighted_rrf",
        channel_weights={"dense_region": 1.1, "dense_image": 0.85, "sparse_lexical": 0.40},
        enable_rerank=True,
        rerank_weights={
            "global_semantic": 0.40,
            "best_region_semantic": 0.45,
            "spatial_satisfaction": 0.45,
            "lexical_relevance": 0.15,
        },
        enable_diversity=False,
        mmr_lambda=0.80,
        limitations=("2D box relationships cannot confirm 3D depth or physical contact.",),
    ),
    "visual_similarity": RetrievalProfileSpec(
        name="visual_similarity",
        description="Reference image/region/frame similarity anchored in embedding cosine space.",
        enabled_channels=("dense_image", "dense_region", "dense_video_frame"),
        channel_budgets={
            "dense_image": 100,
            "dense_region": 80,
            "dense_video_frame": 80,
        },
        fusion_method="weighted_rrf",
        channel_weights={
            "dense_image": 1.2,
            "dense_region": 0.8,
            "dense_video_frame": 0.8,
        },
        enable_rerank=True,
        rerank_weights={
            "global_semantic": 0.70,
            "best_region_semantic": 0.30,
            "video_frame_similarity": 0.30,
        },
        enable_diversity=False,
        mmr_lambda=0.85,
        limitations=("Pure visual similarity prioritizes visual appearance over lexical terms.",),
    ),
    "compositional": RetrievalProfileSpec(
        name="compositional",
        description="Balances reference vectors, modification text, concepts, and lexical hints.",
        enabled_channels=("dense_image", "dense_region", "sparse_lexical"),
        channel_budgets={"dense_image": 100, "dense_region": 100, "sparse_lexical": 60},
        fusion_method="weighted_rrf",
        channel_weights={"dense_image": 1.0, "dense_region": 0.85, "sparse_lexical": 0.45},
        enable_rerank=True,
        rerank_weights={
            "global_semantic": 0.55,
            "best_region_semantic": 0.35,
            "positive_concept_score": 0.30,
            "negative_concept_penalty": -1.0,
            "lexical_relevance": 0.20,
            "spatial_satisfaction": 0.35,
        },
        enable_diversity=False,
        mmr_lambda=0.75,
        limitations=("Training-free CLIP arithmetic and negative penalties remain heuristic.",),
    ),
    "video_scene": RetrievalProfileSpec(
        name="video_scene",
        description="Hybrid frame-level, pooled-segment, and video-metadata retrieval.",
        enabled_channels=("dense_video_frame", "dense_video_segment", "sparse_lexical"),
        channel_budgets={
            "dense_video_frame": 160,
            "dense_video_segment": 80,
            "sparse_lexical": 60,
        },
        fusion_method="weighted_rrf",
        channel_weights={
            "dense_video_frame": 1.0,
            "dense_video_segment": 0.85,
            "sparse_lexical": 0.55,
        },
        enable_rerank=True,
        rerank_weights={
            "video_frame_similarity": 0.55,
            "video_segment_similarity": 0.35,
            "temporal_consistency": 0.15,
            "lexical_relevance": 0.25,
            "exact_filename_match": 0.30,
        },
        enable_diversity=False,
        mmr_lambda=0.75,
        limitations=("Uses static CLIP frame features and order-agnostic segment pooling.",),
    ),
    "balanced_hybrid": RetrievalProfileSpec(
        name="balanced_hybrid",
        description="Unified multi-domain dense + lexical hybrid profile across images and videos.",
        enabled_channels=(
            "dense_image",
            "dense_region",
            "dense_video_frame",
            "dense_video_segment",
            "sparse_lexical",
        ),
        channel_budgets={
            "dense_image": 80,
            "dense_region": 80,
            "dense_video_frame": 100,
            "dense_video_segment": 60,
            "sparse_lexical": 60,
        },
        fusion_method="rrf",
        channel_weights={
            "dense_image": 1.0,
            "dense_region": 0.85,
            "dense_video_frame": 0.90,
            "dense_video_segment": 0.70,
            "sparse_lexical": 0.75,
        },
        enable_rerank=True,
        rerank_weights={
            "global_semantic": 0.45,
            "best_region_semantic": 0.35,
            "video_frame_similarity": 0.40,
            "video_segment_similarity": 0.25,
            "lexical_relevance": 0.35,
            "exact_filename_match": 0.35,
            "caption_phrase_match": 0.25,
            "positive_concept_score": 0.20,
            "negative_concept_penalty": -1.0,
            "spatial_satisfaction": 0.30,
        },
        enable_diversity=False,
        mmr_lambda=0.75,
        limitations=("All fusion and re-ranking weights are explicit heuristic configurations.",),
    ),
}


def get_retrieval_profile(name: str) -> RetrievalProfileSpec:
    """Resolve a configured RetrievalProfileSpec by exact profile identifier."""
    cleaned = name.strip().lower()
    if cleaned not in RETRIEVAL_PROFILES:
        raise ValueError(
            f"Unknown retrieval profile '{name}'. Available: {sorted(RETRIEVAL_PROFILES)}."
        )
    return RETRIEVAL_PROFILES[cleaned]


def list_retrieval_profiles() -> list[RetrievalProfileSpec]:
    """Return all configured retrieval profiles in deterministic sorted order."""
    return [RETRIEVAL_PROFILES[k] for k in sorted(RETRIEVAL_PROFILES)]
