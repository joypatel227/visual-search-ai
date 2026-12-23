"""Video ingestion, evaluation, benchmarking, and CLI workflows."""

from pipelines.video.video_benchmark import VideoBenchmarkReport, run_video_benchmark
from pipelines.video.video_eval import (
    TemporalGroundTruthSpan,
    VideoEvalQuery,
    VideoStrategyEvaluation,
    compute_boundary_mae_ms,
    evaluate_temporal_localization,
    evaluate_video_search_strategies,
)

__all__ = [
    "TemporalGroundTruthSpan",
    "VideoBenchmarkReport",
    "VideoEvalQuery",
    "VideoStrategyEvaluation",
    "compute_boundary_mae_ms",
    "evaluate_temporal_localization",
    "evaluate_video_search_strategies",
    "run_video_benchmark",
]
