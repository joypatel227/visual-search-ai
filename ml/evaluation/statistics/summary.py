"""Descriptive statistics, paired differences, and cluster-bootstrap intervals."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DistributionSummary:
    """Exact summary statistics without hiding small-sample uncertainty."""

    n: int
    mean: float | None
    median: float | None
    std: float | None
    min_val: float | None
    max_val: float | None
    p50: float | None
    p90: float | None
    p95: float | None
    p99: float | None


@dataclass(frozen=True)
class PairedBootstrapComparison:
    """Clustered paired bootstrap comparison across correlated query groups."""

    n_queries: int
    n_clusters: int
    baseline_mean: float | None
    candidate_mean: float | None
    mean_delta: float | None
    median_delta: float | None
    ci_95_lower: float | None
    ci_95_upper: float | None
    bootstrap_resamples: int
    seed: int
    small_sample_warning: str | None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 6)
    pos = (pct / 100.0) * float(len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 6)


def summarize_distribution(values: Sequence[float]) -> DistributionSummary:
    """Compute sample count, mean, median, std, min/max, and quantiles safely."""
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    n = len(clean)
    if n == 0:
        return DistributionSummary(
            n=0,
            mean=None,
            median=None,
            std=None,
            min_val=None,
            max_val=None,
            p50=None,
            p90=None,
            p95=None,
            p99=None,
        )
    mean_v = sum(clean) / float(n)
    med_v = statistics.median(clean)
    std_v = statistics.stdev(clean) if n >= 2 else 0.0
    return DistributionSummary(
        n=n,
        mean=round(mean_v, 6),
        median=round(float(med_v), 6),
        std=round(float(std_v), 6),
        min_val=round(clean[0], 6),
        max_val=round(clean[-1], 6),
        p50=_percentile(clean, 50.0),
        p90=_percentile(clean, 90.0),
        p95=_percentile(clean, 95.0),
        p99=_percentile(clean, 99.0),
    )


def paired_cluster_bootstrap(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> PairedBootstrapComparison:
    """Perform deterministic paired cluster bootstrap CI over query groups (e.g. paraphrases)."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have identical length.")
    if not baseline_scores:
        return PairedBootstrapComparison(
            n_queries=0,
            n_clusters=0,
            baseline_mean=None,
            candidate_mean=None,
            mean_delta=None,
            median_delta=None,
            ci_95_lower=None,
            ci_95_upper=None,
            bootstrap_resamples=n_resamples,
            seed=seed,
            small_sample_warning="Empty sample cannot establish statistical confidence.",
        )

    eff_clusters = (
        list(cluster_ids)
        if cluster_ids is not None
        else [f"q_{idx}" for idx in range(len(baseline_scores))]
    )
    if len(eff_clusters) != len(baseline_scores):
        raise ValueError("cluster_ids length must match scores.")

    grouped_deltas: dict[str, list[float]] = defaultdict(list)
    deltas: list[float] = []
    for b, c, cid in zip(baseline_scores, candidate_scores, eff_clusters, strict=True):
        d = float(c) - float(b)
        deltas.append(d)
        grouped_deltas[cid].append(d)

    cluster_keys = sorted(grouped_deltas.keys())
    n_clusters = len(cluster_keys)
    # Cluster mean delta respects intra-group correlation cleanly
    cluster_means = [sum(grouped_deltas[k]) / float(len(grouped_deltas[k])) for k in cluster_keys]

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(max(100, n_resamples)):
        sampled = [cluster_means[rng.randrange(n_clusters)] for _ in range(n_clusters)]
        boot_means.append(sum(sampled) / float(n_clusters))
    boot_means.sort()

    ci_lo = _percentile(boot_means, 2.5)
    ci_hi = _percentile(boot_means, 97.5)

    warning: str | None = None
    if n_clusters < 25:
        warning = (
            f"Small independent cluster sample size (n_clusters={n_clusters} < 25): "
            "bootstrap confidence intervals remain exploratory and do not establish "
            "generalizable statistical significance."
        )

    return PairedBootstrapComparison(
        n_queries=len(deltas),
        n_clusters=n_clusters,
        baseline_mean=round(sum(float(x) for x in baseline_scores) / len(baseline_scores), 6),
        candidate_mean=round(sum(float(x) for x in candidate_scores) / len(candidate_scores), 6),
        mean_delta=round(sum(deltas) / len(deltas), 6),
        median_delta=round(float(statistics.median(deltas)), 6),
        ci_95_lower=ci_lo,
        ci_95_upper=ci_hi,
        bootstrap_resamples=max(100, n_resamples),
        seed=seed,
        small_sample_warning=warning,
    )


def distribution_to_dict(summary: DistributionSummary) -> dict[str, Any]:
    return {
        "n": summary.n,
        "mean": summary.mean,
        "median": summary.median,
        "std": summary.std,
        "min": summary.min_val,
        "max": summary.max_val,
        "p50": summary.p50,
        "p90": summary.p90,
        "p95": summary.p95,
        "p99": summary.p99,
    }
