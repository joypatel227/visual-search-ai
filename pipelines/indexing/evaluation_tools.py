"""Semantic alignment verification, inference benchmarking, and embedding integrity."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from sqlalchemy.orm import Session

from backend.app.core.storage import StoragePaths, ensure_within_directory
from backend.app.modules.embeddings.repository import EmbeddingRepository
from ml.embeddings.math import pairwise_cosine_similarity
from ml.embeddings.storage import EmbeddingStorageError, load_embedding_npy
from ml.encoders.base import MultimodalEncoder


@dataclass(frozen=True)
class AlignmentPair:
    """Real local image-caption pair for semantic alignment verification."""

    label: str
    image_path: Path
    caption: str


def run_semantic_alignment_check(
    encoder: MultimodalEncoder,
    pairs: Sequence[AlignmentPair],
    *,
    truncate: bool = False,
) -> dict[str, Any]:
    """Evaluate i2t, t2i, i2i, and t2t similarity matrices on local image-caption pairs."""
    if len(pairs) < 2:
        raise ValueError("Semantic alignment check requires at least 2 image-caption pairs.")

    img_results = encoder.encode_images([p.image_path for p in pairs])
    txt_results = encoder.encode_texts([p.caption for p in pairs], truncate=truncate)

    img_mat = np.stack([r.embedding for r in img_results], axis=0)
    txt_mat = np.stack([r.embedding for r in txt_results], axis=0)

    i2t = pairwise_cosine_similarity(img_mat, txt_mat)
    t2i = pairwise_cosine_similarity(txt_mat, img_mat)
    i2i = pairwise_cosine_similarity(img_mat, img_mat)
    t2t = pairwise_cosine_similarity(txt_mat, txt_mat)

    n = len(pairs)
    diag = np.diag(i2t)
    off_mask = ~np.eye(n, dtype=bool)
    off_diag = i2t[off_mask]

    i2t_top1_hits = 0
    t2i_top1_hits = 0
    unexpected_rankings: list[dict[str, Any]] = []

    for idx in range(n):
        best_txt_idx = int(np.argmax(i2t[idx]))
        if best_txt_idx == idx:
            i2t_top1_hits += 1
        else:
            unexpected_rankings.append(
                {
                    "direction": "image_to_text",
                    "query_label": pairs[idx].label,
                    "expected_caption": pairs[idx].caption,
                    "expected_score": round(float(i2t[idx, idx]), 4),
                    "top_matched_label": pairs[best_txt_idx].label,
                    "top_matched_caption": pairs[best_txt_idx].caption,
                    "top_matched_score": round(float(i2t[idx, best_txt_idx]), 4),
                }
            )

        best_img_idx = int(np.argmax(t2i[idx]))
        if best_img_idx == idx:
            t2i_top1_hits += 1
        else:
            unexpected_rankings.append(
                {
                    "direction": "text_to_image",
                    "query_caption": pairs[idx].caption,
                    "expected_label": pairs[idx].label,
                    "expected_score": round(float(t2i[idx, idx]), 4),
                    "top_matched_label": pairs[best_img_idx].label,
                    "top_matched_score": round(float(t2i[idx, best_img_idx]), 4),
                }
            )

    model_info = encoder.get_model_info()
    return {
        "model_identifier": model_info.model_identifier,
        "model_revision": model_info.model_revision,
        "sample_count": n,
        "labels": [p.label for p in pairs],
        "captions": [p.caption for p in pairs],
        "matching_pair_mean_cosine": round(float(np.mean(diag)), 4),
        "non_matching_pair_mean_cosine": round(float(np.mean(off_diag)), 4),
        "mean_margin": round(float(np.mean(diag) - np.mean(off_diag)), 4),
        "i2t_top1_matches": i2t_top1_hits,
        "t2i_top1_matches": t2i_top1_hits,
        "unexpected_rankings": unexpected_rankings,
        "matrices": {
            "image_to_text": [[round(float(v), 4) for v in row] for row in i2t.tolist()],
            "text_to_image": [[round(float(v), 4) for v in row] for row in t2i.tolist()],
            "image_to_image": [[round(float(v), 4) for v in row] for row in i2i.tolist()],
            "text_to_text": [[round(float(v), 4) for v in row] for row in t2t.tolist()],
        },
        "note": (
            "Cosine similarity scores reflect geometric alignment, not calibrated probabilities."
        ),
    }


def run_inference_benchmark(
    encoder: MultimodalEncoder,
    sample_images: Sequence[Path],
    sample_texts: Sequence[str],
    *,
    warmup_iterations: int = 1,
    timed_iterations: int = 3,
    batch_size: int = 4,
    embeddings_dir: Path | None = None,
) -> dict[str, Any]:
    """Measure cold load, first inference, warm latency, batch throughput, and RSS RAM."""
    if not sample_images or not sample_texts:
        raise ValueError("Benchmark requires at least one image and one text sample.")

    proc = psutil.Process(os.getpid())
    encoder.unload()
    rss_before_mb = round(proc.memory_info().rss / (1024**2), 2)

    t_load_start = time.perf_counter()
    encoder.load()
    load_ms = round((time.perf_counter() - t_load_start) * 1000.0, 2)
    rss_after_load_mb = round(proc.memory_info().rss / (1024**2), 2)

    # First cold image & text inference right after loading
    t0 = time.perf_counter()
    encoder.encode_image(sample_images[0])
    first_image_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    encoder.encode_text(sample_texts[0])
    first_text_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    # Warm-up passes
    for _ in range(warmup_iterations):
        encoder.encode_image(sample_images[0])
        encoder.encode_text(sample_texts[0])

    warm_img_times: list[float] = []
    warm_txt_times: list[float] = []
    for i in range(timed_iterations):
        img_target = sample_images[i % len(sample_images)]
        txt_target = sample_texts[i % len(sample_texts)]

        ti = time.perf_counter()
        encoder.encode_image(img_target)
        warm_img_times.append((time.perf_counter() - ti) * 1000.0)

        tt = time.perf_counter()
        encoder.encode_text(txt_target)
        warm_txt_times.append((time.perf_counter() - tt) * 1000.0)

    batch_inputs = [sample_images[i % len(sample_images)] for i in range(batch_size)]
    tb = time.perf_counter()
    encoder.encode_images(batch_inputs)
    batch_ms = round((time.perf_counter() - tb) * 1000.0, 2)
    imgs_per_sec = round(batch_size / max(batch_ms / 1000.0, 1e-6), 2)

    rss_peak_mb = round(proc.memory_info().rss / (1024**2), 2)
    model_info = encoder.get_model_info()
    device_info = encoder.get_device_info()

    cuda_alloc_mb: float | None = None
    cuda_reserved_mb: float | None = None
    if model_info.device == "cuda":
        import torch

        if torch.cuda.is_available():
            cuda_alloc_mb = round(torch.cuda.memory_allocated() / (1024**2), 2)
            cuda_reserved_mb = round(torch.cuda.memory_reserved() / (1024**2), 2)

    emb_storage_bytes = 0
    if embeddings_dir is not None and embeddings_dir.is_dir():
        emb_storage_bytes = sum(
            p.stat().st_size for p in embeddings_dir.rglob("*.npy") if p.is_file()
        )

    return {
        "model_identifier": model_info.model_identifier,
        "model_revision": model_info.model_revision,
        "device": model_info.device,
        "precision": model_info.precision,
        "device_decision_notes": device_info.get("decision_notes", []),
        "sample_image_count": len(sample_images),
        "sample_text_count": len(sample_texts),
        "warmup_iterations": warmup_iterations,
        "timed_iterations": timed_iterations,
        "batch_size": batch_size,
        "model_load_ms": load_ms,
        "first_image_inference_ms": first_image_ms,
        "first_text_inference_ms": first_text_ms,
        "warm_image_mean_ms": round(sum(warm_img_times) / len(warm_img_times), 2),
        "warm_text_mean_ms": round(sum(warm_txt_times) / len(warm_txt_times), 2),
        "batch_image_latency_ms": batch_ms,
        "images_per_second": imgs_per_sec,
        "rss_before_load_mb": rss_before_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "rss_after_inference_mb": rss_peak_mb,
        "cuda_memory_allocated_mb": cuda_alloc_mb,
        "cuda_memory_reserved_mb": cuda_reserved_mb,
        "persisted_embeddings_bytes": emb_storage_bytes,
        "methodology": (
            "Unloaded encoder before measuring cold load via perf_counter; separated cold first "
            "inference from warm iterations after explicit warm-up; used CUDA synchronization "
            "when device=='cuda'."
        ),
    }


def verify_persisted_embeddings(
    session: Session,
    storage_paths: StoragePaths,
    *,
    model_id: str | None = None,
    limit: int = 1000,
) -> dict[str, Any]:
    """Verify persisted .npy embedding files, checksums, dtypes, dims, and source hashes."""
    repo = EmbeddingRepository(session)
    rows = repo.list_embeddings_for_model(model_id=model_id, limit=limit)
    verified_ok = 0
    total_bytes = 0
    failures: list[dict[str, str]] = []

    for row in rows:
        if row.processing_status != "ready":
            failures.append(
                {
                    "embedding_id": row.id,
                    "media_asset_id": row.media_asset_id,
                    "error": f"status={row.processing_status}",
                }
            )
            continue

        try:
            abs_path = ensure_within_directory(
                storage_paths.storage_dir / row.relative_embedding_path,
                storage_paths.embeddings_dir,
            )
            load_embedding_npy(
                abs_path,
                expected_dim=row.embedding_dimension,
                expected_checksum=row.embedding_checksum,
            )
            if row.media_asset.sha256_hash != row.source_sha256_hash:
                raise EmbeddingStorageError(
                    "Source media SHA-256 changed since embedding generation."
                )
            if row.model.preprocessing_fingerprint != row.preprocessing_fingerprint:
                raise EmbeddingStorageError("Model preprocessing fingerprint mismatch.")
            total_bytes += abs_path.stat().st_size
            verified_ok += 1
        except Exception as exc:
            failures.append(
                {
                    "embedding_id": row.id,
                    "media_asset_id": row.media_asset_id,
                    "error": str(exc),
                }
            )

    return {
        "total_checked": len(rows),
        "verified_ok": verified_ok,
        "failed_count": len(failures),
        "total_embedding_bytes": total_bytes,
        "failures": failures,
    }
