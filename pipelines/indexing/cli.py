"""Local CLI utilities for model management, embedding generation, similarity, and benchmarks."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.hardware import detect_hardware
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from backend.app.modules.embeddings.service import EmbeddingService
from ml.encoders.model_manager import (
    download_approved_model,
    inspect_local_artifacts,
)
from ml.encoders.registry import EncoderRegistry
from pipelines.indexing.embedding_pipeline import BatchEmbeddingPipeline
from pipelines.indexing.evaluation_tools import (
    AlignmentPair,
    run_inference_benchmark,
    run_semantic_alignment_check,
    verify_persisted_embeddings,
)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 03 model, embedding, and evaluation commands."""
    parser = argparse.ArgumentParser(
        prog="vsa-embed",
        description="Local multimodal model management, embedding generation, and evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-env", help="Inspect model dependencies and hardware readiness.")

    dl = sub.add_parser("download-model", help="Explicitly download an approved model revision.")
    dl.add_argument("--model-id", default=None, help="Approved Hugging Face model identifier")
    dl.add_argument("--revision", default=None, help="Pinned model commit SHA")
    dl.add_argument("--force", action="store_true", help="Re-download existing local artifacts")

    chk = sub.add_parser("check-model", help="Verify offline readiness of local model artifacts.")
    chk.add_argument("--model-id", default=None, help="Model identifier")
    chk.add_argument("--revision", default=None, help="Pinned model revision")

    enc_m = sub.add_parser("encode-media", help="Encode a ready media asset into .npy embedding.")
    enc_m.add_argument("--media-id", required=True, help="MediaAsset UUID")
    enc_m.add_argument(
        "--force", action="store_true", help="Regenerate even if valid embedding exists"
    )

    enc_t = sub.add_parser(
        "encode-text", help="Encode a text query into normalized vector metadata."
    )
    enc_t.add_argument("--text", required=True, help="Text prompt to encode")
    enc_t.add_argument(
        "--truncate", action="store_true", help="Allow explicit truncation at context limit"
    )
    enc_t.add_argument("--include-vector", action="store_true", help="Print full 512-d vector")

    batch = sub.add_parser("generate-batch", help="Generate embeddings for ready media assets.")
    batch.add_argument("--dataset-id", default=None, help="Optional Dataset UUID filter")
    batch.add_argument("--limit", type=int, default=None, help="Max assets to process")
    batch.add_argument("--batch-size", type=int, default=None, help="Inference batch size")
    batch.add_argument("--regenerate", action="store_true", help="Regenerate valid embeddings")

    insp = sub.add_parser(
        "inspect-embeddings", help="Inspect persisted embedding metadata for a media asset."
    )
    insp.add_argument("--media-id", required=True, help="MediaAsset UUID")
    insp.add_argument("--include-vector", action="store_true", help="Include stored Float32 vector")

    sim = sub.add_parser(
        "similarity", help="Compute cosine similarity between a query and targets."
    )
    sim.add_argument("--query-text", default=None, help="Query text string")
    sim.add_argument("--query-media-id", default=None, help="Query MediaAsset UUID")
    sim.add_argument("--target-text", action="append", default=[], help="Target text (repeatable)")
    sim.add_argument(
        "--target-media-id", action="append", default=[], help="Target media UUID (repeatable)"
    )
    sim.add_argument("--truncate", action="store_true", help="Allow explicit text truncation")

    sem = sub.add_parser(
        "semantic-check", help="Run semantic alignment matrix over image-caption pairs."
    )
    sem.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to JSON file containing [{'label', 'image_path', 'caption'}]",
    )

    bench = sub.add_parser(
        "benchmark", help="Measure cold load, warm inference latency, and RSS RAM."
    )
    bench.add_argument(
        "--image", action="append", required=True, type=Path, help="Local sample image path"
    )
    bench.add_argument(
        "--text", action="append", default=["a photo of a scene"], help="Sample text"
    )
    bench.add_argument("--warmup", type=int, default=1, help="Warm-up iterations")
    bench.add_argument("--iterations", type=int, default=3, help="Timed warm iterations")
    bench.add_argument("--batch-size", type=int, default=4, help="Batch size for throughput test")

    ver = sub.add_parser(
        "verify-embeddings", help="Verify persisted .npy embedding files and checksums."
    )
    ver.add_argument("--model-id", default=None, help="Optional MLModel UUID filter")
    ver.add_argument("--limit", type=int, default=1000, help="Max embedding records to verify")

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a Phase 03 CLI command and return a structured result dict."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    resolved_settings = settings or get_settings()
    storage_paths = initialize_storage(resolved_settings)

    if args.command == "check-env":
        hw = detect_hardware(resolved_settings.device_preference)
        pkg_versions: dict[str, str | None] = {}
        for pkg in (
            "torch",
            "transformers",
            "huggingface-hub",
            "safetensors",
            "tokenizers",
            "numpy",
            "pillow",
        ):
            try:
                pkg_versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                pkg_versions[pkg] = None
        return {
            "hardware": {
                "cpu_model": hw.cpu_model,
                "memory_total_gb": hw.memory_total_gb,
                "memory_available_gb": hw.memory_available_gb,
                "gpu_available": hw.gpu_available,
                "selected_device": hw.selected_device,
                "execution_notes": hw.execution_notes,
            },
            "packages": pkg_versions,
            "default_model_id": resolved_settings.default_model_id,
            "default_model_revision": resolved_settings.default_model_revision,
        }

    if args.command == "download-model":
        status = download_approved_model(
            storage_paths.models_dir,
            args.model_id or resolved_settings.default_model_id,
            args.revision or resolved_settings.default_model_revision,
            offline_mode=resolved_settings.offline_mode,
            storage_root=storage_paths.storage_dir,
            force=args.force,
        )
        return {
            "model_identifier": status.model_identifier,
            "model_revision": status.model_revision,
            "available": status.available,
            "weight_format": status.weight_format,
            "artifact_bytes": status.artifact_bytes,
            "relative_artifact_ref": status.relative_artifact_ref,
            "preprocessing_fingerprint": status.preprocessing_fingerprint,
            "tokenizer_fingerprint": status.tokenizer_fingerprint,
        }

    if args.command == "check-model":
        status = inspect_local_artifacts(
            storage_paths.models_dir,
            args.model_id or resolved_settings.default_model_id,
            args.revision or resolved_settings.default_model_revision,
            storage_root=storage_paths.storage_dir,
        )
        return {
            "model_identifier": status.model_identifier,
            "model_revision": status.model_revision,
            "available": status.available,
            "missing_files": status.missing_files,
            "weight_format": status.weight_format,
            "artifact_bytes": status.artifact_bytes,
            "relative_artifact_ref": status.relative_artifact_ref,
            "preprocessing_fingerprint": status.preprocessing_fingerprint,
            "tokenizer_fingerprint": status.tokenizer_fingerprint,
        }

    db = DatabaseManager(storage_paths.database_file)
    registry = EncoderRegistry(
        resolved_settings,
        storage_paths.models_dir,
        storage_paths.storage_dir,
    )
    try:
        with db.session_scope() as session:
            service = EmbeddingService(session, resolved_settings, storage_paths, registry)

            if args.command == "encode-media":
                res = service.encode_media_asset(args.media_id, force=args.force)
                return {
                    "embedding_id": res.embedding.id,
                    "media_asset_id": res.embedding.media_asset_id,
                    "model_id": res.model.id,
                    "embedding_dimension": res.embedding.embedding_dimension,
                    "reused": res.reused,
                    "inference_ms": res.inference_ms,
                    "relative_embedding_path": res.embedding.relative_embedding_path,
                    "embedding_checksum": res.embedding.embedding_checksum,
                }

            if args.command == "encode-text":
                model, outputs = service.encode_texts([args.text], truncate=args.truncate)
                out = outputs[0]
                payload: dict[str, Any] = {
                    "model_id": model.id,
                    "model_identifier": model.model_identifier,
                    "embedding_dimension": int(out.embedding.shape[0]),
                    "original_token_count": out.original_token_count,
                    "used_token_count": out.used_token_count,
                    "max_context_tokens": out.max_context_tokens,
                    "was_truncated": out.was_truncated,
                    "inference_ms": out.inference_ms,
                    "device": out.device,
                    "precision": out.precision,
                }
                if args.include_vector:
                    payload["vector"] = [float(x) for x in out.embedding.tolist()]
                return payload

            if args.command == "generate-batch":
                pipeline = BatchEmbeddingPipeline(
                    session, resolved_settings, storage_paths, registry
                )
                summary = pipeline.run(
                    dataset_id=args.dataset_id,
                    limit=args.limit,
                    batch_size=args.batch_size,
                    regenerate=args.regenerate,
                )
                return {
                    "job_id": summary.job.id,
                    "job_status": summary.job.status,
                    "model_id": summary.model.id,
                    "total_items": summary.job.total_items,
                    "processed_items": summary.job.processed_items,
                    "newly_generated": summary.newly_generated,
                    "skipped_existing": summary.skipped_existing,
                    "failed_items": summary.failed_items,
                    "errors": summary.errors,
                }

            if args.command == "inspect-embeddings":
                rows = service.list_media_embeddings(
                    args.media_id,
                    include_vector=args.include_vector,
                )
                return {
                    "media_asset_id": args.media_id,
                    "embeddings": [
                        {
                            "id": emb.id,
                            "model_id": emb.model_id,
                            "embedding_dimension": emb.embedding_dimension,
                            "dtype": emb.dtype,
                            "normalized": emb.normalized,
                            "processing_status": emb.processing_status,
                            "relative_embedding_path": emb.relative_embedding_path,
                            "embedding_checksum": emb.embedding_checksum,
                            "vector": vec,
                        }
                        for emb, vec in rows
                    ],
                }

            if args.command == "similarity":
                model, comps = service.compute_similarity(
                    query_text=args.query_text,
                    query_media_id=args.query_media_id,
                    target_texts=args.target_text,
                    target_media_ids=args.target_media_id,
                    truncate=args.truncate,
                )
                return {
                    "model_id": model.id,
                    "model_identifier": model.model_identifier,
                    "comparisons": [
                        {
                            "target": c.target_label,
                            "cosine_similarity": c.cosine_similarity,
                            "dot_product": c.dot_product,
                            "euclidean_distance": c.euclidean_distance,
                        }
                        for c in comps
                    ],
                }

            if args.command == "semantic-check":
                raw = json.loads(args.manifest.read_text(encoding="utf-8"))
                base_dir = args.manifest.resolve().parent
                pairs = [
                    AlignmentPair(
                        label=str(item["label"]),
                        image_path=(base_dir / item["image_path"]).resolve(),
                        caption=str(item["caption"]),
                    )
                    for item in raw
                ]
                encoder = registry.get_encoder(load_immediately=True)
                return run_semantic_alignment_check(encoder, pairs)

            if args.command == "benchmark":
                encoder = registry.get_encoder(load_immediately=False)
                return run_inference_benchmark(
                    encoder,
                    [p.resolve() for p in args.image],
                    args.text,
                    warmup_iterations=args.warmup,
                    timed_iterations=args.iterations,
                    batch_size=args.batch_size,
                    embeddings_dir=storage_paths.embeddings_dir,
                )

            if args.command == "verify-embeddings":
                return verify_persisted_embeddings(
                    session,
                    storage_paths,
                    model_id=args.model_id,
                    limit=args.limit,
                )

            raise ValueError(f"Unsupported command: {args.command}")
    finally:
        registry.unload_all()
        db.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint outputting formatted JSON."""
    result = run_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
