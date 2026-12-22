"""Local CLI commands for dataset ingestion, statistics, failures, and verification."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import initialize_storage
from backend.app.database.session import DatabaseManager
from backend.app.modules.media.repository import MediaRepository
from pipelines.ingestion.dataset_service import DatasetIngestionService


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for local dataset and media operations."""
    parser = argparse.ArgumentParser(
        prog="vsa-ingest",
        description="Local dataset ingestion, statistics, and media integrity CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ingest-folder
    folder_cmd = subparsers.add_parser(
        "ingest-folder",
        help="Ingest images from a local directory into a registered dataset.",
    )
    folder_cmd.add_argument("--dataset-name", required=True, help="Dataset name")
    folder_cmd.add_argument("--path", required=True, type=Path, help="Local image directory")
    folder_cmd.add_argument(
        "--split",
        default="unspecified",
        choices=["train", "validation", "test", "unspecified"],
        help="Dataset split assigned to ingested images",
    )
    folder_cmd.add_argument("--max-samples", type=int, default=None, help="Maximum files to ingest")
    folder_cmd.add_argument(
        "--no-recursive",
        action="store_true",
        help="Disable recursive directory traversal",
    )
    folder_cmd.add_argument("--description", default="", help="Optional dataset description")
    folder_cmd.add_argument("--source", default="local_folder", help="Dataset source label")

    # ingest-manifest
    manifest_cmd = subparsers.add_parser(
        "ingest-manifest",
        help="Ingest images, splits, and captions from a JSON or JSONL manifest.",
    )
    manifest_cmd.add_argument("--dataset-name", required=True, help="Dataset name")
    manifest_cmd.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to .json or .jsonl caption manifest",
    )
    manifest_cmd.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum manifest entries to ingest",
    )
    manifest_cmd.add_argument("--description", default="", help="Optional dataset description")
    manifest_cmd.add_argument("--source", default="caption_manifest", help="Dataset source label")
    manifest_cmd.add_argument("--source-version", default=None, help="Dataset version")
    manifest_cmd.add_argument("--license", default=None, help="Dataset license information")

    # stats
    stats_cmd = subparsers.add_parser(
        "stats",
        help="Display actual computed media and dataset statistics.",
    )
    stats_cmd.add_argument("--dataset-id", default=None, help="Dataset UUID")
    stats_cmd.add_argument("--dataset-name", default=None, help="Dataset name")

    # failures
    fail_cmd = subparsers.add_parser(
        "failures",
        help="Report failed media records and ingestion jobs with errors.",
    )
    fail_cmd.add_argument("--job-id", default=None, help="Specific processing job UUID")
    fail_cmd.add_argument("--limit", type=int, default=20, help="Maximum items to report")

    # verify
    verify_cmd = subparsers.add_parser(
        "verify",
        help="Verify stored media files on disk against SHA-256 hashes and Pillow decoding.",
    )
    verify_cmd.add_argument("--dataset-id", default=None, help="Optional dataset UUID scope")
    verify_cmd.add_argument("--limit", type=int, default=None, help="Maximum assets to verify")

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a CLI command and return a structured result dictionary."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    resolved_settings = settings or get_settings()
    storage_paths = initialize_storage(resolved_settings)
    db = DatabaseManager(storage_paths.database_file)

    try:
        with db.session_scope() as session:
            service = DatasetIngestionService(session, resolved_settings, storage_paths)
            repo = MediaRepository(session)

            if args.command == "ingest-folder":
                dataset = service.get_or_create_dataset(
                    name=args.dataset_name,
                    description=args.description,
                    source=args.source,
                    dataset_type="local_folder",
                )
                summary = service.ingest_local_folder(
                    dataset_id=dataset.id,
                    folder_path=args.path,
                    split=args.split,
                    max_samples=args.max_samples,
                    recursive=not args.no_recursive,
                )
                return {
                    "dataset_id": dataset.id,
                    "dataset_name": dataset.name,
                    "job_id": summary.job.id,
                    "job_status": summary.job.status,
                    "total_items": summary.job.total_items,
                    "processed_items": summary.job.processed_items,
                    "successful_items": summary.job.successful_items,
                    "failed_items": summary.job.failed_items,
                    "skipped_items": summary.job.skipped_items,
                    "new_assets_created": summary.new_assets_created,
                    "duplicate_assets_reused": summary.duplicate_assets_reused,
                    "memberships_created": summary.memberships_created,
                    "errors": summary.errors,
                }

            if args.command == "ingest-manifest":
                dataset = service.get_or_create_dataset(
                    name=args.dataset_name,
                    description=args.description,
                    source=args.source,
                    source_version=args.source_version,
                    license_information=args.license,
                    dataset_type="caption_manifest",
                )
                summary = service.ingest_caption_manifest(
                    dataset_id=dataset.id,
                    manifest_path=args.manifest,
                    max_samples=args.max_samples,
                )
                return {
                    "dataset_id": dataset.id,
                    "dataset_name": dataset.name,
                    "job_id": summary.job.id,
                    "job_status": summary.job.status,
                    "total_items": summary.job.total_items,
                    "processed_items": summary.job.processed_items,
                    "successful_items": summary.job.successful_items,
                    "failed_items": summary.job.failed_items,
                    "skipped_items": summary.job.skipped_items,
                    "new_assets_created": summary.new_assets_created,
                    "duplicate_assets_reused": summary.duplicate_assets_reused,
                    "memberships_created": summary.memberships_created,
                    "captions_added": summary.captions_added,
                    "errors": summary.errors,
                }

            if args.command == "stats":
                target_dataset_id = args.dataset_id
                if target_dataset_id is None and args.dataset_name is not None:
                    ds = repo.get_dataset_by_name(args.dataset_name)
                    if ds is None:
                        raise ValueError(f"Dataset '{args.dataset_name}' not found.")
                    target_dataset_id = ds.id
                return repo.compute_statistics(dataset_id=target_dataset_id)

            if args.command == "failures":
                return service.get_failed_records(
                    job_id=args.job_id,
                    limit=args.limit,
                )

            if args.command == "verify":
                verify_res = service.verify_media_integrity(
                    dataset_id=args.dataset_id,
                    limit=args.limit,
                )
                return {
                    "job_id": verify_res.job.id,
                    "job_status": verify_res.job.status,
                    "total_items": verify_res.job.total_items,
                    "verified_ok": verify_res.verified_ok,
                    "failed_items": verify_res.job.failed_items,
                    "failed_assets": verify_res.failed_assets,
                }

            raise ValueError(f"Unsupported command: {args.command}")
    finally:
        db.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing structured JSON output."""
    result = run_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

