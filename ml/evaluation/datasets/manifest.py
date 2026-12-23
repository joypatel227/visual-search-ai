"""Versioned evaluation dataset manifests (JSON & JSONL) and strict integrity validation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

SplitName = Literal["dev", "val", "test"]
AnnotationOriginType = Literal[
    "human_verified",
    "curated_filename_heuristic",
    "synthetic_fixture",
]


@dataclass(frozen=True)
class EvalMediaRecord:
    """Registered evaluation media entry with checksum and provenance."""

    media_id: str
    relative_path: str
    sha256_hash: str
    media_type: Literal["image", "video"]
    source_provenance: str
    license_or_permission: str
    collection_group: str = "default"
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    split: SplitName = "dev"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalBoxAnnotation:
    """Canonical ground-truth object bounding box [x1, y1, x2, y2] in source pixels."""

    media_id: str
    class_label: str
    bbox_xyxy: tuple[float, float, float, float]
    ignore: bool = False


@dataclass(frozen=True)
class EvalIntervalAnnotation:
    """Canonical ground-truth video timestamp interval in milliseconds."""

    media_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int


@dataclass(frozen=True)
class EvalQueryRecord:
    """Versioned multimodal evaluation query with binary, graded, box, & span ground truth."""

    query_id: str
    query_text: str | None
    category: str
    split: SplitName = "dev"
    reference_media_id: str | None = None
    reference_region_id: str | None = None
    paraphrase_group: str | None = None
    relevant_media_ids: tuple[str, ...] = field(default_factory=tuple)
    graded_relevance: dict[str, float] = field(default_factory=dict)
    relevant_boxes: tuple[EvalBoxAnnotation, ...] = field(default_factory=tuple)
    relevant_intervals: tuple[EvalIntervalAnnotation, ...] = field(default_factory=tuple)
    hard_negative_media_ids: tuple[str, ...] = field(default_factory=tuple)
    exclude_class_labels: tuple[str, ...] = field(default_factory=tuple)
    positive_concepts: tuple[str, ...] = field(default_factory=tuple)
    negative_concepts: tuple[str, ...] = field(default_factory=tuple)
    is_no_match: bool = False
    media_type_filter: Literal["image", "video"] | None = None
    annotation_origin: AnnotationOriginType = "human_verified"
    annotation_notes: str = ""


@dataclass
class EvaluationDatasetManifest:
    """Top-level reproducible evaluation dataset container."""

    dataset_id: str
    version: str
    description: str
    media: list[EvalMediaRecord]
    queries: list[EvalQueryRecord]
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    split_protocol: str = "fixed_corpus_query_split"
    notes: str = ""

    def manifest_checksum(self) -> str:
        payload = json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestValidationReport:
    """Structured validation outcome with exact errors and dataset summary."""

    valid: bool
    media_count: int
    query_count: int
    no_match_query_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    manifest_checksum: str


def _parse_media(raw: dict[str, Any]) -> EvalMediaRecord:
    return EvalMediaRecord(
        media_id=str(raw["media_id"]),
        relative_path=str(raw["relative_path"]),
        sha256_hash=str(raw["sha256_hash"]),
        media_type=raw["media_type"],
        source_provenance=str(raw.get("source_provenance", "local")),
        license_or_permission=str(raw.get("license_or_permission", "local_authorized")),
        collection_group=str(raw.get("collection_group", "default")),
        width=raw.get("width"),
        height=raw.get("height"),
        duration_ms=raw.get("duration_ms"),
        split=raw.get("split", "dev"),
        metadata=dict(raw.get("metadata", {})),
    )


def _parse_query(raw: dict[str, Any]) -> EvalQueryRecord:
    boxes = tuple(
        EvalBoxAnnotation(
            media_id=str(b["media_id"]),
            class_label=str(b["class_label"]),
            bbox_xyxy=tuple(float(v) for v in b["bbox_xyxy"]),  # type: ignore[arg-type]
            ignore=bool(b.get("ignore", False)),
        )
        for b in raw.get("relevant_boxes", ())
    )
    intervals = tuple(
        EvalIntervalAnnotation(
            media_id=str(iv["media_id"]),
            start_timestamp_ms=int(iv["start_timestamp_ms"]),
            end_timestamp_ms=int(iv["end_timestamp_ms"]),
        )
        for iv in raw.get("relevant_intervals", ())
    )
    return EvalQueryRecord(
        query_id=str(raw["query_id"]),
        query_text=raw.get("query_text"),
        category=str(raw.get("category", "general")),
        split=raw.get("split", "dev"),
        reference_media_id=raw.get("reference_media_id"),
        reference_region_id=raw.get("reference_region_id"),
        paraphrase_group=raw.get("paraphrase_group"),
        relevant_media_ids=tuple(str(m) for m in raw.get("relevant_media_ids", ())),
        graded_relevance={
            str(k): float(v) for k, v in dict(raw.get("graded_relevance", {})).items()
        },
        relevant_boxes=boxes,
        relevant_intervals=intervals,
        hard_negative_media_ids=tuple(str(m) for m in raw.get("hard_negative_media_ids", ())),
        exclude_class_labels=tuple(str(c) for c in raw.get("exclude_class_labels", ())),
        positive_concepts=tuple(str(c) for c in raw.get("positive_concepts", ())),
        negative_concepts=tuple(str(c) for c in raw.get("negative_concepts", ())),
        is_no_match=bool(raw.get("is_no_match", False)),
        media_type_filter=raw.get("media_type_filter"),
        annotation_origin=raw.get("annotation_origin", "human_verified"),
        annotation_notes=str(raw.get("annotation_notes", "")),
    )


def save_manifest(manifest: EvaluationDatasetManifest, path: Path) -> Path:
    """Persist manifest either as formatted JSON or typed-record JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".jsonl":
        lines: list[str] = [
            json.dumps(
                {
                    "record_type": "header",
                    "dataset_id": manifest.dataset_id,
                    "version": manifest.version,
                    "description": manifest.description,
                    "created_at_utc": manifest.created_at_utc,
                    "split_protocol": manifest.split_protocol,
                    "notes": manifest.notes,
                },
                ensure_ascii=True,
            )
        ]
        for m in manifest.media:
            lines.append(json.dumps({"record_type": "media", **asdict(m)}, ensure_ascii=True))
        for q in manifest.queries:
            lines.append(json.dumps({"record_type": "query", **asdict(q)}, ensure_ascii=True))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        path.write_text(json.dumps(asdict(manifest), indent=2, ensure_ascii=True), encoding="utf-8")
    return path


def load_manifest(path: Path) -> EvaluationDatasetManifest:
    """Load evaluation manifest cleanly from `.json` or `.jsonl`."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation manifest does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        header: dict[str, Any] = {}
        media: list[EvalMediaRecord] = []
        queries: list[EvalQueryRecord] = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            rtype = obj.get("record_type")
            if rtype == "header":
                header = obj
            elif rtype == "media":
                media.append(_parse_media(obj))
            elif rtype == "query":
                queries.append(_parse_query(obj))
            else:
                raise ValueError(f"Invalid record_type '{rtype}' on line {idx} of {path}.")
        if not header:
            raise ValueError(f"JSONL manifest {path} is missing a 'header' record.")
        return EvaluationDatasetManifest(
            dataset_id=str(header["dataset_id"]),
            version=str(header["version"]),
            description=str(header.get("description", "")),
            media=media,
            queries=queries,
            created_at_utc=str(header.get("created_at_utc", datetime.now(UTC).isoformat())),
            split_protocol=str(header.get("split_protocol", "fixed_corpus_query_split")),
            notes=str(header.get("notes", "")),
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvaluationDatasetManifest(
        dataset_id=str(raw["dataset_id"]),
        version=str(raw["version"]),
        description=str(raw.get("description", "")),
        media=[_parse_media(m) for m in raw.get("media", ())],
        queries=[_parse_query(q) for q in raw.get("queries", ())],
        created_at_utc=str(raw.get("created_at_utc", datetime.now(UTC).isoformat())),
        split_protocol=str(raw.get("split_protocol", "fixed_corpus_query_split")),
        notes=str(raw.get("notes", "")),
    )


def validate_manifest(
    manifest: EvaluationDatasetManifest,
    *,
    media_root: Path | None = None,
    verify_files_exist: bool = False,
    verify_checksums: bool = False,
) -> ManifestValidationReport:
    """Validate ID uniqueness, file existence, checksums, boxes, spans, and judgment logic."""
    errors: list[str] = []
    warnings: list[str] = []

    media_by_id: dict[str, EvalMediaRecord] = {}
    for m in manifest.media:
        if not m.media_id.strip():
            errors.append("Media entry has empty media_id.")
            continue
        if m.media_id in media_by_id:
            errors.append(f"Duplicate media_id '{m.media_id}'.")
            continue
        media_by_id[m.media_id] = m

        if not m.sha256_hash or len(m.sha256_hash) != 64:
            errors.append(f"Media '{m.media_id}' has invalid sha256_hash length.")

        if m.width is not None and m.width < 1:
            errors.append(f"Media '{m.media_id}' has non-positive width ({m.width}).")
        if m.height is not None and m.height < 1:
            errors.append(f"Media '{m.media_id}' has non-positive height ({m.height}).")
        if m.duration_ms is not None and m.duration_ms <= 0:
            errors.append(f"Media '{m.media_id}' has non-positive duration_ms ({m.duration_ms}).")

        rel = Path(m.relative_path)
        if rel.is_absolute() or ".." in rel.parts:
            errors.append(f"Media '{m.media_id}' uses unsafe relative_path '{m.relative_path}'.")
        elif media_root is not None and (verify_files_exist or verify_checksums):
            resolved = (media_root / rel).resolve()
            if not resolved.is_relative_to(media_root.resolve()):
                errors.append(f"Media '{m.media_id}' path escapes media_root.")
            elif not resolved.is_file():
                errors.append(f"Media '{m.media_id}' missing on disk: {m.relative_path}.")
            elif verify_checksums:
                actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
                if actual_sha != m.sha256_hash.lower():
                    errors.append(
                        f"Checksum mismatch for media '{m.media_id}': "
                        f"expected {m.sha256_hash}, got {actual_sha}."
                    )

    seen_qids: set[str] = set()
    for q in manifest.queries:
        if not q.query_id.strip():
            errors.append("Query entry has empty query_id.")
            continue
        if q.query_id in seen_qids:
            errors.append(f"Duplicate query_id '{q.query_id}'.")
            continue
        seen_qids.add(q.query_id)

        if not (q.query_text and q.query_text.strip()) and not (
            q.reference_media_id or q.reference_region_id
        ):
            errors.append(f"Query '{q.query_id}' lacks query_text and visual reference.")

        if q.reference_media_id and q.reference_media_id not in media_by_id:
            errors.append(
                f"Query '{q.query_id}' references unknown media_id '{q.reference_media_id}'."
            )

        rel_set = set(q.relevant_media_ids) | set(q.graded_relevance.keys())
        hn_set = set(q.hard_negative_media_ids)

        for mid in rel_set | hn_set:
            if mid not in media_by_id:
                errors.append(f"Query '{q.query_id}' references unknown media_id '{mid}'.")

        overlap = rel_set & hn_set
        if overlap:
            errors.append(
                f"Query '{q.query_id}' has conflicting media in both relevant and hard_negative: "
                f"{sorted(overlap)}."
            )

        if q.is_no_match and (rel_set or q.relevant_boxes or q.relevant_intervals):
            errors.append(
                f"No-match query '{q.query_id}' must not define positive relevant targets."
            )
        if not q.is_no_match and not (rel_set or q.relevant_boxes or q.relevant_intervals):
            warnings.append(
                f"Positive query '{q.query_id}' has zero relevant annotations; will behave as "
                "unlabeled unless marked is_no_match=true."
            )

        for mid, gval in q.graded_relevance.items():
            if not math.isfinite(gval) or gval < 0.0:
                errors.append(f"Query '{q.query_id}' has invalid graded_relevance '{mid}: {gval}'.")

        for b in q.relevant_boxes:
            if b.media_id not in media_by_id:
                errors.append(f"Box on query '{q.query_id}' references unknown '{b.media_id}'.")
            if len(b.bbox_xyxy) != 4:
                errors.append(f"Box on query '{q.query_id}' must have 4 coordinates.")
                continue
            x1, y1, x2, y2 = b.bbox_xyxy
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                errors.append(f"Non-finite box coordinate on query '{q.query_id}'.")
            elif x1 < 0.0 or y1 < 0.0 or x2 <= x1 or y2 <= y1:
                errors.append(f"Invalid bounding box coordinates {b.bbox_xyxy} on '{q.query_id}'.")
            elif b.media_id in media_by_id:
                mr = media_by_id[b.media_id]
                if mr.width and x2 > float(mr.width) + 1.0:
                    errors.append(f"Box x2={x2} exceeds width={mr.width} on media '{b.media_id}'.")
                if mr.height and y2 > float(mr.height) + 1.0:
                    errors.append(
                        f"Box y2={y2} exceeds height={mr.height} on media '{b.media_id}'."
                    )

        for iv in q.relevant_intervals:
            if iv.media_id not in media_by_id:
                errors.append(
                    f"Interval on query '{q.query_id}' references unknown '{iv.media_id}'."
                )
            if iv.start_timestamp_ms < 0 or iv.end_timestamp_ms <= iv.start_timestamp_ms:
                errors.append(
                    f"Invalid timestamp interval [{iv.start_timestamp_ms}, {iv.end_timestamp_ms}] "
                    f"on query '{q.query_id}'."
                )
            elif iv.media_id in media_by_id:
                mr = media_by_id[iv.media_id]
                if mr.duration_ms is not None and iv.end_timestamp_ms > mr.duration_ms + 500:
                    errors.append(
                        f"Interval end {iv.end_timestamp_ms}ms exceeds duration {mr.duration_ms}ms "
                        f"on '{iv.media_id}'."
                    )

    return ManifestValidationReport(
        valid=len(errors) == 0,
        media_count=len(media_by_id),
        query_count=len(seen_qids),
        no_match_query_count=sum(1 for q in manifest.queries if q.is_no_match),
        errors=tuple(errors),
        warnings=tuple(warnings),
        manifest_checksum=manifest.manifest_checksum(),
    )


def generate_annotation_template(
    *,
    source_dir: Path,
    dataset_id: str,
    version: str = "0.1.0-template",
    source_provenance: str = "local_workspace",
    license_or_permission: str = "local_authorized_unreviewed",
    max_media: int = 200,
) -> EvaluationDatasetManifest:
    """Scan local media directory cleanly into an unannotated manifest template for human review."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    vid_exts = {".mp4", ".mov", ".webm", ".mkv"}

    seen_sha: set[str] = set()
    records: list[EvalMediaRecord] = []

    for fp in sorted(source_dir.rglob("*")):
        if not fp.is_file():
            continue
        ext = fp.suffix.lower()
        if ext not in img_exts and ext not in vid_exts:
            continue

        raw_bytes = fp.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in seen_sha:
            continue

        width: int | None = None
        height: int | None = None
        if ext in img_exts:
            try:
                with Image.open(fp) as im:
                    im.verify()
                with Image.open(fp) as im2:
                    width, height = im2.size
            except (UnidentifiedImageError, OSError, ValueError):
                continue

        seen_sha.add(sha)
        rel = fp.relative_to(source_dir).as_posix()
        col_group = fp.parent.relative_to(source_dir).as_posix() or "root"
        m_id = f"m_{len(records) + 1:04d}_{sha[:8]}"
        records.append(
            EvalMediaRecord(
                media_id=m_id,
                relative_path=rel,
                sha256_hash=sha,
                media_type="image" if ext in img_exts else "video",
                source_provenance=source_provenance,
                license_or_permission=license_or_permission,
                collection_group=col_group,
                width=width,
                height=height,
                split="dev",
            )
        )
        if len(records) >= max_media:
            break

    template_queries = []
    if records:
        first_img = next((r for r in records if r.media_type == "image"), records[0])
        template_queries.append(
            EvalQueryRecord(
                query_id="TEMPLATE_Q_0001",
                query_text="REPLACE_WITH_HUMAN_WRITTEN_SEARCH_QUERY",
                category="semantic_natural_language",
                split="dev",
                paraphrase_group="pg_0001",
                relevant_media_ids=(first_img.media_id,),
                graded_relevance={first_img.media_id: 2.0},
                hard_negative_media_ids=(),
                is_no_match=False,
                annotation_origin="human_verified",
                annotation_notes="Template entry: replace query_text and judgments before use.",
            )
        )
        template_queries.append(
            EvalQueryRecord(
                query_id="TEMPLATE_NO_MATCH_0001",
                query_text="REPLACE_WITH_OUT_OF_COLLECTION_NEGATIVE_QUERY",
                category="no_match_ood",
                split="val",
                paraphrase_group="pg_nomatch_0001",
                relevant_media_ids=(),
                is_no_match=True,
                annotation_origin="human_verified",
                annotation_notes="No-match OOD template entry for threshold validation.",
            )
        )

    return EvaluationDatasetManifest(
        dataset_id=dataset_id,
        version=version,
        description=(
            f"Human annotation template scanned from '{source_dir.name}' "
            f"({len(records)} deduplicated local files). Replace placeholder queries manually."
        ),
        media=records,
        queries=template_queries,
        split_protocol="unseen_media_split",
        notes="Generated automatically without fabricating human relevance judgments.",
    )
