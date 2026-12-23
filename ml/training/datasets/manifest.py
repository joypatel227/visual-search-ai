"""Versioned Phase 10 training manifests, pair preparation, mining hygiene, & unseen splits."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

from ml.evaluation.datasets.splits import compute_tiny_visual_signature

AnnotationStatusType = Literal["human_verified", "auto_candidate", "synthetic_fixture"]
TrainingSplitName = Literal["train", "val", "test", "unspecified"]


def normalize_caption(text: str) -> str:
    """Normalize whitespace cleanly without altering semantic case/punctuation tokens harshly."""
    return " ".join(text.strip().split())


@dataclass(frozen=True)
class TrainingSampleRecord:
    """Reproducible training sample binding media asset, positive/negative texts, & groups."""

    sample_id: str
    image_id: str
    relative_image_path: str
    image_sha256: str
    positive_caption: str
    region_id: str | None = None
    alternative_positive_captions: tuple[str, ...] = field(default_factory=tuple)
    negative_captions: tuple[str, ...] = field(default_factory=tuple)
    hard_negative_image_ids: tuple[str, ...] = field(default_factory=tuple)
    hard_negative_captions: tuple[str, ...] = field(default_factory=tuple)
    object_annotations: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    relevance_grade: float = 1.0
    source_provenance: str = "local_workspace"
    annotation_status: AnnotationStatusType = "human_verified"
    split: TrainingSplitName = "train"
    duplicate_group: str = ""
    semantic_group: str = ""
    source_collection: str = "default"
    usage_permission: str = "local_authorized"


@dataclass
class TrainingDatasetManifest:
    """Top-level Phase 10 training dataset manifest with deterministic fingerprinting."""

    dataset_id: str
    version: str
    description: str
    samples: list[TrainingSampleRecord]
    split_protocol: str = "unseen_media_split"
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    notes: str = ""

    def dataset_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "dataset_id": self.dataset_id,
                "version": self.version,
                "split_protocol": self.split_protocol,
                "samples": [asdict(s) for s in self.samples],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparedTrainingPair:
    """Expanded image-caption pair emitted from verified multi-positive sample records."""

    pair_id: str
    sample_id: str
    image_id: str
    image_sha256: str
    caption: str
    semantic_group: str
    duplicate_group: str
    split: TrainingSplitName
    relevance_grade: float
    hard_negative_image_ids: tuple[str, ...]
    negative_captions: tuple[str, ...]


@dataclass(frozen=True)
class TrainingManifestValidationReport:
    """Structured integrity audit of a training dataset manifest."""

    valid: bool
    sample_count: int
    unique_image_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    dataset_fingerprint: str


def _parse_sample(raw: dict[str, Any]) -> TrainingSampleRecord:
    return TrainingSampleRecord(
        sample_id=str(raw["sample_id"]),
        image_id=str(raw["image_id"]),
        region_id=raw.get("region_id"),
        relative_image_path=str(raw["relative_image_path"]),
        image_sha256=str(raw["image_sha256"]),
        positive_caption=normalize_caption(str(raw["positive_caption"])),
        alternative_positive_captions=tuple(
            normalize_caption(str(c))
            for c in raw.get("alternative_positive_captions", ())
            if str(c).strip()
        ),
        negative_captions=tuple(
            normalize_caption(str(c)) for c in raw.get("negative_captions", ()) if str(c).strip()
        ),
        hard_negative_image_ids=tuple(str(x) for x in raw.get("hard_negative_image_ids", ())),
        hard_negative_captions=tuple(
            normalize_caption(str(c))
            for c in raw.get("hard_negative_captions", ())
            if str(c).strip()
        ),
        object_annotations=tuple(dict(o) for o in raw.get("object_annotations", ())),
        relevance_grade=float(raw.get("relevance_grade", 1.0)),
        source_provenance=str(raw.get("source_provenance", "local_workspace")),
        annotation_status=raw.get("annotation_status", "human_verified"),
        split=raw.get("split", "train"),
        duplicate_group=str(raw.get("duplicate_group", "")),
        semantic_group=str(raw.get("semantic_group", "")),
        source_collection=str(raw.get("source_collection", "default")),
        usage_permission=str(raw.get("usage_permission", "local_authorized")),
    )


def save_training_manifest(manifest: TrainingDatasetManifest, path: Path) -> Path:
    """Persist training manifest cleanly as formatted JSON or JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".jsonl":
        lines = [
            json.dumps(
                {
                    "record_type": "header",
                    "dataset_id": manifest.dataset_id,
                    "version": manifest.version,
                    "description": manifest.description,
                    "split_protocol": manifest.split_protocol,
                    "created_at_utc": manifest.created_at_utc,
                    "notes": manifest.notes,
                },
                ensure_ascii=True,
            )
        ]
        for s in manifest.samples:
            lines.append(json.dumps({"record_type": "sample", **asdict(s)}, ensure_ascii=True))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        path.write_text(json.dumps(asdict(manifest), indent=2, ensure_ascii=True), encoding="utf-8")
    return path


def load_training_manifest(path: Path) -> TrainingDatasetManifest:
    """Load training manifest from `.json` or `.jsonl`."""
    if not path.is_file():
        raise FileNotFoundError(f"Training manifest does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        header: dict[str, Any] = {}
        samples: list[TrainingSampleRecord] = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            st = line.strip()
            if not st:
                continue
            obj = json.loads(st)
            rtype = obj.get("record_type")
            if rtype == "header":
                header = obj
            elif rtype == "sample":
                samples.append(_parse_sample(obj))
            else:
                raise ValueError(f"Invalid record_type '{rtype}' on line {idx} of {path}.")
        if not header:
            raise ValueError(f"Missing header record in JSONL manifest {path}.")
        return TrainingDatasetManifest(
            dataset_id=str(header["dataset_id"]),
            version=str(header["version"]),
            description=str(header.get("description", "")),
            samples=samples,
            split_protocol=str(header.get("split_protocol", "unseen_media_split")),
            created_at_utc=str(header.get("created_at_utc", datetime.now(UTC).isoformat())),
            notes=str(header.get("notes", "")),
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    return TrainingDatasetManifest(
        dataset_id=str(raw["dataset_id"]),
        version=str(raw["version"]),
        description=str(raw.get("description", "")),
        samples=[_parse_sample(s) for s in raw.get("samples", ())],
        split_protocol=str(raw.get("split_protocol", "unseen_media_split")),
        created_at_utc=str(raw.get("created_at_utc", datetime.now(UTC).isoformat())),
        notes=str(raw.get("notes", "")),
    )


def validate_training_manifest(
    manifest: TrainingDatasetManifest,
    *,
    media_root: Path | None = None,
    verify_files_exist: bool = False,
    verify_checksums: bool = False,
) -> TrainingManifestValidationReport:
    """Validate sample IDs, paths, checksums, captions, hard negatives, & provenance."""
    errors: list[str] = []
    warnings: list[str] = []
    seen_sids: set[str] = set()
    img_ids = {s.image_id for s in manifest.samples}
    valid_statuses = {"human_verified", "auto_candidate", "synthetic_fixture"}

    for s in manifest.samples:
        if not s.sample_id.strip():
            errors.append("Training sample has empty sample_id.")
            continue
        if s.sample_id in seen_sids:
            errors.append(f"Duplicate sample_id '{s.sample_id}'.")
            continue
        seen_sids.add(s.sample_id)

        if not s.image_sha256 or len(s.image_sha256) != 64:
            errors.append(f"Sample '{s.sample_id}' has invalid image_sha256.")
        if not s.positive_caption.strip():
            errors.append(f"Sample '{s.sample_id}' has empty positive_caption.")
        if s.annotation_status not in valid_statuses:
            errors.append(
                f"Sample '{s.sample_id}' uses disallowed annotation_status '{s.annotation_status}'."
            )
        if not math.isfinite(s.relevance_grade) or s.relevance_grade < 0.0:
            errors.append(
                f"Sample '{s.sample_id}' has invalid relevance_grade ({s.relevance_grade})."
            )
        if s.image_id in s.hard_negative_image_ids:
            errors.append(
                f"Sample '{s.sample_id}' lists its own image_id '{s.image_id}' as hard negative."
            )
        for hn_id in s.hard_negative_image_ids:
            if hn_id not in img_ids:
                warnings.append(
                    f"Sample '{s.sample_id}' references hard_negative_image_id '{hn_id}' "
                    "not present in manifest sample pool."
                )
        if normalize_caption(s.positive_caption).lower() in {
            c.lower() for c in s.negative_captions
        }:
            errors.append(
                f"Sample '{s.sample_id}' lists positive_caption inside negative_captions."
            )

        rel = Path(s.relative_image_path)
        if rel.is_absolute() or ".." in rel.parts:
            errors.append(
                f"Sample '{s.sample_id}' uses unsafe relative_image_path '{s.relative_image_path}'."
            )
        elif media_root is not None and (verify_files_exist or verify_checksums):
            resolved = (media_root / rel).resolve()
            if not resolved.is_relative_to(media_root.resolve()):
                errors.append(f"Sample '{s.sample_id}' image path escapes media_root.")
            elif not resolved.is_file():
                errors.append(f"Sample '{s.sample_id}' missing image on disk: {rel.as_posix()}.")
            elif verify_checksums:
                actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
                if actual_sha != s.image_sha256.lower():
                    errors.append(
                        f"Checksum mismatch on '{s.sample_id}': "
                        f"expected {s.image_sha256}, got {actual_sha}."
                    )

    if any(s.annotation_status == "auto_candidate" for s in manifest.samples):
        warnings.append(
            "Manifest contains unreviewed auto_candidate annotations; manual verification required."
        )

    return TrainingManifestValidationReport(
        valid=len(errors) == 0,
        sample_count=len(seen_sids),
        unique_image_count=len(img_ids),
        errors=tuple(errors),
        warnings=tuple(warnings),
        dataset_fingerprint=manifest.dataset_fingerprint(),
    )


def prepare_training_pairs(
    manifest: TrainingDatasetManifest,
    *,
    splits: set[str] | None = None,
    include_auto_candidates: bool = False,
) -> list[PreparedTrainingPair]:
    """Expand multi-positive captions into deduplicated normalized image-text pairs."""
    pairs: list[PreparedTrainingPair] = []
    seen_img_cap: set[tuple[str, str]] = set()
    allowed_statuses = {"human_verified", "synthetic_fixture"}
    if include_auto_candidates:
        allowed_statuses.add("auto_candidate")

    for s in manifest.samples:
        if splits is not None and s.split not in splits:
            continue
        if s.annotation_status not in allowed_statuses:
            continue
        if "REPLACE_WITH_HUMAN" in s.positive_caption:
            continue
        captions = [s.positive_caption, *s.alternative_positive_captions]
        for idx, raw_cap in enumerate(captions):
            cap = normalize_caption(raw_cap)
            if not cap:
                continue
            key = (s.image_sha256, cap.lower())
            if key in seen_img_cap:
                continue
            seen_img_cap.add(key)
            pairs.append(
                PreparedTrainingPair(
                    pair_id=f"{s.sample_id}_p{idx}",
                    sample_id=s.sample_id,
                    image_id=s.image_id,
                    image_sha256=s.image_sha256,
                    caption=cap,
                    semantic_group=s.semantic_group or s.image_id,
                    duplicate_group=s.duplicate_group or s.image_sha256,
                    split=s.split,
                    relevance_grade=s.relevance_grade,
                    hard_negative_image_ids=s.hard_negative_image_ids,
                    negative_captions=s.negative_captions,
                )
            )
    return pairs


def _uf_groups(
    samples: list[TrainingSampleRecord],
    *,
    media_root: Path | None = None,
    near_dup_threshold: float = 0.985,
) -> list[list[TrainingSampleRecord]]:
    parent = {s.sample_id: s.sample_id for s in samples}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_sha: dict[str, list[str]] = {}
    by_dup: dict[str, list[str]] = {}
    by_sem: dict[str, list[str]] = {}
    by_col: dict[str, list[str]] = {}
    by_img: dict[str, list[str]] = {}

    for s in samples:
        by_sha.setdefault(s.image_sha256, []).append(s.sample_id)
        by_img.setdefault(s.image_id, []).append(s.sample_id)
        if s.duplicate_group:
            by_dup.setdefault(s.duplicate_group, []).append(s.sample_id)
        if s.semantic_group:
            by_sem.setdefault(s.semantic_group, []).append(s.sample_id)
        if s.source_collection and s.source_collection != "default":
            by_col.setdefault(s.source_collection, []).append(s.sample_id)

    for grp in [
        *by_sha.values(),
        *by_dup.values(),
        *by_sem.values(),
        *by_col.values(),
        *by_img.values(),
    ]:
        if len(grp) >= 2:
            for other in grp[1:]:
                union(grp[0], other)

    if media_root is not None:
        sigs: list[tuple[str, Any]] = []
        for s in samples:
            fp = media_root / s.relative_image_path
            if fp.is_file():
                sig = compute_tiny_visual_signature(fp)
                if sig is not None:
                    sigs.append((s.sample_id, sig))
        import numpy as np

        for i in range(len(sigs)):
            sa, va = sigs[i]
            for j in range(i + 1, len(sigs)):
                sb, vb = sigs[j]
                if float(np.dot(va, vb)) >= near_dup_threshold:
                    union(sa, sb)

    clusters: dict[str, list[TrainingSampleRecord]] = {}
    for s in samples:
        clusters.setdefault(find(s.sample_id), []).append(s)
    return list(clusters.values())


def create_unseen_media_training_splits(
    manifest: TrainingDatasetManifest,
    *,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
    media_root: Path | None = None,
) -> TrainingDatasetManifest:
    """Partition training samples cleanly by connected duplicate, collection, & semantic groups."""
    if len(manifest.samples) < 3:
        return manifest
    clusters = _uf_groups(manifest.samples, media_root=media_root)
    clusters.sort(key=lambda g: sorted(s.sample_id for s in g)[0])
    rng = random.Random(seed)
    rng.shuffle(clusters)

    split_names: list[TrainingSplitName] = ["train", "val", "test"]
    split_counts: dict[TrainingSplitName, int] = {"train": 0, "val": 0, "test": 0}
    total = len(manifest.samples)
    targets = {
        "train": ratios[0] * total,
        "val": ratios[0] * total,
        "test": ratios[2] * total,
    }
    targets["val"] = ratios[1] * total

    assign_map: dict[str, TrainingSplitName] = {}
    # Ensure at least one group hits test and val if >= 3 groups exist
    if len(clusters) >= 3:
        for sp_idx, grp in enumerate(clusters[:3]):
            sp = split_names[sp_idx]
            for s in grp:
                assign_map[s.sample_id] = sp
            split_counts[sp] += len(grp)
        remaining = clusters[3:]
    else:
        remaining = clusters

    for grp in remaining:
        best_sp = max(
            split_names,
            key=lambda sp: (targets[sp] - split_counts[sp], -split_counts[sp]),
        )
        for s in grp:
            assign_map[s.sample_id] = best_sp
        split_counts[best_sp] += len(grp)

    split_by_img = {s.image_id: assign_map[s.sample_id] for s in manifest.samples}
    new_samples = [
        replace(
            s,
            split=assign_map[s.sample_id],
            hard_negative_image_ids=tuple(
                hn
                for hn in s.hard_negative_image_ids
                if split_by_img.get(hn) == assign_map[s.sample_id]
            ),
        )
        for s in manifest.samples
    ]
    return replace(manifest, samples=new_samples, split_protocol="unseen_media_split")


def validate_training_split_leakage(
    manifest: TrainingDatasetManifest,
    *,
    media_root: Path | None = None,
) -> tuple[bool, list[str]]:
    """Audit splits for SHA-256, near-dup, semantic/collection group, & hard-negative leakage."""
    issues: list[str] = []
    sha_splits: dict[str, set[str]] = {}
    img_splits: dict[str, set[str]] = {}
    dup_splits: dict[str, set[str]] = {}
    sem_splits: dict[str, set[str]] = {}
    col_splits: dict[str, set[str]] = {}

    split_of_image: dict[str, str] = {}
    for s in manifest.samples:
        split_of_image[s.image_id] = s.split
        sha_splits.setdefault(s.image_sha256, set()).add(s.split)
        img_splits.setdefault(s.image_id, set()).add(s.split)
        if s.duplicate_group:
            dup_splits.setdefault(s.duplicate_group, set()).add(s.split)
        if s.semantic_group:
            sem_splits.setdefault(s.semantic_group, set()).add(s.split)
        if s.source_collection and s.source_collection != "default":
            col_splits.setdefault(s.source_collection, set()).add(s.split)

    for label, mapping in (
        ("SHA-256", sha_splits),
        ("image_id", img_splits),
        ("duplicate_group", dup_splits),
        ("semantic_group", sem_splits),
        ("source_collection", col_splits),
    ):
        for key, sps in sorted(mapping.items()):
            if len(sps) > 1:
                issues.append(f"Leakage: {label} '{key[:16]}' spans splits {sorted(sps)}.")

    # Ensure no split references another split's image as a hard negative (e.g. test into train)
    for s in manifest.samples:
        for hn in s.hard_negative_image_ids:
            hn_sp = split_of_image.get(hn)
            if hn_sp is not None and hn_sp != s.split:
                issues.append(
                    f"Hard-negative leakage: {s.split} sample '{s.sample_id}' references "
                    f"{hn_sp} image '{hn}'."
                )

    if media_root is not None:
        import numpy as np

        sigs: list[tuple[TrainingSampleRecord, Any]] = []
        for s in manifest.samples:
            fp = media_root / s.relative_image_path
            if fp.is_file():
                sig = compute_tiny_visual_signature(fp)
                if sig is not None:
                    sigs.append((s, sig))
        for i in range(len(sigs)):
            sa, va = sigs[i]
            for j in range(i + 1, len(sigs)):
                sb, vb = sigs[j]
                if sa.split != sb.split and float(np.dot(va, vb)) >= 0.985:
                    issues.append(
                        f"Near-duplicate visual leakage: '{sa.sample_id}' ({sa.split}) and "
                        f"'{sb.sample_id}' ({sb.split})."
                    )

    return len(issues) == 0, issues


def compute_training_dataset_stats(
    manifest: TrainingDatasetManifest,
    *,
    media_root: Path | None = None,
) -> dict[str, Any]:
    """Summarize training dataset readiness dimensions cleanly without fabricating counts."""
    val_rep = validate_training_manifest(manifest, media_root=media_root)
    leak_ok, leak_issues = validate_training_split_leakage(manifest, media_root=media_root)
    splits: dict[str, int] = {"train": 0, "val": 0, "test": 0, "unspecified": 0}
    for s in manifest.samples:
        splits[s.split] = splits.get(s.split, 0) + 1

    human_count = sum(
        1
        for s in manifest.samples
        if s.annotation_status == "human_verified"
        and "REPLACE_WITH_HUMAN" not in s.positive_caption
    )
    hn_links = sum(
        len(s.hard_negative_image_ids) + len(s.negative_captions) for s in manifest.samples
    )
    sem_groups = {s.semantic_group or s.image_id for s in manifest.samples}
    disallowed_licenses = [
        s.usage_permission
        for s in manifest.samples
        if "prohibit" in s.usage_permission.lower() or "restricted" in s.usage_permission.lower()
    ]
    return {
        "dataset_id": manifest.dataset_id,
        "version": manifest.version,
        "dataset_fingerprint": manifest.dataset_fingerprint(),
        "split_protocol": manifest.split_protocol,
        "total_samples": len(manifest.samples),
        "unique_images": len({s.image_sha256 for s in manifest.samples}),
        "human_verified_samples": human_count,
        "auto_candidate_samples": sum(
            1 for s in manifest.samples if s.annotation_status == "auto_candidate"
        ),
        "synthetic_samples": sum(
            1 for s in manifest.samples if s.annotation_status == "synthetic_fixture"
        ),
        "train_samples": splits["train"],
        "val_samples": splits["val"],
        "test_samples": splits["test"],
        "hard_negative_links": hn_links,
        "semantic_group_count": len(sem_groups),
        "manifest_valid": val_rep.valid,
        "manifest_errors": list(val_rep.errors),
        "leakage_audit_passed": leak_ok,
        "leakage_issues": leak_issues,
        "license_compatible": len(disallowed_licenses) == 0,
    }


def generate_training_annotation_template(
    *,
    source_dir: Path,
    dataset_id: str = "phase10_training_template",
    source_provenance: str = "local_authorized",
    usage_permission: str = "local_authorized_unreviewed",
    max_samples: int = 250,
) -> TrainingDatasetManifest:
    """Scan local non-sensitive images cleanly into a blank training manifest template."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    expected_fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    seen_sha: set[str] = set()
    samples: list[TrainingSampleRecord] = []

    for fp in sorted(source_dir.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in expected_fmt:
            continue
        try:
            with Image.open(fp) as im:
                fmt = (im.format or "").upper()
            if fmt != expected_fmt[fp.suffix.lower()]:
                continue
        except (UnidentifiedImageError, OSError, ValueError):
            continue
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        rel = fp.relative_to(source_dir).as_posix()
        col = fp.parent.relative_to(source_dir).as_posix() or "root"
        samples.append(
            TrainingSampleRecord(
                sample_id=f"trn_{len(samples) + 1:04d}_{sha[:8]}",
                image_id=f"img_{sha[:12]}",
                relative_image_path=rel,
                image_sha256=sha,
                positive_caption="REPLACE_WITH_HUMAN_VERIFIED_TRAINING_CAPTION",
                source_provenance=source_provenance,
                annotation_status="human_verified",
                split="train",
                duplicate_group=f"sha_{sha[:12]}",
                semantic_group=f"sem_{fp.stem.lower()}",
                source_collection=col,
                usage_permission=usage_permission,
            )
        )
        if len(samples) >= max_samples:
            break

    return TrainingDatasetManifest(
        dataset_id=dataset_id,
        version="0.10.0-template",
        description=(
            f"Human annotation template scanned from '{source_dir.name}' "
            f"({len(samples)} valid deduplicated files). "
            "Replace placeholder captions before training."
        ),
        samples=samples,
        split_protocol="unseen_media_split",
        notes=(
            "Generated cleanly without treating filenames or detector outputs as verified labels."
        ),
    )
