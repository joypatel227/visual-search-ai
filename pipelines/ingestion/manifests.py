"""Caption manifest validation and streaming parser (JSON and JSONL)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from backend.app.core.exceptions import StorageError, ValidationAppError
from backend.app.core.storage import ensure_within_directory

DatasetSplitType = Literal["train", "validation", "test", "unspecified"]


class CaptionEntrySchema(BaseModel):
    """Structured caption entry inside a manifest sample."""

    text: str = Field(min_length=1)
    language: str = Field(default="en", min_length=2, max_length=16)
    source: str = Field(default="manifest", min_length=1, max_length=64)

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Caption text must not be empty.")
        return cleaned


class ManifestSampleSchema(BaseModel):
    """Validated manifest item describing an image, split, and captions."""

    image_path: str = Field(min_length=1)
    external_sample_id: str | None = Field(default=None, max_length=255)
    split: DatasetSplitType = "unspecified"
    captions: list[CaptionEntrySchema] = Field(default_factory=list)
    metadata: dict[str, Any] | None = None

    @field_validator("split", mode="before")
    @classmethod
    def _normalize_split(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "val":
                return "validation"
            return normalized
        return value

    @model_validator(mode="before")
    @classmethod
    def _coerce_caption_fields(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        raw_captions = payload.get("captions")
        single_caption = payload.pop("caption", None)
        default_lang = str(payload.get("language") or "en")
        default_src = str(payload.get("source") or "manifest")

        items: list[Any] = []
        if isinstance(raw_captions, list):
            items.extend(raw_captions)
        elif isinstance(raw_captions, str):
            items.append(raw_captions)

        if isinstance(single_caption, str) and single_caption.strip():
            items.append(single_caption)

        normalized_items: list[dict[str, str]] = []
        for entry in items:
            if isinstance(entry, str):
                normalized_items.append(
                    {"text": entry, "language": default_lang, "source": default_src}
                )
            elif isinstance(entry, dict):
                normalized_items.append(
                    {
                        "text": str(entry.get("text", "")),
                        "language": str(entry.get("language") or default_lang),
                        "source": str(entry.get("source") or default_src),
                    }
                )
            else:
                raise ValueError("Unsupported caption item type in manifest.")

        payload["captions"] = normalized_items
        return payload


def resolve_manifest_image_path(
    image_ref: str,
    *,
    manifest_dir: Path,
    authorized_root: Path,
) -> Path:
    """Resolve a manifest image_path safely inside the authorized dataset directory."""
    if "\x00" in image_ref:
        raise ValidationAppError("Manifest image_path contains invalid null byte.")

    candidate = Path(image_ref)
    if candidate.is_absolute():
        raise ValidationAppError("Manifest image_path must be relative to the manifest directory.")

    resolved = (manifest_dir / candidate).resolve()
    try:
        ensure_within_directory(resolved, manifest_dir.resolve())
        return ensure_within_directory(resolved, authorized_root.resolve())
    except StorageError as exc:
        raise ValidationAppError(
            "Manifest image_path escapes the authorized dataset directory."
        ) from exc


def iter_manifest_samples(
    manifest_path: Path,
    *,
    authorized_root: Path,
) -> Iterator[tuple[int, ManifestSampleSchema | None, Path | None, str | None]]:
    """Yield ``(line_or_index, sample, resolved_image_path, error_message)`` lazily.

    Streams JSONL line by line and validates JSON array/object manifests safely.
    """
    if not manifest_path.is_file():
        raise ValidationAppError("Caption manifest file does not exist.")

    manifest_dir = manifest_path.resolve().parent
    ensure_within_directory(manifest_path.resolve(), authorized_root.resolve())

    suffix = manifest_path.suffix.lower()
    if suffix == ".jsonl":
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    raw_obj = json.loads(stripped)
                    sample = ManifestSampleSchema.model_validate(raw_obj)
                    resolved = resolve_manifest_image_path(
                        sample.image_path,
                        manifest_dir=manifest_dir,
                        authorized_root=authorized_root,
                    )
                    yield line_no, sample, resolved, None
                except (json.JSONDecodeError, ValidationError, ValidationAppError) as exc:
                    yield line_no, None, None, f"Manifest entry {line_no}: {exc}"
        return

    if suffix == ".json":
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationAppError("Caption manifest is not valid JSON.") from exc

        if isinstance(data, dict):
            raw_samples = data.get("samples")
        elif isinstance(data, list):
            raw_samples = data
        else:
            raise ValidationAppError(
                "JSON manifest must be a list of samples or an object with a 'samples' list."
            )

        if not isinstance(raw_samples, list):
            raise ValidationAppError("JSON manifest 'samples' field must be a list.")

        for idx, raw_obj in enumerate(raw_samples, start=1):
            try:
                sample = ManifestSampleSchema.model_validate(raw_obj)
                resolved = resolve_manifest_image_path(
                    sample.image_path,
                    manifest_dir=manifest_dir,
                    authorized_root=authorized_root,
                )
                yield idx, sample, resolved, None
            except (ValidationError, ValidationAppError) as exc:
                yield idx, None, None, f"Manifest entry {idx}: {exc}"
        return

    raise ValidationAppError("Unsupported manifest format. Use .json or .jsonl.")
