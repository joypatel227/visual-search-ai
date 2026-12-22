"""Streaming SHA-256 hashing utilities for exact media duplicate detection."""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_sha256_file(file_path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest via bounded streaming reads."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()

