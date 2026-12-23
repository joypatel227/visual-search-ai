"""Local SQLite FTS5 BM25 sparse lexical indexing, lifecycle, and fallback retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, selectinload

from backend.app.core.config import Settings
from backend.app.core.exceptions import IndexCorruptionError, IndexNotReadyError, ValidationAppError
from backend.app.database.models import (
    DatasetAsset,
    LexicalDocument,
    LexicalIndexState,
    MediaAsset,
)
from ml.retrieval.hybrid.fusion import ChannelCandidate, convert_fts5_bm25_to_positive_relevance
from ml.retrieval.query_analysis.analyzer import build_safe_fts5_query, tokenize_lexical_terms

DEFAULT_FIELD_WEIGHTS: dict[str, float] = {
    "original_filename": 2.5,
    "captions_text": 2.0,
    "detector_labels_text": 1.8,
    "dataset_names_text": 1.2,
    "video_metadata_text": 1.0,
    "user_descriptions_text": 1.0,
}

SEARCHABLE_COLUMNS: tuple[str, ...] = (
    "original_filename",
    "captions_text",
    "detector_labels_text",
    "dataset_names_text",
    "video_metadata_text",
    "user_descriptions_text",
)


@dataclass(frozen=True)
class LexicalStatusSummary:
    """Current lexical index capability, document count, and integrity state."""

    backend_type: str
    fts5_compiled: bool
    status: str
    tokenizer_name: str
    total_documents: int
    ready_media_count: int
    fts_row_count: int | None
    field_weights: dict[str, float]
    index_checksum: str | None
    last_rebuilt_at: datetime | None
    last_verified_at: datetime | None
    error_summary: str | None = None


@dataclass(frozen=True)
class LexicalRebuildSummary:
    """Outcome summary of building, rebuilding, or incrementally syncing lexical docs."""

    backend_type: str
    status: str
    total_documents: int
    added_count: int
    updated_count: int
    skipped_unchanged: int
    removed_count: int
    index_checksum: str
    elapsed_ms: float


@dataclass(frozen=True)
class LexicalVerificationSummary:
    """Integrity audit result across lexical_documents, media_lexical_fts, and MediaAsset."""

    integrity_ok: bool
    backend_type: str
    status: str
    total_documents: int
    fts_row_count: int | None
    missing_ready_media_count: int
    orphaned_document_count: int
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class LexicalSearchOutcome:
    """Structured sparse BM25 results with raw negative FTS5 scores and field provenance."""

    candidates: list[ChannelCandidate]
    backend_type: str
    safe_fts_query: str | None
    extracted_terms: tuple[str, ...]
    total_documents: int
    search_ms: float
    limitations: tuple[str, ...] = field(default_factory=tuple)


class LexicalIndexService:
    """Coordinates SQLite FTS5 virtual-table indexing and pure-Python BM25 fallback."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    def parse_field_weights(
        self,
        override: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        weights = dict(DEFAULT_FIELD_WEIGHTS)
        try:
            configured = json.loads(self.settings.lexical_field_weights_json)
            if isinstance(configured, dict):
                for col in SEARCHABLE_COLUMNS:
                    if col in configured:
                        val = float(configured[col])
                        if math.isfinite(val) and val >= 0.0:
                            weights[col] = val
        except (ValueError, TypeError):
            pass
        if override:
            for col in SEARCHABLE_COLUMNS:
                if col in override:
                    val = float(override[col])
                    if not math.isfinite(val) or val < 0.0:
                        raise ValidationAppError(f"Invalid lexical weight for '{col}': {val}")
                    weights[col] = val
        return weights

    def is_fts5_compiled(self) -> bool:
        try:
            res = self.session.execute(
                text("SELECT sqlite_compileoption_used('ENABLE_FTS5')")
            ).scalar()
            return bool(res)
        except Exception:
            return False

    def active_backend_type(self) -> str:
        if self.settings.lexical_force_python_fallback:
            return "python_bm25_fallback"
        return "sqlite_fts5" if self.is_fts5_compiled() else "python_bm25_fallback"

    def ensure_lexical_schema(self) -> str:
        """Idempotently ensure FTS5 virtual table and delete trigger exist when FTS5 is active."""
        backend_type = self.active_backend_type()
        if backend_type == "sqlite_fts5":
            self.session.execute(
                text(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS media_lexical_fts USING fts5("
                    "media_asset_id UNINDEXED, "
                    "original_filename, "
                    "captions_text, "
                    "detector_labels_text, "
                    "dataset_names_text, "
                    "video_metadata_text, "
                    "user_descriptions_text, "
                    "tokenize='unicode61 remove_diacritics 2'"
                    ")"
                )
            )
            self.session.execute(
                text(
                    "CREATE TRIGGER IF NOT EXISTS tr_lexical_documents_after_delete "
                    "AFTER DELETE ON lexical_documents "
                    "WHEN old.fts_rowid IS NOT NULL "
                    "BEGIN "
                    "DELETE FROM media_lexical_fts WHERE rowid = old.fts_rowid; "
                    "END"
                )
            )
        return backend_type

    def _get_or_init_state(self) -> LexicalIndexState:
        row = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        if row is not None:
            return row
        weights = self.parse_field_weights()
        row = LexicalIndexState(
            id="default",
            backend_type=self.active_backend_type(),
            tokenizer_name="unicode61 remove_diacritics 2",
            status="unbuilt",
            total_documents=0,
            field_weights_json=json.dumps(weights, sort_keys=True),
        )
        self.session.add(row)
        self.session.flush()
        return row

    def _build_asset_document_fields(
        self,
        asset: MediaAsset,
    ) -> tuple[dict[str, str], dict[str, Any], str]:
        """Extract strictly verified metadata fields with complete provenance (zero fabrication)."""
        original_filename = asset.original_filename.strip()
        # Normalize separators in filenames cleanly so token lookup matches both stems and full name
        stem_tokens = " ".join(tokenize_lexical_terms(original_filename, include_stop_words=True))
        filename_field = f"{original_filename} {stem_tokens}".strip()

        caption_list = sorted(
            {
                " ".join(c.caption.strip().split())
                for c in asset.captions
                if c.caption and c.caption.strip()
            }
        )
        captions_field = " | ".join(caption_list)

        label_counts: Counter[str] = Counter()
        for reg in asset.regions:
            lbl = reg.class_label.strip().lower()
            if lbl:
                label_counts[lbl] += 1
        labels_field = " ".join(sorted(label_counts.keys()))

        ds_names: list[str] = []
        ds_descs: list[str] = []
        for mem in asset.dataset_memberships:
            if mem.dataset is not None:
                if mem.dataset.name and mem.dataset.name not in ds_names:
                    ds_names.append(mem.dataset.name.strip())
                if mem.dataset.description and mem.dataset.description.strip():
                    cleaned_desc = " ".join(mem.dataset.description.strip().split())
                    if cleaned_desc not in ds_descs:
                        ds_descs.append(cleaned_desc)
        dataset_names_field = " | ".join(sorted(ds_names))

        video_tokens: list[str] = []
        if asset.media_type == "video" and asset.video_metadata is not None:
            vm = asset.video_metadata
            video_tokens.append("video")
            if vm.video_codec:
                video_tokens.append(vm.video_codec.lower())
            if vm.container_format:
                video_tokens.extend(
                    tok.strip().lower() for tok in vm.container_format.split(",") if tok.strip()
                )
            if vm.has_audio:
                video_tokens.append("audio")
        video_field = " ".join(dict.fromkeys(video_tokens))

        # Keep user descriptions restricted to safe non-path metadata (no raw host paths).
        desc_parts = list(ds_descs)
        if (
            asset.source_reference
            and "/" not in asset.source_reference
            and "\\" not in asset.source_reference
        ):
            cleaned_ref = " ".join(asset.source_reference.strip().split())
            if cleaned_ref:
                desc_parts.append(cleaned_ref)
        desc_field = " | ".join(dict.fromkeys(desc_parts))

        fields = {
            "original_filename": filename_field,
            "captions_text": captions_field,
            "detector_labels_text": labels_field,
            "dataset_names_text": dataset_names_field,
            "video_metadata_text": video_field,
            "user_descriptions_text": desc_field,
        }
        provenance = {
            "media_asset_id": asset.id,
            "media_type": asset.media_type,
            "caption_count": len(caption_list),
            "detector_label_counts": dict(sorted(label_counts.items())),
            "dataset_count": len(ds_names),
            "has_video_metadata": bool(asset.video_metadata is not None),
            "ocr_or_speech_transcript": False,
        }
        checksum_payload = json.dumps(
            {"media_type": asset.media_type, "fields": fields},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        checksum = hashlib.sha256(checksum_payload.encode("utf-8")).hexdigest()
        return fields, provenance, checksum

    def _delete_fts_row(self, fts_rowid: int | None) -> None:
        if fts_rowid is None or self.active_backend_type() != "sqlite_fts5":
            return
        self.session.execute(
            text("DELETE FROM media_lexical_fts WHERE rowid = :rid"),
            {"rid": int(fts_rowid)},
        )

    def _insert_fts_row(self, media_asset_id: str, fields: dict[str, str]) -> int | None:
        if self.active_backend_type() != "sqlite_fts5":
            return None
        res = self.session.execute(
            text(
                "INSERT INTO media_lexical_fts("
                "media_asset_id, original_filename, captions_text, detector_labels_text, "
                "dataset_names_text, video_metadata_text, user_descriptions_text"
                ") VALUES ("
                ":media_asset_id, :original_filename, :captions_text, :detector_labels_text, "
                ":dataset_names_text, :video_metadata_text, :user_descriptions_text"
                ")"
            ),
            {"media_asset_id": media_asset_id, **fields},
        )
        return int(res.lastrowid) if res.lastrowid is not None else None

    def _compute_corpus_checksum(self) -> str:
        rows = self.session.execute(
            select(LexicalDocument.media_asset_id, LexicalDocument.document_checksum).order_by(
                LexicalDocument.media_asset_id.asc()
            )
        ).all()
        hasher = hashlib.sha256()
        for mid, doc_sha in rows:
            hasher.update(f"{mid}:{doc_sha}\n".encode())
        return hasher.hexdigest()

    def rebuild_or_sync(
        self,
        *,
        force_rebuild: bool = False,
    ) -> LexicalRebuildSummary:
        """Build from scratch or incrementally synchronize lexical documents & FTS5."""
        t0 = time.perf_counter()
        backend_type = self.ensure_lexical_schema()
        state = self._get_or_init_state()

        if force_rebuild:
            if backend_type == "sqlite_fts5":
                self.session.execute(text("DELETE FROM media_lexical_fts"))
            self.session.query(LexicalDocument).delete()
            self.session.flush()

        self.session.expire_all()
        ready_assets = list(
            self.session.execute(
                select(MediaAsset)
                .execution_options(populate_existing=True)
                .options(
                    selectinload(MediaAsset.captions),
                    selectinload(MediaAsset.regions),
                    selectinload(MediaAsset.dataset_memberships).selectinload(DatasetAsset.dataset),
                    selectinload(MediaAsset.video_metadata),
                )
                .where(MediaAsset.processing_status == "ready")
                .order_by(MediaAsset.created_at.asc(), MediaAsset.id.asc())
            )
            .scalars()
            .all()
        )
        ready_by_id = {a.id: a for a in ready_assets}

        existing_docs = list(self.session.execute(select(LexicalDocument)).scalars().all())
        existing_by_media = {d.media_asset_id: d for d in existing_docs}

        added = 0
        updated = 0
        skipped = 0
        removed = 0

        for doc in existing_docs:
            if doc.media_asset_id not in ready_by_id:
                self._delete_fts_row(doc.fts_rowid)
                self.session.delete(doc)
                removed += 1

        self.session.flush()

        for asset in ready_assets:
            fields, provenance, doc_checksum = self._build_asset_document_fields(asset)
            existing = existing_by_media.get(asset.id)
            if existing is None:
                fts_rowid = self._insert_fts_row(asset.id, fields)
                row = LexicalDocument(
                    id=str(uuid.uuid4()),
                    media_asset_id=asset.id,
                    media_type=asset.media_type,
                    original_filename=fields["original_filename"],
                    captions_text=fields["captions_text"],
                    detector_labels_text=fields["detector_labels_text"],
                    dataset_names_text=fields["dataset_names_text"],
                    video_metadata_text=fields["video_metadata_text"],
                    user_descriptions_text=fields["user_descriptions_text"],
                    field_provenance_json=json.dumps(provenance, sort_keys=True),
                    document_checksum=doc_checksum,
                    fts_rowid=fts_rowid,
                    sync_status="synced",
                )
                self.session.add(row)
                added += 1
            else:
                fts_missing = backend_type == "sqlite_fts5" and existing.fts_rowid is None
                if (
                    existing.document_checksum == doc_checksum
                    and existing.sync_status == "synced"
                    and not fts_missing
                ):
                    skipped += 1
                    continue

                self._delete_fts_row(existing.fts_rowid)
                new_rowid = self._insert_fts_row(asset.id, fields)
                existing.media_type = asset.media_type
                existing.original_filename = fields["original_filename"]
                existing.captions_text = fields["captions_text"]
                existing.detector_labels_text = fields["detector_labels_text"]
                existing.dataset_names_text = fields["dataset_names_text"]
                existing.video_metadata_text = fields["video_metadata_text"]
                existing.user_descriptions_text = fields["user_descriptions_text"]
                existing.field_provenance_json = json.dumps(provenance, sort_keys=True)
                existing.document_checksum = doc_checksum
                existing.fts_rowid = new_rowid
                existing.sync_status = "synced"
                updated += 1

        self.session.flush()
        total_docs = int(self.session.execute(select(func.count(LexicalDocument.id))).scalar_one())
        corpus_checksum = self._compute_corpus_checksum()
        now = datetime.now(UTC)

        state.backend_type = backend_type
        state.status = "ready"
        state.total_documents = total_docs
        state.index_checksum = corpus_checksum
        state.field_weights_json = json.dumps(self.parse_field_weights(), sort_keys=True)
        state.last_rebuilt_at = now
        state.last_verified_at = now
        state.error_summary = None
        self.session.commit()

        return LexicalRebuildSummary(
            backend_type=backend_type,
            status=state.status,
            total_documents=total_docs,
            added_count=added,
            updated_count=updated,
            skipped_unchanged=skipped,
            removed_count=removed,
            index_checksum=corpus_checksum,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def mark_stale_if_built(self) -> None:
        state = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        if state is not None and state.status == "ready":
            state.status = "stale"

    def verify_integrity(self) -> LexicalVerificationSummary:
        """Audit consistency between media_assets, lexical_documents, and media_lexical_fts."""
        backend_type = self.ensure_lexical_schema()
        state = self._get_or_init_state()
        issues: list[str] = []

        ready_ids = {
            str(mid)
            for mid in self.session.execute(
                select(MediaAsset.id).where(MediaAsset.processing_status == "ready")
            )
            .scalars()
            .all()
        }
        docs = list(self.session.execute(select(LexicalDocument)).scalars().all())
        doc_media_ids = {d.media_asset_id for d in docs}

        missing_ready = len(ready_ids - doc_media_ids)
        orphans = len(doc_media_ids - ready_ids)
        if missing_ready > 0:
            issues.append(f"{missing_ready} ready media assets are missing from lexical_documents.")
        if orphans > 0:
            issues.append(f"{orphans} lexical_documents entries lack ready parent MediaAsset.")
        if state.total_documents != len(docs):
            issues.append(
                f"LexicalIndexState total_documents ({state.total_documents}) != "
                f"lexical_documents count ({len(docs)})."
            )

        fts_count: int | None = None
        if backend_type == "sqlite_fts5":
            fts_count = int(
                self.session.execute(text("SELECT COUNT(*) FROM media_lexical_fts")).scalar_one()
            )
            if fts_count != len(docs):
                issues.append(
                    f"media_lexical_fts row count ({fts_count}) != "
                    f"lexical_documents count ({len(docs)})."
                )

        if state.index_checksum and self._compute_corpus_checksum() != state.index_checksum:
            issues.append("Lexical corpus SHA-256 checksum mismatch.")

        integrity_ok = len(issues) == 0 and state.status != "unbuilt"
        state.last_verified_at = datetime.now(UTC)
        if issues:
            state.status = (
                "corrupted"
                if orphans > 0 or (fts_count != len(docs) and fts_count is not None)
                else "stale"
            )
            state.error_summary = "; ".join(issues)[:1000]
        else:
            state.error_summary = None
        self.session.commit()

        return LexicalVerificationSummary(
            integrity_ok=integrity_ok,
            backend_type=backend_type,
            status=state.status,
            total_documents=len(docs),
            fts_row_count=fts_count,
            missing_ready_media_count=missing_ready,
            orphaned_document_count=orphans,
            issues=tuple(issues),
        )

    def get_status(self) -> LexicalStatusSummary:
        fts5_compiled = self.is_fts5_compiled()
        backend_type = self.active_backend_type()
        state = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        ready_count = int(
            self.session.execute(
                select(func.count(MediaAsset.id)).where(MediaAsset.processing_status == "ready")
            ).scalar_one()
        )
        doc_count = int(self.session.execute(select(func.count(LexicalDocument.id))).scalar_one())
        fts_count: int | None = None
        if backend_type == "sqlite_fts5":
            try:
                fts_count = int(
                    self.session.execute(
                        text("SELECT COUNT(*) FROM media_lexical_fts")
                    ).scalar_one()
                )
            except Exception:
                fts_count = None

        return LexicalStatusSummary(
            backend_type=backend_type,
            fts5_compiled=fts5_compiled,
            status=state.status if state else "unbuilt",
            tokenizer_name=state.tokenizer_name if state else "unicode61 remove_diacritics 2",
            total_documents=doc_count,
            ready_media_count=ready_count,
            fts_row_count=fts_count,
            field_weights=self.parse_field_weights(),
            index_checksum=state.index_checksum if state else None,
            last_rebuilt_at=state.last_rebuilt_at if state else None,
            last_verified_at=state.last_verified_at if state else None,
            error_summary=state.error_summary if state else None,
        )

    def _eligible_media_ids_sql(
        self,
        *,
        media_type: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        source_type: str | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        video_codec: str | None = None,
        container_format: str | None = None,
        has_audio: bool | None = None,
        min_duration_ms: int | None = None,
        max_duration_ms: int | None = None,
        exclude_media_ids: set[str] | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> set[str]:
        stmt = (
            select(MediaAsset.id)
            .join(LexicalDocument, LexicalDocument.media_asset_id == MediaAsset.id)
            .where(MediaAsset.processing_status == "ready")
        )
        if media_type is not None:
            stmt = stmt.where(MediaAsset.media_type == media_type)
        if dataset_id is not None or split is not None:
            sub = select(DatasetAsset.media_asset_id)
            if dataset_id is not None:
                sub = sub.where(DatasetAsset.dataset_id == dataset_id)
            if split is not None:
                sub = sub.where(DatasetAsset.split == split)
            stmt = stmt.where(MediaAsset.id.in_(sub))
        if source_type is not None:
            stmt = stmt.where(MediaAsset.source_type == source_type)
        if min_width is not None:
            stmt = stmt.where(MediaAsset.width >= min_width)
        if max_width is not None:
            stmt = stmt.where(MediaAsset.width <= max_width)
        if min_height is not None:
            stmt = stmt.where(MediaAsset.height >= min_height)
        if max_height is not None:
            stmt = stmt.where(MediaAsset.height <= max_height)
        if created_after is not None:
            stmt = stmt.where(MediaAsset.created_at >= created_after)
        if created_before is not None:
            stmt = stmt.where(MediaAsset.created_at <= created_before)
        if any(
            v is not None
            for v in (video_codec, container_format, has_audio, min_duration_ms, max_duration_ms)
        ):
            from backend.app.database.models import VideoMetadata

            stmt = stmt.join(VideoMetadata, VideoMetadata.media_asset_id == MediaAsset.id)
            if video_codec is not None:
                stmt = stmt.where(VideoMetadata.video_codec == video_codec.strip().lower())
            if container_format is not None:
                stmt = stmt.where(
                    VideoMetadata.container_format.contains(container_format.strip().lower())
                )
            if has_audio is not None:
                stmt = stmt.where(VideoMetadata.has_audio.is_(has_audio))
            if min_duration_ms is not None:
                stmt = stmt.where(VideoMetadata.duration_ms >= min_duration_ms)
            if max_duration_ms is not None:
                stmt = stmt.where(VideoMetadata.duration_ms <= max_duration_ms)
        if exclude_media_ids:
            stmt = stmt.where(~MediaAsset.id.in_(sorted(exclude_media_ids)))

        return {str(mid) for mid in self.session.execute(stmt).scalars().all()}

    def _python_bm25_search(
        self,
        *,
        tokens: list[str],
        phrases: Sequence[str],
        allowed_media_ids: set[str],
        weights: dict[str, float],
        limit: int,
    ) -> list[tuple[str, float]]:
        """Deterministic pure-Python Okapi BM25 fallback over lexical_documents."""
        docs = list(
            self.session.execute(
                select(LexicalDocument).where(
                    LexicalDocument.media_asset_id.in_(sorted(allowed_media_ids))
                )
            )
            .scalars()
            .all()
        )
        if not docs or not tokens:
            return []

        n_docs = len(docs)
        k1 = 1.5
        b = 0.75
        doc_field_tokens: dict[str, dict[str, list[str]]] = {}
        df_per_field: dict[str, Counter[str]] = {col: Counter() for col in SEARCHABLE_COLUMNS}
        avgdl: dict[str, float] = {}

        for col in SEARCHABLE_COLUMNS:
            tot_len = 0
            for doc in docs:
                val = str(getattr(doc, col) or "")
                toks = tokenize_lexical_terms(val, include_stop_words=True)
                doc_field_tokens.setdefault(doc.media_asset_id, {})[col] = toks
                tot_len += len(toks)
                for unique_tok in set(toks):
                    df_per_field[col][unique_tok] += 1
            avgdl[col] = max(1.0, tot_len / float(n_docs))

        scores: list[tuple[str, float]] = []
        lower_phrases = [" ".join(p.lower().split()) for p in phrases if p.strip()]

        for doc in docs:
            mid = doc.media_asset_id
            total_bm25 = 0.0
            matched_any = False

            for col in SEARCHABLE_COLUMNS:
                w = weights[col]
                if w <= 0.0:
                    continue
                ftoks = doc_field_tokens[mid][col]
                if not ftoks:
                    continue
                dl = float(len(ftoks))
                tf_map = Counter(ftoks)

                for qtok in tokens:
                    # Match exact token or >= 3 char prefix cleanly matching FTS5 prefix mode.
                    tf = tf_map.get(qtok, 0)
                    if tf == 0 and len(qtok) >= 3:
                        tf = sum(cnt for tok, cnt in tf_map.items() if tok.startswith(qtok))
                    if tf <= 0:
                        continue
                    matched_any = True
                    df = df_per_field[col].get(qtok, 1)
                    idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
                    tf_norm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl[col])))
                    total_bm25 += w * idf * tf_norm

                if lower_phrases:
                    raw_lower = " ".join(str(getattr(doc, col) or "").lower().split())
                    if any(ph in raw_lower for ph in lower_phrases):
                        total_bm25 += w * 1.5
                        matched_any = True

            if matched_any and total_bm25 > 0.0:
                scores.append((mid, float(total_bm25)))

        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:limit]

    def search_lexical(
        self,
        query_text: str,
        *,
        limit: int = 80,
        phrases: Sequence[str] = (),
        media_type: str | None = None,
        dataset_id: str | None = None,
        split: str | None = None,
        source_type: str | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        video_codec: str | None = None,
        container_format: str | None = None,
        has_audio: bool | None = None,
        min_duration_ms: int | None = None,
        max_duration_ms: int | None = None,
        exclude_media_ids: set[str] | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        field_weights_override: Mapping[str, float] | None = None,
        allow_unbuilt_empty: bool = False,
        allow_stale: bool = True,
    ) -> LexicalSearchOutcome:
        """Execute safe sparse lexical retrieval with hard pre-filtering and provenance."""
        t0 = time.perf_counter()
        state = self.session.execute(
            select(LexicalIndexState).where(LexicalIndexState.id == "default")
        ).scalar_one_or_none()
        if state is None or state.status == "unbuilt":
            if allow_unbuilt_empty:
                return LexicalSearchOutcome(
                    candidates=[],
                    backend_type=self.active_backend_type(),
                    safe_fts_query=None,
                    extracted_terms=(),
                    total_documents=0,
                    search_ms=(time.perf_counter() - t0) * 1000.0,
                    limitations=(
                        "Lexical index is unbuilt; rebuild via /v1/search/lexical/rebuild "
                        "to enable sparse BM25 candidates.",
                    ),
                )
            raise IndexNotReadyError(
                "Sparse lexical index has not been built yet. "
                "Call POST /v1/search/lexical/rebuild first."
            )
        if state.status == "corrupted":
            raise IndexCorruptionError(
                "Sparse lexical index is marked corrupted; rebuild via /v1/search/lexical/rebuild."
            )
        if state.status == "stale" and not allow_stale:
            raise IndexNotReadyError(
                "Sparse lexical index is stale; call POST /v1/search/lexical/rebuild."
            )

        weights = self.parse_field_weights(field_weights_override)
        safe_match, tokens = build_safe_fts5_query(query_text, phrases=phrases)
        backend_type = self.active_backend_type()

        if safe_match is None or not tokens:
            return LexicalSearchOutcome(
                candidates=[],
                backend_type=backend_type,
                safe_fts_query=None,
                extracted_terms=(),
                total_documents=state.total_documents,
                search_ms=(time.perf_counter() - t0) * 1000.0,
                limitations=("No searchable alphanumeric tokens found in query.",),
            )

        allowed_ids = self._eligible_media_ids_sql(
            media_type=media_type,
            dataset_id=dataset_id,
            split=split,
            source_type=source_type,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            video_codec=video_codec,
            container_format=container_format,
            has_audio=has_audio,
            min_duration_ms=min_duration_ms,
            max_duration_ms=max_duration_ms,
            exclude_media_ids=exclude_media_ids,
            created_after=created_after,
            created_before=created_before,
        )
        if not allowed_ids:
            return LexicalSearchOutcome(
                candidates=[],
                backend_type=backend_type,
                safe_fts_query=safe_match,
                extracted_terms=tuple(tokens),
                total_documents=state.total_documents,
                search_ms=(time.perf_counter() - t0) * 1000.0,
                limitations=(),
            )

        candidates: list[ChannelCandidate] = []
        if backend_type == "sqlite_fts5":
            # Column 0 is media_asset_id UNINDEXED -> weight 0.0 precedes the 6 text columns!
            bm25_args = (
                f"0.0, {weights['original_filename']:.4f}, {weights['captions_text']:.4f}, "
                f"{weights['detector_labels_text']:.4f}, {weights['dataset_names_text']:.4f}, "
                f"{weights['video_metadata_text']:.4f}, {weights['user_descriptions_text']:.4f}"
            )
            raw_limit = min(max(limit * 4, 200), 2000)
            rows = self.session.execute(
                text(
                    f"SELECT media_asset_id, bm25(media_lexical_fts, {bm25_args}) AS raw_bm25 "
                    "FROM media_lexical_fts "
                    "WHERE media_lexical_fts MATCH :query_expr "
                    "ORDER BY raw_bm25 ASC, media_asset_id ASC "
                    "LIMIT :lim"
                ),
                {"query_expr": safe_match, "lim": raw_limit},
            ).all()

            filtered: list[tuple[str, float, float]] = []
            for mid_raw, raw_bm25 in rows:
                mid = str(mid_raw)
                if mid not in allowed_ids:
                    continue
                pos_rel = convert_fts5_bm25_to_positive_relevance(float(raw_bm25))
                filtered.append((mid, pos_rel, float(raw_bm25)))
                if len(filtered) >= limit:
                    break

            for rank_idx, (mid, pos_rel, raw_bm25) in enumerate(filtered, start=1):
                candidates.append(
                    ChannelCandidate(
                        candidate_id=f"lex:{mid}",
                        parent_media_id=mid,
                        channel="sparse_lexical",
                        domain="lexical",
                        rank=rank_idx,
                        raw_score=pos_rel,
                        metadata={
                            "raw_fts5_bm25": raw_bm25,
                            "backend_type": "sqlite_fts5",
                        },
                    )
                )
        else:
            py_hits = self._python_bm25_search(
                tokens=tokens,
                phrases=phrases,
                allowed_media_ids=allowed_ids,
                weights=weights,
                limit=limit,
            )
            for rank_idx, (mid, bm25_pos) in enumerate(py_hits, start=1):
                candidates.append(
                    ChannelCandidate(
                        candidate_id=f"lex:{mid}",
                        parent_media_id=mid,
                        channel="sparse_lexical",
                        domain="lexical",
                        rank=rank_idx,
                        raw_score=bm25_pos,
                        metadata={
                            "python_bm25_score": bm25_pos,
                            "backend_type": "python_bm25_fallback",
                        },
                    )
                )

        return LexicalSearchOutcome(
            candidates=candidates,
            backend_type=backend_type,
            safe_fts_query=safe_match,
            extracted_terms=tuple(tokens),
            total_documents=state.total_documents,
            search_ms=(time.perf_counter() - t0) * 1000.0,
            limitations=(
                "Lexical search indexes filename, verified captions, COCO detector labels, "
                "dataset names, and technical video metadata (no OCR or speech transcripts).",
            ),
        )
