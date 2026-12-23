# Sparse Lexical Search (SQLite FTS5 & Python BM25 Fallback)

## 1. Engine Selection & Verified Environment Support

- **Active SQLite Version**: `3.50.4` compiled with `ENABLE_FTS5 = True`.
- **Primary Backend (`sqlite_fts5`)**: Virtual FTS5 table `media_lexical_fts` created by Alembic migration [`0006_phase08_lexical_fts5.py`](file:///D:/Shriyu/visual-search-ai/backend/migrations/versions/0006_phase08_lexical_fts5.py) using `tokenize='unicode61 remove_diacritics 2'`.
- **Automatic Fallback (`python_bm25_fallback`)**: Pure-Python Okapi BM25 (`k1=1.2, b=0.75`) over persisted `lexical_documents` rows when `ENABLE_FTS5` is unavailable or `lexical_force_python_fallback=True` is configured.

## 2. Indexed Columns & Verified Field Provenance

All indexed text comes strictly from verified metadata (zero synthetic captions, zero OCR transcripts, zero speech-to-text transcripts):

| Column Index | Column Name | Source | Default `bm25()` Weight |
| ------------ | ----------- | ------ | ----------------------- |
| `0` (`UNINDEXED`) | `media_asset_id` | UUID identifier for joins | `0.0` (excluded cleanly) |
| `1` | `original_filename` | Sanitized filename + stemmed tokens | `2.5` |
| `2` | `captions_text` | `MediaCaption` records | `2.0` |
| `3` | `detector_labels_text` | Distinct COCO `class_label` values from `MediaRegion` | `1.8` |
| `4` | `dataset_names_text` | Linked `Dataset.name` values | `1.2` |
| `5` | `video_metadata_text` | `video`, `video_codec`, `container_format`, `audio` | `1.0` |
| `6` | `user_descriptions_text` | Linked dataset descriptions / safe non-path refs | `1.0` |

**Critical `bm25()` Alignment Detail**: Because column `0` (`media_asset_id UNINDEXED`) is declared first in `media_lexical_fts`, SQLite `bm25(media_lexical_fts, w0, w1, ...)` requires passing `0.0` as the first weight argument (`0.0, w_filename, w_captions, w_labels, w_datasets, w_video_meta, w_descriptions`) so weights align with columns `1..6`.

## 3. BM25 Score Direction & Unsafe Query Escaping

- **Score Direction**: SQLite FTS5 `bm25()` returns **negative floats** where smaller (more negative) numbers denote stronger lexical relevance (`ORDER BY raw_bm25 ASC`). `convert_fts5_bm25_to_positive_relevance()` negates the score (`-raw_bm25 > 0`) for monotonic Stage-1 normalization while preserving `raw_fts5_bm25` in candidate provenance metadata. Raw BM25 values are uncalibrated ordinal scores, never probabilities.
- **Query Escaping (`build_safe_fts5_query`)**: Alphanumeric tokens are extracted and individually double-quoted (`"tok" OR "tok"*` for `len >= 3`), preventing FTS5 syntax errors or operator injection from queries containing `AND`, `OR`, `NOT`, `NEAR`, `*`, `:`, quotes, parentheses, or hyphens.

## 4. Lifecycle, Staleness, Integrity & Deletion Synchronization

- [`LexicalIndexService`](file:///D:/Shriyu/visual-search-ai/backend/app/modules/search/lexical_service.py) supports idempotent incremental updates using `lexical_documents.document_checksum` (SHA-256 of canonical field dictionary) and `.execution_options(populate_existing=True)` + `session.expire_all()` so mid-session caption or detector updates are never masked by stale SQLAlchemy identity-map collections.
- `MediaService` (`ingest_local_file`, `ingest_local_video`, `delete_media`) and `DetectionAndRegionService` (`detect_media_asset`) automatically mark ready lexical state `"stale"` when metadata changes.
- `AFTER DELETE` trigger `tr_lexical_documents_after_delete` plus explicit FTS row deletion on media deletion ensure deleted media never appears in sparse results.
- `verify_integrity()` detects row count mismatches, missing ready media, orphaned documents, or corpus checksum mismatches and surfaces `"corrupted"` / `"stale"` status cleanly for recovery via `force_rebuild=True`.

