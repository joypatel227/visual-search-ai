# Local Security & Hardening Architecture

## 1. Threat Model & Local-First Posture

`visual-search-ai` operates solely on the developer's local machine with no multi-tenant auth layer, exposing HTTP strictly on loopback `127.0.0.1:8000`. Security controls focus on protecting local filesystem integrity, bounding memory/disk consumption, neutralizing parser/SQL injection vectors, and preventing information leakage.

## 2. Network & Request Guards

| Guard | Implementation | Default Policy |
|---|---|---|
| Loopback Bind | `uvicorn` host `settings.host` | `127.0.0.1:8000` (`is_local_bind=True`) |
| Host Header Validation | `TrustedHostMiddleware` | `("127.0.0.1", "localhost", "::1", "testserver")` (`400` otherwise) |
| Local CORS Allowlist | `CORSMiddleware` | `["http://localhost:3000", "http://127.0.0.1:3000"]`, `allow_credentials=False` |
| Non-Multipart Payload Cap | `RequestSizeLimitMiddleware` | `2,097,152` bytes (returns structured `413 payload_too_large` + `X-Request-ID`) |
| Upload Batch Cap | `settings.max_upload_batch_files` | `10` files max per `POST /v1/media/upload/batch` request |

## 3. Media, Path, and Subprocess Isolation

- **No Untrusted Host Path Execution or Leakage**:
  - Upload filenames are sanitized (`Content-Disposition` stripped of path separators, quotes, and control chars); stored filenames use generated UUIDs independent of client input.
  - `ensure_within_directory()` guards all filesystem accesses across `storage/`, `datasets/benchmarks/`, and `storage/experiments/`.
  - Dynamic benchmark/experiment IDs enforce regex `^[A-Za-z0-9._-]{1,128}$` before opening files.
  - `_sanitize_payload()` strips keys like `experiment_dir`, `best_checkpoint_path`, and host drive-letter paths from read-only insight endpoints.
- **Image & Video Stream Limits**:
  - Images checked by actual Pillow decoded bitstream + decompression bomb pixel limit (`max_image_pixels=50,000,000`, max dim `16,384`, max upload `26,214,400` bytes).
  - Videos validated via FFprobe with explicit argument arrays (`shell=False`), `-protocol_whitelist file` blocking remote network protocols, bounded timeouts, max file size `104,857,600` bytes, max duration `1,800,000` ms, max `3840x2160`, and hard frame cap `300`.
- **SQL & FTS5 Injection Safety**:
  - All SQLAlchemy queries use parameterized bindings.
  - SQLite FTS5 queries sanitize user strings via `build_safe_fts5_query()`, quoting tokens cleanly to prevent operator abuse (`NEAR`, `NOT`, column qualifiers).
- **Offline Model Safety**:
  - `local_files_only=True` and `trust_remote_code=False` across encoders and detectors; no remote weight downloads or arbitrary repository code execution during serving.

