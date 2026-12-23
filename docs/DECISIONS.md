# Architectural Decisions Log

## ADR-001: Global Python Execution Without Virtual Environment
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: While the project template suggested a dedicated virtual environment on Python 3.11, the user explicitly requested using the normal global Python installation (`C:\Python313\python.exe`, Python 3.13.7) without creating a virtual environment.
- **Decision**: Configure `pyproject.toml` with `requires-python = ">=3.11"` and install/verify dependencies globally using `--no-cache-dir` where appropriate. Keep Phase 01 runtime dependencies minimal and modularized via `[project.optional-dependencies]`.
- **Consequences**: Zero duplicate package storage on the space-constrained drives; requires disciplined version compatibility checks before adding Phase 03+ ML packages (`faiss-cpu`, CUDA `torch`).

## ADR-002: Lightweight Foundation Hardware Inspection Without Importing PyTorch
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Phase 01 requires CPU, RAM, and GPU inspection without requiring PyTorch to be installed, and host RAM headroom was observed around `~1.04 GB` free. Importing `torch` at API startup consumes significant startup latency and memory.
- **Decision**: Detect CPU via `psutil`/`winreg`, RAM via `psutil`, NVIDIA GPUs via `nvidia-smi`, and PyTorch package status via `importlib.util.find_spec` + `importlib.metadata.version`. Provide `resolve_torch_device()` as a lazy-imported helper exclusively for Phase 03+.
- **Consequences**: FastAPI startup remains lightweight and functional even when PyTorch or GPUs are absent, while accurately detecting CPU-only PyTorch wheels (`+cpu`).

## ADR-003: SQLite Pragmas (`foreign_keys=ON`, `WAL`, `busy_timeout=5000`)
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: SQLite disables foreign key enforcement by default on every new connection, and future ingestion/indexing pipelines may perform concurrent reads while FastAPI serves queries.
- **Decision**: Attach a SQLAlchemy `connect` event listener in `backend/app/database/session.py` enforcing `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, and (for file-backed databases) `PRAGMA journal_mode = WAL` + `PRAGMA synchronous = NORMAL`. Validate `PRAGMA foreign_keys` inside `verify_connectivity()` and `/health/ready`.
- **Consequences**: Referential integrity is guaranteed from Phase 01 onward, and `/health/ready` catches misconfigured connections immediately.

## ADR-004: Pure ASGI Request ID Middleware & Path-Safe Responses
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Every API request and error response needs traceable correlation IDs in logs and response headers without leaking internal host filesystem paths or stack traces.
- **Decision**: Implement `RequestIDMiddleware` as pure ASGI middleware backed by `contextvars.ContextVar`, coupled with uniform `SuccessResponse` / `ErrorResponse` envelopes and sanitized `/v1/system/info` schemas returning only boolean storage/DB flags.
- **Consequences**: Consistent observability across normal responses, validation errors (`422`), service unavailability (`503`), and unexpected `500` errors without host path leakage.

## ADR-005: Resource-Gated Vector Backend (`NumpyExactIndex` + Guarded `FaissFlatIPIndex`)
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `C:\` had only `0.23 GB` free at Phase 04 Resource Safety Gate inspection, making global installation of `faiss-cpu` (`1.16.1`, `16.28 MB` wheel + extracted binaries on `C:\Python313`) unsafe.
- **Decision**: Implement the shared `VectorIndexBackend` contract with both `FaissFlatIPIndex` (`IndexIDMap2(IndexFlatIP)`) and `NumpyExactIndex` (`FlatIP` reference baseline), routing `"auto"` explicitly to `"numpy"` when `faiss` is unavailable while raising `503 VectorBackendUnavailableError` when `"faiss"` is explicitly requested without `faiss-cpu`.
- **Consequences**: All Phase 04 exact nearest-neighbor retrieval, versioned persistence, and semantic search workflows run cleanly and reproducibly offline without falsifying FAISS execution.

## ADR-006: Collision-Safe SQLite `AUTOINCREMENT` Integer Vector IDs
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `media_assets` and `media_embeddings` use UUID strings, while FAISS `IndexIDMap2` requires signed 64-bit integer vector IDs that must remain stable across deletions and rebuilds.
- **Decision**: Use `vector_index_entries.vector_id` defined with SQLite `INTEGER PRIMARY KEY AUTOINCREMENT` (`sqlite_autoincrement=True`) rather than truncated UUID hashes or transient array row positions.
- **Consequences**: Zero birthday collision risk and guaranteed monotonic non-reuse of deleted IDs.

## ADR-007: Exact SQLite-Constrained Subset Filtering Over Overfetch Post-Filtering
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Approximate post-filtering after fixed top-$K$ overfetch can return fewer than $K$ hits or miss true filtered matches on skewed/narrow metadata subsets.
- **Decision**: Resolve exact eligible `vector_id` sets in SQLite via parameterized joins and execute exact inner-product search directly over the eligible subset (`exact_filtering: true`), while preserving deleted-media exclusion even when `allow_stale=True`.
- **Consequences**: Guaranteed exact Top-$K$ accuracy for all metadata filters (`dataset_id`, `split`, `image_format`, dimensions, dates) at local collection scales.

## ADR-008: Resource-Gated Pure-PIL `PekingU/rtdetr_r18vd` Detector Selection
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: At Phase 05 Resource Safety Gate, `C:\` had only `0.237 GiB` free and global `torch 2.13.0+cpu` had neither `torchvision` (which required `torch>=2.14.0`) nor `ultralytics` (`AGPL-3.0`) installed. Installing heavy packages onto `C:\Python313` risked exhausting the OS partition.
- **Decision**: Select `PekingU/rtdetr_r18vd` (rev `ac77a11ff0170a41b771c03264987f8ce2b0d753`, `Apache-2.0`, `80.91 MB` Safetensors) using already-installed `transformers 5.14.1` pure-PIL `RTDetrImageProcessorPil` (`0 B` additional installation on `C:\`), cached strictly under `D:\Shriyu\visual-search-ai\storage\models\`, with `hustvl/yolos-tiny` as an optional approved fallback and `IDEA-Research/grounding-dino-tiny` deferred to future open-vocabulary phases.
- **Consequences**: Zero-install offline object detection runs cleanly in FP32 on CPU (`398.61 ms` median warm latency), constrained explicitly to the 80 closed-vocabulary COCO categories.

## ADR-009: In-Memory Canonical Region Cropping & SQLite XOR Domain Isolation
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Persisting raw image crops for every detected box inflates disk usage, while mixing global image vectors and cropped region vectors inside a single FAISS/NumPy index would corrupt image-level and object-level retrieval results.
- **Decision**: Store only canonical EXIF-corrected XYXY coordinates and fingerprints in `media_regions`, crop deterministically in memory during region CLIP encoding (`storage/embeddings/regions/<model_id>/<region_id>.npy`), add `vector_indexes.index_domain` (`'image'` | `'region'`), and enforce `(media_embedding_id) XOR (region_embedding_id, region_id)` via SQLite check constraint `ck_vector_index_entries_valid_entry_target_domain`.
- **Consequences**: Eliminates redundant crop image bloat while guaranteeing strict retrieval isolation and atomic cascade invalidation across both index domains.

## ADR-010: Training-Free Compositional Baselines & Stateless Schema Reuse
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `C:\` had `0.228 GiB` free at Phase 06 Resource Safety Gate with CPU-only `torch 2.13.0+cpu`, ruling out downloading/training `Combiner`, `Pic2Word`, or Grounding DINO models, while query-time composition does not justify storing ephemeral query tensors in SQLite.
- **Decision**: Keep Phase 06 completely stateless at the database layer (zero schema changes beyond `0004_phase05_object_regions`), reuse cached CLIP + RT-DETR artifacts, add `get_vectors_by_ids` to `VectorIndexBackend`, and provide transparent weighted embedding fusion, equivalent score-level fusion, experimental text-difference composition, and global-region context aggregation.
- **Consequences**: Clean separation between heuristic training-free baselines and future learned compositional modules without increasing disk pressure.

## ADR-011: Edge-Gap 2D Spatial Reasoning & Deterministic Non-LLM Parser
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Phase 05 demonstrated that `oq04` (`"a computer mouse next to a keyboard"`) regresses under single-object region crops (`MRR 0.3333`). Measuring center-to-center distance alone penalizes wide boxes (`keyboard`) sitting next to small boxes (`mouse`), while unconstrained LLMs violate local/resource constraints.
- **Decision**: Evaluate 2D spatial relations using box-to-box Euclidean `edge_distance <= 0.25` (plus `center_distance <= 0.75`) over distinct region pairs (`subject.region_id != object.region_id`), add explicit `pair_score` weighting and canonical COCO-alias class priors, and use a strict deterministic regex parser that declines ambiguous clauses instead of fabricating constraints.
- **Consequences**: Resolved the Phase 05 `mouse next to keyboard` regression cleanly to Rank 1 (`MRR 1.0`, `nDCG@5 0.967468`) while maintaining explicit 2D geometry limitations.

## ADR-012: Local FFmpeg/FFprobe Subprocess Extraction with Protocol Whitelisting & Transient Frame Cleanup
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `C:\` free space dropped to `~0.215 GiB`, blocking OpenCV/FFmpeg Python wrapper wheel installs, while unbounded extraction of raw full-resolution video frames would rapidly exhaust `D:\` headroom and RAM (`~2.03 GiB` available).
- **Decision**: Use already-installed local FFmpeg/FFprobe (`9.0.1-full_build-shared`) via `shell=False` argument lists prefixed with `-protocol_whitelist file`, strict local-path validation, bounded timeouts, `-vf select=...,showinfo` + `-fps_mode vfr` real-PTS extraction into ephemeral `D:\` staging dirs deleted immediately in `finally:`, lightweight preview thumbnails (`storage/thumbnails/video_frames/`), and cached CLIP ViT-B/32 without loading RT-DETR.
- **Consequences**: Zero extra Python packages or `C:\` disk consumption, `57.69 fps` uniform frame extraction, `< 960 MB` process RSS, and deterministic on-demand single-frame recovery via FFmpeg `-ss`.

## ADR-013: Four-Way Domain-Isolated VectorIndexEntry & Mean-Pooled Temporal Windows
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Video frame vectors and multi-second segment summary vectors operate at distinct temporal granularities and must remain isolated from global images and object crops while preserving collision-safe `int64` vector IDs and cascade deletions.
- **Decision**: Extend `VectorIndex.index_domain` (`image`, `region`, `video_frame`, `video_segment`), enforce a strict 4-way XOR check constraint on `VectorIndexEntry`, reuse normalized Float32 `NumpyExactIndex` (`clip-vit-base-patch32`), and provide sliding window mean-pooling (`normalize(mean(v_1..v_n))`) alongside query-time contiguous interval grouping (`max_gap_ms`, smoothing, temporal NMS, `tIoU`).
- **Consequences**: Zero cross-domain leakage across image, region, frame, and segment indexes, automatic cascade staleness/purge on video delete, and clear separation between static keyframe matching, order-agnostic segment summaries, and future temporal video-language encoders (`X-CLIP`/`VideoCLIP`).

## ADR-014: SQLite FTS5 BM25 Sparse Retrieval with Pure-Python Fallback (`0006`)
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `C:\` had `~0.407 GiB` free at Phase 08 inspection, forbidding external search engines or extra Lucene/Java/BM25 dependencies, while single-channel CLIP struggles on exact filenames and structured metadata terms.
- **Decision**: Verify compiled `sqlite3` FTS5 (`3.50.4`, `ENABLE_FTS5=True`), create `media_lexical_fts` (`unicode61 remove_diacritics 2`) + `lexical_documents` + delete trigger in migration `0006`, neutralize FTS5 syntax operators via quoted tokens (`build_safe_fts5_query`), pass `0.0` column-0 weight before the 6 text weights to align `bm25()`, negate negative FTS5 BM25 scores cleanly, and maintain a pure-Python BM25 fallback (`lexical_force_python_fallback`).
- **Consequences**: Sub-millisecond sparse retrieval (`0.747 ms` p50) across filenames, captions, verified COCO labels, datasets, and video metadata with zero external packages or fabrication of OCR/speech text.

## ADR-015: Explainable Heuristic Second-Stage Re-Ranking & Mandatory Pre-Rank Constraint Gate
- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Heavy neural cross-encoders violate zero-install `C:\` resource limits and risk obscuring why results rank higher or bypassing metadata/spatial exclusions if evaluated post-ranking.
- **Decision**: Enforce all hard filters (`media_type`, `dataset_id`, `image_format`, `exclude_class_labels`, `require_spatial_satisfaction`) prior to fusion and re-ranking, extract strictly observed features via availability masks (`FeatureBasedReranker`, non-probabilistic weights), and keep MMR diversity (`lambda`) and heuristic cosine no-match gating opt-in/explicit.
- **Consequences**: Auditable per-feature explanations, guaranteed zero leakage of disqualified items, `MRR@5 = 0.766667` (`+0.3472` over `dense_only`), and clear distinction between heuristic features and future learned rankers.

## ADR-016: Zero-Dependency Local Experiment Tracking & Resource-Gated Model Registry Extensions
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Neither `mlflow`, `faiss-cpu`, nor `torchvision` is installed globally, host physical RAM sits at `~0.41–0.56 GiB` free, and Phase 09 requires reproducible experiment tracking and comparison tables across alternative vision-language (`SigLIP`/`SigLIP2`/`OpenCLIP`/`ViT-B/16`) and open-vocabulary detection (`Grounding DINO`) models without downloading uncached weights.
- **Decision**: Implement lightweight local JSON/JSONL/CSV + Matplotlib tracking under `storage/experiments/` (`ml/evaluation/experiments/tracker.py`), extend `CLIPMultimodalEncoder` and approved registries with `AutoModel` / resource-gated metadata marked strictly `blocked_uncached_resource_gate` when artifacts are absent offline, and forbid automatic weight downloads during evaluation.
- **Consequences**: Complete deterministic experiment provenance (`metadata.json`, `metrics.json`, `per_query.json`, `summary.csv`, charts) stored cleanly on `D:\` without fabricating metrics for uncached models or risking RAM exhaustion.

## ADR-017: Leakage-Guarded Split Separation & Sample-Gated Probability Calibration
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Over a `32`-image workspace collection, naïve random query splitting leaks reworded paraphrases across `val` and `test`, while fitting Platt logistic or isotonic calibration on tiny counts (`< 15` positive/negative samples) creates overconfident false probabilities.
- **Decision**: Enforce Union-Find component splitting (`fixed_corpus_query_split` vs `unseen_media_split`) grouped by `paraphrase_group`, SHA-256 checksum, `16x16` near-duplicate visual similarity, and `collection_group`, add `lexical_field_weights` override forwarding on `HybridCommonOptions` for validation-only tuning, and hard-gate `LogisticRegression`/`IsotonicRegression` fitting behind `min_pos >= 15` and `min_neg >= 15`.
- **Consequences**: Zero paraphrase leakage across `dev/val/test`, honest `blocked_insufficient_labeled_samples` status when `train_negative_count = 6 < 15`, explicit `small_sample_warning` on cluster-bootstrap CIs (`n_clusters < 25`), and clean evidence preserving Phase 10 fine-tuning prerequisites.

## ADR-018: Non-Bypassable 13-Point Training Readiness Gate & Frozen-Base Adaptation First
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: The workspace currently holds `32` clean staged non-sensitive images with `0` human-verified captions on CPU-only `torch 2.13.0+cpu` (`~1.44–2.47 GiB` available physical RAM, `peft` uninstalled). Running unconstrained fine-tuning would overfit tiny toy data, exhaust memory, or falsify domain accuracy gains.
- **Decision**: Gate all real Phase 10 training workflows behind an explicit 13-point `TrainingReadinessReport` (`ready_for_training`, `ready_for_smoke_test_only`, `blocked_insufficient_data`, `blocked_insufficient_memory`, `blocked_insufficient_storage`, `blocked_incompatible_runtime`, `blocked_missing_annotations`), keep `openai/clip-vit-base-patch32` frozen and default, prioritize lightweight projection heads over cached embeddings for CPU practicality, implement pure-PyTorch `LoRALinear` natively without adding `peft`, and block smoke-test models from ever passing `evaluate_promotion_eligibility()`.
- **Consequences**: Real domain fine-tuning refuses safely (`blocked_insufficient_data`), while offline CLIP smoke runs verify gradients, Safetensors dual-SHA checkpoints, interrupt/resume, train-only mining, single-block LoRA gradients, and isolated vector indexes cleanly without polluting production baselines.

## ADR-019: Isolated Adapted Model Versioning & SQLite Single-Promoted Partial Index (`0007`)
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Adapted projection heads and LoRA checkpoints produce new embedding spaces incompatible with pretrained CLIP vectors; mixing them inside existing `MLModel` rows or `VectorIndex` generations silently corrupts cosine retrieval.
- **Decision**: Add `training_runs` and `adapted_model_versions` in Alembic `0007_phase10_model_adaptation`, require distinct `(model_identifier, model_revision)` rows per `AdaptedMultimodalEncoder` linked cleanly via `parent_ml_model_id`, enforce at most one promoted version via SQLite partial unique index `ix_uq_adapted_model_versions_single_promoted`, and provide one-call `rollback_to_parent()`.
- **Consequences**: Complete isolation of baseline CLIP assets, embeddings, and vector indexes alongside transactional promotion and instant rollback guarantees.

## ADR-020: SQLite-Backed Local Job Orchestration & Serialized Inference Lock (`0008`)
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: In-memory FastAPI background tasks lose state across restarts, cannot prevent duplicate concurrent ML reprocessing of the same media/dataset, and risk SQLite write-lock contention or RAM exhaustion on the 15.7 GB host when search requests overlap heavy detection/encoding jobs.
- **Decision**: Extend `processing_jobs` in Alembic `0008_phase11_job_orchestration` with `media_asset_id`, `dataset_id`, `parent_job_id`, `current_stage`, `progress_percent`, `request_fingerprint`, `payload_json`, `result_summary_json`, `cancel_requested_at`, `interrupted_at`, and `updated_at`; execute background tasks inside `LocalJobManager` (`ThreadPoolExecutor(max_workers=1)`, `job_max_queue_size=32`) opening isolated `db.session_scope()` sessions under shared `ml_inference_lock` (`threading.RLock`), enforcing cooperative cancellation at stage boundaries and marking stale active jobs `interrupted` at startup without introducing Redis or Celery.
- **Consequences**: Zero external broker dependencies, restart-safe auditability with linked retries, `409 duplicate_job_conflict` deduplication, and zero SQLite lock errors across concurrent benchmark probes (`concurrent_errors=[]`).

## ADR-021: Discriminated Unified Search Facade & Zero-Load Read-Only Insights
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Phases 04–09 accumulated specialized endpoints across `/v1/search/*`, `/v1/indexes/*`, `/v1/models/*`, and offline evaluation/training modules whose differing score scales, legacy route schemas, and host filesystem artifact fields pose integration hazards for a Next.js UI.
- **Decision**: Add `UnifiedSearchService` (`/v1/search`, `/upload`, `/capabilities`, `/profiles`) validating `(mode, target)` compatibility (`422 invalid_search_combination`), enforcing deterministic rule-based `auto` routing, returning typed `result_type`-discriminated hits alongside explicit `score_semantics` disclaimers, keeping all Phase 04–09 endpoints intact, and exposing read-only `/v1/dashboard/summary`, `/v1/models/{status,default,adaptations}`, `/v1/training/*`, and `/v1/evaluation/*` endpoints that sanitize host paths, preserve real/synthetic/smoke provenance tags, and avoid loading CLIP or RT-DETR weights into memory.
- **Consequences**: Frontend integration reads a single `docs/openapi.json` (`91` paths, `98` operations) without risking idle RAM bloat (`~278.8 MB`), hidden neural fallback guesses, or host path disclosure.

## ADR-022: Next.js 16 WorkerThreads Compilation & Bundled Local Fontsource Typography
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Running `next build` on Windows hit PostCSS child-process `EACCES 127.0.0.1` loopback errors with Next.js 16 default IPC worker spawning, and `next/font/google` requires external internet access during build/runtime.
- **Decision**: Configure `experimental.turbopackPluginRuntimeStrategy: "workerThreads"` + explicit `turbopack.root` in `frontend/next.config.ts`, bundle `@fontsource/inter` and `@fontsource/jetbrains-mono` inside `frontend/src/app/globals.css`, pin `vitest@^3.2.4` + `@vitejs/plugin-react@^4.5.2` + `jsdom@^26.1.0` cleanly with npm cache on `D:\Temp\npm-cache`, and disable Next telemetry (`NEXT_TELEMETRY_DISABLED=1`).
- **Consequences**: Deterministic offline compilation (`12` routes, `.next/static 2.84 MB`) with zero Google Fonts or CDN network requests at build or serving time.

## ADR-023: Non-Probabilistic Score Display & OpenAPI Payload Parity
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Cosine similarity (`~0.24`), negated SQLite BM25, RRF ranks, and re-ranking totals are heterogeneous uncalibrated ranking signals rather than calibrated confidence probabilities, while live browser E2E testing surfaced two UI/OpenAPI divergences (`VideoMetadataOut.average_frame_rate` returned as rational FFprobe strings like `"4/1"`, and `DatasetCreateRequest.dataset_type` restricted to `custom|local_folder|caption_manifest|mixed`).
- **Decision**: Render all retrieval scores strictly in monospace decimals (`formatScore`) alongside explicit `score_semantics` banners without `%` fabrication, preserve `Real workspace eval` vs `Synthetic smoke test` tags and read-only `blocked_insufficient_data` training gates, parse rational/numeric frame rates cleanly in `formatFrameRate()`, and align `createDatasetSchema` and `datasets/page.tsx` to `docs/openapi.json` enums.
- **Consequences**: Accurate multimodal transparency with zero fabricated probabilities, reliable dataset creation/media-detail rendering, and zero console/page/external-network errors in full-stack verification.

## ADR-024: Canonical `balanced_hybrid` Alias Alignment, Read-Only Integrity Audits & Reproducible Offline Demo Fixtures
- **Date**: 2026-12-23
- **Status**: Accepted
- **Context**: Final Phase 13 auditing exposed that `"phase09_validated_hybrid"` inside `UnifiedSearchService` mapped to `"multimodal_balanced"` instead of `"balanced_hybrid"` (`422 invalid_retrieval_profile` on default `Auto` queries), PowerShell 5.1 failed on stderr output under `$ErrorActionPreference="Stop"`, `pipelines/video/video_benchmark.py` hardcoded `D:\Temp`, and new users cloning from GitHub lack access to private workstation asset folders.
- **Decision**: Fix `"phase09_validated_hybrid"` -> `"balanced_hybrid"` with unit regression tests, make `D:\Temp` conditional in `video_benchmark.py`, exclude generated `*.tsbuildinfo` in `.gitignore`, provide read-only `scripts/verify_integrity.py` + safe Windows startup scripts (`start_backend.ps1`, `start_frontend.ps1`, `verify_system.ps1`), and ship `scripts/prepare_demo_corpus.py` generating copyright-free synthetic PNGs and a 6s H.264 MP4 manifest locally under git-ignored `datasets/processed/demo_corpus/`.
- **Consequences**: Zero-friction offline demonstration, verified end-to-end default `Auto` hybrid retrieval, safe read-only DB/storage/model checksum audits, and full cross-environment portability without adding dependencies or fabricating metrics.




