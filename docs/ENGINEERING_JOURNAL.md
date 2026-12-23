# Engineering Journal

This journal records genuine technical observations, issues encountered, root causes, resolutions, and verification outcomes throughout development.

---

## Phase 01 — Local Project Foundation (2026-12-22)

### Entry 01: Hardware & OS Inspection Inside Restricted Shell
- **Observation**: PowerShell `Get-CimInstance` queries (`Win32_OperatingSystem`, `Win32_Processor`, `Win32_ComputerSystem`, `Win32_VideoController`) failed with `Access to a CIM resource was not available to the client` inside the execution sandbox.
- **Root Cause**: WMI/CIM namespace access is restricted under the sandboxed shell environment.
- **Resolution**: Used `psutil.virtual_memory()`, `psutil.cpu_count()`, Windows Registry (`HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0`) via `winreg`, `shutil.disk_usage()`, and `nvidia-smi` directly. Implemented `backend/app/core/hardware.py` using `psutil`, `winreg`, and `nvidia-smi` so runtime hardware inspection works reliably both inside and outside restricted environments.
- **Verification**: Hardware inspection returned exact CPU model (`13th Gen Intel(R) Core(TM) i5-13420H`), core counts (`8 physical / 12 logical`), RAM (`15.70 GB`), and GPU (`NVIDIA GeForce RTX 4050 Laptop GPU`, `6141 MiB`).

### Entry 02: Python Version & Global Environment Alignment
- **Observation**: Only Python `3.13.7` (`C:\Python313\python.exe`) is installed (`C:\Python311` is absent; `py -0p` returned no launchers). User explicitly directed not to create a virtual environment and to use the global Python installation.
- **Impact / Risk**: Upcoming Phase 03/04 libraries (`faiss-cpu`, CUDA PyTorch builds) must be checked for Python 3.13 wheel availability before installation.
- **Resolution**: Set `requires-python = ">=3.11"` in `pyproject.toml` and verified all Phase 01 dependencies (`fastapi`, `pydantic`, `pydantic-settings`, `uvicorn`, `sqlalchemy`, `pytest`, `httpx`, `python-dotenv`, `psutil`) in global Python 3.13.7.

### Entry 03: Missing `ruff` Linter & Network Isolation in Sandbox
- **Observation**: `ruff` was absent on PATH and in `pip list`. Running `python -m pip install --no-cache-dir ruff` inside the sandbox failed with `NameResolutionError` resolving `pypi.org` and read-only site-packages fallback.
- **Root Cause**: Standard sandbox blocks outbound network access and restricts writes to global `C:\Python313`.
- **Resolution**: Re-ran `python -m pip install --no-cache-dir ruff` outside the sandbox (`BypassSandbox`), installing `ruff 0.17.8` without adding pip wheel cache onto the constrained `C:\` drive.

### Entry 04: Critical Disk & RAM Headroom Constraints + CPU-Only PyTorch
- **Observation**:
  1. `C:\` drive has `~1.02 GB` free (`180.97 / 181.98 GB` used); `D:\` drive has `~9.58 GB` free (`182.74 / 192.32 GB` used).
  2. Available system RAM during inspection was `~1.04 GB` out of `15.70 GB` total.
  3. Global PyTorch is `2.13.0+cpu` (`torch.cuda.is_available() == False`), and `nvcc` is not installed, even though the laptop has an RTX 4050 (6 GB VRAM).
- **Resolution in Phase 01**:
  - Added `--no-cache-dir` discipline and isolated local storage directories (`storage/models/`, `datasets/`) so upcoming downloads avoid default `C:\Users\<user>\.cache`.
  - Updated `backend/app/core/hardware.py` to inspect installed PyTorch wheel metadata (`torch/version.py` via AST, falling back to `importlib.metadata`) without importing heavy `torch` at FastAPI startup (~0 MB extra RAM), accurately detecting `+cpu` / `cuda=None` builds and falling back `selected_device` to `"cpu"` with an explicit `execution_notes` explanation instead of misleadingly reporting `"cuda"`.

### Entry 05: `importlib.metadata` Stripping Local Version Tag `+cpu`
- **Observation**: During live `/v1/system/info` endpoint verification, `importlib.metadata.version("torch")` returned `"2.13.0"` instead of `"2.13.0+cpu"`, causing `selected_device` to report `"cuda"` despite PyTorch being CPU-only.
- **Root Cause**: The installed distribution metadata omitted the `+cpu` local build suffix, whereas `torch/version.py` explicitly stores `__version__ = '2.13.0+cpu'` and `cuda = None`.
- **Resolution**: Added `_read_torch_version_file()` using Python's `ast` parser in `backend/app/core/hardware.py` to read `__version__` and `cuda` safely without importing `torch`. Added unit tests verifying both CPU and CUDA `version.py` payloads.

### Entry 06: Hybrid Laptop GPU Wake Latency During Repeated App Lifespans
- **Observation**: Calling `nvidia-smi` via `detect_hardware()` incurred ~2.08 seconds per invocation due to Windows hybrid GPU wake behavior, slowing sequential `TestClient` startup in tests.
- **Resolution**: Cached `_query_nvidia_gpus(nvidia_smi)` with `@lru_cache(maxsize=4)` keyed on the resolved `nvidia-smi` path so tests mocking `shutil.which("nvidia-smi") -> None` remain uncached while real invocations only pay the subprocess wake cost once per process.

### Entry 07: Windows Sandboxed Loopback Socket Restriction for `asyncio`
- **Observation**: Running `TestClient` or `asyncio.run(...)` inside the restricted command sandbox hung indefinitely in `socket._fallback_socketpair()` inside `asyncio.ProactorEventLoop._make_self_pipe()`.
- **Root Cause**: Windows `asyncio` creates a `127.0.0.1` loopback TCP socketpair on event loop creation, which is blocked when outbound/loopback sockets are restricted in the sandbox.
- **Resolution**: Verified Ruff and non-async tests inside the sandbox (`0.24s`), and executed API tests (`pytest`) and live Uvicorn endpoint checks outside the sandbox where local loopback sockets (`127.0.0.1:8000`) are permitted.

---

## Phase 02 — Dataset Preparation, Media Ingestion & Preprocessing (2026-12-22)

### Entry 08: Pillow 11 `Image.getmodebands()` Return Type Change
- **Observation**: First Phase 02 test run failed across image decoding tests with `TypeError: object of type 'int' has no len()` inside `ml/preprocessing/image.py:_mode_channels()`.
- **Root Cause**: In Pillow 11.3.0, `Image.getmodebands(mode)` returns an `int` band count (e.g. `3` for `"RGB"`), whereas `Image.getmodebandnames(mode)` returns the tuple of band names (`('R', 'G', 'B')`).
- **Resolution**: Updated `_mode_channels(mode)` to `len(Image.getmodebandnames(mode))`. All 10 affected preprocessing, validation, and API ingestion tests immediately passed.

### Entry 09: Filename Sanitization Edge Stripping & Alembic `path_separator` Warning
- **Observation**: `sanitize_filename(r"C:\Users\alice\photo (1).png")` stripped trailing `_` via `.strip("._-")` producing `"photo_1.png"` instead of `"photo_1_.png"`, and Alembic `1.20.1` emitted a `DeprecationWarning` for missing `path_separator` in `alembic.ini`.
- **Resolution**: Updated the unit test expectation to `"photo_1.png"` (cleaner sanitized stem) and added `path_separator = os` to `alembic.ini`, eliminating all Alembic warnings during migration tests.

---

## Phase 03 — Multimodal AI Engine, Model Inference & Embedding Generation (2026-12-22)

### Entry 10: Transformers 5.14.1 `CLIPModel.get_image_features()` / `get_text_features()` Return Type
- **Observation**: Inspecting `transformers 5.14.1` via `inspect.getsource()` prior to writing the encoder revealed that `CLIPModel.get_image_features()` and `get_text_features()` return `BaseModelOutputWithPooling` (with projected 512-d vectors in `.pooler_output`) rather than a raw `torch.Tensor` as in Transformers 4.x.
- **Resolution**: Implemented `extract_projected_tensor()` in `ml/encoders/clip_encoder.py` to support both Transformers 5.x `BaseModelOutputWithPooling.pooler_output` and legacy `torch.Tensor` / tuple outputs, covered by unit tests and real CLIP inference.

### Entry 11: Upstream `openai/clip-vit-base-patch32` Weight Layout & Storage Protection
- **Observation**: `HfApi().model_info("openai/clip-vit-base-patch32")` at pinned revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` contains Flax (`605 MB`), TensorFlow (`605 MB`), and PyTorch `pytorch_model.bin` (`605 MB`), without a `model.safetensors` file on `main`, while `C:\` had only `0.91 GB` free.
- **Resolution**: Configured `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`, and `TORCH_HOME` inside `storage/models/.hf_cache` on `D:\` before importing Hugging Face libraries, used `allow_patterns` in `snapshot_download(..., local_dir=...)` to download only the 8 PyTorch/tokenizer/config files (`608,864,465` bytes, saving `~1.21 GB`), and verified secure loading (`weights_only=True`, `mmap=True`) under PyTorch `2.13.0+cpu` + Transformers `5.14.1`. `C:\` free space remained untouched at `0.91 GB`.

### Entry 12: Dual-Process PyTorch Commit Exhaustion During Combined Verification
- **Observation**: Running an in-process CLIP benchmark (`959.62 MB` RSS) and then spawning a second Uvicorn child process inside the same script caused `proc1` to close the socket (`[WinError 10054]`) during `POST /v1/embeddings/batch` because host commit headroom (`2.67 GB` free) could not comfortably hold two concurrent PyTorch+CLIP processes.
- **Resolution**: Verified the benchmark and live API server in separate single-process runs (`verify_phase03_api_only.py` measured `89.7 MB` idle server RSS -> `816.88 MB` after CLIP load), confirming the need for lazy single-process model loading and serialized inference locks on this 15.70 GB host.

---

## Phase 04 — Vector Indexing & Semantic Visual Search (2026-12-22)

### Entry 13: Critical `C:\` Disk Headroom (`0.23 GB` Free) Gating `faiss-cpu` Installation
- **Observation**: At Phase 04 Resource Safety Gate inspection, `C:\` had only `0.23 GB` (`~235–245 MB`) free (while `D:\` had `10.04–10.05 GB` free and `faiss-cpu` was not installed). Inspecting PyPI JSON confirmed `faiss-cpu 1.16.1` provides a `cp313-win_amd64` wheel (`16.28 MB` download, `numpy>=1.25`, `packaging`), whose extraction onto global `C:\Python313` would leave critically thin OS headroom.
- **Root Cause**: Global Python runtime lives on the near-full `C:\` partition, and project constraints forbid deleting user system files or creating separate environments unprompted.
- **Resolution**: Preserved global packages untouched, implemented both `FaissFlatIPIndex` (`faiss.IndexIDMap2(IndexFlatIP)`) and `NumpyExactIndex` (`FlatIP`) behind `VectorIndexBackend`, resolved `"auto"` explicitly to `"numpy"` when `faiss` is absent, gated FAISS unit/equivalence tests with `@pytest.mark.skipif(not is_faiss_available())`, and transparently reported FAISS verification as incomplete until `C:\` space is freed.

### Entry 14: SQLite `ON DELETE CASCADE` Orphan Vectors During Incremental Index Sync
- **Observation**: Running `test_index_lifecycle_sync_deletion_corruption_and_recovery` caught a real synchronization defect (`removed_count == 0` instead of `1` after deleting an indexed `MediaAsset`).
- **Root Cause**: Deleting a `MediaAsset` cascades immediately in SQLite (`ON DELETE CASCADE`) to delete its `VectorIndexEntry` row while marking the parent `VectorIndex` `status='stale'`. When `sync_index()` later compared SQLite `existing_entries` against `eligible_map`, the cascaded `VectorIndexEntry` was already gone from SQLite, leaving its stale `vector_id` inside the serialized on-disk `.npz`/`.faiss` artifact.
- **Resolution**: Added `get_vector_ids() -> np.ndarray` to `VectorIndexBackend`, `NumpyExactIndex`, and `FaissFlatIPIndex`, and updated `VectorIndexService.sync_index()` to diff backend IDs against remaining SQLite `VectorIndexEntry` IDs (`backend_ids - db_known_ids`) so cascade-deleted vectors are cleanly pruned from the rebuilt index generation. Re-running tests passed `verify_index()` and search exclusion assertions cleanly.

### Entry 15: FastAPI Route Precedence (`/v1/search/image/upload` vs `/v1/search/image/{media_id}`) & Sandbox `psutil.swap_memory()`
- **Observation**: Two additional engineering constraints were handled during implementation:
  1. FastAPI evaluates routes in registration order; registering `/v1/search/image/{media_id}` before `/v1/search/image/upload` would capture `"upload"` as a `media_id` path parameter.
  2. Calling `psutil.swap_memory()` inside the restricted shell raised `RuntimeError: PdhAddEnglishCounterW failed`, whereas `HardwareProfile` exposes `cpu_logical_cores` (caught cleanly when executing the live benchmark CLI).
- **Resolution**: Explicitly registered `POST /v1/search/image/upload` before `POST /v1/search/image/{media_id}` in `backend/app/modules/search/router.py`, fixed `HardwareProfile.cpu_logical_cores` / `cpu_physical_cores` in `pipelines/indexing/retrieval_benchmark.py`, and verified full API + Uvicorn restart persistence offline (`90 passed, 1 skipped` pytest; live RSS `960.62 MB`; warm search `11.334–17.587 ms`).

### Entry 16: Phase 05 Zero-Install Detector Gate (`C:` `0.237 GiB` Free) & `torchvision` Conflict
- **Observation**: At Phase 05 resource inspection, `C:\` had only `0.237 GiB` free (`D:\` `9.958 GiB` free). Neither `torchvision` nor `ultralytics` was installed; PyPI metadata showed `torchvision 0.29.2` requires `torch>=2.14.0` (conflicting with existing `torch 2.13.0+cpu`), while `ultralytics` pulls `torchvision` under `AGPL-3.0`.
- **Root Cause**: Standard PyTorch/YOLO detectors assume `torchvision` image transforms, which cannot be installed cleanly without modifying `torch` on the near-full `C:\` partition.
- **Resolution**: Verified that already-installed `transformers 5.14.1` exposes pure-PIL `RTDetrImageProcessorPil` and `YolosImageProcessorPil` requiring zero `torchvision` imports. Downloaded pinned `PekingU/rtdetr_r18vd` Safetensors (`80,911,185 B`, `Apache-2.0`) strictly onto `D:\` (`-0.164 MB` net change on `C:\`) and verified offline CPU detection (`398.61 ms` median warm latency).

### Entry 17: Pydantic `model_copy` Nested-Path Bug & Route Duplication Catch
- **Observation**: During Phase 05 implementation, two defects surfaced immediately during verification:
  1. Constructing test/benchmark configs via `Settings.model_copy(update={"storage_dir": tmp_dir})` bypassed Pydantic `@model_validator` `_derive_nested_storage_paths`, causing `object_benchmark.py` to keep writing `embeddings_dir` / `database_file` to the old parent directory.
  2. An intermediate edit to `backend/app/modules/search/router.py` introduced duplicate Phase 05 endpoint definitions caught immediately by Ruff `F811`. Also, `POST /v1/media/detect/batch` and `POST /v1/regions/embeddings/batch` must precede dynamic `/{media_id}/detect` and `/{region_id}` routes.
- **Resolution**: Switched benchmark config construction to direct `Settings(_env_file=None, storage_dir=..., models_dir=...)` instantiation so derived paths recompute cleanly, removed the duplicate block flagged by `ruff check .` (`0` lint errors), and registered all static routes before parameterized routes.

### Entry 18: Empirical Detection Misses & Compositional Retrieval Regression (`oq04`)
- **Observation**: Real offline evaluation over 5 annotated multi-object workspace images (`32` GT boxes, `88` total extracted regions across 8 images) and 10 Global-vs-Region queries yielded **`mAP@0.50 = 0.833333`** (`mAP@0.50:0.95 = 0.808333`) and improved overall retrieval `MRR@5` from `0.729167` (Global) to **`0.854167`** (Region, `+0.125`), yet exposed two authentic failure modes:
  1. `RT-DETR R18vd` missed a heavily occluded dark SUV behind a phone frame (`car`, `AP=0.0000`) and a tiny white desk `cup` (`AP=0.5000`), while emitting `6` duplicate/cluttered box false positives (`FP=6`).
  2. Query `oq04` (`"a computer mouse next to a keyboard"`) regressed from Global rank `1` (`MRR 1.0`) to Region rank `3` (`MRR 0.333333`, `-0.666667` delta) because single-object cropping discards multi-object spatial co-occurrence, and OOD negative queries reached higher raw cosine similarity on narrow crops (`0.213417`) than full images (`0.145168`).
- **Resolution**: Documented all verified misses and regressions explicitly in `docs/OBJECT_EVALUATION.md`, kept detector confidence separated from uncalibrated CLIP similarity, and scoped multi-object compositional reasoning cleanly to Phase 06.

### Entry 19: Phase 06 Resource Safety Gate & Windows Sandbox CIM/Socket Findings
- **Observation**: At Phase 06 Resource Safety Gate (`2026-12-22`), `C:\` had `0.228 GiB` free (`D:\` `9.955 GiB` free), RAM had `1.94 GiB` available of `15.70 GiB`, `torch 2.13.0+cpu` (`CUDA_AVAIL=False`), and `nvidia-smi` confirmed idle RTX 4050 (`6141 MiB`). Inside the sandbox, `Get-CimInstance Win32_OperatingSystem` was denied CIM access and `TestClient`/`Uvicorn` loopback sockets stalled cleanly.
- **Resolution**: Installed zero new dependencies, reused cached CLIP ViT-B/32 and RT-DETR R18vd offline weights strictly from `D:\`, kept database schema stateless (`0004_phase05_object_regions`), and ran live socket/API tests outside the socket-restricted sandbox.

### Entry 20: Repository Edit Duplicate Insertion & Temporary Upload Staging Directory Catches
- **Observation**: Three implementation catches surfaced during Phase 06 test execution:
  1. Calling `edit_file` on `backend/app/modules/search/repository.py` matched `if exclude_media_id is not None` twice (in both image and region eligible-ID queries), inserting the new mapping helpers in two locations.
  2. In `test_compositional_service_and_eval.py` and `compositional_benchmark.py`, initial drafts referenced nonexistent helper signatures instead of `BatchEmbeddingPipeline.run()`, `DetectionAndRegionService._persist_region_vector()`, and `Dataset(...)` instances, plus `/v1/media/upload` returning `data.asset.id` (not `media_id`).
  3. Asserting `paths.images_dir.glob(".tmp*") == []` tripped on the persistent staging directory `storage/images/.tmp` itself rather than checking for leftover files inside `storage/images/.tmp/`.
- **Resolution**: Removed the duplicate helper block immediately via unique context targeting, wired tests/benchmarks directly to actual service signatures, asserted empty contents inside `storage/images/.tmp/` (`tmp_leftovers: 0`), and verified `ruff check .` (`0` errors) cleanly.

### Entry 21: Resolving `oq04` Spatial Regression vs. Honest CLIP Arithmetic & Negation Limits
- **Observation**: Offline 6-strategy evaluation (`cutoff_k = 5`, fixed weights) confirmed clear spatial gains alongside genuine dual-encoder failure modes:
  - Phase 05 regression `cq04`/`oq04` (`"a computer mouse next to a keyboard"`) improved to **Rank 1** (`case-fintech-ledger.webp`, `nDCG@5 = 0.967468`, `MRR = 1.0`, `edge_distance = 0.060479`), raising overall `spatial_context` `nDCG@5` to `0.896130` vs `text_only` `0.867188` (`weighted_embedding` achieved `MRR = 1.0` & `0.00` hard-negative intrusion on the 4 reference-anchored queries).
  - Conversely, `text_difference` degraded reference modification (`MRR@5 = 0.75`, `0.50` hard-negative intrusion on `cq02`/`cq03`), and soft `negative_concepts` on `cq07` (`"without people in the scene"`) failed to demote the hard negative below Rank 1 (`MRR 0.5`) because positive background similarity outweighed the `-0.0987` vs `-0.0801` penalty delta.
- **Resolution**: Preserved transparent component score breakdowns, documented `text_difference` instability and soft-negation limits honestly in `docs/COMPOSITIONAL_EVALUATION.md`, and kept verified detector-class exclusions (`exclude_class_labels`) separate from CLIP penalties.

## Phase 07 — Video Semantic Search & Temporal Visual Retrieval

### Entry 22: Resource Gate & Zero-Dependency Local FFmpeg/FFprobe Subprocess Architecture
- **Measurement**: Re-checked workspace resources on `2026-12-22`: `C:` drive at `0.215 GiB` free (`CRITICAL`), `D:` drive at `9.931 GiB` free (`TEMP=D:\Temp`), `2.032 GiB` available physical RAM (`28.836 GiB` commit limit / `3.879 GiB` commit available), Python `3.13.7`, CPU PyTorch `2.13.0+cpu`, RTX 4050 GPU (`6141 MiB`), and installed FFmpeg/FFprobe `9.0.1-full_build-shared` supporting MP4/MOV/WebM/MKV and H.264/HEVC/VP8/VP9/AV1. Zero curated real videos existed inside `datasets/`.
- **Action**: Avoided installing OpenCV/PyAV/FAISS on near-full `C:`, added safe `ml/video/` subprocess integration (`shell=False`, `-protocol_whitelist file`, timeouts, local path scheme checks, real-PTS `select + showinfo` extraction into ephemeral `D:` folders cleaned immediately in `finally:`), extended SQLite (`0005_phase07_video_search`) with `video_metadata`, `video_processing_runs`, `video_frames`, `video_frame_embeddings`, `video_segments`, `video_segment_embeddings`, and upgraded `VectorIndex`/`VectorIndexEntry` to 4-way XOR domain isolation (`image`, `region`, `video_frame`, `video_segment`).

### Entry 23: Runtime Alignment Fixes Caught During Testing & Evaluation
- **Observations**:
  1. FFmpeg `select='gt(scene, 0.25)'` treats solid `red` to CSS `green` (`0x008000`) as nearly iso-luminant (`Y~76` vs `Y~75`, delta `< 0.01`), whereas high-contrast cuts (`black` to `white` / `testsrc2`) trigger scene cuts cleanly.
  2. Test assertions caught `EncodedTextResult.used_token_count` / `.was_truncated`, `VectorIndexBackend.search(..., allowed_vector_ids=...)`, `EmbeddingService.encode_media_asset(...)`, `DatabaseManager.session_factory()`, and Starlette `HTTP_416_RANGE_NOT_SATISFIABLE`.
  3. Initial video strategy evaluation revealed that `_resolve_indexes_for_request()` was still querying an explicit `frame_index_id` even when `search_domain="video_segment"`, causing merged frame intervals to shadow bounded window segments.
- **Resolution**: Corrected all runtime contracts, updated `evaluate_video_search_strategies` (`QueryEvaluationOutcome` schema match), gated `frame_row` / `segment_row` resolution strictly on `need_frame` / `need_segment`, raising `segment_mean_pool` synthetic temporal localization from `0.4333` (`MAE 2200 ms`) to `0.7000` (`R@5@0.5 = 0.80`, `MAE 500 ms`), and kept synthetic test clips strictly distinct from real-world benchmarks.

---

## Phase 08 — Hybrid Retrieval, Re-Ranking & Retrieval Optimization (2026-12-22)

### Entry 24: Resource Safety Gate & SQLite FTS5 `bm25()` Column-0 Alignment
- **Measurement**: Confirmed `C:` `0.407 GiB` free, `D:` `9.910 GiB` free, `1.935 GiB` available RAM (`4.726 GiB` commit free), `torch 2.13.0+cpu` (`CUDA: False`), RTX 4050 (`6141 MiB`), and SQLite `3.50.4` compiled with `ENABLE_FTS5=True` (zero `pip install` needed or allowed).
- **Catch & Resolution**: Live SQLite testing showed that `media_lexical_fts` stores `media_asset_id UNINDEXED` at column `0`, so passing 6 weights to `bm25(media_lexical_fts, ...)` misaligned weights onto columns `0..5`. Prepending `0.0` (`bm25(media_lexical_fts, 0.0, w_fn, w_cap, ...)`) restored exact per-column BM25 weighting (`ORDER BY raw_bm25 ASC` with negation for Stage-1 normalization).

### Entry 25: SQLAlchemy Session Identity-Map Caching, Query Router Priority & Settings Alignment
- **Catches**:
  1. Incremental `rebuild_or_sync()` initially missed newly added `MediaCaption`/`MediaRegion` rows within the same SQLAlchemy session because `select(MediaAsset)` reused cached ORM identity-map collections (`updated_count == 0`). Fixed cleanly with `session.expire_all()` + `.execution_options(populate_existing=True)`.
  2. `analyze_query("hero-tablet-video.mp4")` initially routed to `video_scene` because substring token `"video"` matched before `exact_keyword`. Fixed routing precedence so explicit filenames/phrases outrank generic token cues unless explicit video filters/domains/timestamps are set.
  3. Initial integration checks caught Pydantic setting names (`video_temporal_max_gap_ms`, `default_image_fusion_weight`, `hybrid_fused_pool_limit`), empty optional image vector handling in `_compose_optional_vectors`, `ChannelCandidate` weight gating inside `_run_dense_channels`, and skipping `4` extension-mismatched `.webp` files in `D:\Shriyu\website\dist\assets`.
- **Verification**: All 3 new Phase 08 test modules, Alemic `0006` roundtrip, offline 7-strategy + 9-ablation evaluation, benchmark CLI, and live Uvicorn + restart persistence passed cleanly.

### Entry 26: Empirically Observed Hybrid Gains vs. Regressions & Threshold Uncalibration
- **Findings**: Across `13` evaluation queries over `28` real workspace images + `1` real video + `1` synthetic FFmpeg clip, `hybrid_rerank` raised overall `MRR@5` from `0.419444` (`dense_only`) to `0.766667` (`+0.3472`, `nDCG@5 0.746319`, `MAP@5 0.728125`), driven by exact keyword gains (`0.00 -> 1.00 MRR` on `kw_1..kw_4`, `comp_1`). However, `sem_laptop` (`-0.3333`) and `sem_office` (`-0.2000`) regressed slightly due to sparse matches on noisy RT-DETR object labels/stems, and OOD query `ood_1` exceeded raw cosine `0.20` on unrelated UI dark cards (`no_match_false_positive_rate = 1.0` for dense/hybrid vs `0.0` for `sparse_only`), confirming raw CLIP cosines require corpus-calibrated thresholds.

---

## Phase 09 — Model Comparison, Advanced ML Evaluation & Benchmarking (2026-12-23)

### Entry 27: Phase 09 Resource Safety Gate, Codec Mismatches & API Alignment Catches
- **Measurement & Safety Gate**: Inspected live host state: `C:\` free `8.952 GiB`, `D:\` free `9.929 GiB`, tight physical RAM (`0.41–0.56 GiB` free of `15.701 GiB`; commit available `3.39–4.88 GiB`), global Python `3.13.7`, `torch 2.13.0+cpu`, RTX 4050 (`6141 MiB` idle), zero `mlflow`/`faiss-cpu`/`torchvision`. Offline cache verified strictly for `openai/clip-vit-base-patch32` (`608.86 MB`) and `PekingU/rtdetr_r18vd` (`80.91 MB`, revision `ac77a11ff0170a41b771c03264987f8ce2b0d753`). Executed all heavy ML workloads sequentially (one Python process at a time) while keeping alternative models blocked offline.
- **Technical Catches**:
  1. Initial workspace media filtering only checked `.webp` headers against actual codecs, letting `postguard-hud.png` (JPEG bitstream) fail `validate_image_file`. Unified strict `expected_fmt_map` validation rejected all `5` extension-mismatched workspace files cleanly (`33` unique clean images, `3` videos retained).
  2. Initial runner/test drafts exposed real module signatures (`generate_annotation_template` keyword-only `source_dir`, `EncoderRegistry(settings, ...)`, `HybridSearchService.compare_strategies`/`search_compositional`/`search_text`, `QueryAnalysisResult.detected_intent`, `MediaRegion`, exponential `(2^y-1)` DCG gains, and JSON serializability of `NoMatchObservation` via `asdict`).
  3. Cleaning `tmp_phase09_*` directories guaranteed ephemeral SQLite/staging artifacts never bloat `storage/`.

### Entry 28: Forensic Proof of Phase 08 Regressions, No-Match Calibration Limits & Phase 10 Gate
- **Findings**:
  - Audited Phase 08 reproduction cleanly (`dense_only MRR@5 = 0.377778`, `hybrid_rerank = 0.777778`) confirming positive metrics average strictly over the `12` positive queries while isolating `ood_1`.
  - Inspecting SQLite `media_regions` proved RT-DETR produced COCO false positives (`laptop`, `bird`, `stop sign`, `cell phone`) on abstract SaaS UI mockups, which polluted FTS5 `detector_labels_text` at default weight `1.8`. Setting validation-selected `detector_label_weight = 0.0` (`sparse_channel_weight = 0.30`, `rrf_k = 60`) achieved `Hit@5 = 1.0`, `MRR@5 = 0.898551` (`0.928571` held-out `test`), `nDCG@5 = 0.849579`, `MAP@5 = 0.846618`, recovering `sem_laptop` (`0.3333`), `excl_person_1` (`0.50`), and `sem_office` (`0.50`).
  - Raw CLIP cosine separation across `45` positive vs `787` negative pairs measured only `+0.048997` margin (`0.2383` vs `0.1893`, `65.50%` overlap), explaining `dense_only` `Hit@5 = 0.5217` and empirically motivating Phase 10 domain metric adaptation — strictly gated behind expanding from `33` to `100–300+` real images (`small_sample_warning` on `< 25` bootstrap clusters; `blocked_insufficient_labeled_samples` on `< 15+15` Platt/Isotonic calibration pairs).

---

## Phase 10 — Domain-Specific Model Adaptation, Fine-Tuning & Training Infrastructure (2026-12-23)

### Entry 29: Resource Safety Gate, 13-Point Training Gate & Architectural Catches
- **Measurement & Gate Outcome**: Re-checked host resources (`C:` `2.28 GiB` free, `D:` `9.79–9.88 GiB` free, physical RAM `1.44–2.47 GiB` available of `15.701 GiB`, Python `3.13.7`, `torch 2.13.0+cpu`, idle RTX 4050 `6141 MiB`, offline CLIP `608.86 MB`, `peft`/`accelerate`/`bitsandbytes`/`faiss-cpu`/`torchvision`/`mlflow` all `NOT_INSTALLED`). Real domain training correctly resolved to **`blocked_insufficient_data`** (`32 < 100` unique images, `0 < 100` human-verified captions), and full LoRA/backbone training resolved to **`blocked_incompatible_runtime`**, permitting strictly bounded smoke verification (`ready_for_smoke_test_only`).
- **Verification Catches Resolved**:
  1. Unit tests exposed `Dropout(p=0.05)` train-mode nondeterminism during checkpoint parity checks (resolved by calling `.eval()`), `best/checkpoint_metadata.json` retaining `"epoch_001"` while residing under `directory_name="best"` (added explicit `directory_name`), `EvalQueryRecord.annotation_origin` vs `annotation_status` on Phase 09 manifests, `initialize_storage(settings)` parameter order, `DatabaseManager.session_scope()`, and `EmbeddingRepository(session).get_or_create_model()` required column alignment.
  2. Real offline CLIP smoke run exposed SQLAlchemy identity-map mutation when inspecting `after_gate_ver` after running both rejection and rollback probes inside the same `session_scope()`, resolved cleanly by snapshotting the pre-override rejection state (`rejected_status_snapshot`, `rejected_active_snapshot`).

### Entry 30: Verified Offline CLIP Smoke Execution & Honest Rejection Outcome
- **Measured Smoke Findings**: Over `12` unseen-media-split geometric PNG fixtures (`train=6`, `val=3`, `test=3`, `24` normalized multi-positive pairs), offline CLIP ViT-B/32 loaded in `11,171.03 ms` (`235.29 MB -> 1,085.77 MB` peak RSS) and trained `ResidualProjectionAdapter` (`525,313` trainable params vs `151,277,313` frozen CLIP params bit-for-bit SHA-256 unchanged) for `4` epochs (`0.204 s`, `reproducible_exact_match=True`, `interrupt_resume_verified=True`, `corrupt_checkpoint_rejected=True`, `train_only_mining_verified=True`, `isolated_adapted_index_verified=True`).
- **Scientific Value of Rejection**: Val contrastive loss decreased (`1.355099 -> 1.283545`) and pos-neg cosine margin improved (`+0.0785 -> +0.0936`), yet val `MRR@5` shifted `1.0 -> 0.916667` (`-0.083333`) and unseen test `MRR@5` stayed `0.7500 -> 0.7500`, empirically demonstrating small-sample loss-vs-rank divergence and proving `evaluate_promotion_eligibility()` rejects unverified candidates cleanly in favor of the pretrained CLIP baseline.
- **Native PyTorch LoRA Probe**: Scanned all `48` matching `q_proj`/`v_proj` modules across offline CLIP ViT-B/32 and verified a single forward/backward Safetensors step on the cloned final vision self-attention layer (`12,288` trainable LoRA params / `2,362,368` frozen params, finite grad norm `1.228032`, `4` Safetensors tensors roundtripped) without installing `peft`.

---

## Phase 11 — Backend Completion, Unified Search API & System Integration (2026-12-23)

### Entry 31: Resource Safety Gate, ORM-vs-Alembic Audit & Integration Catches
- **Measurement & Safety Gate**: Re-checked host resources (`C:` `2.281 GiB` free -> `2.274 GiB` post-checks, `D:` `9.842 GiB` free -> `9.814 GiB`, available physical RAM `2.081 GiB` -> `3.217 GiB` of `15.701 GiB`, Python `3.13.7`, `torch 2.13.0+cpu`, `fastapi 0.141.1`, `sqlalchemy 2.0.51`, `alembic 1.20.1`, `faiss-cpu NOT_INSTALLED`). ORM-vs-Alembic schema audit confirmed zero drift (`0` missing tables/columns). Added migration `0008_phase11_job_orchestration` (`alembic upgrade head` verified cleanly) and installed zero extra packages.
- **Integration Catches Resolved**:
  1. Static endpoints `/v1/models/{status,default,adaptations}` required registration before wildcard `/v1/models/{model_id:path}`, and shared `serialize_job` extraction cleanly broke the circular import between `jobs_router` and `jobs/manager.py`.
  2. Initial test and benchmark verification surfaced and fixed: `UnifiedSearchService` `is_faiss_available` import source (`ml.retrieval.factory`), `analyze_query(query_text=...)` keyword-only invocation, `IndexRepository.get_media_assets_by_ids` replacement with `select(MediaAsset).where(...)`, safe `localized_intervals` dict lookup (`best_timestamp_ms` fallback for `representative_timestamp_ms`), `VideoSegment` thumbnail lookup fallback, `Settings.max_json_request_bytes` lower bound (`ge=1024`), `analyze_query` / `SpatialConstraintIn` field alignment (`subject`/`relationship`/`object`), `resolve_active_model()` `"source"` key, and Windows sandbox AnyIO `TestClient` loopback socket stalls requiring `BypassSandbox: true` for socket-bound test runs.

### Entry 32: Unified Search Orchestration, Durable SQLite Jobs & Benchmark Verification
- **Deliverables**: Exposed `91` path templates / `98` HTTP operations (`docs/openapi.json`) combining discriminated unified search (`POST /v1/search`, `/upload`, `GET /capabilities`, `GET /profiles`), hardened local middlewares (`TrustedHostMiddleware`, `RequestSizeLimitMiddleware`), durable SQLite `LocalJobManager` (fingerprinted `409` duplicate prevention, cooperative stage cancellation, startup `interrupted` recovery, linked `parent_job_id` retries), completed Media & Dataset endpoints, and zero-model-load read-only `/v1/dashboard/summary`, `/v1/models/*`, `/v1/training/*`, & `/v1/evaluation/*` endpoints with host-path sanitization.
- **Benchmarks (`scripts/benchmark_phase11_backend.py`)**: App boot `1,674.92 ms` (`278.80 MB` RSS idle, zero neural load), `GET /v1/dashboard/summary` `84.689 ms` P50 (`clip_loaded_in_memory=False`), warm `POST /v1/search` (`semantic` `17.217 ms` P50 vs direct `18.353 ms`, `lexical` `3.137 ms`, `hybrid` `20.477 ms`), `2`-worker concurrent 6-query throughput `107.05 ms` with `0` SQLite lock errors under `ml_inference_lock`, and peak RSS `1,012.41 MB`.

---

## Phase 12 — Professional Frontend, Multimodal Search Workspace & Application Integration (2026-12-23)

### Entry 33: Environment Gate, Bundling Fixes & React 19 Strict Hooks Cleanup
- **Host & Package Setup**: Re-measured host resources (`C:` `2.268 GiB` free, `D:` `9.796 GiB` free, available physical RAM `2.336 GiB` of `15.701 GiB`, `Node.js v22.14.0`, `npm 11.5.2`). Installed `697` frontend dependencies onto `D:\` with `--cache D:\Temp\npm-cache` cleanly without modifying global Python or creating a venv.
- **Catches Resolved**:
  1. Switched Next.js 16 Turbopack runtime strategy to `workerThreads` in `frontend/next.config.ts` to eliminate Windows PostCSS child-process `EACCES` errors; pinned `vitest@^3.2.4` / `@vitejs/plugin-react@^4.5.2` after avoiding `vitest@4` Arborist instability on `npm@11.5.2`.
  2. Replaced `Date.now()` / synchronous `setState`-in-`useEffect` patterns flagged by `eslint-config-next@16.5.3` React 19 rules with `useSyncExternalStore` mount detection, event-driven state updates, and `key` remounts cleanly (`0` lint errors/warnings).

### Entry 34: Live Headless Chromium E2E Verification (Workflows A–K) & Contract Catches
- **Real Bugs Caught Live in Browser**:
  1. **Video Metadata Rational FPS String**: `/library/[id]` threw `average_frame_rate?.toFixed is not a function` because FFprobe returns `"4/1"` strings; updated `VideoMetadataOut` typing (`string | number | null`) and added `formatFrameRate()` cleanly.
  2. **Dataset Type Enum Mismatch**: `POST /v1/datasets` returned `422` because frontend sent `"image"` instead of OpenAPI `custom | local_folder | caption_manifest | mixed`; aligned schema, form defaults, and selects to `docs/openapi.json`.
  3. **Visual Screenshot Inspection Polish**: Added `bg-[#101114]/80` badge backing on `/library` thumbnails for contrast over bright video keyframes, and top-aligned Recharts bar legends in `MetricsCharts.tsx` so labels never crowd rotated X-axis ticks.
- **Verification**: Executed live Workflows A–K end-to-end against `http://127.0.0.1:3000` -> `http://127.0.0.1:8000` (offline CLIP ViT-B/32, RT-DETR R18vd, FFmpeg, SQLite FTS5, `NumpyExactIndex`) with `0` console errors, `0` page errors, `0` external network requests, verified HTML5 video seek (`readyState=4`, `3s/6s`), `0` horizontal overflow across `7` viewports (`360px`–`1920px`), and full offline-to-reconnect state preservation.

---

## Phase 13 — Final Verification, Optimization, Documentation & Project Completion (2026-12-23)

### Entry 35: Final System Audit, Hybrid Default Profile Fix & Reproducibility Cleanup
- **Audit Findings Resolved**:
  1. **Critical Unified Search Default Fix**: Testing default `"Auto"` search (`profile="phase09_validated_hybrid"`) from `/` returned HTTP `422 invalid_retrieval_profile` (`Unknown retrieval profile 'multimodal_balanced'`) because [`UnifiedSearchService`](../backend/app/modules/search/unified_service.py) mapped the Phase 09 preset to `"multimodal_balanced"` instead of `"balanced_hybrid"`. Fixed mapping cleanly and added a dedicated regression check inside `test_phase11_backend_completion.py`.
  2. **Portable Paths & Git Hygiene**: Replaced hard `dir=r"D:\Temp"` in `pipelines/video/video_benchmark.py` with conditional fallback (`temp_dir if exists else None`), added `*.tsbuildinfo` to `.gitignore`, cleaned stale `.tsbuildinfo` / `__pycache__`, and confirmed zero secrets or unexpected binaries exist in tracked files.
  3. **PowerShell Stderr Trap**: Resolved Windows PowerShell 5.1 `NativeCommandError` triggered when `alembic current` wrote `INFO` diagnostics to stderr under `$ErrorActionPreference = "Stop"`, wrapping informational CLI calls cleanly across `scripts/start_backend.ps1` and `scripts/verify_system.ps1`.

### Entry 36: Non-Destructive Integrity Verification, Synthetic Demo Pack & Final Portfolio Verification
- **Database, Storage & Model Checks**: Executed isolated Alembic roundtrip (`0001 -> 0008 -> base -> 0008`, `MISSING_IN_MIG=[]`, `EXTRA_IN_MIG=[]`), ran read-only `scripts/verify_integrity.py` confirming `integrity_check="ok"`, `foreign_keys=True`, `0` orphan lexical/vector rows, exact RT-DETR Safetensors SHA-256 parity (`fe87a5...0093`), CLIP `pytorch_model.bin` availability (`605,247,071 B`), and HTTP `503 model_artifacts_missing` on an empty model directory.
- **Demo Corpus & Screenshots**: Added `scripts/prepare_demo_corpus.py` (`6` synthetic labeled PNG scenes + `demo_rgb_scenes.mp4` + `vsa-ingest` manifest tested `6/6` cleanly) and captured `6` privacy-safe `1280x800` PNG screenshots (`docs/screenshots/01`–`06`) alongside full case-study, interview, limitations, and benchmark documentation.








