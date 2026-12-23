# Vector Indexing Architecture & Storage

## 1. Vector Indexes vs. Vector Databases

`visual-search-ai` runs **strictly locally** without hosted or standalone vector database servers (Pinecone, cloud Qdrant, Milvus server, or Redis):
- **Metadata & Filtering**: Handled by local **SQLite** (`media_assets`, `datasets`, `dataset_assets`, `media_embeddings`, `vector_indexes`, `vector_index_entries`).
- **Vector Nearest-Neighbor Search**: Handled in-process by a modular **vector index** (`ml/retrieval/`), persisting immutable versioned artifacts under `storage/indexes/<index_id>/<generation_id>/`.
- Why separate SQLite metadata from vector artifacts? Vector indexes optimize compact contiguous linear scans (`N × D Float32` inner-product matrices), whereas SQLite excels at relational joins, foreign keys, range predicates, and transactional state management.

## 2. Exact vs. Approximate Nearest-Neighbor Search

| Method | Time Complexity | Memory Overhead | Training Needed | Recall | Status in Phase 04 |
| --- | --- | --- | --- | --- | --- |
| **Exact Flat IP** (`faiss.IndexFlatIP` / `NumpyExactIndex`) | $O(N \cdot D)$ | Minimal (`N × D × 4 B` + `int64` IDs) | None | **100% Exact** | **Active Production Baseline** |
| **IVF (`IndexIVFFlat`)** | $O(\frac{N}{nlist} \cdot nprobe \cdot D)$ | Centroid table + inverted lists | Yes (`k-means`) | Approximate | Future Optimization |
| **HNSW (`IndexHNSWFlat`)** | $O(\log N)$ graph hops | Graph adjacency links per vector (`M × 8 B`) | None | High Approximate | Future Optimization |
| **Product Quantization (`IndexPQ` / `IVFPQ`)** | Asymmetric LUT distance | High compression (`M` bytes/vec) | Yes (codebooks) | Lossy Approximate | Future Optimization |

For small-to-medium local visual libraries ($10^2\text{–}10^5$ images at 512 dimensions ≈ `0.2 MB–200 MB` RAM), **exact inner-product search** serves as an unambiguous mathematical reference baseline with zero training instability or approximate recall drop.

## 3. Inner Product and Cosine Similarity

Every stored image embedding and text query vector in `visual-search-ai` is validated to be **Float32**, finite, and **L2-normalized** ($\|x\|_2 = 1.0 \pm 10^{-3}$):

$$
\text{cosine\_similarity}(\mathbf{q}, \mathbf{v}) = \frac{\mathbf{q} \cdot \mathbf{v}}{\|\mathbf{q}\|_2 \|\mathbf{v}\|_2} = \mathbf{q} \cdot \mathbf{v} = \sum_{i=1}^{D} q_i v_i
$$

- Because unit normalization collapses the denominator to `1`, exact **inner product (`IP`)** produces exact **cosine similarity** in $[-1.0, 1.0]$.
- `ml/retrieval/validation.py` explicitly verifies norm bounds and finite values **before** vector insertion or querying; vectors failing validation are rejected rather than silently re-normalized so corrupted `.npy` files are never masked.
- **Cosine similarity is an uncalibrated geometric score**, never a calibrated probability or confidence percentage.

## 4. Backends Implemented in `ml/retrieval/`

### A. Preferred FAISS Backend (`ml/retrieval/faiss_backend.py`)
- Uses `faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))`:
  - `IndexFlatIP` executes exact inner-product search.
  - `IndexIDMap2` preserves explicit signed `int64` vector IDs across insertions, serialization, and `remove_ids`.
- Handles FAISS sentinel IDs (`-1`) returned when fewer than `top_k` vectors exist.
- Guarded behind `is_faiss_available()`: raises explicit `VectorBackendUnavailableError` (HTTP `503`) if `"faiss"` is requested without `faiss-cpu`, and `"auto"` resolves explicitly to `"numpy"` (never mislabeling NumPy as FAISS).

### B. Exact Reference NumPy Backend (`ml/retrieval/numpy_backend.py`)
- Uses a contiguous Float32 matrix (`N, D`) + sorted/mapped `int64` vector ID array (`N,`), executing `np.matmul(sub_vecs, query)` with `[-1.0, 1.0]` clipping and deterministic tie-breaking `(-score, vector_id)`.
- Supports exact filtered search directly over eligible `allowed_vector_ids` row subsets (`sub_vecs = self._vectors[positions]`).
- Used for reference correctness cross-checking, offline development without `faiss-cpu`, and fallback under host disk constraints.

## 5. Stable `int64` Vector ID Mapping

Media assets and embeddings use UUID strings, whereas FAISS requires signed 64-bit integers. Truncating UUID hashes risks birthday collisions and invalid removals. Instead:
- `vector_index_entries.vector_id` uses SQLite `INTEGER PRIMARY KEY AUTOINCREMENT` (`sqlite_autoincrement=True`).
- SQLite guarantees monotonically increasing, collision-free 64-bit integer IDs that are **never reused** after deletions, persisting identically across restarts and incremental syncs.

## 6. Model Isolation & Index Scope

Every row in `vector_indexes` is bound to a single `model_id` (carrying immutable `model_identifier`, `model_revision`, `preprocessing_fingerprint`, and `embedding_dimension`), `scope_type` (`global` or `dataset`), optional `dataset_id`, and `backend_type`.
- Embeddings from mismatched models or stale `source_sha256_hash` / `preprocessing_fingerprint` are rejected during builds and syncs.
- Partial unique SQLite indexes enforce at most one global index and one dataset-scoped index per `(model_id, backend_type)`.

## 7. Persistence, Atomic Generations & Incremental Sync

Each build or sync writes artifacts to a new generation folder `storage/indexes/<index_id>/gen_<version>_<hex>/`:
1. Write serialized index (`index.faiss` or `index.npz`) atomically via temp file + `os.replace()` and compute `SHA-256`.
2. Write `manifest.json` atomically containing model identity, revision, preprocessing fingerprint, backend type/version, dimension, vector count, and index SHA-256.
3. Update SQLite `vector_indexes` (`active_generation`, `relative_index_path`, `index_checksum`, `manifest_checksum`, `status='ready'`) in one commit, cache in bounded `LoadedIndexRegistry` (`MAX_LOADED_INDEXES=4`), and prune old generations beyond `RETAINED_INDEX_GENERATIONS=2`.
4. **Trust boundary note**: Local SHA-256 checksums detect accidental file corruption or partial writes, not adversarial tampering of both files on disk. Serialized `.faiss` / `.npz` artifacts must originate strictly from local trusted storage, never user uploads.
5. **Incremental Synchronization (`POST /v1/indexes/{index_id}/sync`)**: Deleting a `MediaAsset`, detaching a dataset member, or regenerating an embedding immediately marks affected `vector_indexes.status = 'stale'` (and returns HTTP `409 Conflict` for standard queries until `sync` or `rebuild` reconciles added/updated/deleted vectors, unless `allow_stale=True` excludes deleted rows cleanly via SQLite eligible IDs).

