# Embedding Architecture, Mathematics & Versioning

## 1. Mathematical Contract (`ml/embeddings/math.py`)

Every generated embedding is validated and converted into a contiguous **1D `Float32` L2-normalized vector** (`||v||_2 = 1.0`, dimension `512` for CLIP ViT-B/32):
- **Validation**: Rejects non-numeric/boolean/complex arrays, empty arrays, 0D/3D+ shapes, `NaN`/`Inf`, dimension mismatches, and zero-norm vectors (`||v||_2 <= 1e-12`).
- **Normalization**: `v_norm = v / ||v||_2`.
- **Similarity Metrics**:
  - **Dot Product**: `dot(a, b) = sum(a_i * b_i)`
  - **Cosine Similarity**: `cos(a, b) = dot(l2_normalize(a), l2_normalize(b))` clamped to `[-1.0, 1.0]`
  - **Pairwise Similarity Matrix**: `Q_norm @ G_norm^T` (`[M, N]` Float32 matrix)
  - **Euclidean Distance**: `||a - b||_2`

For L2-normalized vectors, `cosine_similarity(a, b) == dot_product(a, b)` and `||a - b||_2^2 = 2 - 2 * cosine_similarity(a, b)`. Scores are uncalibrated geometric measurements, not probabilities.

## 2. Persistence & File Storage (`ml/embeddings/storage.py`)

- **Vector Storage**: Stored as individual Float32 `.npy` files under `storage/embeddings/<model_id>/<media_asset_id>.npy` (`2,176` bytes per `512`-d vector including the 128-byte NumPy header).
- **Safe Serialization**: Written atomically via `.tmp_<stem>_<pid>.npy` + `os.replace`, loaded strictly with `np.load(..., allow_pickle=False)`, and verified via canonical little-endian `<f4` SHA-256 checksum (`embedding_checksum`).
- **Query Privacy**: Ad-hoc user text queries are encoded in memory (`POST /v1/embeddings/text`) and are not persisted in SQLite.

## 3. Versioning, Isolation & Invalidation

### Model Identity (`ml_models`)
A model version identity is uniquely defined by `(provider, model_identifier, model_revision, preprocessing_fingerprint, tokenizer_fingerprint)`:
- `preprocessing_fingerprint`: SHA-256 of canonical `preprocessor_config.json`.
- `tokenizer_fingerprint`: SHA-256 of canonical `tokenizer_config.json`.
- Any revision upgrade or preprocessing change produces a new `MLModel.id`, preventing embeddings from incompatible configs from ever mixing.

### Automatic Embedding Invalidation (`media_embeddings`)
An existing embedding row (`uq_media_embeddings_asset_model`) is reused (`reused=True`) only when ALL checks pass:
1. `processing_status == "ready"`
2. `source_sha256_hash == media_asset.sha256_hash` (invalidated if media content changes)
3. `preprocessing_fingerprint == model.preprocessing_fingerprint`
4. `embedding_dimension == model.embedding_dimension`
5. Target `.npy` file exists on disk under `storage/embeddings/`

### Media Deletion Cleanup
`DELETE /v1/media/{media_id}` collects all `media_embeddings.relative_embedding_path` records before cascade deletion and unlinks every associated `.npy` file safely after database commit.

## 4. Bounded Batch Pipeline (`pipelines/indexing/embedding_pipeline.py`)

- Fetches `ready` `MediaAsset` rows in deterministic keyset pages (`(created_at, id)`) of size `batch_size` (`8` default) so entire datasets are never loaded into RAM.
- Skips valid existing embeddings unless `regenerate=True`.
- Recovers cleanly from interruptions or per-item failures: failed items roll back safely without broken `.npy` files and are retried automatically on the next run; batch failures automatically fall back to per-item execution so healthy assets still succeed.

