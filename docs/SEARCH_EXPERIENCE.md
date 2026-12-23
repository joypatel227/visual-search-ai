# Search Experience & Honest AI Boundaries

## 1. Unified Multimodal Workbench (`/`)

[`SearchComposer.tsx`](../frontend/src/components/search/SearchComposer.tsx) and `src/app/page.tsx` expose all `8` backend search modes over a unified workbench:
- `auto` (deterministic query analyzer resolving concrete channels), `semantic`, `lexical`, `hybrid`, `object`, `compositional`, `spatial`, and `video`.
- Target selector constrained cleanly by `getAllowedTargetsForMode()` using live `GET /v1/search/capabilities` metadata (`valid_mode_target_matrix`) so unsupported combinations (e.g., `object` + `video`, or `lexical` + uploaded reference image) are prevented client-side before submission.
- **Visual Reference & Cropper**: Supports referencing any indexed image, detected region, sampled video frame, or temporary local upload with optional normalized crop selection inside the UI (`crop_x1,crop_y1,crop_x2,crop_y2`) dispatched via `POST /v1/search/upload`.
- **Compositional & Spatial Builders**: Lets users configure image/text fusion weights, `weighted_embedding` vs. `score_fusion` vs. `text_difference`, positive/negative concepts, excluded COCO labels, and 2D relational tuples (`left_of`, `right_of`, `above`, `below`, `near`, `overlapping`, `inside`).
- **Temporal Video Results & Seeking**: Displays keyframe thumbnails and `[start_ms – end_ms]` ranges; opening `ResultDetailDrawer` mounts [`VideoTimestampPlayer`](../frontend/src/components/video/VideoPlayerModal.tsx) backed by HTTP `206` byte-range streaming and seeks automatically once `loadedmetadata` fires.

## 2. Scientific Honesty & UX Safeguards

1. **No Fake Confidence Percentages**: Cosine similarities (`0.2494`), negated FTS5 BM25 scores, RRF totals, and heuristic re-rank sums render verbatim with `4` decimal places in monospace (`formatScore`) alongside `score_semantics` disclaimers stating explicitly that they are **uncalibrated ranking signals, not probabilities**.
2. **Closed-Vocabulary Object Transparency**: `/models` and Search options clarify that RT-DETR R18vd covers **80 COCO classes only** and `/library/[id]` overlays boxes using a canonical-orientation `<svg viewBox="0 0 sourceWidth sourceHeight">` coordinate transform.
3. **Compositional, Spatial & Video Caveats**: UI disclosures document that negative concepts act as soft embedding penalties (unless paired with `exclude_class_labels`), spatial reasoning checks 2D boxes without 3D depth estimation, and CLIP video search matches static sampled keyframes/mean-pooled segments rather than temporal motion models.
4. **Honest Research Provenance**: `/evaluation` and `/training` preserve `Real workspace eval` vs. `Synthetic smoke test` tags, surface small-corpus warnings, display `blocked_insufficient_data` for domain fine-tuning (`32 < 100` images, `0 < 100` captions), and show exact `rejected` promotion metrics for synthetic smoke checkpoints.
5. **Exact Vector Backend Naming**: `/indexes`, `/models`, `/system`, and `/` badge exact NumPy retrieval accurately (`numpy (FAISS: off)` / `FAISS unavailable`) without mislabeling NumPy as FAISS.

