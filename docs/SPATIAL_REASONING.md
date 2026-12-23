# 2D Spatial Relationship Reasoning (Phase 06)

## 1. Geometry Conventions (`ml/retrieval/spatial.py`)

Spatial checks operate directly on persisted canonical normalized `[0.0, 1.0]` top-down image bounding boxes `(nx1, ny1, nx2, ny2)` (`MediaRegion.normalized_x1..y2`), reusing `compute_iou` from [ml/detection/boxes.py](file:///D:/Shriyu/visual-search-ai/ml/detection/boxes.py):

- **Box Centers**: `scx = (sx1 + sx2) / 2`, `scy = (sy1 + sy2) / 2`; `ocx = (ox1 + ox2) / 2`, `ocy = (oy1 + oy2) / 2`.
- **Signed Center Deltas**: `dx = scx - ocx`, `dy = scy - ocy`.
- **Edge-to-Edge Euclidean Distance (`edge_distance`)**: `hypot(max(0, sx1 - ox2, ox1 - sx2), max(0, sy1 - oy2, oy1 - sy2))` (`0.0` whenever boxes touch or overlap).
- **Containment Ratio**: `intersection_area(S, O) / area(S)`.

### Supported Relationships & Configured Thresholds

| Relationship | Condition (Normalized `[0, 1]`) | Default Cutoff (`config.py`) | Geometry Score (`[0, 1]`) |
| --- | --- | --- | --- |
| `left_of` | `ocx - scx >= min_offset` | `0.01` | Horizontal separation + vertical alignment |
| `right_of` | `scx - ocx >= min_offset` | `0.01` | Horizontal separation + vertical alignment |
| `above` | `ocy - scy >= min_offset` | `0.01` | Vertical separation + horizontal alignment |
| `below` | `scy - ocy >= min_offset` | `0.01` | Vertical separation + horizontal alignment |
| `near` | `edge_distance <= max_edge` AND `center_distance <= max_center` | Edge `0.25`, Center `0.75` | `max(0.05, 1.0 - 0.8 * (edge_distance / max_edge))` |
| `overlapping` | `IoU(S, O) >= min_iou` | `0.05` | `min(1.0, IoU / 0.5)` |
| `inside` | `intersection / area(S) >= min_containment` | `0.70` | `min(1.0, containment_ratio)` |

Using **edge-to-edge gap** (`edge_distance`) alongside bounded center distance prevents false negatives when wide objects (e.g., `keyboard` or `diningtable`) sit immediately beside small objects (e.g., `mouse` or `cup`).

## 2. Distinct Region Pairing & Role Scoring

For each constraint within a candidate parent media item:
1. Evaluates only distinct region pairs where **`subject.region_id != object.region_id`** (never self-pairs even when subject and object share a class such as `"person"`).
2. Computes CLIP region cosine similarity `s_clip = dot(t_subject, r_s)` and `o_clip = dot(t_object, r_o)`, plus optional COCO label alias matching (`COCO_LABEL_ALIASES`, e.g., `"computer mouse" -> "mouse"`, `"coffee mug" -> "cup"`, `"monitor" -> "tvmonitor"` -> `+0.15` hybrid prior boost unless `require_exact_class_match=True`).
3. Ranks valid satisfied pairs deterministically by:
   `pair_score = 0.35 * subj_role_score + 0.35 * obj_role_score + 0.30 * geometry_score`.
4. Adds `spatial_bonus = spatial_bonus_weight * mean_satisfied_pair_score` (`default spatial_bonus_weight = 0.2`) cleanly into `final_score` (or strictly filters parents when `require_spatial_satisfaction=True`).

## 3. Deterministic NL Spatial Parser (`parse_spatial_query`)

A lightweight regex parser extracts single explicit constraints (`"next to" / "beside" / "near" -> near`, `"left of" -> left_of`, `"right of" -> right_of`, `"above" / "over" / "on top of" -> above`, `"below" / "under" / "beneath" -> below`, `"inside" / "within" -> inside`, `"overlapping" -> overlapping`) without any external or heavyweight LLM.
- If **0** or **>1** relationship triggers match (ambiguous clauses such as `"a cup left of a laptop above a table"`), `parsed_spatial_query=False` and explicit `parse_limitations` are returned while falling back cleanly to semantic retrieval without fabricating constraints.

## 4. Known Geometric Limitations

- **2D Projection Only**: Axis-aligned 2D bounding boxes measure projected image-plane coordinates; they cannot establish 3D depth ordering, occlusion separation, physical support, or real contact.
- **Detector Dependence**: Spatial pairing relies on stored `MediaRegion` detections (`PekingU/rtdetr_r18vd`, 80 COCO classes). Un-detected tiny or out-of-vocabulary objects cannot participate in geometric verification.

