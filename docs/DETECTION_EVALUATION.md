# Detection & Temporal Video Evaluation Methodology

## 1. Extended Object Detection Evaluation (`ml/evaluation/metrics/detection.py`)

`evaluate_detection_extended` computes COCO-style box localization metrics on canonical EXIF-corrected pixel coordinates:
- `Precision`, `Recall`, `F1`, and class-averaged `AP@0.50`
- Strict localization `AP@0.75` (`IoU >= 0.75`)
- 10-threshold averaged `mAP@0.50:0.95` (`0.50` through `0.95`, step `0.05`)
- Optional `ignore=True` ground-truth regions (`ExtendedGroundTruthBox`): any prediction matching an ignored ground-truth box of the same class with `IoU >= 0.50` is filtered before scoring rather than penalized as a false positive.

### Scope & Caveats in Workspace Evaluation
- Phase 05 previously measured **`mAP@0.50 = 0.833333`** (`mAP@0.50:0.95 = 0.808333`) for `PekingU/rtdetr_r18vd` on 5 real annotated multi-object workspace images (`32` GT boxes), alongside known misses on occluded `car` (`AP=0.00`) and tiny `cup` (`AP=0.50`).
- During Phase 09, no additional human-annotated COCO bounding boxes existed on the SaaS UI website collection; `evaluate_detection_extended` was verified end-to-end both in unit tests (mixed IoU `0.7225` giving `AP@0.50=1.0`, `AP@0.75=0.0`, ignored prediction excluded cleanly) and on a controlled synthetic geometric probe (`0` false-positive RT-DETR triggers, `gt_box_count=1`, `ignored_gt_count=1`).

## 2. Video Temporal Localization (`ml/evaluation/metrics/temporal.py`)

`evaluate_temporal_spans_extended` decomposes temporal alignment error separately into:
- `max_tiou` and threshold recall at `tIoU >= {0.3, 0.5, 0.7}`
- `start_boundary_mae_ms` ($|\hat{s} - s|$)
- `end_boundary_mae_ms` ($|\hat{e} - e|$)
- `mean_boundary_mae_ms` ($\frac{|\hat{s} - s| + |\hat{e} - e|}{2}$)

### Measured Uniform vs. Scene-Change Evaluation (`synthetic_ffmpeg_fixture`, `4` Queries)

*Strictly separated from the `1` real local video (`hero-tablet-video.mp4`), which lacks dense timestamp-interval annotations:*

| Sampling & Search Domain | Mean Max tIoU | R@0.3 | R@0.5 | R@0.7 | Start MAE (ms) | End MAE (ms) | Mean MAE (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_1000ms_video_frame` | 0.283334 | 0.50 | 0.00 | 0.00 | 2500.0 | 1500.0 | 2000.0 |
| **`uniform_1000ms_video_segment`** | **1.000000** | **1.00** | **1.00** | **1.00** | **0.0** | **0.0** | **0.0** |
| `uniform_1000ms_combined` | 0.283334 | 0.50 | 0.00 | 0.00 | 2500.0 | 1500.0 | 2000.0 |
| `scene_change_0.25_video_frame` | 0.000000 | 0.00 | 0.00 | 0.00 | 2500.0 | 3500.0 | 3000.0 |
| `scene_change_0.25_video_segment` | 0.356250 | 0.50 | 0.50 | 0.25 | 1750.0 | 1500.0 | 1625.0 |
| `scene_change_0.25_combined` | 0.000000 | 0.00 | 0.00 | 0.00 | 2500.0 | 3500.0 | 3000.0 |

### Key Takeaway
Uniform 1-second frame sampling paired with `video_segment` mean-pooled windows (`2000 ms` window, `1000 ms` stride) aligned identically (`tIoU = 1.0`) with `[0-2000]`, `[2000-4000]`, `[4000-6000]` scene transitions, whereas `scene_change` threshold `0.25` missed iso-luminant color cuts in solid-color synthetic clips. Note also that in `combined` mode, `interval_hits` merged single keyframes into wider spans than discrete pooled windows, explaining why `video_segment` outperformed `combined` for bounded intervals.

