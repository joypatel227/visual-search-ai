# Dataset Format & Manual Preparation Guide

## 1. Supported Dataset Modes

`visual-search-ai` supports two local dataset ingestion mechanisms:
1. **Local Folder Dataset**: Recursive or flat directory of `.jpg`, `.jpeg`, `.png`, and `.webp` files assigned to a configurable split (`train`, `validation`, `test`, or `unspecified`) with optional `--max-samples` capping (e.g., 50–100 images for local development).
2. **Caption Manifest Dataset**: Structured `.json` or streaming `.jsonl` manifest files linking local image paths, official split assignments, external sample IDs, and one or more captions per image.

## 2. Caption Manifest Specification

### JSONL Format (Recommended for Streaming)
Each line is an independent JSON object:

```json
{"image_path": "images/0001.jpg", "external_sample_id": "coco_0001", "split": "train", "captions": ["A golden retriever running on grass", "A dog playing outdoors"]}
{"image_path": "images/0002.png", "external_sample_id": "coco_0002", "split": "validation", "captions": [{"text": "A street market at dusk", "language": "en", "source": "human_annotator"}]}
```

### JSON Format
Either a top-level array of sample objects, or an object wrapping `"samples": [...]`:

```json
{
  "samples": [
    {
      "image_path": "images/0001.jpg",
      "external_sample_id": "sample_001",
      "split": "test",
      "caption": "Single caption shorthand"
    }
  ]
}
```

### Field Reference
| Field | Required | Allowed Values / Constraints |
| ----- | -------- | ---------------------------- |
| `image_path` | Yes | Relative path resolved from the manifest's directory; cannot escape authorized dataset root |
| `external_sample_id` | No | Optional upstream dataset ID (max 255 chars) |
| `split` | No | `train`, `validation` (`val` accepted as alias), `test`, or `unspecified` (default) |
| `captions` / `caption` | No | List of strings or `{"text", "language", "source"}` objects, or single `caption` string |

## 3. Split Preservation & Cross-Split Duplicate Detection

- Official dataset splits (`train`, `validation`, `test`) supplied in manifests are preserved verbatim.
- Repeated ingestion of the same dataset + image + split reuses the existing `dataset_assets` membership without creating duplicate rows or duplicate captions.
- If identical image bytes (`sha256_hash`) appear across multiple splits (either within the same dataset or across separate datasets), both memberships are preserved and surfaced in `cross_split_duplicates` inside dataset statistics (`GET /v1/datasets/{id}` and `cli.py stats`) so data leakage can be audited explicitly without silently modifying benchmark splits.

## 4. Manually Adding Real Local Images & Development Datasets

Large external benchmarks (Flickr30k, MS COCO, OpenImages) are **not** automatically downloaded. To prepare a 50–100 image local development dataset:

1. Place a folder of curated local images (or a subset + `manifest.jsonl`) under `datasets/raw/<dataset_name>/` (this directory is git-ignored).
2. Verify each dataset's licensing terms and record them via `license_information` and `source_version` when registering the dataset (`POST /v1/datasets` or CLI `--license` / `--source-version`).
3. Ensure redistribution and usage comply with upstream dataset licenses (e.g., CC-BY, Flickr terms, Unsplash, or internal owned media) before evaluating or sharing artifacts.
4. Run bounded ingestion:
   ```powershell
   python -m pipelines.ingestion.cli ingest-folder --dataset-name dev-50 --path datasets\raw\dev_50 --split train --max-samples 100
   ```
   Or via the local API (`POST /v1/datasets/{dataset_id}/ingest`) using `"relative_path": "raw/dev_50"`.

