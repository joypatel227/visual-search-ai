"""Generate an offline, copyright-free synthetic multimodal demo corpus.

All generated images and MP4 video clips are explicitly synthetic test fixtures
written into git-ignored `datasets/processed/demo_corpus/` so any developer
can ingest, embed, index, and demo retrieval workflows offline without external
copyrighted datasets or internet downloads.

Usage:
    python scripts/prepare_demo_corpus.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from backend.app.core.storage import get_project_root
from ml.video.ffmpeg import VideoToolUnavailableError, resolve_ffmpeg_toolchain


def _draw_demo_images(images_dir: Path) -> list[dict[str, Any]]:
    images_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, tuple[int, int, int], str, str]] = [
        (
            "demo_blue_ocean_squares.png",
            (22, 68, 178),
            "blue",
            "[SYNTHETIC DEMO] Deep blue cobalt geometric panels",
        ),
        (
            "demo_sunset_amber_horizon.png",
            (215, 96, 38),
            "amber",
            "[SYNTHETIC DEMO] Warm amber sunset horizon rectangles",
        ),
        (
            "demo_emerald_botanical_grid.png",
            (28, 134, 82),
            "green",
            "[SYNTHETIC DEMO] Emerald green structured modular cards",
        ),
        (
            "demo_minimal_dark_workstation.png",
            (18, 22, 30),
            "dark_desk",
            "[SYNTHETIC DEMO] Minimalist dark monitor and keyboard geometry",
        ),
        (
            "demo_crimson_studio_signal.png",
            (186, 38, 44),
            "red",
            "[SYNTHETIC DEMO] High-contrast crimson signal banner",
        ),
        (
            "demo_light_architecture_sketch.png",
            (236, 240, 246),
            "blueprint",
            "[SYNTHETIC DEMO] Clean light blueprint diagram layout",
        ),
    ]

    manifest_items: list[dict[str, Any]] = []
    for filename, bg, motif, caption in specs:
        img = Image.new("RGB", (640, 400), color=bg)
        draw = ImageDraw.Draw(img)
        if motif == "dark_desk":
            # Stylised dark screen, dashboard chart bars & desk rectangle
            draw.rectangle([130, 50, 510, 260], fill=(32, 38, 52), outline=(160, 187, 255), width=3)
            draw.rectangle([160, 175, 220, 235], fill=(91, 175, 137))
            draw.rectangle([240, 135, 300, 235], fill=(160, 187, 255))
            draw.rectangle([320, 155, 380, 235], fill=(216, 173, 104))
            draw.rectangle(
                [180, 290, 430, 340], fill=(56, 62, 76), outline=(113, 113, 122), width=2
            )
            draw.ellipse([455, 295, 495, 340], fill=(160, 187, 255))
        elif motif == "blueprint":
            for x in range(40, 620, 80):
                draw.line([(x, 30), (x, 370)], fill=(205, 214, 228), width=1)
            for y in range(40, 380, 60):
                draw.line([(30, y), (610, y)], fill=(205, 214, 228), width=1)
            draw.rectangle([90, 80, 270, 220], outline=(43, 92, 217), width=3)
            draw.rectangle([330, 140, 540, 300], outline=(29, 123, 82), width=3)
        else:
            draw.rectangle([60, 60, 300, 340], outline=(255, 255, 255), width=4)
            draw.ellipse([340, 90, 560, 310], outline=(255, 255, 255), width=4)

        out_path = images_dir / filename
        img.save(out_path, format="PNG")
        manifest_items.append(
            {
                "external_sample_id": filename.replace(".png", ""),
                "image_path": f"images/{filename}",
                "split": "unspecified",
                "captions": [
                    {"text": caption, "language": "en", "source": "synthetic_demo_fixture"}
                ],
            }
        )
    return manifest_items


def _generate_demo_video(videos_dir: Path) -> Path | None:
    videos_dir.mkdir(parents=True, exist_ok=True)
    video_path = videos_dir / "demo_rgb_scenes.mp4"
    try:
        tc = resolve_ffmpeg_toolchain()
    except VideoToolUnavailableError as exc:
        print(f"Warning: skipping synthetic demo video ({exc})", file=sys.stderr)
        return None

    cmd = [
        str(tc.ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x240:d=2.0:r=8",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=320x240:d=2.0:r=8",
        "-f",
        "lavfi",
        "-i",
        "color=c=green:s=320x240:d=2.0:r=8",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    subprocess.run(cmd, check=True)
    return video_path


def main() -> int:
    root = get_project_root()
    demo_root = root / "datasets" / "processed" / "demo_corpus"
    if demo_root.exists():
        shutil.rmtree(demo_root)
    demo_root.mkdir(parents=True, exist_ok=True)

    images_dir = demo_root / "images"
    videos_dir = demo_root / "videos"
    items = _draw_demo_images(images_dir)
    video_path = _generate_demo_video(videos_dir)

    manifest = {
        "dataset_name": "visual_search_ai_synthetic_demo",
        "description": "Copyright-free offline synthetic demonstration fixtures generated locally.",
        "source": "synthetic_generator",
        "samples": items,
    }
    manifest_path = demo_root / "demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "demo_root": str(demo_root.relative_to(root)),
        "images_created": len(items),
        "video_created": str(video_path.relative_to(root)) if video_path else None,
        "manifest_path": str(manifest_path.relative_to(root)),
        "next_command": (
            f"python -m pipelines.ingestion.cli ingest-manifest "
            f"--dataset-name visual_search_ai_synthetic_demo "
            f"--manifest {manifest_path.relative_to(root)}"
        ),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
