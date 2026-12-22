"""Tests for image preprocessing, EXIF orientation, RGB/RGBA, cropping, and thumbnails."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.preprocessing import (
    ImageDecompressionLimitError,
    ImagePreprocessingConfig,
    ImageProcessingError,
    ThumbnailConfig,
    ThumbnailGenerationError,
    center_crop_image,
    convert_image_to_rgb,
    decode_and_verify_image,
    generate_thumbnail,
    image_to_numpy,
    preprocess_image,
    resize_preserve_aspect,
)


def _save_oriented_jpeg(path: Path, size: tuple[int, int], orientation: int) -> None:
    img = Image.new("RGB", size, color=(20, 120, 220))
    exif = img.getexif()
    exif[274] = orientation
    img.save(path, format="JPEG", exif=exif.tobytes())


def test_exif_orientation_correction_and_metadata(tmp_path: Path) -> None:
    """EXIF orientation 6 rotates a 60x40 JPEG into upright 40x60 dimensions."""
    img_path = tmp_path / "rotated.jpg"
    _save_oriented_jpeg(img_path, size=(60, 40), orientation=6)

    decoded, meta = decode_and_verify_image(img_path)
    try:
        assert decoded.size == (40, 60)
        assert meta.width == 40
        assert meta.height == 60
        assert meta.format_name == "JPEG"
        assert meta.has_exif is True
        assert meta.exif_orientation == 6
    finally:
        decoded.close()


def test_grayscale_and_rgba_to_rgb_conversion() -> None:
    """Grayscale and RGBA images convert to RGB with explicit background compositing."""
    gray = Image.new("L", (16, 16), color=128)
    rgb_from_gray = convert_image_to_rgb(gray)
    assert rgb_from_gray.mode == "RGB"
    assert rgb_from_gray.getpixel((0, 0)) == (128, 128, 128)

    rgba = Image.new("RGBA", (10, 10), color=(200, 100, 50, 0))
    rgb_from_rgba = convert_image_to_rgb(rgba, rgba_background=(10, 20, 30))
    assert rgb_from_rgba.mode == "RGB"
    assert rgb_from_rgba.getpixel((0, 0)) == (10, 20, 30)

    opaque_rgba = Image.new("RGBA", (10, 10), color=(200, 100, 50, 255))
    rgb_opaque = convert_image_to_rgb(opaque_rgba, rgba_background=(10, 20, 30))
    assert rgb_opaque.getpixel((0, 0)) == (200, 100, 50)


def test_aspect_ratio_resizing_center_crop_and_numpy_normalization(tmp_path: Path) -> None:
    """Resizing preserves aspect ratio, center crop extracts exact size, and NumPy normalizes."""
    img = Image.new("RGB", (200, 100), color=(255, 0, 0))

    contained = resize_preserve_aspect(img, (100, 100), mode="contain")
    assert contained.size == (100, 50)

    covered = resize_preserve_aspect(img, (100, 100), mode="cover")
    assert covered.size == (200, 100)

    cropped = center_crop_image(covered, (100, 100))
    assert cropped.size == (100, 100)

    arr_chw = image_to_numpy(
        cropped,
        rescale_0_1=True,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        layout="CHW",
    )
    assert arr_chw.shape == (3, 100, 100)
    assert arr_chw.dtype == np.float32
    assert np.allclose(arr_chw[0], 1.0, atol=1e-4)
    assert np.allclose(arr_chw[1], -1.0, atol=1e-4)

    src_path = tmp_path / "sample.png"
    img.save(src_path, format="PNG")
    cfg = ImagePreprocessingConfig(target_size=(80, 80), rescale_0_1=True)
    out = preprocess_image(src_path, cfg)
    assert out.shape == (40, 80, 3)


def test_decode_rejects_decompression_bomb_limit(tmp_path: Path) -> None:
    """Images exceeding max_pixels raise ImageDecompressionLimitError before decode."""
    large_png = tmp_path / "big.png"
    Image.new("RGB", (400, 400), color=(1, 2, 3)).save(large_png, format="PNG")

    with pytest.raises(ImageDecompressionLimitError):
        decode_and_verify_image(large_png, max_pixels=10_000, max_dimension=1000)


def test_decode_rejects_corrupted_bytes(tmp_path: Path) -> None:
    """Corrupted image files raise ImageProcessingError cleanly."""
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not-a-valid-jpeg-payload")

    with pytest.raises(ImageProcessingError):
        decode_and_verify_image(bad)


def test_thumbnail_generation_preserves_aspect_avoids_upscale_and_handles_failure(
    tmp_path: Path,
) -> None:
    """Thumbnails preserve aspect ratio, correct EXIF, avoid upscaling, and clean temp files."""
    small_img = tmp_path / "small.png"
    Image.new("RGBA", (120, 60), color=(40, 180, 90, 255)).save(small_img, format="PNG")

    small_thumb = tmp_path / "thumbs" / "small.webp"
    thumb_size = generate_thumbnail(
        small_img,
        small_thumb,
        ThumbnailConfig(max_width=384, max_height=384, output_format="WEBP"),
    )
    assert thumb_size == (120, 60)  # Must not upscale small image
    assert small_thumb.is_file()

    large_rotated = tmp_path / "large_rot.jpg"
    _save_oriented_jpeg(large_rotated, size=(1000, 500), orientation=6)
    large_thumb = tmp_path / "thumbs" / "large.webp"
    large_size = generate_thumbnail(
        large_rotated,
        large_thumb,
        ThumbnailConfig(max_width=200, max_height=200, output_format="WEBP"),
    )
    assert large_size == (100, 200)

    missing_src = tmp_path / "missing.jpg"
    failed_dest = tmp_path / "thumbs" / "failed.webp"
    with pytest.raises(ThumbnailGenerationError):
        generate_thumbnail(missing_src, failed_dest)
    assert not failed_dest.exists()
    assert not failed_dest.with_name(".tmp_failed.webp").exists()

