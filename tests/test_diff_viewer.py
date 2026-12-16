"""Tests for pixel-level diff viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sentinel.app.duplicate_detection.diff_viewer import compute_pixel_diff


def _save_image(path: Path, color: tuple[int, int, int] = (100, 150, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 128), color).save(path, format="PNG")


def test_compute_pixel_diff_identical(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    _save_image(a, (100, 150, 200))
    _save_image(b, (100, 150, 200))

    result = compute_pixel_diff(a, b, size=(64, 64))

    assert result.error is None
    assert result.pixel_diff_percent < 1.0  # essentially identical
    assert result.mean_abs_diff < 5.0
    assert result.ssim_score is not None
    assert result.ssim_score > 0.95  # very similar
    assert result.diff_image is not None
    assert result.diff_image.ndim == 3


def test_compute_pixel_diff_different(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    _save_image(a, (30, 40, 50))
    _save_image(b, (200, 210, 220))

    result = compute_pixel_diff(a, b, size=(64, 64))

    assert result.error is None
    assert result.pixel_diff_percent > 50.0  # very different colors
    assert result.mean_abs_diff > 100.0


def test_compute_pixel_diff_partial_diff(tmp_path):
    """Same color but one image has a white square in the corner."""
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"

    img_a = Image.new("RGB", (128, 128), (100, 100, 100))
    img_b = Image.new("RGB", (128, 128), (100, 100, 100))
    # Draw a white square on b
    for y in range(0, 32):
        for x in range(0, 32):
            img_b.putpixel((x, y), (255, 255, 255))

    img_a.save(a, format="PNG")
    img_b.save(b, format="PNG")

    result = compute_pixel_diff(a, b, size=(128, 128))

    assert result.error is None
    # Roughly 32*32 / (128*128) = ~6% of pixels differ
    assert 2.0 < result.pixel_diff_percent < 15.0


def test_compute_pixel_diff_invalid_file(tmp_path):
    a = tmp_path / "missing.png"
    b = tmp_path / "also_missing.png"

    result = compute_pixel_diff(a, b, size=(64, 64))

    assert result.error is not None
    assert result.pixel_diff_percent == 0.0


def test_diff_result_dataclass_defaults():
    from sentinel.app.duplicate_detection.diff_viewer import DiffResult

    r = DiffResult(path_a="a.jpg", path_b="b.jpg", diff_image=np.zeros((10, 10, 3), dtype=np.uint8))
    assert r.path_a == "a.jpg"
    assert r.path_b == "b.jpg"
    assert r.pixel_diff_percent == 0.0
    assert r.mean_abs_diff == 0.0
    assert r.ssim_score is None
    assert r.error is None
