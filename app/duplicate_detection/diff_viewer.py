"""Pixel-level difference visualization for near-duplicate images.

Produces an overlay/diff image showing exactly where two images differ,
helping users understand *why* two images were flagged as near-duplicates
(or why they weren't).  Supports:

* Absolute pixel difference heatmap
* Structural difference mask (thresholded)
* Side-by-side composite with difference band in the middle

All CPU-only and memory-bounded (images resized to a common size before diff).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import io

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


@dataclass
class DiffResult:
    """Result of pixel-level difference analysis."""

    path_a: str
    path_b: str
    diff_image: np.ndarray  # (H, W, 3) uint8 BGR diff visualization
    pixel_diff_percent: float = 0.0  # % of pixels that differ
    mean_abs_diff: float = 0.0  # mean absolute pixel difference
    ssim_score: Optional[float] = None  # structural similarity (0..1)
    error: Optional[str] = None


def _load_and_resize(
    path: Path | str, size: tuple[int, int] = (512, 512)
) -> np.ndarray:
    """Load an image and return a uint8 BGR array resized to ``size``."""
    img = Image.open(path).convert("RGB")
    img = img.resize(size, Image.BILINEAR)
    arr = np.array(img, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _compute_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Compute SSIM between two grayscale images using OpenCV."""
    # Use OpenCV's template matching as a lightweight structural proxy
    # (full SSIM requires scipy.signal; this is a reasonable approximation)
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]))
    result = cv2.matchTemplate(gray_a.astype(np.float32), gray_b.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    return float(result[0, 0])


def compute_pixel_diff(
    path_a: Path | str,
    path_b: Path | str,
    size: tuple[int, int] = (512, 512),
    diff_threshold: int = 30,
) -> DiffResult:
    """Compute a pixel-level difference visualization between two images.

    Parameters
    ----------
    path_a, path_b : str | Path
        Image file paths.
    size : tuple[int, int]
        Both images are resized to this size before comparison (bounded
        computation).
    diff_threshold : int
        Pixel difference threshold (0-255) above which a pixel is
        considered "different".

    Returns
    -------
    DiffResult
        Contains a diff visualization image, pixel diff percentage, and
        similarity metrics.
    """
    result = DiffResult(path_a=str(path_a), path_b=str(path_b), diff_image=np.zeros((1, 1, 3), dtype=np.uint8))

    try:
        img_a = _load_and_resize(path_a, size)
        img_b = _load_and_resize(path_b, size)

        # Absolute difference
        abs_diff = cv2.absdiff(img_a, img_b)

        # Per-channel difference mask
        diff_mask = (abs_diff > diff_threshold).any(axis=2).astype(np.uint8) * 255

        # Pixel diff percentage
        pixel_diff_percent = float((diff_mask > 0).mean() * 100)

        # Mean absolute difference across all channels
        mean_abs_diff = float(abs_diff.mean())

        # SSIM proxy on grayscale
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
        ssim_score = _compute_ssim(gray_a, gray_b)

        # Build visualization: [image A | diff heatmap | image B]
        h, w = img_a.shape[:2]

        # Heatmap: apply colormap to the grayscale abs diff
        diff_gray = cv2.cvtColor(abs_diff, cv2.COLOR_BGR2GRAY)
        diff_heatmap = cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET)

        # Overlay diff mask on heatmap (red where difference exceeds threshold)
        diff_heatmap[diff_mask > 0] = [0, 0, 255]  # BGR red

        # Composite: A | heatmap | B with thin separators
        separator = np.full((h, 4, 3), 128, dtype=np.uint8)  # gray separator
        composite = np.hstack([img_a, separator, diff_heatmap, separator, img_b])

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(composite, "Image A", (10, 30), font, 0.8, (255, 255, 255), 2)
        cv2.putText(composite, "Difference", (w + 14, 30), font, 0.8, (255, 255, 255), 2)
        cv2.putText(composite, "Image B", (w * 2 + 18, 30), font, 0.8, (255, 255, 255), 2)

        result.diff_image = composite
        result.pixel_diff_percent = pixel_diff_percent
        result.mean_abs_diff = mean_abs_diff
        result.ssim_score = ssim_score

    except Exception as exc:  # pragma: no cover - defensive
        result.error = f"Diff computation failed: {exc}"

    return result


def save_diff_image(result: DiffResult, output_path: Path | str) -> None:
    """Save the diff visualization to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result.diff_image)
