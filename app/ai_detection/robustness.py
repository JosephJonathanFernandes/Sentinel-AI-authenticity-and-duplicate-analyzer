"""Robustness testing for AI detection and duplicate detection under image
transformations.

This module implements the research direction from the Sentinel project:

    "Robust Image Authenticity and Near-Duplicate Detection Under Image
    Transformations"

It applies a battery of transformations (crop, JPEG compression, resize,
screenshot simulation, colour adjustment) to images and measures how the
AI classifier and duplicate-detection engine behave on each transformed
variant.  Results are reported as measurable deltas in accuracy, FPR, FNR,
and similarity scores — suitable for baselines in a research paper.

All transformations are CPU-only and memory-bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
import csv
import io
import json
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageFilter

from .inference import AIClassifier
from .dataset import LABEL_AUTHENTIC, LABEL_SYNTHETIC


# ---------------------------------------------------------------------------
# Transformation registry
# ---------------------------------------------------------------------------

@dataclass
class TransformSpec:
    """A single image transformation."""

    name: str
    fn: Callable[[Image.Image], Image.Image]
    description: str = ""


def _crop_center(img: Image.Image, fraction: float = 0.8) -> Image.Image:
    """Crop the central ``fraction`` of the image then restore size."""
    w, h = img.size
    cw, ch = int(w * fraction), int(h * fraction)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)


def _crop_corner(img: Image.Image, fraction: float = 0.8) -> Image.Image:
    """Crop a corner region (simulates partial framing) then restore size."""
    w, h = img.size
    cw, ch = int(w * fraction), int(h * fraction)
    return img.crop((0, 0, cw, ch)).resize((w, h), Image.BILINEAR)


def _jpeg_compress(img: Image.Image, quality: int = 70) -> Image.Image:
    """Re-encode as JPEG at the given quality."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize_down_up(img: Image.Image, scale: float = 0.5) -> Image.Image:
    """Downscale then upscale (simulates resizing in a messenger app)."""
    w, h = img.size
    small = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def _screenshot_sim(img: Image.Image, downscale: float = 0.6) -> Image.Image:
    """Simulate a screenshot: downscale, add slight noise, upscale."""
    w, h = img.size
    small = img.resize((int(w * downscale), int(h * downscale)), Image.BILINEAR)
    arr = np.array(small.convert("RGB"), dtype=np.float32)
    arr += np.random.default_rng(0).normal(0, 8, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").resize((w, h), Image.BILINEAR)


def _brightness(img: Image.Image, factor: float = 1.3) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)


def _contrast(img: Image.Image, factor: float = 1.4) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)


def _colour_jitter(img: Image.Image, factor: float = 1.2) -> Image.Image:
    return ImageEnhance.Color(img).enhance(factor)


def _gaussian_blur(img: Image.Image, radius: int = 2) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def _grayscale(img: Image.Image) -> Image.Image:
    return ImageOps.grayscale(img).convert("RGB")


# Ordered registry: name -> (transform, description)
TRANSFORMS: dict[str, TransformSpec] = {
    "original": TransformSpec(
        "original", lambda img: img, "Unmodified baseline"
    ),
    "center_crop_80": TransformSpec(
        "center_crop_80", lambda img: _crop_center(img, 0.8),
        "Center crop 80% then restore size",
    ),
    "center_crop_60": TransformSpec(
        "center_crop_60", lambda img: _crop_center(img, 0.6),
        "Center crop 60% then restore size",
    ),
    "corner_crop_80": TransformSpec(
        "corner_crop_80", lambda img: _crop_corner(img, 0.8),
        "Corner crop 80% then restore size",
    ),
    "jpeg_q90": TransformSpec(
        "jpeg_q90", lambda img: _jpeg_compress(img, 90), "JPEG quality 90"
    ),
    "jpeg_q70": TransformSpec(
        "jpeg_q70", lambda img: _jpeg_compress(img, 70), "JPEG quality 70"
    ),
    "jpeg_q50": TransformSpec(
        "jpeg_q50", lambda img: _jpeg_compress(img, 50), "JPEG quality 50"
    ),
    "jpeg_q30": TransformSpec(
        "jpeg_q30", lambda img: _jpeg_compress(img, 30), "JPEG quality 30"
    ),
    "resize_05x": TransformSpec(
        "resize_05x", lambda img: _resize_down_up(img, 0.5),
        "Downscale 0.5x then upscale",
    ),
    "resize_075x": TransformSpec(
        "resize_075x", lambda img: _resize_down_up(img, 0.75),
        "Downscale 0.75x then upscale",
    ),
    "screenshot_06": TransformSpec(
        "screenshot_06", lambda img: _screenshot_sim(img, 0.6),
        "Screenshot simulation (0.6x)",
    ),
    "brightness_13": TransformSpec(
        "brightness_13", lambda img: _brightness(img, 1.3), "Brightness +30%"
    ),
    "brightness_07": TransformSpec(
        "brightness_07", lambda img: _brightness(img, 0.7), "Brightness -30%"
    ),
    "contrast_14": TransformSpec(
        "contrast_14", lambda img: _contrast(img, 1.4), "Contrast +40%"
    ),
    "colour_jitter_12": TransformSpec(
        "colour_jitter_12", lambda img: _colour_jitter(img, 1.2),
        "Colour saturation +20%",
    ),
    "gaussian_blur_2": TransformSpec(
        "gaussian_blur_2", lambda img: _gaussian_blur(img, 2),
        "Gaussian blur radius 2",
    ),
    "grayscale": TransformSpec(
        "grayscale", _grayscale, "Convert to grayscale",
    ),
}


@dataclass
class TransformResult:
    """Result of applying one transformation to one image."""

    transform: str
    image_path: str
    true_label: int
    predicted_label: str
    ai_probability: float
    confidence: float
    uncertain: bool
    correct: bool = False
    error: Optional[str] = None


@dataclass
class RobustnessReport:
    """Aggregated robustness results across a transformation."""

    transform: str
    n_images: int
    accuracy: float
    fpr: float          # authentic flagged as AI
    fnr: float          # AI flagged as authentic
    uncertain_rate: float
    mean_ai_prob_authentic: float
    mean_ai_prob_ai: float
    results: list[TransformResult] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "transform": self.transform,
            "n_images": self.n_images,
            "accuracy": self.accuracy,
            "fpr": self.fpr,
            "fnr": self.fnr,
            "uncertain_rate": self.uncertain_rate,
            "mean_ai_prob_authentic": self.mean_ai_prob_authentic,
            "mean_ai_prob_ai": self.mean_ai_prob_ai,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class RobustnessEngine:
    """Evaluate AI-detection robustness across a battery of transformations."""

    def __init__(
        self,
        classifier: AIClassifier,
        transforms: Optional[dict[str, TransformSpec]] = None,
    ):
        self.classifier = classifier
        self.transforms = transforms or TRANSFORMS

    def evaluate_image(
        self,
        image_path: Path | str,
        true_label: int,
    ) -> dict[str, TransformResult]:
        """Apply every transform to one image and classify each variant."""
        image_path = Path(image_path)
        original = Image.open(image_path).convert("RGB")

        results: dict[str, TransformResult] = {}
        for name, spec in self.transforms.items():
            try:
                transformed = spec.fn(original)
                results[name] = self._classify_pil(
                    transformed, image_path, true_label, name
                )
            except Exception as exc:
                results[name] = TransformResult(
                    transform=name,
                    image_path=str(image_path),
                    true_label=true_label,
                    predicted_label=LABEL_UNCERTAIN,
                    ai_probability=0.5,
                    confidence=0.0,
                    uncertain=True,
                    error=str(exc),
                )
        return results

    def _classify_pil(
        self,
        img: Image.Image,
        original_path: Path,
        true_label: int,
        transform: str,
    ) -> TransformResult:
        """Classify an in-memory PIL image by saving to a temp file."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            img.save(tmp_path, format="PNG")
        try:
            result = self.classifier.predict_path(tmp_path)
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass

        correct = (
            (true_label == LABEL_AUTHENTIC and result.label == "authentic")
            or (true_label == LABEL_SYNTHETIC and result.label == "ai_generated")
        )
        return TransformResult(
            transform=transform,
            image_path=str(original_path),
            true_label=true_label,
            predicted_label=result.label,
            ai_probability=result.ai_probability,
            confidence=result.confidence,
            uncertain=result.uncertain,
            correct=correct,
        )

    def evaluate_dataset(
        self,
        image_paths_labels: list[tuple[Path | str, int]],
    ) -> dict[str, RobustnessReport]:
        """Evaluate the classifier across all transforms for a list of images.

        Parameters
        ----------
        image_paths_labels : list[(path, label)]
            List of (image path, true label) pairs.

        Returns
        -------
        dict[str, RobustnessReport]
            One report per transform.
        """
        per_transform: dict[str, list[TransformResult]] = {
            name: [] for name in self.transforms
        }

        for path, label in image_paths_labels:
            results = self.evaluate_image(path, label)
            for name, result in results.items():
                per_transform[name].append(result)

        reports: dict[str, RobustnessReport] = {}
        for name, results in per_transform.items():
            reports[name] = self._aggregate(name, results)
        return reports

    @staticmethod
    def _aggregate(transform: str, results: list[TransformResult]) -> RobustnessReport:
        n = len(results)
        if n == 0:
            return RobustnessReport(
                transform=transform, n_images=0, accuracy=0.0, fpr=0.0,
                fnr=0.0, uncertain_rate=0.0,
                mean_ai_prob_authentic=0.0, mean_ai_prob_ai=0.0,
            )

        correct = sum(1 for r in results if r.correct)
        accuracy = correct / n

        authentic_results = [r for r in results if r.true_label == LABEL_AUTHENTIC]
        ai_results = [r for r in results if r.true_label == LABEL_SYNTHETIC]

        fpr = sum(1 for r in authentic_results if r.predicted_label == "ai_generated") / max(len(authentic_results), 1)
        fnr = sum(1 for r in ai_results if r.predicted_label == "authentic") / max(len(ai_results), 1)

        uncertain = sum(1 for r in results if r.uncertain) / n

        mean_ai_prob_auth = (
            sum(r.ai_probability for r in authentic_results) / max(len(authentic_results), 1)
        )
        mean_ai_prob_ai = (
            sum(r.ai_probability for r in ai_results) / max(len(ai_results), 1)
        )

        return RobustnessReport(
            transform=transform,
            n_images=n,
            accuracy=accuracy,
            fpr=fpr,
            fnr=fnr,
            uncertain_rate=uncertain,
            mean_ai_prob_authentic=mean_ai_prob_auth,
            mean_ai_prob_ai=mean_ai_prob_ai,
            results=results,
        )

    @staticmethod
    def reports_to_csv(reports: dict[str, RobustnessReport]) -> str:
        """Serialize summary reports to CSV string."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "transform", "n_images", "accuracy", "fpr", "fnr",
            "uncertain_rate", "mean_ai_prob_authentic", "mean_ai_prob_ai",
        ])
        for name in sorted(reports):
            r = reports[name]
            writer.writerow([
                r.transform, r.n_images, f"{r.accuracy:.4f}", f"{r.fpr:.4f}",
                f"{r.fnr:.4f}", f"{r.uncertain_rate:.4f}",
                f"{r.mean_ai_prob_authentic:.4f}", f"{r.mean_ai_prob_ai:.4f}",
            ])
        return buf.getvalue()

    @staticmethod
    def reports_to_json(reports: dict[str, RobustnessReport]) -> str:
        """Serialize summary reports to JSON string."""
        data = {name: r.as_dict() for name, r in reports.items()}
        return json.dumps(data, indent=2)
