"""Tests for the robustness / transformation testing engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sentinel.app.ai_detection.robustness import (
    TRANSFORMS,
    RobustnessEngine,
    TransformSpec,
    TransformResult,
    RobustnessReport,
)
from sentinel.app.ai_detection.inference import (
    AIClassifier,
    LABEL_AUTHENTIC,
    LABEL_AI_GENERATED,
    LABEL_UNCERTAIN,
)


def _save_image(path: Path, color: tuple[int, int, int] = (100, 150, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 128), color).save(path, format="PNG")


def test_transform_registry_not_empty():
    assert len(TRANSFORMS) > 10
    assert "original" in TRANSFORMS
    assert "jpeg_q70" in TRANSFORMS
    assert "center_crop_80" in TRANSFORMS
    assert "screenshot_06" in TRANSFORMS


def test_all_transforms_produce_valid_images(tmp_path):
    """Every transform should run without error on a valid image."""
    img = Image.new("RGB", (128, 128), (50, 100, 150))
    for name, spec in TRANSFORMS.items():
        out = spec.fn(img)
        assert isinstance(out, Image.Image), f"Transform {name} did not return an Image"
        assert out.mode == "RGB", f"Transform {name} changed mode to {out.mode}"


def test_robustness_report_aggregation():
    results = [
        TransformResult(
            transform="jpeg_q70",
            image_path="/a.jpg",
            true_label=0,
            predicted_label="authentic",
            ai_probability=0.2,
            confidence=0.8,
            uncertain=False,
            correct=True,
        ),
        TransformResult(
            transform="jpeg_q70",
            image_path="/b.jpg",
            true_label=1,
            predicted_label="ai_generated",
            ai_probability=0.8,
            confidence=0.9,
            uncertain=False,
            correct=True,
        ),
        TransformResult(
            transform="jpeg_q70",
            image_path="/c.jpg",
            true_label=0,
            predicted_label="ai_generated",
            ai_probability=0.9,
            confidence=0.95,
            uncertain=False,
            correct=False,
        ),
    ]
    report = RobustnessEngine._aggregate("jpeg_q70", results)

    assert report.n_images == 3
    assert report.accuracy == 2 / 3
    # 2 authentic images (/a.jpg correct, /c.jpg flagged as AI)
    # FPR = 1 authentic flagged as AI / 2 authentic total = 0.5
    assert report.fpr == 0.5
    # 0 AI flagged as authentic out of 1 AI -> FNR = 0.0
    assert report.fnr == 0.0
    assert report.uncertain_rate == 0.0


def test_robustness_report_empty():
    report = RobustnessEngine._aggregate("none", [])
    assert report.n_images == 0
    assert report.accuracy == 0.0


def test_robustness_engine_end_to_end(tmp_path):
    """Run the transform pipeline on images without a model (classifier is
    optional for the transform stage).  Verifies every transform produces a
    valid output image."""
    # Create a couple of test images
    img_a = tmp_path / "authentic.jpg"
    img_b = tmp_path / "ai.jpg"
    _save_image(img_a, (100, 100, 100))
    _save_image(img_b, (200, 50, 50))

    engine = RobustnessEngine.__new__(RobustnessEngine)
    engine.transforms = TRANSFORMS

    # Verify each transform runs on both images (produces valid PIL output)
    for path in [img_a, img_b]:
        original = Image.open(path).convert("RGB")
        for name, spec in engine.transforms.items():
            out = spec.fn(original)
            assert isinstance(out, Image.Image), f"Transform {name} did not return an Image"
            assert out.mode == "RGB", f"Transform {name} changed mode to {out.mode}"


def test_reports_to_csv_and_json():
    report = RobustnessReport(
        transform="jpeg_q70",
        n_images=10,
        accuracy=0.8,
        fpr=0.1,
        fnr=0.2,
        uncertain_rate=0.1,
        mean_ai_prob_authentic=0.3,
        mean_ai_prob_ai=0.7,
    )
    reports = {"jpeg_q70": report}

    csv_str = RobustnessEngine.reports_to_csv(reports)
    assert "jpeg_q70" in csv_str
    assert "0.8000" in csv_str

    json_str = RobustnessEngine.reports_to_json(reports)
    assert '"jpeg_q70"' in json_str
    assert '"accuracy": 0.8' in json_str


def test_original_transform_is_identity():
    """The 'original' transform should return the image unchanged."""
    img = Image.new("RGB", (100, 100), (42, 42, 42))
    out = TRANSFORMS["original"].fn(img)
    assert np.array_equal(np.array(img), np.array(out))
