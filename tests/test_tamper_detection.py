"""Tests for metadata tampering detection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest
from PIL import Image, ExifTags

from sentinel.app.forensics.tamper_detection import (
    MetadataTamperDetector,
    TamperReport,
    TamperSignal,
)


def _save_jpeg_with_exif(path: Path, exif_dict: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (200, 200), (100, 150, 200))
    if exif_dict:
        exif = Image.Exif()
        for tag_id, val in exif_dict.items():
            exif[tag_id] = val
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")


def test_detector_init():
    det = MetadataTamperDetector()
    assert det is not None


def test_analyze_no_exif(tmp_path):
    p = tmp_path / "no_exif.jpg"
    _save_jpeg_with_exif(p)

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert report.has_exif is False
    assert report.tamper_score > 0
    assert len(report.signals) > 0
    assert any(s.signal == "missing_exif" for s in report.signals)


def test_analyze_clean_exif(tmp_path):
    p = tmp_path / "clean.jpg"
    _save_jpeg_with_exif(
        p,
        {
            271: "Canon",  # Make
            272: "EOS 5D",  # Model
            306: "2024:01:15 12:00:00",  # DateTime
            36867: "2024:01:15 12:00:00",  # DateTimeOriginal
            36868: "2024:01:15 12:00:00",  # DateTimeDigitized
            305: "Canon Digital Camera",  # Software (not an editor)
        },
    )

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert report.has_exif is True
    assert report.exif_tag_count > 0
    # Should have low tamper score for clean camera EXIF
    assert report.tamper_score < 0.3


def test_analyze_editing_software(tmp_path):
    p = tmp_path / "edited.jpg"
    _save_jpeg_with_exif(
        p,
        {
            271: "Canon",
            272: "EOS 5D",
            305: "Adobe Photoshop",  # Editing software
            36867: "2024:01:15 12:00:00",
            36868: "2024:01:15 12:00:00",
        },
    )

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert report.has_exif is True
    assert any(s.signal == "editing_software" for s in report.signals)
    assert report.tamper_score > 0


def test_analyze_timestamp_inconsistency(tmp_path):
    p = tmp_path / "inconsistent.jpg"
    _save_jpeg_with_exif(
        p,
        {
            36867: "2024:01:15 12:00:00",  # Original
            36868: "2024:01:14 12:00:00",  # Digitized (BEFORE original = suspicious)
        },
    )

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert any(s.signal == "timestamp_inconsistency" for s in report.signals)


def test_analyze_datetime_modified(tmp_path):
    p = tmp_path / "modified.jpg"
    _save_jpeg_with_exif(
        p,
        {
            306: "2024:01:16 12:00:00",  # DateTime
            36867: "2024:01:15 12:00:00",  # Original (different = modified)
        },
    )

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert any(s.signal == "datetime_modified" for s in report.signals)


def test_analyze_future_date(tmp_path):
    p = tmp_path / "future.jpg"
    _save_jpeg_with_exif(
        p,
        {
            36867: "2099:01:15 12:00:00",  # Future date
        },
    )

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert any(s.signal == "future_date" for s in report.signals)


def test_analyze_incomplete_exif(tmp_path):
    p = tmp_path / "incomplete.jpg"
    _save_jpeg_with_exif(
        p,
        {
            271: "Canon",  # Only one standard tag
        },
    )

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert any(s.signal == "incomplete_exif" for s in report.signals)


def test_analyze_corrupt_file(tmp_path):
    p = tmp_path / "corrupt.jpg"
    p.write_bytes(b"not a real jpeg")

    det = MetadataTamperDetector()
    report = det.analyze(p)

    assert report.error is not None


def test_tamper_report_as_dict():
    report = TamperReport(
        path="/test.jpg",
        has_exif=True,
        exif_tag_count=5,
        has_maker_notes=False,
        signals=[
            TamperSignal(signal="editing_software", description="Edited", severity="medium", evidence="Photoshop"),
        ],
        tamper_score=0.3,
    )
    d = report.as_dict()
    assert d["path"] == "/test.jpg"
    assert d["tamper_score"] == 0.3
    assert d["risk_level"] == "medium"
    assert len(d["signals"]) == 1


def test_risk_levels():
    from sentinel.app.forensics.tamper_detection import TamperReport

    r = TamperReport(path="x", has_exif=True, exif_tag_count=1, has_maker_notes=False, tamper_score=0.7)
    assert r.risk_level == "high"

    r = TamperReport(path="x", has_exif=True, exif_tag_count=1, has_maker_notes=False, tamper_score=0.5)
    assert r.risk_level == "medium"

    r = TamperReport(path="x", has_exif=True, exif_tag_count=1, has_maker_notes=False, tamper_score=0.1)
    assert r.risk_level == "low"
