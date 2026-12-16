"""Metadata tampering detection for forensic analysis.

Detects signs that EXIF metadata may have been edited or stripped after
image capture.  This is supporting forensic evidence only — it does not
prove an image is AI-generated or authentic.

Detection signals:

* **Missing EXIF** — images that should have EXIF (e.g. JPEG from camera)
  but have none
* **Software edits** — software tags pointing to editors (Photoshop, GIMP,
  online editors)
* **Inconsistent timestamps** — DateTimeOriginal before DateTimeDigitized,
  or future dates
* **Missing maker notes** — camera-specific metadata absent
* **Edited date/time** — DateTime differs from DateTimeOriginal
* **Low EXIF completeness** — few standard tags present
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime


@dataclass
class TamperSignal:
    """A single tampering signal."""

    signal: str  # short name
    description: str  # human-readable description
    severity: str  # "low" | "medium" | "high"
    evidence: Optional[str] = None  # supporting detail


@dataclass
class TamperReport:
    """Metadata tampering analysis for one image."""

    path: str
    has_exif: bool
    exif_tag_count: int
    has_maker_notes: bool
    signals: list[TamperSignal] = field(default_factory=list)
    tamper_score: float = 0.0  # 0..1, higher = more suspicious
    error: Optional[str] = None

    @property
    def risk_level(self) -> str:
        if self.tamper_score >= 0.6:
            return "high"
        if self.tamper_score >= 0.3:
            return "medium"
        return "low"

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "has_exif": self.has_exif,
            "exif_tag_count": self.exif_tag_count,
            "has_maker_notes": self.has_maker_notes,
            "tamper_score": self.tamper_score,
            "risk_level": self.risk_level,
            "signals": [
                {"signal": s.signal, "description": s.description, "severity": s.severity, "evidence": s.evidence}
                for s in self.signals
            ],
            "error": self.error,
        }


class MetadataTamperDetector:
    """Analyze image metadata for signs of tampering."""

    # Software names that indicate post-capture editing
    EDITING_SOFTWARE = (
        "photoshop",
        "gimp",
        "lightroom",
        "paint",
        "photoscape",
        "fotor",
        "canva",
        "pixlr",
        "snapseed",
        "afterlight",
        "vsco",
        "adobe",
        "acdsee",
        "corel",
        "affinity",
        "pixelmator",
        "online",
        "editor",
    )

    # Standard EXIF tags that a complete camera image should have
    STANDARD_TAGS = {
        271: "Make",
        272: "Model",
        306: "DateTime",
        36867: "DateTimeOriginal",
        36868: "DateTimeDigitized",
        37377: "Flash",
        33434: "ExposureTime",
        33437: "FNumber",
        34855: "ISOSpeedRatings",
        37386: "FocalLength",
    }

    def __init__(self):
        pass

    def analyze(self, path: Path | str, exif_data: Optional[dict] = None) -> TamperReport:
        """Analyze metadata for tampering signals.

        Parameters
        ----------
        path : str | Path
            Image file path.
        exif_data : dict | None
            Pre-extracted EXIF dict (tag_id -> value).  If None, the image
            is opened and EXIF is extracted with Pillow.

        Returns
        -------
        TamperReport
        """
        path = Path(path)
        report = TamperReport(
            path=str(path),
            has_exif=False,
            exif_tag_count=0,
            has_maker_notes=False,
        )

        try:
            if exif_data is None:
                exif_data = self._extract_exif(path)

            if not exif_data:
                report.error = "No EXIF data found"
                report.tamper_score = 0.5  # Missing EXIF is suspicious but not definitive
                report.signals.append(
                    TamperSignal(
                        signal="missing_exif",
                        description="No EXIF metadata found in image",
                        severity="medium",
                        evidence="Image may have been stripped of metadata or never had any",
                    )
                )
                return report

            report.has_exif = True
            report.exif_tag_count = len(exif_data)
            report.has_maker_notes = 37500 in exif_data or 37510 in exif_data  # MakerNote tags

            signals: list[TamperSignal] = []

            # ---- Check for editing software ----
            software = self._get_tag(exif_data, 305)  # Software tag
            if software:
                for editor in self.EDITING_SOFTWARE:
                    if editor in software.lower():
                        signals.append(
                            TamperSignal(
                                signal="editing_software",
                                description=f"Image edited with {software}",
                                severity="medium",
                                evidence=software,
                            )
                        )
                        break

            # ---- Check timestamp consistency ----
            dt_original = self._get_tag(exif_data, 36867)
            dt_digitized = self._get_tag(exif_data, 36868)
            dt = self._get_tag(exif_data, 306)

            if dt_original and dt_digitized:
                try:
                    do = datetime.strptime(dt_original, "%Y:%m:%d %H:%M:%S")
                    dd = datetime.strptime(dt_digitized, "%Y:%m:%d %H:%M:%S")
                    if do > dd:
                        signals.append(
                            TamperSignal(
                                signal="timestamp_inconsistency",
                                description="DateTimeOriginal is after DateTimeDigitized",
                                severity="high",
                                evidence=f"Original: {dt_original}, Digitized: {dt_digitized}",
                            )
                        )
                except ValueError:
                    pass  # Unparseable timestamps are themselves suspicious

            if dt and dt_original:
                try:
                    d = datetime.strptime(dt, "%Y:%m:%d %H:%M:%S")
                    do = datetime.strptime(dt_original, "%Y:%m:%d %H:%M:%S")
                    if d != do:
                        signals.append(
                            TamperSignal(
                                signal="datetime_modified",
                                description="DateTime differs from DateTimeOriginal",
                                severity="medium",
                                evidence=f"DateTime: {dt}, Original: {dt_original}",
                            )
                        )
                except ValueError:
                    pass

            # ---- Check for future dates ----
            now = datetime.now()
            for tag_id, tag_name in ((36867, "DateTimeOriginal"), (36868, "DateTimeDigitized"), (306, "DateTime")):
                val = self._get_tag(exif_data, tag_id)
                if val:
                    try:
                        dt_val = datetime.strptime(val, "%Y:%m:%d %H:%M:%S")
                        if dt_val > now:
                            signals.append(
                                TamperSignal(
                                    signal="future_date",
                                    description=f"{tag_name} is in the future",
                                    severity="high",
                                    evidence=val,
                                )
                            )
                            break
                    except ValueError:
                        pass

            # ---- Check EXIF completeness ----
            present_standard = sum(1 for tag in self.STANDARD_TAGS if tag in exif_data)
            completeness = present_standard / len(self.STANDARD_TAGS)
            if completeness < 0.3:
                signals.append(
                    TamperSignal(
                        signal="incomplete_exif",
                        description="Very few standard EXIF tags present",
                        severity="low",
                        evidence=f"{present_standard}/{len(self.STANDARD_TAGS)} standard tags",
                    )
                )

            # ---- Missing maker notes for JPEG from camera ----
            if path.suffix.lower() in {".jpg", ".jpeg"} and not report.has_maker_notes:
                signals.append(
                    TamperSignal(
                        signal="missing_maker_notes",
                        description="JPEG image has no camera maker notes",
                        severity="low",
                        evidence="MakerNote EXIF tag absent",
                    )
                )

            report.signals = signals

            # ---- Compute tamper score ----
            score = 0.0
            for s in signals:
                if s.severity == "high":
                    score += 0.3
                elif s.severity == "medium":
                    score += 0.15
                else:
                    score += 0.05
            # Cap at 1.0
            report.tamper_score = min(score, 1.0)

            report.signals = signals

        except Exception as exc:  # pragma: no cover - defensive
            report.error = f"Tamper analysis failed: {exc}"

        return report

    def _extract_exif(self, path: Path) -> dict:
        """Extract EXIF dict from image using Pillow."""
        from PIL import Image, UnidentifiedImageError

        try:
            img = Image.open(path)
            exif = img.getexif()
            img.close()
            if exif:
                return {k: v for k, v in exif.items()}
        except (UnidentifiedImageError, OSError, Exception):
            pass
        return {}

    def _get_tag(self, exif: dict, tag_id: int) -> Optional[str]:
        """Safely get a string value for an EXIF tag."""
        val = exif.get(tag_id)
        if val is None:
            return None
        if isinstance(val, bytes):
            try:
                return val.decode("utf-8", errors="replace").strip("\x00")
            except Exception:
                return None
        return str(val)
