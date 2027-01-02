"""Batch forensic triage: advisory forensic + payload findings for the index.

Single-image forensics already exists on the Image Forensics page, but large
collections need a way to triage *every* indexed image and sort the review
queue.  This module runs the read-only :class:`ForensicEngine` and the
read-only payload scanner for many images, persists a compact summary per
image, and orders the queue by a review-priority bucket.

Design rules
------------

* **Read-only.** Image files are only opened for reading.  Nothing is moved,
  modified, or deleted, and raw embedded payload bytes are never stored —
  only offsets, lengths, signature labels, and statistics.
* **Advisory, never a verdict.** Forensic anomalies and container anomalies
  are supporting observations.  ``review_priority`` only orders manual
  review; it is not an authenticity score, not a probability, and never feeds
  AI classification or duplicate detection.
* **Resumable.** Every processed image is committed together with the run
  row.  A later run skips images whose file size and mtime are unchanged
  (pass ``force=True`` to re-analyse everything), so an interrupted batch
  continues where it stopped.
* **One bad file never aborts the batch.** Unexpected errors are recorded on
  that image's row with priority ``error`` and the run continues.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import models, repository as repo
from .forensic_engine import ForensicEngine, ForensicReport
from .payload_scan import PayloadScanResult, scan_payload

PRIORITIES: tuple[str, ...] = ("high", "medium", "low", "none", "error")
FORENSIC_LEVELS: tuple[str, ...] = ("none", "low", "medium", "high")
PAYLOAD_LEVELS: tuple[str, ...] = ("none", "low", "medium", "high", "error")

FORENSIC_HIGH_THRESHOLD = 0.5
FORENSIC_MEDIUM_THRESHOLD = 0.25

_LEVEL_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


# ---------------------------------------------------------------------------
# Plain-data helpers
# ---------------------------------------------------------------------------
def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat()


def forensic_level_from_score(score: Optional[float]) -> str:
    """Bucket a forensic composite anomaly score into a review level."""
    if score is None:
        return "none"
    if score >= FORENSIC_HIGH_THRESHOLD:
        return "high"
    if score >= FORENSIC_MEDIUM_THRESHOLD:
        return "medium"
    if score > 0:
        return "low"
    return "none"


def combine_priority(
    forensic_level: str,
    payload_level: str,
    *,
    forensic_unavailable: bool = False,
) -> str:
    """Return the review-priority bucket for independent signal levels.

    ``high > medium > low > none``.  ``error`` is used only when no signal
    could be computed at all.  This orders manual review; it is not a score.
    """
    payload_norm = payload_level if payload_level in PAYLOAD_LEVELS else "error"
    forensic_norm = forensic_level if forensic_level in FORENSIC_LEVELS else "none"
    if payload_norm == "error":
        if forensic_unavailable:
            return "error"
        payload_norm = "none"
    best = max(
        (forensic_norm, payload_norm),
        key=lambda level: _LEVEL_RANK.get(level, 0),
    )
    return best


def _file_fingerprint(path: Path) -> tuple[int, int]:
    """Return ``(size, mtime_ns)``; ``(-1, 0)`` when the file is unavailable."""
    try:
        if not path.is_file():
            return -1, 0
        stat = path.stat()
        return int(stat.st_size), int(stat.st_mtime_ns)
    except OSError:
        return -1, 0


def _loads(raw: Optional[str]) -> list:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return []
    return value if isinstance(value, list) else []


def _loads_dict(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Building one result row
# ---------------------------------------------------------------------------
def _reasons_for(
    report: Optional[ForensicReport],
    scan: Optional[PayloadScanResult],
    payload_level: str,
) -> list[str]:
    reasons: list[str] = []
    if report is not None:
        if report.metadata_suspicious:
            detail = ""
            if report.metadata is not None and report.metadata.suspicious_reason:
                detail = f": {report.metadata.suspicious_reason}"
            reasons.append(f"Metadata check flagged suspicious signals{detail}.")
        if report.frequency_anomaly_score and report.frequency_anomaly_score > 0:
            reasons.append(
                "Frequency-domain anomaly score "
                f"{report.frequency_anomaly_score:.2f} (supporting evidence only)."
            )
        if report.noise_anomaly_score and report.noise_anomaly_score > 0:
            reasons.append(
                "Noise-residual anomaly score "
                f"{report.noise_anomaly_score:.2f} (supporting evidence only)."
            )
    if scan is not None and payload_level in ("low", "medium", "high"):
        reasons.extend(scan.anomalies)
    return reasons


def build_triage_values(
    path: Path | str,
    *,
    engine: Optional[ForensicEngine] = None,
    payload_scanner: Callable[..., PayloadScanResult] = scan_payload,
) -> dict:
    """Run forensic + payload analysis for one file and return row values.

    The returned dictionary maps directly onto
    :class:`~sentinel.app.database.models.ForensicTriageResult` columns
    (everything except ``image_id``).
    """
    file_path = Path(path)
    size, mtime_ns = _file_fingerprint(file_path)
    base: dict = {
        "analyzed_at": _utcnow(),
        "file_size_bytes": size,
        "file_mtime_ns": mtime_ns,
        "forensic_level": "none",
        "forensic_composite": None,
        "metadata_suspicious": False,
        "frequency_anomaly_score": None,
        "noise_anomaly_score": None,
        "fft_energy_ratio": None,
        "dct_energy_ratio": None,
        "noise_residual_std": None,
        "compression_estimate": None,
        "payload_level": "error",
        "detected_format": None,
        "trailer_offset": None,
        "trailing_bytes": 0,
        "trailing_zero_padding": False,
        "signature_count": 0,
        "dangerous_signature_count": 0,
        "signatures_json": "[]",
        "payload_anomalies_json": "[]",
        "payload_notes_json": "[]",
        "lsb_ones_ratio": None,
        "lsb_entropy_bits": None,
        "scan_truncated": False,
        "payload_error": None,
        "review_priority": "error",
        "reasons_json": "[]",
        "errors_json": "[]",
    }

    if size < 0:
        message = f"File not found: {file_path}"
        base["payload_error"] = message
        base["errors_json"] = _dumps([message])
        return base

    analyzer = engine or ForensicEngine()
    report = analyzer.analyze(file_path)
    scan = payload_scanner(file_path)

    frequency = report.frequency
    noise = report.noise
    forensic_unavailable = (
        frequency is None and noise is None and report.metadata is None
    )
    forensic_level = "none" if forensic_unavailable else forensic_level_from_score(
        report.composite_score
    )
    payload_level = (
        scan.risk_level if scan.risk_level in PAYLOAD_LEVELS else "error"
    )
    priority = combine_priority(
        forensic_level,
        payload_level,
        forensic_unavailable=forensic_unavailable,
    )

    errors = list(report.errors)
    if scan.error:
        errors.append(f"payload: {scan.error}")

    signatures = [sig.as_dict() for sig in scan.signatures]
    base.update(
        {
            "forensic_level": forensic_level,
            "forensic_composite": float(report.composite_score),
            "metadata_suspicious": bool(report.metadata_suspicious),
            "frequency_anomaly_score": float(report.frequency_anomaly_score),
            "noise_anomaly_score": float(report.noise_anomaly_score),
            "fft_energy_ratio": (
                frequency.fft_energy_ratio_high if frequency is not None else None
            ),
            "dct_energy_ratio": (
                frequency.dct_energy_ratio_high if frequency is not None else None
            ),
            "noise_residual_std": (
                noise.noise_residual_std if noise is not None else None
            ),
            "compression_estimate": (
                frequency.compression_indicator if frequency is not None else None
            ),
            "payload_level": payload_level,
            "detected_format": scan.detected_format,
            "trailer_offset": scan.trailer_offset,
            "trailing_bytes": int(scan.trailing_bytes or 0),
            "trailing_zero_padding": bool(scan.trailing_zero_padding),
            "signature_count": len(signatures),
            "dangerous_signature_count": sum(
                1 for sig in scan.signatures if sig.severity == "dangerous"
            ),
            "signatures_json": _dumps(signatures),
            "payload_anomalies_json": _dumps(list(scan.anomalies)),
            "payload_notes_json": _dumps(list(scan.notes)),
            "lsb_ones_ratio": scan.lsb_ones_ratio,
            "lsb_entropy_bits": scan.lsb_entropy_bits,
            "scan_truncated": bool(scan.scan_truncated),
            "payload_error": scan.error,
            "review_priority": priority,
            "reasons_json": _dumps(
                _reasons_for(report, scan, payload_level)
            ),
            "errors_json": _dumps(errors),
        }
    )
    return base


def _error_values(path: Path, exc: Exception) -> dict:
    size, mtime_ns = _file_fingerprint(path)
    message = f"{type(exc).__name__}: {exc}"
    return {
        "analyzed_at": _utcnow(),
        "file_size_bytes": size,
        "file_mtime_ns": mtime_ns,
        "forensic_level": "none",
        "forensic_composite": None,
        "metadata_suspicious": False,
        "frequency_anomaly_score": None,
        "noise_anomaly_score": None,
        "fft_energy_ratio": None,
        "dct_energy_ratio": None,
        "noise_residual_std": None,
        "compression_estimate": None,
        "payload_level": "error",
        "detected_format": None,
        "trailer_offset": None,
        "trailing_bytes": 0,
        "trailing_zero_padding": False,
        "signature_count": 0,
        "dangerous_signature_count": 0,
        "signatures_json": "[]",
        "payload_anomalies_json": "[]",
        "payload_notes_json": "[]",
        "lsb_ones_ratio": None,
        "lsb_entropy_bits": None,
        "scan_truncated": False,
        "payload_error": message,
        "review_priority": "error",
        "reasons_json": "[]",
        "errors_json": _dumps([message]),
    }


# ---------------------------------------------------------------------------
# Run summary / serialisation
# ---------------------------------------------------------------------------
def _empty_counts() -> dict[str, int]:
    return {priority: 0 for priority in PRIORITIES}


@dataclass
class TriageRunSummary:
    """Outcome of one batch triage run."""

    run_id: str
    status: str  # completed | interrupted | failed
    total_images: int = 0
    processed: int = 0
    skipped: int = 0
    counts: dict[str, int] = field(default_factory=_empty_counts)
    error_message: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "total_images": self.total_images,
            "processed": self.processed,
            "skipped": self.skipped,
            "counts": {priority: self.counts.get(priority, 0) for priority in PRIORITIES},
            "error_message": self.error_message,
        }


def triage_run_as_dict(run: models.ForensicTriageRun) -> dict:
    raw_counts = _loads_dict(run.counts_json)
    counts = _empty_counts()
    for priority in PRIORITIES:
        counts[priority] = int(raw_counts.get(priority, 0) or 0)
    return {
        "run_id": run.run_id,
        "status": run.status,
        "started_at": _iso(run.started_at),
        "completed_at": _iso(run.completed_at),
        "total_images": int(run.total_images or 0),
        "processed": int(run.processed or 0),
        "skipped": int(run.skipped or 0),
        "counts": counts,
        "error_message": run.error_message,
    }


def triage_result_as_dict(
    row: models.ForensicTriageResult, *, include_notes: bool = True
) -> dict:
    """Serialise a persisted triage row (no image bytes, ever)."""
    image = row.image
    result = {
        "image_id": row.image_id,
        "file_name": image.file_name if image is not None else None,
        "path": image.path if image is not None else None,
        "review_priority": row.review_priority,
        "forensic_level": row.forensic_level,
        "forensic_composite": row.forensic_composite,
        "metadata_suspicious": bool(row.metadata_suspicious),
        "frequency_anomaly_score": row.frequency_anomaly_score,
        "noise_anomaly_score": row.noise_anomaly_score,
        "fft_energy_ratio": row.fft_energy_ratio,
        "dct_energy_ratio": row.dct_energy_ratio,
        "noise_residual_std": row.noise_residual_std,
        "compression_estimate": row.compression_estimate,
        "payload_level": row.payload_level,
        "detected_format": row.detected_format,
        "trailer_offset": row.trailer_offset,
        "trailing_bytes": int(row.trailing_bytes or 0),
        "trailing_zero_padding": bool(row.trailing_zero_padding),
        "has_appended_data": int(row.trailing_bytes or 0) > 0,
        "signature_count": int(row.signature_count or 0),
        "dangerous_signature_count": int(row.dangerous_signature_count or 0),
        "signatures": _loads(row.signatures_json),
        "lsb_ones_ratio": row.lsb_ones_ratio,
        "lsb_entropy_bits": row.lsb_entropy_bits,
        "scan_truncated": bool(row.scan_truncated),
        "payload_error": row.payload_error,
        "payload_anomalies": _loads(row.payload_anomalies_json),
        "reasons": _loads(row.reasons_json),
        "errors": _loads(row.errors_json),
        "analyzed_at": _iso(row.analyzed_at),
        "file_size_bytes": row.file_size_bytes,
        "file_mtime_ns": row.file_mtime_ns,
    }
    if include_notes:
        result["payload_notes"] = _loads(row.payload_notes_json)
    return result


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
def _is_fresh(
    existing: Optional[models.ForensicTriageResult], size: int, mtime_ns: int
) -> bool:
    if existing is None:
        return False
    return (
        int(existing.file_size_bytes) == int(size)
        and int(existing.file_mtime_ns) == int(mtime_ns)
    )


def run_triage(
    session: Session,
    *,
    force: bool = False,
    image_ids: Optional[Sequence[int]] = None,
    limit: Optional[int] = None,
    engine: Optional[ForensicEngine] = None,
    payload_scanner: Callable[..., PayloadScanResult] = scan_payload,
    progress: Optional[Callable[[int, int], None]] = None,
    run_id: Optional[str] = None,
    commit_every: int = 1,
) -> TriageRunSummary:
    """Run (or resume) batch triage over indexed images.

    Images whose persisted result matches the current file size and mtime are
    skipped unless ``force=True``, so calling this again after an interrupted
    run continues with the remaining files.  ``limit`` caps how many stale
    images are *processed* in this run.

    Progress and each processed image are committed incrementally, which
    keeps the batch resumable even if the process stops mid-run.
    """
    run_key = run_id or uuid.uuid4().hex
    query = select(models.Image).order_by(models.Image.id.asc())
    if image_ids is not None:
        ids = [int(value) for value in image_ids]
        candidates = (
            list(session.execute(query.where(models.Image.id.in_(ids))).scalars().all())
            if ids
            else []
        )
    else:
        candidates = list(session.execute(query).scalars().all())

    counts = _empty_counts()
    summary = TriageRunSummary(
        run_id=run_key,
        status="running",
        total_images=len(candidates),
        counts=counts,
    )
    run = repo.create_triage_run(
        session,
        {
            "run_id": run_key,
            "status": "running",
            "total_images": len(candidates),
            "processed": 0,
            "skipped": 0,
            "counts_json": _dumps(counts),
        },
    )
    session.commit()

    limit_value = max(0, int(limit)) if limit is not None else None
    commit_every = max(1, int(commit_every))
    pending_commits = 0
    try:
        for image in candidates:
            if limit_value is not None and summary.processed >= limit_value:
                break
            path = Path(image.path)
            size, mtime_ns = _file_fingerprint(path)
            existing = repo.get_triage_result(session, image.id)
            if not force and _is_fresh(existing, size, mtime_ns):
                summary.skipped += 1
                continue

            try:
                values = build_triage_values(
                    path, engine=engine, payload_scanner=payload_scanner
                )
            except Exception as exc:  # one bad file must not abort the batch
                values = _error_values(path, exc)

            repo.upsert_triage_result(session, image.id, values)
            summary.processed += 1
            priority = values.get("review_priority", "error")
            counts[priority] = counts.get(priority, 0) + 1
            pending_commits += 1

            if pending_commits >= commit_every:
                repo.update_triage_run(
                    session,
                    run,
                    {
                        "processed": summary.processed,
                        "skipped": summary.skipped,
                        "counts_json": _dumps(counts),
                    },
                )
                session.commit()
                pending_commits = 0
            if progress is not None:
                progress(summary.processed, summary.total_images)

        repo.update_triage_run(
            session,
            run,
            {
                "status": "completed",
                "completed_at": _utcnow(),
                "processed": summary.processed,
                "skipped": summary.skipped,
                "counts_json": _dumps(counts),
            },
        )
        session.commit()
        summary.status = "completed"
        return summary
    except Exception as exc:
        try:
            session.rollback()
        except Exception:  # pragma: no cover - defensive
            pass
        summary.status = "interrupted"
        summary.error_message = str(exc)
        try:
            interrupted_run = repo.get_triage_run(session, run_key)
            if interrupted_run is not None:
                repo.update_triage_run(
                    session,
                    interrupted_run,
                    {
                        "status": "interrupted",
                        "completed_at": _utcnow(),
                        "processed": summary.processed,
                        "skipped": summary.skipped,
                        "counts_json": _dumps(counts),
                        "error_message": str(exc),
                    },
                )
                session.commit()
        except Exception:  # pragma: no cover - defensive
            session.rollback()
        raise


# ---------------------------------------------------------------------------
# Overview helpers for API / UI / reports
# ---------------------------------------------------------------------------
def triage_overview(session: Session, *, run_limit: int = 5) -> dict:
    """Aggregate triage coverage and review-priority counts."""
    indexed = repo.count_images(session)
    triaged = repo.count_triage_results(session)
    by_priority = _empty_counts()
    for priority, count in repo.count_triage_by_priority(session).items():
        if priority in by_priority:
            by_priority[priority] = int(count)
    payload_levels = repo.count_triage_by_payload_level(session)
    runs = [
        triage_run_as_dict(run)
        for run in repo.list_triage_runs(session, limit=run_limit)
    ]
    return {
        "indexed_images": indexed,
        "triaged_images": triaged,
        "untriaged_images": max(0, indexed - triaged),
        "by_priority": by_priority,
        "by_payload_level": {
            level: int(payload_levels.get(level, 0)) for level in PAYLOAD_LEVELS
        },
        "payload_flagged": int(payload_levels.get("medium", 0))
        + int(payload_levels.get("high", 0)),
        "latest_run": runs[0] if runs else None,
        "recent_runs": runs,
    }


def triage_result_for_image(
    session: Session, image_id: int
) -> Optional[models.ForensicTriageResult]:
    return repo.get_triage_result(session, image_id)
