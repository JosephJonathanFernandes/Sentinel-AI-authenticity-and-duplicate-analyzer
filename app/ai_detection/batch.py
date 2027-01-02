"""Resumable batch AI classification over the indexed image collection.

The AI Image Detection page can classify a single image and the Image
Inspector shows stored results, but a collection needs one resumable pass over
every indexed image.  This module runs the local CPU classifier over indexed
images, persists a compact per-image outcome, and records run history.

Design rules
------------
* **Local and honest.** Inference runs only on the local model.  If no trained
  model exists, the batch refuses to run (:class:`AIBatchModelUnavailable`)
  instead of inventing labels.  Predictions below the uncertainty threshold
  are stored as ``uncertain``.  Per-image failures are stored as ``error`` on
  the batch row and are never written as an authentic/AI label.
* **Independent.** Only image pixels and the AI model are used.  Duplicate,
  lineage, forensic, payload, and triage data never influence AI labels.
* **Resumable.** Each processed image is committed incrementally together
  with its ``(size, mtime_ns)`` file fingerprint and the model file
  fingerprint.  Unchanged files classified by the same model are skipped
  unless ``force=True``; a retrained or promoted model invalidates stale rows
  automatically.  Rows that previously recorded ``error`` are retried.
* **One bad file never aborts the batch.** Unexpected errors are recorded on
  that image's row and the run continues.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import models, repository as repo
from .inference import (
    LABEL_AI_GENERATED,
    LABEL_AUTHENTIC,
    LABEL_UNCERTAIN,
    MODEL_VERSION,
    AIClassifier,
    PredictionResult,
)

LABEL_ERROR = "error"
BATCH_LABELS: tuple[str, ...] = (
    LABEL_AI_GENERATED,
    LABEL_AUTHENTIC,
    LABEL_UNCERTAIN,
    LABEL_ERROR,
)
PREDICTION_LABELS: tuple[str, ...] = (
    LABEL_AI_GENERATED,
    LABEL_AUTHENTIC,
    LABEL_UNCERTAIN,
)
PROBABILITY_MIN = 0.0
PROBABILITY_MAX = 1.0


class AIBatchModelUnavailable(RuntimeError):
    """Raised when batch classification is requested without a trained model."""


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


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def parse_ai_features(raw: Optional[str]) -> dict:
    """Parse the ``features_used`` JSON stored with an AI result safely."""
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _loads_dict(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _clamp_probability(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(PROBABILITY_MIN, min(PROBABILITY_MAX, number))


def _file_fingerprint(path: Path) -> tuple[int, int]:
    """Return ``(size, mtime_ns)``; ``(-1, 0)`` when the file is unavailable."""
    try:
        if not path.is_file():
            return -1, 0
        stat = path.stat()
        return int(stat.st_size), int(stat.st_mtime_ns)
    except OSError:
        return -1, 0


# ---------------------------------------------------------------------------
# Building one result row
# ---------------------------------------------------------------------------
def _empty_counts() -> dict[str, int]:
    return {label: 0 for label in BATCH_LABELS}


def _base_values(
    path: Path, model_fingerprint: tuple[int, int], model_version: str
) -> dict:
    size, mtime_ns = _file_fingerprint(path)
    model_size, model_mtime_ns = model_fingerprint
    return {
        "analyzed_at": _utcnow(),
        "file_size_bytes": size,
        "file_mtime_ns": mtime_ns,
        "model_size_bytes": int(model_size),
        "model_mtime_ns": int(model_mtime_ns),
        "model_version": model_version,
        "label": LABEL_ERROR,
        "confidence": 0.0,
        "ai_probability": 0.5,
        "uncertain": True,
        "error": None,
    }


def build_batch_values(
    path: Path | str,
    *,
    classifier: Any,
    model_fingerprint: tuple[int, int] = (-1, 0),
    uncertainty_threshold: float = 0.60,
    model_version: str = MODEL_VERSION,
) -> dict:
    """Classify one file and return row values for :class:`AIBatchResult`.

    The returned dictionary maps directly onto batch-result columns (everything
    except ``image_id``).  Prediction failures never fabricate a label: they
    produce ``label="error"`` with the failure message.
    """
    file_path = Path(path)
    base = _base_values(file_path, model_fingerprint, model_version)
    if base["file_size_bytes"] < 0:
        base["error"] = f"File not found: {file_path}"
        return base

    try:
        prediction = classifier.predict_path(file_path)
    except Exception as exc:  # one bad file must not abort the batch
        base["error"] = f"{type(exc).__name__}: {exc}"
        return base

    if prediction is None:
        base["error"] = "Classifier returned no prediction."
        return base

    confidence = _clamp_probability(getattr(prediction, "confidence", 0.0), 0.0)
    ai_probability = _clamp_probability(
        getattr(prediction, "ai_probability", 0.5), 0.5
    )
    error = getattr(prediction, "error", None)
    if error:
        base.update(
            {
                "confidence": confidence,
                "ai_probability": ai_probability,
                "uncertain": True,
                "error": str(error),
            }
        )
        return base

    label = getattr(prediction, "label", LABEL_UNCERTAIN)
    # Enforce the uncertainty band even if a custom predictor forgets to.
    uncertain = bool(getattr(prediction, "uncertain", False)) or (
        confidence < float(uncertainty_threshold)
    )
    if label not in PREDICTION_LABELS or uncertain:
        label = LABEL_UNCERTAIN
    if label == LABEL_UNCERTAIN:
        uncertain = True

    base.update(
        {
            "label": label,
            "confidence": confidence,
            "ai_probability": ai_probability,
            "uncertain": bool(uncertain),
            "error": None,
        }
    )
    return base


# ---------------------------------------------------------------------------
# Run summary / serialisation
# ---------------------------------------------------------------------------
@dataclass
class AIBatchRunSummary:
    """Outcome of one batch AI classification run."""

    run_id: str
    status: str  # completed | interrupted | failed
    model_version: Optional[str] = None
    total_images: int = 0
    processed: int = 0
    skipped: int = 0
    counts: dict[str, int] = field(default_factory=_empty_counts)
    error_message: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "model_version": self.model_version,
            "total_images": self.total_images,
            "processed": self.processed,
            "skipped": self.skipped,
            "counts": {label: self.counts.get(label, 0) for label in BATCH_LABELS},
            "error_message": self.error_message,
        }


def ai_batch_run_as_dict(run: models.AIBatchRun) -> dict:
    raw_counts = _loads_dict(run.counts_json)
    counts = _empty_counts()
    for label in BATCH_LABELS:
        counts[label] = int(raw_counts.get(label, 0) or 0)
    return {
        "run_id": run.run_id,
        "status": run.status,
        "model_version": run.model_version,
        "started_at": _iso(run.started_at),
        "completed_at": _iso(run.completed_at),
        "total_images": int(run.total_images or 0),
        "processed": int(run.processed or 0),
        "skipped": int(run.skipped or 0),
        "counts": counts,
        "error_message": run.error_message,
    }


def ai_batch_result_as_dict(row: models.AIBatchResult) -> dict:
    """Serialise a persisted batch AI result (metadata only, never pixels)."""
    image = row.image
    return {
        "image_id": row.image_id,
        "file_name": image.file_name if image is not None else None,
        "path": image.path if image is not None else None,
        "label": row.label,
        "confidence": row.confidence,
        "ai_probability": row.ai_probability,
        "uncertain": bool(row.uncertain),
        "error": row.error,
        "model_version": row.model_version,
        "analyzed_at": _iso(row.analyzed_at),
        "file_size_bytes": row.file_size_bytes,
        "file_mtime_ns": row.file_mtime_ns,
        "model_size_bytes": row.model_size_bytes,
        "model_mtime_ns": row.model_mtime_ns,
    }


def ai_result_as_dict(result: models.AIDetectionResult) -> dict:
    """Serialise the current AI classification for an image."""
    features = parse_ai_features(result.features_used)
    probability = features.get("ai_probability")
    ai_probability = (
        float(probability)
        if isinstance(probability, (int, float))
        else None
    )
    return {
        "image_id": result.image_id,
        "label": result.label,
        "confidence": result.confidence,
        "ai_probability": ai_probability,
        "uncertain": result.label == LABEL_UNCERTAIN,
        "model_version": result.model_version,
        "explanation": result.explanation,
        "source": features.get("source"),
        "created_at": _iso(result.created_at),
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
def _is_fresh(
    existing: Optional[models.AIBatchResult],
    *,
    file_size: int,
    file_mtime_ns: int,
    model_size: int,
    model_mtime_ns: int,
    model_version: str,
) -> bool:
    if existing is None or existing.label == LABEL_ERROR:
        return False
    return (
        int(existing.file_size_bytes) == int(file_size)
        and int(existing.file_mtime_ns) == int(file_mtime_ns)
        and int(existing.model_size_bytes) == int(model_size)
        and int(existing.model_mtime_ns) == int(model_mtime_ns)
        and (existing.model_version or "") == model_version
    )


def run_ai_batch(
    session: Session,
    *,
    model_path: Optional[Path | str] = None,
    model_version: Optional[str] = None,
    image_size: Optional[int] = None,
    uncertainty_threshold: float = 0.60,
    force: bool = False,
    image_ids: Optional[Sequence[int]] = None,
    limit: Optional[int] = None,
    classifier: Optional[Any] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    run_id: Optional[str] = None,
    commit_every: int = 1,
) -> AIBatchRunSummary:
    """Run (or resume) batch AI classification over indexed images.

    Images whose persisted batch result matches the current file fingerprint
    and model fingerprint are skipped unless ``force=True``, so calling this
    again after an interrupted run continues with the remaining files.
    ``limit`` caps how many stale images are *processed* in this run.

    A default classifier is created from ``model_path`` (or the configured
    active model).  If that file does not exist, :class:`AIBatchModelUnavailable`
    is raised before any run row is created.  Tests may inject a ``classifier``
    object exposing ``predict_path(path)``.
    """
    run_key = run_id or uuid.uuid4().hex
    resolved_model_path = (
        Path(model_path) if model_path is not None else Path(settings.ai_model_path)
    )
    resolved_version = model_version or MODEL_VERSION
    resolved_image_size = int(image_size or settings.ai_image_size)

    if classifier is None:
        if not resolved_model_path.is_file():
            raise AIBatchModelUnavailable(
                f"No trained model found at {resolved_model_path}. Train one with "
                "`python train_ai.py` or the Fine-Tuning page before running batch "
                "classification."
            )
        classifier = AIClassifier(
            model_path=resolved_model_path,
            image_size=resolved_image_size,
            uncertainty_threshold=uncertainty_threshold,
        )

    # Load once up front so a corrupt checkpoint fails cleanly instead of
    # producing an error row for every image.
    loader = getattr(classifier, "load", None)
    if callable(loader):
        loader()

    model_size, model_mtime_ns = _file_fingerprint(resolved_model_path)
    model_fingerprint = (model_size, model_mtime_ns)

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
    summary = AIBatchRunSummary(
        run_id=run_key,
        status="running",
        model_version=resolved_version,
        total_images=len(candidates),
        counts=counts,
    )
    run = repo.create_ai_batch_run(
        session,
        {
            "run_id": run_key,
            "status": "running",
            "model_version": resolved_version,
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
            file_size, file_mtime_ns = _file_fingerprint(path)
            existing = repo.get_ai_batch_result(session, image.id)
            if not force and _is_fresh(
                existing,
                file_size=file_size,
                file_mtime_ns=file_mtime_ns,
                model_size=model_size,
                model_mtime_ns=model_mtime_ns,
                model_version=resolved_version,
            ):
                summary.skipped += 1
                continue

            try:
                values = build_batch_values(
                    path,
                    classifier=classifier,
                    model_fingerprint=model_fingerprint,
                    uncertainty_threshold=uncertainty_threshold,
                    model_version=resolved_version,
                )
            except Exception as exc:  # pragma: no cover - defensive
                values = _base_values(path, model_fingerprint, resolved_version)
                values["error"] = f"{type(exc).__name__}: {exc}"

            repo.upsert_ai_batch_result(session, image.id, values)
            if values.get("label") != LABEL_ERROR:
                features = {
                    "ai_probability": values["ai_probability"],
                    "uncertain": bool(values["uncertain"]),
                    "uncertainty_threshold": float(uncertainty_threshold),
                    "source": "ai_batch",
                }
                repo.set_ai_result(
                    session,
                    image=image,
                    label=values["label"],
                    confidence=values["confidence"],
                    model_version=values["model_version"],
                    features_used=_dumps(features),
                    explanation=(
                        f"AI probability: {values['ai_probability']:.3f}; "
                        f"uncertain: {values['uncertain']}"
                    ),
                )

            summary.processed += 1
            label = values.get("label", LABEL_ERROR)
            counts[label] = counts.get(label, 0) + 1
            pending_commits += 1

            if pending_commits >= commit_every:
                repo.update_ai_batch_run(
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

        repo.update_ai_batch_run(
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
            interrupted_run = repo.get_ai_batch_run(session, run_key)
            if interrupted_run is not None:
                repo.update_ai_batch_run(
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
def ai_batch_overview(session: Session, *, run_limit: int = 5) -> dict:
    """Aggregate batch classification coverage, label counts, and recent runs."""
    indexed = repo.count_images(session)
    raw_batch = repo.count_ai_batch_by_label(session)
    by_label = {label: int(raw_batch.get(label, 0) or 0) for label in BATCH_LABELS}
    batch_results = sum(by_label.values())

    current_raw = repo.count_ai_results_by_label(session)
    current_by_label = {
        label: int(current_raw.get(label, 0) or 0)
        for label in PREDICTION_LABELS
    }
    classified = int(repo.count_ai_results(session))

    runs = [
        ai_batch_run_as_dict(run)
        for run in repo.list_ai_batch_runs(session, limit=run_limit)
    ]
    return {
        "indexed_images": int(indexed),
        "classified_images": classified,
        "unclassified_images": max(0, int(indexed) - classified),
        "batch_results": batch_results,
        "unbatched_images": max(0, int(indexed) - batch_results),
        "by_label": by_label,
        "current_by_label": current_by_label,
        "latest_run": runs[0] if runs else None,
        "recent_runs": runs,
    }


def batch_result_for_image(
    session: Session, image_id: int
) -> Optional[models.AIBatchResult]:
    return repo.get_ai_batch_result(session, image_id)


# ``PredictionResult`` is re-exported for callers that inject/fake predictors so
# tests and integrations share one shape.
__all__ = [
    "AIBatchModelUnavailable",
    "AIBatchRunSummary",
    "BATCH_LABELS",
    "LABEL_ERROR",
    "PREDICTION_LABELS",
    "PredictionResult",
    "ai_batch_overview",
    "ai_batch_result_as_dict",
    "ai_batch_run_as_dict",
    "ai_result_as_dict",
    "batch_result_for_image",
    "build_batch_values",
    "parse_ai_features",
    "run_ai_batch",
]
