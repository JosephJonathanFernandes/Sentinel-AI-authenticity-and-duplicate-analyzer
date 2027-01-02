"""Repository layer: CRUD and query helpers for the Sentinel domain models.

All database access funnels through this module so the rest of the app
remains independent of SQLAlchemy details.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Sequence

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, joinedload

from . import models

# Lower rank = reviewed first in the triage queue.
_PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2, "error": 3, "none": 4}
# Lower rank = reviewed first in the batch AI results queue.
_AI_LABEL_RANK = {"ai_generated": 0, "uncertain": 1, "authentic": 2, "error": 3}


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def get_image_by_path(session: Session, path: str) -> Optional[models.Image]:
    return session.execute(
        select(models.Image).where(models.Image.path == path)
    ).scalar_one_or_none()


def create_image(session: Session, image_data: dict) -> models.Image:
    image = models.Image(**image_data)
    session.add(image)
    session.flush()
    return image


def upsert_image(session: Session, image_data: dict) -> models.Image:
    """Create an image row or update the existing one with the same path.

    Rescans and resumed scans revisit files that are already indexed; using a
    plain ``create_image`` would violate the unique path constraint.
    """
    existing = get_image_by_path(session, image_data["path"])
    if existing is None:
        return create_image(session, image_data)
    updates = {key: value for key, value in image_data.items() if key != "path"}
    return update_image(session, existing, updates)


def update_image(session: Session, image: models.Image, updates: dict) -> models.Image:
    for key, value in updates.items():
        setattr(image, key, value)
    session.add(image)
    session.flush()
    return image


def list_images(session: Session, limit: int = 1000, offset: int = 0):
    return session.execute(
        select(models.Image).offset(offset).limit(limit)
    ).scalars().all()


def count_images(session: Session) -> int:
    return session.execute(select(func.count(models.Image.id))).scalar() or 0


def count_by_extension(session: Session):
    rows = session.execute(
        select(models.Image.extension, func.count(models.Image.id))
        .group_by(models.Image.extension)
    ).all()
    return {ext: cnt for ext, cnt in rows}


def delete_image(session: Session, image: models.Image) -> None:
    session.delete(image)
    session.flush()


# ---------------------------------------------------------------------------
# Exact duplicates
# ---------------------------------------------------------------------------
def get_exact_groups(session: Session):
    return session.execute(
        select(models.ExactDuplicateGroup)
        .options(joinedload(models.ExactDuplicateGroup.members).joinedload(models.ExactDuplicateMember.image))
        .order_by(models.ExactDuplicateGroup.id.desc())
    ).unique().scalars().all()


def create_exact_group(
    session: Session,
    sha256: str,
    file_count: int,
    total_size_bytes: int,
    redundant_size_bytes: int,
) -> models.ExactDuplicateGroup:
    group = models.ExactDuplicateGroup(
        sha256=sha256,
        file_count=file_count,
        total_size_bytes=total_size_bytes,
        redundant_size_bytes=redundant_size_bytes,
    )
    session.add(group)
    session.flush()
    return group


def add_exact_member(
    session: Session,
    group: models.ExactDuplicateGroup,
    image: models.Image,
    is_primary: bool = False,
) -> models.ExactDuplicateMember:
    member = models.ExactDuplicateMember(
        group_id=group.id,
        image_id=image.id,
        is_primary=is_primary,
    )
    session.add(member)
    session.flush()
    return member


# ---------------------------------------------------------------------------
# Near duplicates
# ---------------------------------------------------------------------------
def add_near_duplicate_edge(
    session: Session,
    image_a: models.Image,
    image_b: models.Image,
    similarity_score: float,
    hamming_distance: Optional[int] = None,
    method: str = "combined",
) -> models.NearDuplicateEdge:
    edge = models.NearDuplicateEdge(
        image_a_id=image_a.id,
        image_b_id=image_b.id,
        similarity_score=similarity_score,
        hamming_distance=hamming_distance,
        method=method,
    )
    session.add(edge)
    session.flush()
    return edge


def get_near_duplicate_edges(session: Session, limit: int = 500):
    return session.execute(
        select(models.NearDuplicateEdge)
        .options(
            joinedload(models.NearDuplicateEdge.image_a),
            joinedload(models.NearDuplicateEdge.image_b),
        )
        .order_by(models.NearDuplicateEdge.similarity_score.desc())
        .limit(limit)
    ).scalars().all()


# ---------------------------------------------------------------------------
# AI detection
# ---------------------------------------------------------------------------
def get_ai_result(
    session: Session, image_id: int
) -> Optional[models.AIDetectionResult]:
    return session.execute(
        select(models.AIDetectionResult).where(
            models.AIDetectionResult.image_id == image_id
        )
    ).scalar_one_or_none()


def set_ai_result(
    session: Session,
    image: models.Image,
    label: str,
    confidence: float,
    model_version: Optional[str] = None,
    features_used: Optional[str] = None,
    explanation: Optional[str] = None,
) -> models.AIDetectionResult:
    """Create or update the current AI result for ``image``.

    ``ai_detection_results.image_id`` is unique, so re-classifying an image
    (single-image inference or a later batch run) must update the existing row
    instead of inserting a duplicate.
    """
    existing = get_ai_result(session, image.id)
    if existing is None:
        result = models.AIDetectionResult(
            image_id=image.id,
            label=label,
            confidence=confidence,
            model_version=model_version,
            features_used=features_used,
            explanation=explanation,
        )
        session.add(result)
        session.flush()
        return result

    existing.label = label
    existing.confidence = confidence
    existing.model_version = model_version
    existing.features_used = features_used
    existing.explanation = explanation
    existing.created_at = datetime.now(timezone.utc)
    session.add(existing)
    session.flush()
    return existing


def get_ai_results(session: Session, limit: int = 1000):
    return session.execute(
        select(models.AIDetectionResult)
        .options(joinedload(models.AIDetectionResult.image))
        .order_by(models.AIDetectionResult.created_at.desc())
        .limit(limit)
    ).scalars().all()


def count_ai_results(session: Session) -> int:
    return int(
        session.execute(select(func.count(models.AIDetectionResult.id))).scalar() or 0
    )


def count_ai_results_by_label(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(
            models.AIDetectionResult.label,
            func.count(models.AIDetectionResult.id),
        ).group_by(models.AIDetectionResult.label)
    ).all()
    return {str(label): int(count) for label, count in rows}


# ---------------------------------------------------------------------------
# Resumable batch AI classification
# ---------------------------------------------------------------------------
def get_ai_batch_result(
    session: Session, image_id: int
) -> Optional[models.AIBatchResult]:
    return session.execute(
        select(models.AIBatchResult).where(models.AIBatchResult.image_id == image_id)
    ).scalar_one_or_none()


def upsert_ai_batch_result(
    session: Session, image_id: int, values: dict
) -> models.AIBatchResult:
    """Create or replace the batch classification row for ``image_id``."""
    existing = get_ai_batch_result(session, image_id)
    if existing is None:
        row = models.AIBatchResult(image_id=image_id, **values)
        session.add(row)
        session.flush()
        return row
    for key, value in values.items():
        setattr(existing, key, value)
    session.add(existing)
    session.flush()
    return existing


def list_ai_batch_results(
    session: Session,
    *,
    label: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[models.AIBatchResult]:
    """Return batch results ordered for review (AI-generated first), then id."""
    stmt = (
        select(models.AIBatchResult)
        .options(joinedload(models.AIBatchResult.image))
        .order_by(
            case(
                _AI_LABEL_RANK,
                value=models.AIBatchResult.label,
                else_=4,
            ),
            models.AIBatchResult.image_id.asc(),
        )
    )
    if label:
        stmt = stmt.where(models.AIBatchResult.label == label)
    if offset:
        stmt = stmt.offset(max(0, int(offset)))
    if limit is not None:
        stmt = stmt.limit(max(0, int(limit)))
    return list(session.execute(stmt).scalars().all())


def count_ai_batch_results(
    session: Session, *, label: Optional[str] = None
) -> int:
    stmt = select(func.count(models.AIBatchResult.id))
    if label:
        stmt = stmt.where(models.AIBatchResult.label == label)
    return int(session.execute(stmt).scalar() or 0)


def count_ai_batch_by_label(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(
            models.AIBatchResult.label,
            func.count(models.AIBatchResult.id),
        ).group_by(models.AIBatchResult.label)
    ).all()
    return {str(label): int(count) for label, count in rows}


def create_ai_batch_run(session: Session, data: dict) -> models.AIBatchRun:
    run = models.AIBatchRun(**data)
    session.add(run)
    session.flush()
    return run


def update_ai_batch_run(
    session: Session, run: models.AIBatchRun, updates: dict
) -> models.AIBatchRun:
    for key, value in updates.items():
        setattr(run, key, value)
    session.add(run)
    session.flush()
    return run


def get_ai_batch_run(
    session: Session, run_id: str
) -> Optional[models.AIBatchRun]:
    return session.execute(
        select(models.AIBatchRun).where(models.AIBatchRun.run_id == run_id)
    ).scalar_one_or_none()


def list_ai_batch_runs(
    session: Session, limit: int = 10
) -> list[models.AIBatchRun]:
    return list(
        session.execute(
            select(models.AIBatchRun)
            .order_by(models.AIBatchRun.id.desc())
            .limit(max(0, int(limit)))
        )
        .scalars()
        .all()
    )


# ---------------------------------------------------------------------------
# Forensics
# ---------------------------------------------------------------------------
def set_forensic_result(
    session: Session,
    image: models.Image,
    fft_energy_ratio: Optional[float] = None,
    dct_energy_ratio: Optional[float] = None,
    noise_residual_std: Optional[float] = None,
    compression_estimate: Optional[str] = None,
    feature_summary: Optional[str] = None,
) -> models.ForensicResult:
    result = models.ForensicResult(
        image_id=image.id,
        fft_energy_ratio=fft_energy_ratio,
        dct_energy_ratio=dct_energy_ratio,
        noise_residual_std=noise_residual_std,
        compression_estimate=compression_estimate,
        feature_summary=feature_summary,
    )
    session.add(result)
    session.flush()
    return result


# ---------------------------------------------------------------------------
# Scan history / user actions
# ---------------------------------------------------------------------------
def create_scan_history(session: Session, scan_data: dict) -> models.ScanHistory:
    history = models.ScanHistory(**scan_data)
    session.add(history)
    session.flush()
    return history


def update_scan_history(session: Session, history: models.ScanHistory, updates: dict) -> models.ScanHistory:
    for key, value in updates.items():
        setattr(history, key, value)
    session.add(history)
    session.flush()
    return history


def add_user_action(
    session: Session,
    action_type: str,
    source_path: Optional[str] = None,
    destination_path: Optional[str] = None,
    details: Optional[str] = None,
    image: Optional[models.Image] = None,
) -> models.UserAction:
    action = models.UserAction(
        action_type=action_type,
        image_id=image.id if image else None,
        source_path=source_path,
        destination_path=destination_path,
        details=details,
    )
    session.add(action)
    session.flush()
    return action


def get_user_actions(
    session: Session, limit: Optional[int] = None
) -> list[models.UserAction]:
    """Return user actions in stable insertion order (oldest first)."""
    stmt = select(models.UserAction).order_by(models.UserAction.id.asc())
    if limit is not None:
        stmt = stmt.limit(max(0, int(limit)))
    return list(session.execute(stmt).scalars().all())


# ---------------------------------------------------------------------------
# Audit ledger
# ---------------------------------------------------------------------------
def get_audit_entries(
    session: Session, limit: Optional[int] = None
) -> list[models.AuditLedgerEntry]:
    """Return ledger entries in chain order (sequence ascending)."""
    stmt = select(models.AuditLedgerEntry).order_by(
        models.AuditLedgerEntry.sequence.asc()
    )
    if limit is not None:
        stmt = stmt.limit(max(0, int(limit)))
    return list(session.execute(stmt).scalars().all())


def count_audit_entries(session: Session) -> int:
    return (
        session.execute(select(func.count(models.AuditLedgerEntry.id))).scalar() or 0
    )


# ---------------------------------------------------------------------------
# Batch forensic triage
# ---------------------------------------------------------------------------
def get_triage_result(
    session: Session, image_id: int
) -> Optional[models.ForensicTriageResult]:
    return session.execute(
        select(models.ForensicTriageResult).where(
            models.ForensicTriageResult.image_id == image_id
        )
    ).scalar_one_or_none()


def upsert_triage_result(
    session: Session, image_id: int, values: dict
) -> models.ForensicTriageResult:
    """Create or replace the triage row for ``image_id``."""
    existing = get_triage_result(session, image_id)
    if existing is None:
        row = models.ForensicTriageResult(image_id=image_id, **values)
        session.add(row)
        session.flush()
        return row
    for key, value in values.items():
        setattr(existing, key, value)
    session.add(existing)
    session.flush()
    return existing


def list_triage_results(
    session: Session,
    *,
    priority: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[models.ForensicTriageResult]:
    """Return triage rows ordered by review priority (high first), then id."""
    stmt = (
        select(models.ForensicTriageResult)
        .options(joinedload(models.ForensicTriageResult.image))
        .order_by(
            case(
                _PRIORITY_RANK,
                value=models.ForensicTriageResult.review_priority,
                else_=5,
            ),
            models.ForensicTriageResult.image_id.asc(),
        )
    )
    if priority:
        stmt = stmt.where(models.ForensicTriageResult.review_priority == priority)
    if offset:
        stmt = stmt.offset(max(0, int(offset)))
    if limit is not None:
        stmt = stmt.limit(max(0, int(limit)))
    return list(session.execute(stmt).scalars().all())


def count_triage_results(
    session: Session, *, priority: Optional[str] = None
) -> int:
    stmt = select(func.count(models.ForensicTriageResult.id))
    if priority:
        stmt = stmt.where(models.ForensicTriageResult.review_priority == priority)
    return int(session.execute(stmt).scalar() or 0)


def count_triage_by_priority(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(
            models.ForensicTriageResult.review_priority,
            func.count(models.ForensicTriageResult.id),
        ).group_by(models.ForensicTriageResult.review_priority)
    ).all()
    return {str(priority): int(count) for priority, count in rows}


def count_triage_by_payload_level(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(
            models.ForensicTriageResult.payload_level,
            func.count(models.ForensicTriageResult.id),
        ).group_by(models.ForensicTriageResult.payload_level)
    ).all()
    return {str(level): int(count) for level, count in rows}


def create_triage_run(session: Session, data: dict) -> models.ForensicTriageRun:
    run = models.ForensicTriageRun(**data)
    session.add(run)
    session.flush()
    return run


def update_triage_run(
    session: Session, run: models.ForensicTriageRun, updates: dict
) -> models.ForensicTriageRun:
    for key, value in updates.items():
        setattr(run, key, value)
    session.add(run)
    session.flush()
    return run


def get_triage_run(
    session: Session, run_id: str
) -> Optional[models.ForensicTriageRun]:
    return session.execute(
        select(models.ForensicTriageRun).where(
            models.ForensicTriageRun.run_id == run_id
        )
    ).scalar_one_or_none()


def list_triage_runs(
    session: Session, limit: int = 10
) -> list[models.ForensicTriageRun]:
    return list(
        session.execute(
            select(models.ForensicTriageRun)
            .order_by(models.ForensicTriageRun.id.desc())
            .limit(max(0, int(limit)))
        )
        .scalars()
        .all()
    )


# ---------------------------------------------------------------------------
# Investigator annotations: review status, notes, tags, saved searches
# ---------------------------------------------------------------------------
def get_annotation(
    session: Session, image_id: int
) -> Optional[models.ImageAnnotation]:
    return session.execute(
        select(models.ImageAnnotation).where(
            models.ImageAnnotation.image_id == image_id
        )
    ).scalar_one_or_none()


def get_annotations_for_images(
    session: Session, image_ids: Sequence[int]
) -> dict[int, models.ImageAnnotation]:
    if not image_ids:
        return {}
    rows = (
        session.execute(
            select(models.ImageAnnotation).where(
                models.ImageAnnotation.image_id.in_(list(image_ids))
            )
        )
        .scalars()
        .all()
    )
    return {row.image_id: row for row in rows}


def save_annotation(
    session: Session,
    image_id: int,
    *,
    review_status: str,
    note: Optional[str],
    reviewed_at: Optional[datetime],
) -> models.ImageAnnotation:
    """Create or update the annotation row for one image."""
    existing = get_annotation(session, image_id)
    if existing is None:
        existing = models.ImageAnnotation(
            image_id=image_id,
            review_status=review_status,
            note=note,
            reviewed_at=reviewed_at,
        )
        session.add(existing)
    else:
        existing.review_status = review_status
        existing.note = note
        existing.reviewed_at = reviewed_at
        session.add(existing)
    session.flush()
    return existing


def count_annotations_by_status(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(
            models.ImageAnnotation.review_status,
            func.count(models.ImageAnnotation.id),
        ).group_by(models.ImageAnnotation.review_status)
    ).all()
    return {str(status): int(count) for status, count in rows}


def list_image_tags(session: Session, image_id: int) -> list[str]:
    return list(
        session.execute(
            select(models.ImageTag.tag)
            .where(models.ImageTag.image_id == image_id)
            .order_by(models.ImageTag.tag.asc())
        )
        .scalars()
        .all()
    )


def get_tags_for_images(
    session: Session, image_ids: Sequence[int]
) -> dict[int, list[str]]:
    """Return ``{image_id: [tag, ...]}`` for the requested images."""
    if not image_ids:
        return {}
    rows = session.execute(
        select(models.ImageTag.image_id, models.ImageTag.tag)
        .where(models.ImageTag.image_id.in_(list(image_ids)))
        .order_by(models.ImageTag.tag.asc())
    ).all()
    result: dict[int, list[str]] = {}
    for image_id, tag in rows:
        result.setdefault(int(image_id), []).append(str(tag))
    return result


def replace_image_tags(
    session: Session, image_id: int, tags: Sequence[str]
) -> list[str]:
    """Replace all tags on one image and return the stored sorted tags."""
    existing = (
        session.execute(
            select(models.ImageTag).where(models.ImageTag.image_id == image_id)
        )
        .scalars()
        .all()
    )
    existing_by_tag = {row.tag: row for row in existing}
    wanted = set(tags)
    for tag, row in list(existing_by_tag.items()):
        if tag not in wanted:
            session.delete(row)
    for tag in sorted(wanted):
        if tag not in existing_by_tag:
            session.add(models.ImageTag(image_id=image_id, tag=tag))
    session.flush()
    return list_image_tags(session, image_id)


def list_distinct_tags(session: Session) -> list[str]:
    return list(
        session.execute(
            select(models.ImageTag.tag)
            .distinct()
            .order_by(models.ImageTag.tag.asc())
        )
        .scalars()
        .all()
    )


def list_saved_searches(session: Session) -> list[models.SavedSearch]:
    return list(
        session.execute(
            select(models.SavedSearch).order_by(models.SavedSearch.name.asc())
        )
        .scalars()
        .all()
    )


def get_saved_search(
    session: Session, search_id: int
) -> Optional[models.SavedSearch]:
    return session.get(models.SavedSearch, search_id)


def get_saved_search_by_name(
    session: Session, name: str
) -> Optional[models.SavedSearch]:
    return session.execute(
        select(models.SavedSearch).where(models.SavedSearch.name == name)
    ).scalar_one_or_none()


def save_saved_search(
    session: Session, name: str, filters_json: str
) -> models.SavedSearch:
    """Create a saved search, or update the one with the same name."""
    existing = get_saved_search_by_name(session, name)
    if existing is None:
        existing = models.SavedSearch(name=name, filters_json=filters_json)
        session.add(existing)
    else:
        existing.filters_json = filters_json
        session.add(existing)
    session.flush()
    return existing


def delete_saved_search(session: Session, search_id: int) -> bool:
    row = session.get(models.SavedSearch, search_id)
    if row is None:
        return False
    session.delete(row)
    session.flush()
    return True


# ---------------------------------------------------------------------------
# Duplicate-group decisions (keep / dismiss), keyed by group SHA-256
# ---------------------------------------------------------------------------
def get_exact_group_by_id(
    session: Session, group_id: int
) -> Optional[models.ExactDuplicateGroup]:
    return (
        session.execute(
            select(models.ExactDuplicateGroup)
            .where(models.ExactDuplicateGroup.id == group_id)
            .options(
                joinedload(models.ExactDuplicateGroup.members).joinedload(
                    models.ExactDuplicateMember.image
                )
            )
        )
        .unique()
        .scalar_one_or_none()
    )


def get_duplicate_decision(
    session: Session, content_sha256: str
) -> Optional[models.DuplicateGroupDecision]:
    return session.execute(
        select(models.DuplicateGroupDecision).where(
            models.DuplicateGroupDecision.content_sha256 == content_sha256
        )
    ).scalar_one_or_none()


def list_duplicate_decisions(session: Session) -> list[models.DuplicateGroupDecision]:
    return list(
        session.execute(
            select(models.DuplicateGroupDecision).order_by(
                models.DuplicateGroupDecision.id.asc()
            )
        )
        .scalars()
        .all()
    )


def save_duplicate_decision(
    session: Session,
    content_sha256: str,
    decision: str,
    keep_image_id: Optional[int] = None,
    note: Optional[str] = None,
) -> models.DuplicateGroupDecision:
    existing = get_duplicate_decision(session, content_sha256)
    if existing is None:
        existing = models.DuplicateGroupDecision(
            content_sha256=content_sha256,
            decision=decision,
            keep_image_id=keep_image_id,
            note=note,
        )
        session.add(existing)
    else:
        existing.decision = decision
        existing.keep_image_id = keep_image_id
        existing.note = note
        session.add(existing)
    session.flush()
    return existing


def delete_duplicate_decision(session: Session, content_sha256: str) -> bool:
    existing = get_duplicate_decision(session, content_sha256)
    if existing is None:
        return False
    session.delete(existing)
    session.flush()
    return True
