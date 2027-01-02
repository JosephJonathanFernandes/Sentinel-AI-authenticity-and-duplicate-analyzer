"""Investigator annotations: review status, notes, tags, saved searches, and
duplicate-group keep/dismiss decisions.

None of these operations touch image files.  They are reversible working
notes that live beside the detection engines and never change AI labels,
forensic scores, or duplicate detection results.

Design rules
------------

* **Additive and reversible.** Review status, notes, and tags can be changed
  or cleared at any time.  Clearing a group decision restores the default
  recommendation behaviour.
* **Decisions survive rescans.** Exact-duplicate groups are rebuilt and
  re-numbered on every scan, so keep/dismiss decisions are keyed by the
  group's content SHA-256 rather than its row id.
* **Bulk cleanup stays safe.** A group marked ``dismiss`` is skipped by bulk
  cleanup.  A group marked ``keep`` only proposes the non-keeper copies when
  a specific keeper copy was chosen; with no specific keeper, all copies are
  kept.
* **Not part of the audit ledger.** Annotations are not destructive
  management actions and are not anchored into ``user_actions``.  File
  quarantine/deletion continues to be logged there.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

from sqlalchemy.orm import Session

from ..database import models, repository as repo
from .search import ImageSearchFilters

REVIEW_STATUSES: tuple[str, ...] = (
    "unreviewed",
    "in_review",
    "cleared",
    "flagged",
)
DEFAULT_REVIEW_STATUS = "unreviewed"
RESOLVED_REVIEW_STATUSES = ("cleared", "flagged")

DECISIONS: tuple[str, ...] = ("keep", "dismiss")

MAX_TAG_LENGTH = 64
MAX_NOTE_LENGTH = 10_000
MAX_SAVED_SEARCH_NAME = 120

TRIAGE_PRIORITY_VALUES: tuple[str, ...] = (
    "high",
    "medium",
    "low",
    "none",
    "error",
    "untriaged",
)


# ---------------------------------------------------------------------------
# Normalisation helpers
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


def normalize_review_status(status: Optional[str]) -> str:
    """Validate and normalise a review status (empty/None -> unreviewed)."""
    value = DEFAULT_REVIEW_STATUS if status is None else str(status).strip().lower()
    if not value:
        value = DEFAULT_REVIEW_STATUS
    if value not in REVIEW_STATUSES:
        raise ValueError(
            f"Unknown review status {status!r}. Expected one of: "
            + ", ".join(REVIEW_STATUSES)
        )
    return value


def normalize_tag(tag: str) -> str:
    """Normalise one tag: trimmed, collapsed spaces, lowercase, no '#'."""
    value = " ".join(str(tag).strip().lstrip("#").split()).lower()
    if not value:
        raise ValueError("Tag must not be empty.")
    if len(value) > MAX_TAG_LENGTH:
        raise ValueError(f"Tag must be at most {MAX_TAG_LENGTH} characters.")
    return value


def normalize_tags(tags: Iterable[str] | str) -> list[str]:
    """Normalise a collection of tags; strings may be comma-separated."""
    if isinstance(tags, str):
        tags = [tags]
    values: list[str] = []
    for raw in tags or []:
        for part in str(raw).split(","):
            part = part.strip()
            if not part:
                continue
            normalised = normalize_tag(part)
            if normalised not in values:
                values.append(normalised)
    return sorted(values)


def normalize_note(note: Optional[str]) -> Optional[str]:
    if note is None:
        return None
    value = str(note).strip()
    if not value:
        return None
    if len(value) > MAX_NOTE_LENGTH:
        raise ValueError(f"Note must be at most {MAX_NOTE_LENGTH} characters.")
    return value


def normalize_saved_search_name(name: str) -> str:
    value = " ".join(str(name).split())
    if not value:
        raise ValueError("Saved search name must not be empty.")
    if len(value) > MAX_SAVED_SEARCH_NAME:
        raise ValueError(
            f"Saved search name must be at most {MAX_SAVED_SEARCH_NAME} characters."
        )
    return value


# ---------------------------------------------------------------------------
# Review state
# ---------------------------------------------------------------------------
@dataclass
class ReviewState:
    """Review status, note, and tags for one image."""

    image_id: int
    review_status: str = DEFAULT_REVIEW_STATUS
    note: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    reviewed_at: Optional[str] = None
    updated_at: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "review_status": self.review_status,
            "note": self.note,
            "tags": list(self.tags),
            "reviewed_at": self.reviewed_at,
            "updated_at": self.updated_at,
        }


def get_review_state(session: Session, image_id: int) -> ReviewState:
    """Return the stored review state, or the default ``unreviewed`` state."""
    annotation = repo.get_annotation(session, image_id)
    tags = repo.list_image_tags(session, image_id)
    return ReviewState(
        image_id=image_id,
        review_status=(
            annotation.review_status if annotation is not None else DEFAULT_REVIEW_STATUS
        ),
        note=annotation.note if annotation is not None else None,
        tags=tags,
        reviewed_at=_iso(annotation.reviewed_at) if annotation is not None else None,
        updated_at=_iso(annotation.updated_at) if annotation is not None else None,
    )


_UNSET = object()


def update_review(
    session: Session,
    image_id: int,
    *,
    review_status=_UNSET,
    note=_UNSET,
    tags=_UNSET,
) -> ReviewState:
    """Update any subset of review status, note, and tags for one image.

    Raises ``LookupError`` when the image is not indexed and ``ValueError``
    for invalid values.  Only the fields passed by the caller change.
    """
    image = session.get(models.Image, image_id)
    if image is None:
        raise LookupError(f"Image {image_id} not found")

    annotation = repo.get_annotation(session, image_id)
    current_status = (
        annotation.review_status if annotation is not None else DEFAULT_REVIEW_STATUS
    )
    current_note = annotation.note if annotation is not None else None
    current_reviewed_at = (
        annotation.reviewed_at if annotation is not None else None
    )
    annotation_changed = False

    if review_status is not _UNSET:
        new_status = normalize_review_status(review_status)
        if annotation is None or new_status != current_status:
            current_status = new_status
            annotation_changed = True
        if new_status in RESOLVED_REVIEW_STATUSES:
            # Stamp when the image enters a resolved status (or re-resolves).
            was_resolved_same = (
                annotation is not None
                and annotation.review_status == new_status
                and annotation.reviewed_at is not None
            )
            if not was_resolved_same:
                current_reviewed_at = _utcnow()
                annotation_changed = True
        else:
            if current_reviewed_at is not None:
                current_reviewed_at = None
                annotation_changed = True

    if note is not _UNSET:
        new_note = normalize_note(note)
        if new_note != current_note:
            current_note = new_note
            annotation_changed = True

    if annotation_changed:
        repo.save_annotation(
            session,
            image_id,
            review_status=current_status,
            note=current_note,
            reviewed_at=current_reviewed_at,
        )

    if tags is not _UNSET:
        normalised = normalize_tags(tags or [])
        repo.replace_image_tags(session, image_id, normalised)

    return get_review_state(session, image_id)


def review_status_counts(session: Session) -> dict[str, int]:
    """Counts per review status, including implicit ``unreviewed`` images."""
    total = repo.count_images(session)
    stored = repo.count_annotations_by_status(session)
    counts = {status: 0 for status in REVIEW_STATUSES}
    for status, count in stored.items():
        if status in counts:
            counts[status] = int(count)
    stored_unreviewed = stored.get(DEFAULT_REVIEW_STATUS, 0)
    annotated_other = sum(
        int(count)
        for status, count in stored.items()
        if status != DEFAULT_REVIEW_STATUS
    )
    # Images without an annotation row are also unreviewed.
    counts[DEFAULT_REVIEW_STATUS] = max(
        stored_unreviewed, max(0, int(total) - annotated_other)
    )
    counts["total"] = int(total)
    return counts


# ---------------------------------------------------------------------------
# Duplicate-group decisions
# ---------------------------------------------------------------------------
@dataclass
class GroupDecision:
    """A persisted keep/dismiss decision for an exact-duplicate group."""

    content_sha256: str
    decision: str  # keep | dismiss
    group_id: Optional[int] = None
    keep_image_id: Optional[int] = None
    keep_file_name: Optional[str] = None
    note: Optional[str] = None
    updated_at: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "group_id": self.group_id,
            "content_sha256": self.content_sha256,
            "decision": self.decision,
            "keep_image_id": self.keep_image_id,
            "keep_file_name": self.keep_file_name,
            "note": self.note,
            "updated_at": self.updated_at,
        }


def get_group_decisions(session: Session) -> dict[str, GroupDecision]:
    """Return decisions keyed by group content SHA-256."""
    decisions: dict[str, GroupDecision] = {}
    for row in repo.list_duplicate_decisions(session):
        keep_file_name = None
        if row.keep_image_id is not None:
            keep_image = session.get(models.Image, row.keep_image_id)
            if keep_image is not None:
                keep_file_name = keep_image.file_name
        decisions[row.content_sha256] = GroupDecision(
            content_sha256=row.content_sha256,
            decision=row.decision,
            keep_image_id=row.keep_image_id,
            keep_file_name=keep_file_name,
            note=row.note,
            updated_at=_iso(row.updated_at),
        )
    return decisions


def decision_for_sha(
    session: Session, content_sha256: str
) -> Optional[GroupDecision]:
    row = repo.get_duplicate_decision(session, content_sha256)
    if row is None:
        return None
    keep_file_name = None
    if row.keep_image_id is not None:
        keep_image = session.get(models.Image, row.keep_image_id)
        if keep_image is not None:
            keep_file_name = keep_image.file_name
    return GroupDecision(
        content_sha256=row.content_sha256,
        decision=row.decision,
        keep_image_id=row.keep_image_id,
        keep_file_name=keep_file_name,
        note=row.note,
        updated_at=_iso(row.updated_at),
    )


def set_group_decision(
    session: Session,
    group_id: int,
    decision: str,
    *,
    keep_image_id: Optional[int] = None,
    note: Optional[str] = None,
) -> GroupDecision:
    """Set a group decision (``keep`` or ``dismiss``) for an exact group."""
    group = repo.get_exact_group_by_id(session, group_id)
    if group is None:
        raise LookupError(f"Exact duplicate group {group_id} not found")
    value = str(decision).strip().lower()
    if value not in DECISIONS:
        raise ValueError(
            f"Unknown decision {decision!r}. Expected one of: " + ", ".join(DECISIONS)
        )
    member_ids = {member.image_id for member in group.members}
    if keep_image_id is not None:
        if value != "keep":
            raise ValueError("keep_image_id is only valid with decision='keep'")
        if int(keep_image_id) not in member_ids:
            raise ValueError(
                f"Image {keep_image_id} is not a member of duplicate group {group_id}"
            )
    cleaned_note = normalize_note(note)
    row = repo.save_duplicate_decision(
        session,
        group.sha256,
        value,
        keep_image_id=int(keep_image_id) if keep_image_id is not None else None,
        note=cleaned_note,
    )
    keep_file_name = None
    if row.keep_image_id is not None:
        keep_image = session.get(models.Image, row.keep_image_id)
        if keep_image is not None:
            keep_file_name = keep_image.file_name
    return GroupDecision(
        content_sha256=group.sha256,
        decision=row.decision,
        group_id=group.id,
        keep_image_id=row.keep_image_id,
        keep_file_name=keep_file_name,
        note=row.note,
        updated_at=_iso(row.updated_at),
    )


def clear_group_decision(session: Session, group_id: int) -> bool:
    """Remove any decision for an exact-duplicate group."""
    group = repo.get_exact_group_by_id(session, group_id)
    if group is None:
        raise LookupError(f"Exact duplicate group {group_id} not found")
    return repo.delete_duplicate_decision(session, group.sha256)


# ---------------------------------------------------------------------------
# Saved searches
# ---------------------------------------------------------------------------
def filters_to_dict(
    filters: ImageSearchFilters,
    *,
    sort_by: str = "file_name",
    descending: bool = False,
) -> dict:
    """Serialise search filters plus sort options into a JSON-safe dict."""
    return {
        "query": filters.query,
        "extensions": list(filters.extensions),
        "ai_label": filters.ai_label,
        "min_confidence": filters.min_confidence,
        "max_confidence": filters.max_confidence,
        "min_size_bytes": filters.min_size_bytes,
        "max_size_bytes": filters.max_size_bytes,
        "directory": filters.directory,
        "corrupted_only": bool(filters.corrupted_only),
        "duplicates_only": bool(filters.duplicates_only),
        "review_status": filters.review_status,
        "tag": filters.tag,
        "review_priority": filters.review_priority,
        "sort_by": sort_by,
        "descending": bool(descending),
    }


def _optional_float(value, *, minimum=None, maximum=None) -> Optional[float]:
    if value is None or value == "":
        return None
    number = float(value)
    if minimum is not None and number < minimum:
        number = minimum
    if maximum is not None and number > maximum:
        number = maximum
    return number


def _optional_int(value, *, minimum=None) -> Optional[int]:
    if value is None or value == "":
        return None
    number = int(value)
    if minimum is not None and number < minimum:
        number = minimum
    return number


def _optional_str(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def filters_from_dict(data: dict) -> tuple[ImageSearchFilters, str, bool]:
    """Rebuild ``(filters, sort_by, descending)`` from a stored dict.

    Unknown keys are ignored and numeric values are clamped so a hand-edited
    or older saved search can never crash the Inspector.
    """
    if not isinstance(data, dict):
        data = {}
    extensions = data.get("extensions") or []
    if isinstance(extensions, str):
        extensions = [part.strip() for part in extensions.split(",") if part.strip()]
    raw_priority = _optional_str(data.get("review_priority"))
    if raw_priority is not None:
        raw_priority = raw_priority.lower()
        if raw_priority not in TRIAGE_PRIORITY_VALUES:
            raw_priority = None
    raw_status = _optional_str(data.get("review_status"))
    if raw_status is not None:
        raw_status = raw_status.lower()
        if raw_status not in REVIEW_STATUSES and raw_status != "any":
            raw_status = None
    filters = ImageSearchFilters(
        query=str(data.get("query") or ""),
        extensions=tuple(str(ext) for ext in extensions if str(ext).strip()),
        ai_label=_optional_str(data.get("ai_label")),
        min_confidence=_optional_float(
            data.get("min_confidence"), minimum=0.0, maximum=1.0
        ),
        max_confidence=_optional_float(
            data.get("max_confidence"), minimum=0.0, maximum=1.0
        ),
        min_size_bytes=_optional_int(data.get("min_size_bytes"), minimum=0),
        max_size_bytes=_optional_int(data.get("max_size_bytes"), minimum=0),
        directory=str(data.get("directory") or ""),
        corrupted_only=bool(data.get("corrupted_only")),
        duplicates_only=bool(data.get("duplicates_only")),
        review_status=raw_status,
        tag=str(data.get("tag") or ""),
        review_priority=raw_priority,
    )
    sort_by = str(data.get("sort_by") or "file_name")
    descending = bool(data.get("descending"))
    return filters, sort_by, descending


@dataclass
class SavedSearchResult:
    """Serialised saved search."""

    id: int
    name: str
    filters: dict
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "filters": dict(self.filters),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _saved_search_result(row: models.SavedSearch) -> SavedSearchResult:
    try:
        parsed = json.loads(row.filters_json or "{}")
    except (ValueError, TypeError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    return SavedSearchResult(
        id=row.id,
        name=row.name,
        filters=parsed,
        created_at=_iso(row.created_at),
        updated_at=_iso(row.updated_at),
    )


def save_search(
    session: Session,
    name: str,
    filters: ImageSearchFilters,
    *,
    sort_by: str = "file_name",
    descending: bool = False,
) -> SavedSearchResult:
    """Create or update a named saved search."""
    cleaned_name = normalize_saved_search_name(name)
    payload = filters_to_dict(filters, sort_by=sort_by, descending=descending)
    row = repo.save_saved_search(
        session, cleaned_name, json.dumps(payload, ensure_ascii=False)
    )
    return _saved_search_result(row)


def list_saved_searches(session: Session) -> list[SavedSearchResult]:
    return [_saved_search_result(row) for row in repo.list_saved_searches(session)]


def get_saved_search_result(
    session: Session, search_id: int
) -> Optional[SavedSearchResult]:
    row = repo.get_saved_search(session, search_id)
    return _saved_search_result(row) if row is not None else None


def delete_saved_search(session: Session, search_id: int) -> bool:
    return repo.delete_saved_search(session, search_id)


def load_saved_search(
    session: Session, search_id: int
) -> Optional[tuple[ImageSearchFilters, str, bool]]:
    """Return ``(filters, sort_by, descending)`` for a saved search, or None."""
    result = get_saved_search_result(session, search_id)
    if result is None:
        return None
    return filters_from_dict(result.filters)
