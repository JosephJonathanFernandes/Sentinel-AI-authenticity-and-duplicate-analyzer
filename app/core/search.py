"""Searchable image inspection and unified evidence retrieval.

This module backs the Image Inspector page and the ``/images/search`` API.
It is a read-only query layer over the Sentinel database: it never moves or
modifies files.

Two responsibilities:

* :func:`search_images` — filtered, sorted, paginated image search across
  file metadata, AI classification results, and duplicate membership.
* :func:`get_image_evidence` — assemble every piece of evidence Sentinel holds
  about one image (AI result, forensics, duplicate groups, audit trail) so a
  human can review the full picture in one place.

The two detection engines remain independent: search exposes the AI label and
duplicate counts side by side and never blends them into an authenticity
score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from ..database import models


# ---------------------------------------------------------------------------
# Filters, rows, and results
# ---------------------------------------------------------------------------
@dataclass
class ImageSearchFilters:
    """Filter criteria for :func:`search_images`.

    All fields are optional; empty / ``None`` values mean "no constraint".
    """

    query: str = ""  # substring match on file name or path
    extensions: Sequence[str] = ()  # e.g. (".png", ".jpg")
    ai_label: Optional[str] = (
        None  # authentic | ai_generated | uncertain | unclassified
    )
    min_confidence: Optional[float] = None
    max_confidence: Optional[float] = None
    min_size_bytes: Optional[int] = None
    max_size_bytes: Optional[int] = None
    directory: str = ""  # directory prefix match
    corrupted_only: bool = False
    duplicates_only: bool = False
    review_status: Optional[str] = (
        None  # unreviewed | in_review | cleared | flagged | any
    )
    tag: str = ""  # exact normalized tag match
    review_priority: Optional[str] = (
        None  # high | medium | low | none | error | untriaged
    )


@dataclass
class ImageSearchRow:
    """One image plus the summary fields shown in search results."""

    image: models.Image
    ai_label: Optional[str] = None
    ai_confidence: Optional[float] = None
    exact_duplicate_count: int = 0  # other copies in the same exact group
    near_duplicate_count: int = 0
    review_status: str = "unreviewed"
    tags: list[str] = field(default_factory=list)
    review_priority: Optional[str] = None
    forensic_level: Optional[str] = None
    payload_level: Optional[str] = None

    @property
    def has_duplicates(self) -> bool:
        return self.exact_duplicate_count > 0 or self.near_duplicate_count > 0

    def as_dict(self) -> dict:
        img = self.image
        return {
            "id": img.id,
            "path": img.path,
            "file_name": img.file_name,
            "directory": img.directory,
            "extension": img.extension,
            "size_bytes": img.size_bytes,
            "width": img.width,
            "height": img.height,
            "format": img.format,
            "sha256": img.sha256,
            "is_corrupted": img.is_corrupted,
            "ai_label": self.ai_label,
            "ai_confidence": self.ai_confidence,
            "exact_duplicate_count": self.exact_duplicate_count,
            "near_duplicate_count": self.near_duplicate_count,
            "has_duplicates": self.has_duplicates,
            "review_status": self.review_status,
            "tags": list(self.tags),
            "review_priority": self.review_priority,
            "forensic_level": self.forensic_level,
            "payload_level": self.payload_level,
        }


@dataclass
class SearchResults:
    """A page of search results plus the total match count."""

    rows: list[ImageSearchRow] = field(default_factory=list)
    total: int = 0
    limit: int = 100
    offset: int = 0

    @property
    def has_more(self) -> bool:
        return self.offset + len(self.rows) < self.total


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------
_SORT_COLUMNS = {
    "file_name": models.Image.file_name,
    "path": models.Image.path,
    "size": models.Image.size_bytes,
    "size_bytes": models.Image.size_bytes,
    "extension": models.Image.extension,
    "created": models.Image.created_at,
    "created_at": models.Image.created_at,
    "confidence": models.AIDetectionResult.confidence,
    "label": models.AIDetectionResult.label,
    "review_status": models.ImageAnnotation.review_status,
}


def _normalise_extensions(extensions: Sequence[str]) -> list[str]:
    normalised: list[str] = []
    for ext in extensions:
        value = str(ext).strip().lower()
        if not value:
            continue
        if not value.startswith("."):
            value = "." + value
        normalised.append(value)
    return normalised


def _build_conditions(filters: ImageSearchFilters) -> list:
    conditions: list = []

    query = filters.query.strip()
    if query:
        like = f"%{query}%"
        conditions.append(
            or_(models.Image.file_name.ilike(like), models.Image.path.ilike(like))
        )

    extensions = _normalise_extensions(filters.extensions)
    if extensions:
        conditions.append(models.Image.extension.in_(extensions))

    directory = filters.directory.strip()
    if directory:
        conditions.append(models.Image.directory.like(f"{directory}%"))

    if filters.min_size_bytes is not None:
        conditions.append(models.Image.size_bytes >= int(filters.min_size_bytes))
    if filters.max_size_bytes is not None:
        conditions.append(models.Image.size_bytes <= int(filters.max_size_bytes))

    if filters.corrupted_only:
        conditions.append(models.Image.is_corrupted.is_(True))

    if filters.ai_label:
        label = filters.ai_label.strip().lower()
        if label == "unclassified":
            conditions.append(models.AIDetectionResult.id.is_(None))
        else:
            conditions.append(models.AIDetectionResult.label == label)

    if filters.min_confidence is not None:
        conditions.append(
            models.AIDetectionResult.confidence >= float(filters.min_confidence)
        )
    if filters.max_confidence is not None:
        conditions.append(
            models.AIDetectionResult.confidence <= float(filters.max_confidence)
        )

    if filters.duplicates_only:
        exact_exists = (
            select(models.ExactDuplicateMember.id)
            .where(models.ExactDuplicateMember.image_id == models.Image.id)
            .exists()
        )
        near_exists = (
            select(models.NearDuplicateEdge.id)
            .where(
                or_(
                    models.NearDuplicateEdge.image_a_id == models.Image.id,
                    models.NearDuplicateEdge.image_b_id == models.Image.id,
                )
            )
            .exists()
        )
        conditions.append(or_(exact_exists, near_exists))

    if filters.review_status:
        status = filters.review_status.strip().lower()
        if status and status != "any":
            if status == "unreviewed":
                conditions.append(
                    or_(
                        models.ImageAnnotation.id.is_(None),
                        models.ImageAnnotation.review_status == "unreviewed",
                    )
                )
            else:
                conditions.append(models.ImageAnnotation.review_status == status)

    tag = " ".join(str(filters.tag).strip().lstrip("#").split()).lower()
    if tag:
        tag_exists = (
            select(models.ImageTag.id)
            .where(
                models.ImageTag.image_id == models.Image.id,
                models.ImageTag.tag == tag,
            )
            .exists()
        )
        conditions.append(tag_exists)

    if filters.review_priority:
        priority = filters.review_priority.strip().lower()
        if priority == "untriaged":
            conditions.append(models.ForensicTriageResult.id.is_(None))
        elif priority:
            conditions.append(
                models.ForensicTriageResult.review_priority == priority
            )

    return conditions


def _duplicate_counts(
    session: Session, image_ids: Sequence[int]
) -> tuple[dict[int, int], dict[int, int]]:
    """Return (exact_other_copies, near_pair_count) keyed by image id."""
    if not image_ids:
        return {}, {}

    # Number of *other* copies for each image = sum over every exact group it
    # belongs to of (group size - 1).
    group_sizes = (
        select(
            models.ExactDuplicateMember.group_id.label("group_id"),
            func.count(models.ExactDuplicateMember.id).label("group_size"),
        )
        .group_by(models.ExactDuplicateMember.group_id)
        .subquery()
    )
    exact_rows = session.execute(
        select(
            models.ExactDuplicateMember.image_id,
            group_sizes.c.group_size,
        )
        .join(
            group_sizes,
            group_sizes.c.group_id == models.ExactDuplicateMember.group_id,
        )
        .where(models.ExactDuplicateMember.image_id.in_(image_ids))
    ).all()
    exact: dict[int, int] = {}
    for image_id, group_size in exact_rows:
        exact[image_id] = exact.get(image_id, 0) + max(0, int(group_size) - 1)

    near: dict[int, int] = {}
    for column in (
        models.NearDuplicateEdge.image_a_id,
        models.NearDuplicateEdge.image_b_id,
    ):
        rows = session.execute(
            select(column, func.count(models.NearDuplicateEdge.id))
            .where(column.in_(image_ids))
            .group_by(column)
        ).all()
        for image_id, count in rows:
            near[image_id] = near.get(image_id, 0) + int(count)
    return exact, near


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def search_images(
    session: Session,
    filters: Optional[ImageSearchFilters] = None,
    *,
    sort_by: str = "file_name",
    descending: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> SearchResults:
    """Search indexed images with filters, sorting, and pagination."""
    filters = filters or ImageSearchFilters()
    limit = max(1, int(limit))
    offset = max(0, int(offset))

    conditions = _build_conditions(filters)

    def _with_summary_joins(stmt):
        return (
            stmt.outerjoin(
                models.AIDetectionResult,
                models.AIDetectionResult.image_id == models.Image.id,
            )
            .outerjoin(
                models.ImageAnnotation,
                models.ImageAnnotation.image_id == models.Image.id,
            )
            .outerjoin(
                models.ForensicTriageResult,
                models.ForensicTriageResult.image_id == models.Image.id,
            )
        )

    base = _with_summary_joins(select(models.Image.id))
    if conditions:
        base = base.where(*conditions)

    total = (
        session.execute(select(func.count()).select_from(base.subquery())).scalar() or 0
    )

    data_query = _with_summary_joins(
        select(
            models.Image,
            models.AIDetectionResult,
            models.ImageAnnotation,
            models.ForensicTriageResult,
        )
    )
    if conditions:
        data_query = data_query.where(*conditions)

    sort_column = _SORT_COLUMNS.get(sort_by, models.Image.file_name)
    order = sort_column.desc() if descending else sort_column.asc()
    data_query = (
        data_query.order_by(order, models.Image.id.asc()).offset(offset).limit(limit)
    )

    records = session.execute(data_query).unique().all()
    image_ids = [image.id for image, _ai, _annotation, _triage in records]
    exact_counts, near_counts = _duplicate_counts(session, image_ids)

    tags_by_image: dict[int, list[str]] = {}
    if image_ids:
        tag_rows = session.execute(
            select(models.ImageTag.image_id, models.ImageTag.tag)
            .where(models.ImageTag.image_id.in_(image_ids))
            .order_by(models.ImageTag.tag.asc())
        ).all()
        for image_id, tag in tag_rows:
            tags_by_image.setdefault(int(image_id), []).append(str(tag))

    rows = []
    for image, ai, annotation, triage in records:
        rows.append(
            ImageSearchRow(
                image=image,
                ai_label=ai.label if ai is not None else None,
                ai_confidence=ai.confidence if ai is not None else None,
                exact_duplicate_count=exact_counts.get(image.id, 0),
                near_duplicate_count=near_counts.get(image.id, 0),
                review_status=(
                    annotation.review_status if annotation is not None else "unreviewed"
                ),
                tags=tags_by_image.get(image.id, []),
                review_priority=(
                    triage.review_priority if triage is not None else None
                ),
                forensic_level=(
                    triage.forensic_level if triage is not None else None
                ),
                payload_level=(
                    triage.payload_level if triage is not None else None
                ),
            )
        )
    return SearchResults(rows=rows, total=int(total), limit=limit, offset=offset)


def available_extensions(session: Session) -> list[str]:
    """Return sorted extensions currently present in the index."""
    rows = session.execute(
        select(models.Image.extension).distinct().order_by(models.Image.extension)
    ).all()
    return [row[0] for row in rows if row[0]]


def available_ai_labels(session: Session) -> list[str]:
    """Return sorted AI labels currently present, plus ``unclassified`` if any."""
    rows = session.execute(select(models.AIDetectionResult.label).distinct()).all()
    labels = sorted({row[0] for row in rows if row[0]})
    has_unclassified = (
        session.execute(
            select(models.Image.id)
            .outerjoin(
                models.AIDetectionResult,
                models.AIDetectionResult.image_id == models.Image.id,
            )
            .where(models.AIDetectionResult.id.is_(None))
            .limit(1)
        ).first()
        is not None
    )
    if has_unclassified:
        labels.append("unclassified")
    return labels


# ---------------------------------------------------------------------------
# Unified evidence
# ---------------------------------------------------------------------------
@dataclass
class ImageEvidence:
    """Everything Sentinel knows about a single image."""

    image: models.Image
    ai_result: Optional[models.AIDetectionResult]
    forensic: Optional[models.ForensicResult]
    metadata_rows: list[models.ImageMetadata] = field(default_factory=list)
    exact_groups: list[models.ExactDuplicateGroup] = field(default_factory=list)
    near_edges: list[models.NearDuplicateEdge] = field(default_factory=list)
    user_actions: list[models.UserAction] = field(default_factory=list)
    file_exists: bool = False
    triage: Optional[models.ForensicTriageResult] = None
    annotation: Optional[models.ImageAnnotation] = None
    tags: list[str] = field(default_factory=list)

    @property
    def exact_duplicate_count(self) -> int:
        """Number of *other* copies across all exact groups containing this image."""
        others: set[int] = set()
        for group in self.exact_groups:
            for member in group.members:
                if member.image_id != self.image.id:
                    others.add(member.image_id)
        return len(others)


def get_image_evidence(session: Session, image_id: int) -> Optional[ImageEvidence]:
    """Load the full evidence bundle for one image, or ``None`` if unknown."""
    image = (
        session.execute(
            select(models.Image)
            .options(
                joinedload(models.Image.ai_result),
                joinedload(models.Image.forensic),
                joinedload(models.Image.image_metadata),
            )
            .where(models.Image.id == image_id)
        )
        .unique()
        .scalar_one_or_none()
    )
    if image is None:
        return None

    exact_groups = (
        session.execute(
            select(models.ExactDuplicateGroup)
            .join(
                models.ExactDuplicateMember,
                models.ExactDuplicateMember.group_id == models.ExactDuplicateGroup.id,
            )
            .where(models.ExactDuplicateMember.image_id == image_id)
            .options(
                joinedload(models.ExactDuplicateGroup.members).joinedload(
                    models.ExactDuplicateMember.image
                )
            )
        )
        .unique()
        .scalars()
        .all()
    )

    near_edges = (
        session.execute(
            select(models.NearDuplicateEdge)
            .where(
                or_(
                    models.NearDuplicateEdge.image_a_id == image_id,
                    models.NearDuplicateEdge.image_b_id == image_id,
                )
            )
            .options(
                joinedload(models.NearDuplicateEdge.image_a),
                joinedload(models.NearDuplicateEdge.image_b),
            )
            .order_by(models.NearDuplicateEdge.similarity_score.desc())
        )
        .unique()
        .scalars()
        .all()
    )

    user_actions = (
        session.execute(
            select(models.UserAction)
            .where(models.UserAction.image_id == image_id)
            .order_by(models.UserAction.created_at.desc())
        )
        .scalars()
        .all()
    )

    triage = (
        session.execute(
            select(models.ForensicTriageResult).where(
                models.ForensicTriageResult.image_id == image_id
            )
        )
        .scalars()
        .first()
    )
    annotation = (
        session.execute(
            select(models.ImageAnnotation).where(
                models.ImageAnnotation.image_id == image_id
            )
        )
        .scalars()
        .first()
    )
    tags = list(
        session.execute(
            select(models.ImageTag.tag)
            .where(models.ImageTag.image_id == image_id)
            .order_by(models.ImageTag.tag.asc())
        )
        .scalars()
        .all()
    )

    return ImageEvidence(
        image=image,
        ai_result=image.ai_result,
        forensic=image.forensic,
        metadata_rows=list(image.image_metadata),
        exact_groups=list(exact_groups),
        near_edges=list(near_edges),
        user_actions=list(user_actions),
        file_exists=Path(image.path).exists(),
        triage=triage,
        annotation=annotation,
        tags=tags,
    )
