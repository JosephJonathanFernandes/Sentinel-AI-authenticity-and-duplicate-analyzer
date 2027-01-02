"""Safe bulk cleanup: plan, preview, and quarantine duplicate/corrupted files.

Design rules (non-negotiable):

* **Quarantine only.** Bulk cleanup never permanently deletes files. The user
  can review and empty quarantine separately from the Settings page.
* **Never touch the keeper.** The recommendation engine chooses the best copy
  in each duplicate group. Bulk cleanup only proposes the *other* copies, and
  an image that is the keeper in any group is never proposed for removal.
* **Respect investigator decisions.** Exact groups marked ``dismiss`` (or
  ``keep`` with no specific keeper) are skipped entirely; an investigator's
  chosen keeper is protected in every cleanup scope. Decisions are keyed by
  the group's content SHA-256 and survive rescans.
* **Dry-run first.** :meth:`BulkCleanupPlanner.plan` builds a plan without
  touching the filesystem. :func:`execute_plan` refuses to act unless the
  caller explicitly passes ``confirm=True``.
* **Audit everything.** Every quarantined file is recorded in ``user_actions``
  with its group, reason, and destination, plus one summary row per run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from ..core.file_manager import FileManager
from ..database import models
from ..database import repository as repo
from .recommendations import RecommendationEngine

SCOPES = ("exact", "near", "corrupted", "all")


@dataclass
class CleanupAction:
    """A single proposed quarantine action (plain data, safe to cache)."""

    image_id: int
    path: str
    file_name: str
    size_bytes: int
    reason: str
    group_type: str  # "exact" | "near_duplicate" | "corrupted"
    group_id: Optional[int] = None
    keep_image_id: Optional[int] = None
    keep_file_name: Optional[str] = None
    score: Optional[float] = None  # recommendation score of this copy

    def as_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "path": self.path,
            "file_name": self.file_name,
            "size_bytes": self.size_bytes,
            "reason": self.reason,
            "group_type": self.group_type,
            "group_id": self.group_id,
            "keep_image_id": self.keep_image_id,
            "keep_file_name": self.keep_file_name,
            "score": self.score,
        }


@dataclass
class CleanupPlan:
    """A dry-run plan produced before any file is moved."""

    actions: list[CleanupAction] = field(default_factory=list)
    scope: str = "all"
    warnings: list[str] = field(default_factory=list)

    @property
    def total_files(self) -> int:
        return len(self.actions)

    @property
    def total_bytes(self) -> int:
        return sum(action.size_bytes for action in self.actions)

    @property
    def group_count(self) -> int:
        keys = {(action.group_type, action.group_id) for action in self.actions}
        return len(keys)

    def as_rows(self) -> list[dict]:
        return [
            {
                "File": action.file_name,
                "Type": action.group_type.replace("_", " ").title(),
                "Size (bytes)": action.size_bytes,
                "Keep": action.keep_file_name or "—",
                "Reason": action.reason,
            }
            for action in self.actions
        ]

    def as_dict(self) -> dict:
        return {
            "scope": self.scope,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "group_count": self.group_count,
            "warnings": list(self.warnings),
            "actions": [action.as_dict() for action in self.actions],
        }


@dataclass
class CleanupResult:
    """Outcome of executing (or simulating) a cleanup plan."""

    executed: bool
    dry_run: bool
    quarantined: int = 0
    failed: int = 0
    skipped: int = 0
    bytes_freed: int = 0
    details: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "executed": self.executed,
            "dry_run": self.dry_run,
            "quarantined": self.quarantined,
            "failed": self.failed,
            "skipped": self.skipped,
            "bytes_freed": self.bytes_freed,
            "details": list(self.details),
        }


class BulkCleanupPlanner:
    """Build cleanup plans from the current database state."""

    def __init__(self, session: Session):
        self.session = session
        self.recommendations = RecommendationEngine(session)

    def plan(self, scope: str = "all") -> CleanupPlan:
        """Build a quarantine-only cleanup plan for the requested scope."""
        scope = scope if scope in SCOPES else "all"
        warnings: list[str] = []
        protected: set[int] = set()
        actions: list[CleanupAction] = []

        if scope in ("exact", "all"):
            exact_actions, exact_keepers = self._plan_exact()
            actions.extend(exact_actions)
            protected.update(exact_keepers)

        if scope in ("near", "all"):
            near_actions, near_keepers = self._plan_near()
            actions.extend(near_actions)
            protected.update(near_keepers)

        if scope in ("corrupted", "all"):
            actions.extend(self._plan_corrupted())

        # Final safety net: an image protected as a keeper anywhere is never
        # proposed for quarantine, regardless of which scope nominated it.
        actions = [a for a in actions if a.image_id not in protected]

        # De-duplicate by image id (exact + near can nominate the same copy).
        unique: list[CleanupAction] = []
        seen: set[int] = set()
        for action in actions:
            if action.image_id in seen:
                continue
            seen.add(action.image_id)
            unique.append(action)

        if not unique:
            warnings.append("No safe cleanup actions found for this scope.")

        return CleanupPlan(actions=unique, scope=scope, warnings=warnings)

    # ---- exact duplicates -------------------------------------------------
    def _plan_exact(self) -> tuple[list[CleanupAction], set[int]]:
        groups = (
            self.session.execute(
                select(models.ExactDuplicateGroup)
                .options(
                    joinedload(models.ExactDuplicateGroup.members).joinedload(
                        models.ExactDuplicateMember.image
                    )
                )
                .order_by(models.ExactDuplicateGroup.id)
            )
            .unique()
            .scalars()
            .all()
        )
        decisions = {
            row.content_sha256: row
            for row in repo.list_duplicate_decisions(self.session)
        }

        actions: list[CleanupAction] = []
        keepers: set[int] = set()

        for group in groups:
            decision = decisions.get(group.sha256)
            if decision is not None and decision.decision == "dismiss":
                # The investigator marked this group as not a cleanup target.
                continue

            members = [m.image for m in group.members if m.image is not None]
            existing = [image for image in members if Path(image.path).exists()]
            if len(existing) < 2:
                continue

            recommendation = self.recommendations.rank_images(
                existing, group.id, "exact"
            )

            if decision is not None and decision.decision == "keep":
                chosen = None
                if decision.keep_image_id is not None:
                    chosen = next(
                        (
                            image
                            for image in existing
                            if image.id == decision.keep_image_id
                        ),
                        None,
                    )
                if chosen is None:
                    # No specific keeper on disk (or no keeper chosen): keep all
                    # copies in the group and protect them from other scopes.
                    keepers.update(image.id for image in existing)
                    continue
                keepers.add(chosen.id)
                scores = {ranked.image.id: ranked for ranked in recommendation.images}
                for image in existing:
                    if image.id == chosen.id:
                        continue
                    ranked = scores.get(image.id)
                    actions.append(
                        CleanupAction(
                            image_id=image.id,
                            path=image.path,
                            file_name=image.file_name,
                            size_bytes=image.size_bytes or 0,
                            reason=(
                                f"Byte-identical duplicate; investigator chose "
                                f"to keep '{chosen.file_name}'"
                            ),
                            group_type="exact",
                            group_id=group.id,
                            keep_image_id=chosen.id,
                            keep_file_name=chosen.file_name,
                            score=ranked.score if ranked is not None else None,
                        )
                    )
                continue

            keeper = recommendation.recommended_image
            if keeper is None:
                continue
            keepers.add(keeper.id)

            for ranked in recommendation.images:
                image = ranked.image
                if image.id == keeper.id:
                    continue
                actions.append(
                    CleanupAction(
                        image_id=image.id,
                        path=image.path,
                        file_name=image.file_name,
                        size_bytes=image.size_bytes or 0,
                        reason=(
                            f"Byte-identical duplicate; keeping "
                            f"'{keeper.file_name}' (score {recommendation.primary.score:.0f}/100)"
                        ),
                        group_type="exact",
                        group_id=group.id,
                        keep_image_id=keeper.id,
                        keep_file_name=keeper.file_name,
                        score=ranked.score,
                    )
                )
        return actions, keepers

    # ---- near duplicates --------------------------------------------------
    def _plan_near(self) -> tuple[list[CleanupAction], set[int]]:
        edges = (
            self.session.execute(
                select(models.NearDuplicateEdge)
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

        keepers: set[int] = set()
        # image_id -> (image, edge, keeper, loser_score)
        candidates: dict[
            int, tuple[models.Image, models.NearDuplicateEdge, models.Image, float]
        ] = {}

        for edge in edges:
            pair = [edge.image_a, edge.image_b]
            existing = [
                image
                for image in pair
                if image is not None and Path(image.path).exists()
            ]
            if len(existing) < 2:
                continue

            recommendation = self.recommendations.rank_images(
                existing, None, "near_duplicate"
            )
            keeper = recommendation.recommended_image
            if keeper is None:
                continue
            keepers.add(keeper.id)

            for ranked in recommendation.images:
                image = ranked.image
                if image.id == keeper.id:
                    continue
                # Keep the strongest (first, since edges are sorted by
                # similarity) reason for each loser.
                candidates.setdefault(
                    image.id,
                    (image, edge, keeper, ranked.score),
                )

        actions: list[CleanupAction] = []
        for image_id, (image, edge, keeper, score) in candidates.items():
            if image_id in keepers:
                # This copy is the recommended keeper in another pair.
                continue
            actions.append(
                CleanupAction(
                    image_id=image.id,
                    path=image.path,
                    file_name=image.file_name,
                    size_bytes=image.size_bytes or 0,
                    reason=(
                        f"Visually similar to '{keeper.file_name}' "
                        f"(similarity {edge.similarity_score:.0%})"
                    ),
                    group_type="near_duplicate",
                    group_id=edge.id,
                    keep_image_id=keeper.id,
                    keep_file_name=keeper.file_name,
                    score=score,
                )
            )
        return actions, keepers

    # ---- corrupted --------------------------------------------------------
    def _plan_corrupted(self) -> list[CleanupAction]:
        images = (
            self.session.execute(
                select(models.Image).where(models.Image.is_corrupted.is_(True))
            )
            .scalars()
            .all()
        )
        actions: list[CleanupAction] = []
        for image in images:
            if not Path(image.path).exists():
                continue
            actions.append(
                CleanupAction(
                    image_id=image.id,
                    path=image.path,
                    file_name=image.file_name,
                    size_bytes=image.size_bytes or 0,
                    reason="File could not be decoded / reported as corrupted",
                    group_type="corrupted",
                )
            )
        return actions


def execute_plan(
    session: Session,
    plan: CleanupPlan,
    *,
    confirm: bool = False,
    dry_run: bool = False,
    file_manager: Optional[FileManager] = None,
    log_actions: bool = True,
) -> CleanupResult:
    """Execute (or simulate) a cleanup plan by quarantining files.

    Raises
    ------
    PermissionError
        If ``dry_run`` is false and ``confirm`` is not explicitly ``True``.
        This is a hard guard: bulk cleanup can never run by accident.
    """
    if not dry_run and not confirm:
        raise PermissionError(
            "Bulk cleanup requires explicit confirmation (confirm=True)."
        )

    manager = file_manager or FileManager()
    result = CleanupResult(executed=not dry_run, dry_run=dry_run)
    seen_paths: set[str] = set()

    for action in plan.actions:
        if action.path in seen_paths:
            result.skipped += 1
            continue
        seen_paths.add(action.path)

        if not Path(action.path).exists():
            result.skipped += 1
            result.details.append(
                {
                    "image_id": action.image_id,
                    "path": action.path,
                    "status": "missing",
                }
            )
            continue

        if dry_run:
            result.details.append(
                {
                    "image_id": action.image_id,
                    "path": action.path,
                    "status": "would_quarantine",
                }
            )
            continue

        operation = manager.quarantine(action.path)
        if not operation.success:
            result.failed += 1
            result.details.append(
                {
                    "image_id": action.image_id,
                    "path": action.path,
                    "status": "failed",
                    "error": operation.message,
                }
            )
            continue

        result.quarantined += 1
        result.bytes_freed += action.size_bytes
        result.details.append(
            {
                "image_id": action.image_id,
                "path": action.path,
                "status": "quarantined",
                "destination": operation.destination_path,
            }
        )

        if log_actions:
            image = session.get(models.Image, action.image_id)
            repo.add_user_action(
                session,
                action_type="bulk_quarantine",
                image=image,
                source_path=action.path,
                destination_path=operation.destination_path,
                details=f"{action.group_type}: {action.reason}",
            )

    if not dry_run and log_actions:
        repo.add_user_action(
            session,
            action_type="bulk_cleanup",
            details=json.dumps(
                {
                    "scope": plan.scope,
                    "planned": plan.total_files,
                    "quarantined": result.quarantined,
                    "failed": result.failed,
                    "skipped": result.skipped,
                    "bytes_freed": result.bytes_freed,
                }
            ),
        )
        session.commit()

    return result
