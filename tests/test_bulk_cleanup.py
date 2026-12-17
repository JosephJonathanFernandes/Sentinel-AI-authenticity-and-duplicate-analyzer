"""Tests for quarantine-only bulk cleanup planning and execution."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sentinel.app.core.file_manager import FileManager
from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.database import models, repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db
from sentinel.app.management.bulk import BulkCleanupPlanner, execute_plan


def _make_image(path: Path, size, color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _store(session, path: Path) -> models.Image:
    info = get_basic_info(path)
    return repo.create_image(
        session,
        {
            "path": str(path),
            "file_name": path.name,
            "directory": str(path.parent),
            "extension": path.suffix.lower(),
            "size_bytes": info["size_bytes"],
            "width": info["width"],
            "height": info["height"],
            "color_mode": info["mode"],
            "format": info["format"],
        },
    )


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "bulk.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def _exact_pair(engine, tmp_path):
    folder = tmp_path / "images"
    low_path = _make_image(folder / "low.png", (40, 40))
    high_path = _make_image(folder / "high.png", (300, 300))

    with get_session(engine) as session:
        low = _store(session, low_path)
        high = _store(session, high_path)
        group = repo.create_exact_group(
            session,
            sha256="a" * 64,
            file_count=2,
            total_size_bytes=low.size_bytes + high.size_bytes,
            redundant_size_bytes=low.size_bytes,
        )
        repo.add_exact_member(session, group, low, is_primary=False)
        repo.add_exact_member(session, group, high, is_primary=True)
        session.commit()
        return low.id, high.id, low_path, high_path


def test_exact_plan_proposes_only_non_keeper(engine, tmp_path):
    low_id, high_id, low_path, high_path = _exact_pair(engine, tmp_path)

    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope="exact")

    assert plan.scope == "exact"
    assert plan.total_files == 1
    action = plan.actions[0]
    assert action.image_id == low_id
    assert action.keep_image_id == high_id
    assert action.group_type == "exact"
    assert action.size_bytes == low_path.stat().st_size
    # Planning is a pure read: both files still exist.
    assert low_path.exists() and high_path.exists()


def test_dry_run_does_not_move_files(engine, tmp_path):
    _, _, low_path, _ = _exact_pair(engine, tmp_path)
    quarantine_dir = tmp_path / "quarantine"

    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope="exact")
        result = execute_plan(
            session,
            plan,
            dry_run=True,
            file_manager=FileManager(quarantine_dir),
        )

    assert result.dry_run is True
    assert result.executed is False
    assert result.quarantined == 0
    assert low_path.exists()
    assert not any(quarantine_dir.iterdir())


def test_execute_requires_explicit_confirmation(engine, tmp_path):
    _, _, low_path, _ = _exact_pair(engine, tmp_path)

    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope="exact")
        with pytest.raises(PermissionError):
            execute_plan(session, plan, confirm=False, dry_run=False)

    assert low_path.exists()


def test_confirmed_execution_quarantines_and_audits(engine, tmp_path):
    low_id, high_id, low_path, high_path = _exact_pair(engine, tmp_path)
    quarantine_dir = tmp_path / "quarantine"

    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope="exact")
        result = execute_plan(
            session,
            plan,
            confirm=True,
            file_manager=FileManager(quarantine_dir),
        )

    assert result.executed is True
    assert result.quarantined == 1
    assert result.failed == 0
    assert result.bytes_freed > 0
    assert not low_path.exists()
    assert high_path.exists()
    # Quarantined copy still exists (never deleted).
    moved = list(quarantine_dir.iterdir())
    assert [p.name for p in moved] == ["low.png"]

    with get_session(engine) as session:
        actions = session.query(models.UserAction).all()
        types = {a.action_type for a in actions}
        assert "bulk_quarantine" in types
        assert "bulk_cleanup" in types
        item = next(a for a in actions if a.action_type == "bulk_quarantine")
        assert item.image_id == low_id
        assert item.source_path == str(low_path)
        assert item.destination_path is not None
        assert "exact" in (item.details or "")

    # Re-planning after execution proposes nothing: only the keeper remains.
    with get_session(engine) as session:
        replan = BulkCleanupPlanner(session).plan(scope="all")
    assert replan.actions == []


def test_near_duplicate_plan_protects_keepers(engine, tmp_path):
    """An image that is a recommended keeper in any pair is never proposed."""
    folder = tmp_path / "images"
    path_a = _make_image(folder / "a.png", (300, 300))
    path_b = _make_image(folder / "b.png", (200, 200))
    path_c = _make_image(folder / "c.png", (30, 30))

    with get_session(engine) as session:
        a = _store(session, path_a)
        b = _store(session, path_b)
        c = _store(session, path_c)
        repo.add_near_duplicate_edge(
            session, a, b, similarity_score=0.95, hamming_distance=1, method="combined"
        )
        repo.add_near_duplicate_edge(
            session, b, c, similarity_score=0.91, hamming_distance=2, method="phash"
        )
        session.commit()
        ids = {"a": a.id, "b": b.id, "c": c.id}

    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope="near")

    action_ids = {action.image_id for action in plan.actions}
    # A beats B, B beats C: B is a keeper in (B, C) so it is protected even
    # though it lost to A. Only C is safe to quarantine.
    assert action_ids == {ids["c"]}
    action = plan.actions[0]
    assert action.group_type == "near_duplicate"
    assert action.keep_image_id == ids["b"]


def test_corrupted_scope_and_missing_file_skip(engine, tmp_path):
    folder = tmp_path / "images"
    corrupt_path = _make_image(folder / "corrupt.png", (50, 50))

    with get_session(engine) as session:
        broken = _store(session, corrupt_path)
        broken.is_corrupted = True
        session.commit()
        image_id = broken.id

    with get_session(engine) as session:
        planner = BulkCleanupPlanner(session)
        assert planner.plan(scope="exact").actions == []
        plan = planner.plan(scope="corrupted")
        assert [a.image_id for a in plan.actions] == [image_id]
        assert plan.actions[0].group_type == "corrupted"

    # If the file disappears after planning, execution skips it safely.
    corrupt_path.unlink()
    with get_session(engine) as session:
        result = execute_plan(
            session,
            plan,
            confirm=True,
            file_manager=FileManager(tmp_path / "quarantine"),
        )
    assert result.quarantined == 0
    assert result.skipped == 1
    assert result.failed == 0


def test_plan_serialisation_is_plain_data(engine, tmp_path):
    _exact_pair(engine, tmp_path)
    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope="all")

    payload = plan.as_dict()
    assert payload["total_files"] == 1
    assert payload["scope"] == "all"
    assert payload["actions"][0]["group_type"] == "exact"
    assert isinstance(plan.as_rows(), list)
