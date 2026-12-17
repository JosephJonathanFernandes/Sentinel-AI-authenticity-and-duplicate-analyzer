"""Tests for the image upsert helper used by rescans and resumes."""

from __future__ import annotations

import pytest

from sentinel.app.database import repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db


@pytest.fixture
def session(tmp_path):
    engine = create_engine_for(tmp_path / "test.db")
    init_db(engine)
    with get_session(engine) as db_session:
        yield db_session
    engine.dispose()


def _record(tmp_path, size=100):
    path = tmp_path / "photo.png"
    path.write_bytes(b"x" * size)
    return {
        "path": str(path),
        "file_name": "photo.png",
        "directory": str(tmp_path),
        "extension": ".png",
        "size_bytes": size,
        "width": 10,
        "height": 10,
        "color_mode": "RGB",
        "format": "PNG",
    }


def test_upsert_creates_then_updates(session, tmp_path):
    first = repo.upsert_image(session, _record(tmp_path, size=100))
    session.commit()

    second = repo.upsert_image(session, _record(tmp_path, size=250))
    session.commit()

    assert first.id == second.id
    assert repo.count_images(session) == 1
    assert second.size_bytes == 250


def test_upsert_preserves_hashes(session, tmp_path):
    image = repo.upsert_image(session, _record(tmp_path))
    repo.update_image(session, image, {"sha256": "a" * 64})
    session.commit()

    updated = repo.upsert_image(session, _record(tmp_path, size=300))
    session.commit()

    assert updated.sha256 == "a" * 64
    assert updated.size_bytes == 300
