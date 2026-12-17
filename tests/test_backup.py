"""Tests for verified SQLite database backup and restore."""

from __future__ import annotations

import sqlite3

import pytest

from sentinel.app.core.backup import BackupError, DatabaseBackupManager
from sentinel.app.database import repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db


def _seed_image(engine, name: str = "img.png") -> None:
    with get_session(engine) as session:
        repo.create_image(
            session,
            {
                "path": f"/tmp/{name}",
                "file_name": name,
                "directory": "/tmp",
                "extension": ".png",
                "size_bytes": 1234,
                "width": 10,
                "height": 10,
                "color_mode": "RGB",
                "format": "PNG",
            },
        )
        session.commit()


def _count_images(db_path) -> int:
    connection = sqlite3.connect(str(db_path))
    try:
        return connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    finally:
        connection.close()


@pytest.fixture
def env(tmp_path):
    db_path = tmp_path / "sentinel.db"
    backup_dir = tmp_path / "backups"
    engine = create_engine_for(db_path)
    init_db(engine)
    _seed_image(engine, "one.png")
    yield db_path, backup_dir, engine
    engine.dispose()


def test_create_backup_is_verified_and_listed(env):
    db_path, backup_dir, engine = env
    engine.dispose()

    manager = DatabaseBackupManager(db_path, backup_dir)
    info = manager.create_backup(label="before cleanup")

    assert info.path.exists()
    assert info.path.name.startswith("sentinel-")
    assert info.path.name.endswith("-before-cleanup.db")
    assert info.size_bytes > 0
    assert len(info.checksum) == 64
    assert info.integrity_ok is True
    assert info.checksum_ok is True
    assert info.verified is True
    assert info.error is None
    # JSON checksum sidecar written next to the backup.
    assert info.path.with_name(info.path.name + ".json").exists()

    listed = manager.list_backups()
    assert len(listed) == 1
    assert listed[0].path == info.path
    assert listed[0].verified is True
    assert listed[0].checksum == info.checksum

    # The source database is untouched and still consistent.
    assert _count_images(db_path) == 1


def test_backup_detects_tampering(env):
    db_path, backup_dir, engine = env
    engine.dispose()

    manager = DatabaseBackupManager(db_path, backup_dir)
    info = manager.create_backup()

    with open(info.path, "ab") as handle:
        handle.write(b"tampered bytes")

    check = manager.verify_backup(info.path)
    assert check.verified is False
    assert check.checksum_ok is False
    assert "checksum" in (check.error or "").lower()


def test_restore_requires_confirmation_and_creates_safety_backup(env):
    db_path, backup_dir, engine = env
    engine.dispose()

    manager = DatabaseBackupManager(db_path, backup_dir)
    backup = manager.create_backup(label="original")
    assert _count_images(db_path) == 1

    # Add a second image after the backup.
    engine = create_engine_for(db_path)
    init_db(engine)
    _seed_image(engine, "two.png")
    engine.dispose()
    assert _count_images(db_path) == 2

    with pytest.raises(PermissionError):
        manager.restore_backup(backup.path)
    assert _count_images(db_path) == 2

    result = manager.restore_backup(backup.path, confirm=True)
    assert result.success is True
    assert result.restored_from == backup.path
    assert result.safety_backup is not None
    assert result.safety_backup.verified is True

    # Restored DB has only the original image; the safety backup has both.
    assert _count_images(db_path) == 1
    assert _count_images(result.safety_backup.path) == 2

    # Restoring the safety backup brings the newer image back too.
    round_trip = manager.restore_backup(result.safety_backup.path, confirm=True)
    assert round_trip.success is True
    assert _count_images(db_path) == 2


def test_restore_rejects_tampered_backup(env):
    db_path, backup_dir, engine = env
    engine.dispose()

    manager = DatabaseBackupManager(db_path, backup_dir)
    backup = manager.create_backup()

    with open(backup.path, "ab") as handle:
        handle.write(b"garbage")

    with pytest.raises(BackupError):
        manager.restore_backup(backup.path, confirm=True)
    # Live database untouched.
    assert _count_images(db_path) == 1


def test_create_backup_missing_database_raises(tmp_path):
    manager = DatabaseBackupManager(tmp_path / "missing.db", tmp_path / "backups")
    with pytest.raises(BackupError):
        manager.create_backup()


def test_delete_backup_removes_file_and_sidecar(env):
    db_path, backup_dir, engine = env
    engine.dispose()

    manager = DatabaseBackupManager(db_path, backup_dir)
    info = manager.create_backup()
    sidecar = info.path.with_name(info.path.name + ".json")
    assert info.path.exists() and sidecar.exists()

    assert manager.delete_backup(info.path) is True
    assert not info.path.exists()
    assert not sidecar.exists()
    assert manager.list_backups() == []
