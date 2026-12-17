"""Tests for resumable scan checkpoints."""

from __future__ import annotations

import json

import pytest

from sentinel.app.core.checkpoint import (
    CheckpointStore,
    new_checkpoint,
)


def test_new_checkpoint_defaults(tmp_path):
    checkpoint = new_checkpoint(tmp_path)
    assert checkpoint.scan_id
    assert checkpoint.directory == str(tmp_path)
    assert checkpoint.status == "running"
    assert checkpoint.total == 0
    assert checkpoint.processed_count == 0
    assert checkpoint.resumable is True


def test_mark_processed_and_progress(tmp_path):
    checkpoint = new_checkpoint(tmp_path)
    checkpoint.total = 4

    checkpoint.mark_processed(tmp_path / "a.jpg")
    checkpoint.mark_processed(tmp_path / "b.jpg")
    checkpoint.mark_processed(tmp_path / "a.jpg")  # idempotent

    assert checkpoint.processed_count == 2
    assert checkpoint.progress_fraction == pytest.approx(0.5)
    assert checkpoint.is_processed(tmp_path / "a.jpg")
    assert not checkpoint.is_processed(tmp_path / "c.jpg")


def test_progress_with_unknown_total(tmp_path):
    checkpoint = new_checkpoint(tmp_path)
    assert checkpoint.progress_fraction == 0.0
    checkpoint.total = 10
    checkpoint.mark_many_processed([tmp_path / f"{i}.png" for i in range(20)])
    assert checkpoint.progress_fraction == 1.0  # capped


def test_save_load_roundtrip(tmp_path):
    store = CheckpointStore(tmp_path / "state")
    checkpoint = new_checkpoint(tmp_path / "library", scan_id="abc123")
    checkpoint.total = 10
    checkpoint.mark_processed(tmp_path / "library" / "one.jpg")
    checkpoint.valid_images = 1

    path = store.save(checkpoint)
    assert path.exists()

    loaded = store.load("abc123")
    assert loaded is not None
    assert loaded.scan_id == "abc123"
    assert loaded.directory == str(tmp_path / "library")
    assert loaded.total == 10
    assert loaded.valid_images == 1
    assert loaded.is_processed(tmp_path / "library" / "one.jpg")


def test_load_missing_returns_none(tmp_path):
    store = CheckpointStore(tmp_path)
    assert store.load("does-not-exist") is None


def test_find_resumable_matches_directory(tmp_path):
    store = CheckpointStore(tmp_path)
    other = new_checkpoint(tmp_path / "other")
    store.save(other)

    target = tmp_path / "target"
    target.mkdir()
    checkpoint = new_checkpoint(target)
    checkpoint.mark_processed(target / "x.jpg")
    store.save(checkpoint)

    found = store.find_resumable(target)
    assert found is not None
    assert found.scan_id == checkpoint.scan_id


def test_completed_checkpoint_not_resumable(tmp_path):
    store = CheckpointStore(tmp_path)
    checkpoint = new_checkpoint(tmp_path / "target")
    checkpoint.status = "completed"
    store.save(checkpoint)

    assert store.find_resumable(tmp_path / "target") is None
    assert store.load(checkpoint.scan_id) is not None


def test_interrupted_checkpoint_is_resumable(tmp_path):
    store = CheckpointStore(tmp_path)
    checkpoint = new_checkpoint(tmp_path / "target")
    checkpoint.status = "interrupted"
    store.save(checkpoint)

    assert store.find_resumable(tmp_path / "target") is not None


def test_corrupt_checkpoint_is_moved_aside(tmp_path):
    store = CheckpointStore(tmp_path)
    bad = store.path_for("broken")
    bad.write_text("{this is not json", encoding="utf-8")

    assert store.load("broken") is None
    assert not bad.exists()
    assert (tmp_path / "broken.json.corrupt").exists()


def test_scan_id_is_sanitised(tmp_path):
    store = CheckpointStore(tmp_path)
    path = store.path_for("../../etc/passwd")
    assert path.parent == tmp_path
    assert ".." not in path.name


def test_delete_checkpoint(tmp_path):
    store = CheckpointStore(tmp_path)
    checkpoint = new_checkpoint(tmp_path)
    store.save(checkpoint)

    assert store.delete(checkpoint.scan_id) is True
    assert store.delete(checkpoint.scan_id) is False
    assert store.load(checkpoint.scan_id) is None


def test_cleanup_completed_keeps_newest(tmp_path):
    store = CheckpointStore(tmp_path)
    ids = []
    for i in range(4):
        checkpoint = new_checkpoint(tmp_path, scan_id=f"scan{i}")
        checkpoint.status = "completed"
        store.save(checkpoint)
        ids.append(checkpoint.scan_id)

    removed = store.cleanup_completed(keep=2)
    assert removed == 2
    assert len(store.list_checkpoints()) == 2


def test_save_writes_valid_json(tmp_path):
    store = CheckpointStore(tmp_path)
    checkpoint = new_checkpoint(tmp_path, scan_id="jsoncheck")
    checkpoint.mark_processed(tmp_path / "a.png")
    path = store.save(checkpoint)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["scan_id"] == "jsoncheck"
    assert data["status"] == "running"
    assert len(data["processed_paths"]) == 1
