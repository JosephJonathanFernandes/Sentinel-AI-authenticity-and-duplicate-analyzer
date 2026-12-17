"""End-to-end API tests for resumable scans and automation endpoints.

These tests use a temporary database and checkpoint directory so the user's
real ``sentinel.db`` and ``.scan_state/`` are never touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import sentinel.app.main as main
from sentinel.app.core.checkpoint import CheckpointStore, new_checkpoint


def _make_images(directory: Path, count: int = 3) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        Image.new("RGB", (32, 32), (i * 40, 100, 150)).save(directory / f"img{i}.png")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "api.db")

    state_dir = tmp_path / "state"
    original_store = CheckpointStore

    def _store(*_args, **_kwargs):
        return original_store(state_dir)

    monkeypatch.setattr(main, "CheckpointStore", _store)

    with TestClient(main.app) as test_client:
        yield test_client


def test_scan_indexes_images_and_rescan_is_idempotent(client, tmp_path):
    images = tmp_path / "images"
    _make_images(images, count=3)

    first = client.post("/scan", json={"directory": str(images)})
    assert first.status_code == 200
    body = first.json()
    assert body["images_processed"] == 3

    # Rescanning the same folder must update existing rows, not crash on the
    # unique path constraint.
    second = client.post("/scan", json={"directory": str(images)})
    assert second.status_code == 200
    assert second.json()["images_processed"] == 3

    listed = client.get("/images").json()
    assert len(listed) == 3


def test_scan_resumes_from_checkpoint(client, tmp_path):
    images = tmp_path / "images"
    _make_images(images, count=3)

    store = CheckpointStore(tmp_path / "state")
    checkpoint = new_checkpoint(images)
    checkpoint.total = 3
    checkpoint.mark_processed(images / "img0.png")
    checkpoint.valid_images = 1
    store.save(checkpoint)

    response = client.post("/scan", json={"directory": str(images), "resume": True})
    assert response.status_code == 200
    assert response.json()["scan_id"] == checkpoint.scan_id
    assert response.json()["images_processed"] == 3

    checkpoints = client.get("/automation/checkpoints").json()
    assert len(checkpoints) == 1
    assert checkpoints[0]["status"] == "completed"


def test_metadata_snapshot_and_sync(client, tmp_path):
    images = tmp_path / "images"
    _make_images(images, count=2)
    client.post("/scan", json={"directory": str(images)})

    snapshot = client.get("/metadata/snapshot").json()
    assert snapshot["summary"]["total_images"] == 2
    assert snapshot["checksum"]

    destination = tmp_path / "out"
    synced = client.post(
        "/metadata/sync",
        json={"destination": str(destination), "include_paths": False},
    )
    assert synced.status_code == 200
    assert synced.json()["success"] is True
    assert (destination / "sentinel-metadata-latest.json").exists()


def test_webhook_test_endpoint_is_skipped_when_unconfigured(client):
    response = client.post("/notifications/test")
    assert response.status_code == 200
    assert response.json()["skipped"] is True


def test_scan_rejects_invalid_directory(client):
    response = client.post("/scan", json={"directory": "C:/definitely/not/here"})
    assert response.status_code == 400
