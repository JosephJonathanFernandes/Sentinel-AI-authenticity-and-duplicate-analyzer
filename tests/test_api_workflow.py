"""End-to-end API tests for search, evidence, bulk cleanup, and backups.

All paths (database, backups, quarantine, checkpoints) are redirected to
``tmp_path`` so the developer's real Sentinel data is never touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import sentinel.app.core.backup as backup_module
import sentinel.app.core.file_manager as file_manager_module
import sentinel.app.main as main
from sentinel.app.core.checkpoint import CheckpointStore


def _write_identical_pair(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    first = folder / "copy_a.png"
    Image.new("RGB", (32, 32), (12, 34, 56)).save(first, "PNG")
    (folder / "copy_b.png").write_bytes(first.read_bytes())


def _write_single(folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), (200, 100, 50)).save(folder / name, "PNG")


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "api.db"
    backups = tmp_path / "backups"
    quarantine = tmp_path / "quarantine"
    state_dir = tmp_path / "state"

    monkeypatch.setattr(main, "DATABASE_PATH", db_path)
    monkeypatch.setattr(backup_module, "DATABASE_PATH", db_path)
    monkeypatch.setattr(backup_module, "BACKUP_DIR", backups)
    monkeypatch.setattr(file_manager_module, "QUARANTINE_DIR", quarantine)

    original_store = CheckpointStore
    monkeypatch.setattr(
        main, "CheckpointStore", lambda *a, **k: original_store(state_dir)
    )

    with TestClient(main.app) as test_client:
        yield test_client, tmp_path, quarantine


def test_search_evidence_and_cleanup_api(client):
    http, tmp_path, quarantine = client
    images = tmp_path / "images"
    _write_identical_pair(images)

    scan = http.post("/scan", json={"directory": str(images)})
    assert scan.status_code == 200

    # ---- search ---------------------------------------------------------
    by_name = http.get("/images/search", params={"q": "copy_a"}).json()
    assert by_name["total"] == 1
    assert by_name["rows"][0]["file_name"] == "copy_a.png"

    dupes = http.get(
        "/images/search",
        params={"extension": ".png", "duplicates_only": "true"},
    ).json()
    assert dupes["total"] == 2
    assert all(row["has_duplicates"] for row in dupes["rows"])

    unclassified = http.get(
        "/images/search", params={"ai_label": "unclassified"}
    ).json()
    assert unclassified["total"] == 2

    # ---- evidence -------------------------------------------------------
    image_id = by_name["rows"][0]["id"]
    evidence = http.get(f"/images/{image_id}/evidence")
    assert evidence.status_code == 200
    body = evidence.json()
    assert body["image"]["id"] == image_id
    assert body["file_exists"] is True
    assert len(body["exact_groups"]) == 1
    assert body["exact_duplicate_count"] == 1

    assert http.get("/images/999999/evidence").status_code == 404

    # ---- cleanup plan / dry run / confirmation gate ---------------------
    plan = http.get("/cleanup/plan", params={"scope": "exact"}).json()
    assert plan["total_files"] == 1
    action = plan["actions"][0]
    assert action["keep_image_id"] != action["image_id"]

    dry = http.post(
        "/cleanup/execute",
        json={"scope": "exact", "dry_run": True, "confirm": False},
    )
    assert dry.status_code == 200
    assert dry.json()["result"]["quarantined"] == 0
    assert (images / "copy_a.png").exists()
    assert (images / "copy_b.png").exists()

    unconfirmed = http.post(
        "/cleanup/execute",
        json={"scope": "exact", "dry_run": False, "confirm": False},
    )
    assert unconfirmed.status_code == 400

    executed = http.post(
        "/cleanup/execute",
        json={"scope": "exact", "dry_run": False, "confirm": True},
    )
    assert executed.status_code == 200
    result = executed.json()["result"]
    assert result["quarantined"] == 1
    assert len(list(quarantine.iterdir())) == 1
    remaining = [p for p in images.iterdir() if p.exists()]
    assert len(remaining) == 1


def test_backup_and_restore_api(client):
    http, tmp_path, _ = client
    first_folder = tmp_path / "first"
    _write_identical_pair(first_folder)
    assert http.post("/scan", json={"directory": str(first_folder)}).status_code == 200

    created = http.post("/backups", params={"label": "api test"})
    assert created.status_code == 200
    backup = created.json()
    assert backup["verified"] is True
    assert "api-test" in backup["name"]

    listed = http.get("/backups").json()
    assert len(listed["backups"]) == 1
    assert listed["backups"][0]["verified"] is True

    # Add one more image after the backup.
    second_folder = tmp_path / "second"
    _write_single(second_folder, "extra.png")
    assert http.post("/scan", json={"directory": str(second_folder)}).status_code == 200
    assert len(http.get("/images", params={"limit": 100}).json()) == 3

    unconfirmed = http.post(
        "/backups/restore", json={"path": backup["path"], "confirm": False}
    )
    assert unconfirmed.status_code == 400

    restored = http.post(
        "/backups/restore", json={"path": backup["path"], "confirm": True}
    )
    assert restored.status_code == 200
    payload = restored.json()
    assert payload["success"] is True
    assert payload["safety_backup"] is not None
    assert payload["safety_backup"]["verified"] is True

    # Back to the two images captured in the backup.
    assert len(http.get("/images", params={"limit": 100}).json()) == 2

    # A missing backup is rejected cleanly.
    missing = http.post(
        "/backups/restore",
        json={"path": str(tmp_path / "nope.db"), "confirm": True},
    )
    assert missing.status_code == 400
