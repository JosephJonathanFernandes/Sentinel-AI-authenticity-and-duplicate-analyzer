"""End-to-end API tests for lineage, payload scanning, and the audit ledger.

All runtime state is redirected to ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import sentinel.app.core.audit_ledger as audit_ledger_module
import sentinel.app.core.backup as backup_module
import sentinel.app.core.file_manager as file_manager_module
import sentinel.app.main as main
from sentinel.app.core.checkpoint import CheckpointStore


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
    monkeypatch.setattr(
        audit_ledger_module,
        "AUDIT_KEY_PATH",
        tmp_path / ".audit_key",
    )

    original_store = CheckpointStore
    monkeypatch.setattr(
        main, "CheckpointStore", lambda *a, **k: original_store(state_dir)
    )

    with TestClient(main.app) as test_client:
        yield test_client, tmp_path, quarantine


def _scan_folder(http: TestClient, tmp_path: Path) -> Path:
    import numpy as np

    folder = tmp_path / "images"
    folder.mkdir(parents=True, exist_ok=True)
    first = folder / "root.png"
    Image.new("RGB", (120, 120), (10, 20, 30)).save(first, "PNG")
    (folder / "copy.png").write_bytes(first.read_bytes())
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 256, size=(90, 90, 3), dtype=np.uint8)
    Image.fromarray(noise, mode="RGB").save(folder / "other.png", "PNG")
    response = http.post("/scan", json={"directory": str(folder)})
    assert response.status_code == 200
    return folder


def test_lineage_payload_and_audit_api(client):
    http, tmp_path, _quarantine = client
    folder = _scan_folder(http, tmp_path)

    images = http.get("/images", params={"limit": 100}).json()
    by_name = {row["file_name"]: row for row in images}
    assert {"root.png", "copy.png", "other.png"} <= set(by_name)

    # ---- lineage ----------------------------------------------------------
    families = http.get("/lineage/families")
    assert families.status_code == 200
    body = families.json()
    assert body["summary"]["families"] == 1
    assert body["summary"]["images_in_families"] == 2
    assert body["summary"]["exact_copies"] == 1
    family = body["families"][0]
    assert family["member_count"] == 2
    relations = {m["file_name"]: m["relation"] for m in family["members"]}
    assert set(relations) == {"root.png", "copy.png"}
    assert set(relations.values()) == {"canonical_root", "exact_copy"}
    assert family["members"][0]["relation"] == "canonical_root"
    assert family["link_count"] == 1
    assert len(family["links"]) == 1
    link = family["links"][0]
    assert link["source_file_name"] == family["root_file_name"]
    assert link["target_file_name"] != family["root_file_name"]
    assert {link["source_file_name"], link["target_file_name"]} == {
        "root.png",
        "copy.png",
    }
    assert link["kind"] == "exact"
    assert link["method"] == "sha256"
    assert link["similarity_score"] == 1.0
    assert link["hamming_distance"] == 0

    root_id = by_name["root.png"]["id"]
    other_id = by_name["other.png"]["id"]
    one = http.get(f"/images/{root_id}/lineage")
    assert one.status_code == 200
    assert one.json()["family"]["family_id"] == family["family_id"]
    singleton = http.get(f"/images/{other_id}/lineage")
    assert singleton.status_code == 200
    assert singleton.json()["family"] is None
    assert http.get("/images/999999/lineage").status_code == 404

    # ---- payload scan -----------------------------------------------------
    payload_file = tmp_path / "payload.bin.png"
    Image.new("RGB", (40, 40), (1, 2, 3)).save(payload_file, "PNG")
    original_size = payload_file.stat().st_size
    with payload_file.open("ab") as handle:
        handle.write(b"PK\x03\x04" + b"hidden-bytes")

    direct = http.get("/forensics/payload", params={"path": str(payload_file)})
    assert direct.status_code == 200
    scan = direct.json()
    assert scan["risk_level"] == "medium"
    assert scan["trailing_bytes"] == len(b"PK\x03\x04hidden-bytes")
    assert scan["signatures"][0]["kind"] == "zip_archive"
    assert scan["signatures"][0]["offset"] == original_size
    assert "hidden-bytes" not in json.dumps(scan)

    # Append data to an indexed image and scan it through the image API.
    root_file = folder / "root.png"
    with root_file.open("ab") as handle:
        handle.write(b"\x00" * 16)
    indexed_scan = http.get(f"/images/{root_id}/payload-scan")
    assert indexed_scan.status_code == 200
    indexed_body = indexed_scan.json()
    assert indexed_body["image_id"] == root_id
    assert indexed_body["trailing_bytes"] == 16
    assert indexed_body["risk_level"] == "low"
    assert http.get("/images/999999/payload-scan").status_code == 404
    assert http.get(
        "/forensics/payload", params={"path": str(tmp_path / "missing.png")}
    ).status_code == 404

    # ---- audit ledger -----------------------------------------------------
    empty_status = http.get("/audit/status").json()
    assert empty_status["action_count"] == 0
    assert empty_status["entry_count"] == 0

    executed = http.post(
        "/cleanup/execute",
        json={"scope": "exact", "dry_run": False, "confirm": True},
    )
    assert executed.status_code == 200
    assert executed.json()["result"]["quarantined"] == 1

    pending = http.get("/audit/status").json()
    assert pending["action_count"] == 2
    assert pending["entry_count"] == 0
    assert pending["verification"]["status"] == "needs_sync"
    assert pending["verification"]["valid"] is True

    synced = http.post("/audit/sync")
    assert synced.status_code == 200
    sync_body = synced.json()
    assert sync_body["sync"]["appended"] == 2
    assert sync_body["verification"]["status"] == "verified"
    assert sync_body["verification"]["valid"] is True

    ledger = http.get("/audit/ledger").json()
    assert ledger["verification"]["status"] == "verified"
    assert [entry["sequence"] for entry in ledger["entries"]] == [1, 2]
    assert ledger["entries"][0]["prev_hash"] == "0" * 64
    assert (
        ledger["entries"][1]["prev_hash"] == ledger["entries"][0]["entry_hash"]
    )

    export_path = tmp_path / "exports" / "audit.json"
    exported = http.post("/audit/export", json={"path": str(export_path)})
    assert exported.status_code == 200
    export_body = exported.json()
    assert export_body["entry_count"] == 2
    assert export_path.exists()
    exported_json = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported_json["verification"]["valid"] is True

    # Standalone verification of the exported snapshot.
    verified_export = http.get(
        "/audit/verify-export", params={"path": str(export_path)}
    )
    assert verified_export.status_code == 200
    verified_body = verified_export.json()
    assert verified_body["valid"] is True
    assert verified_body["status"] == "verified"
    assert verified_body["entries_checked"] == 2
    assert verified_body["last_hash"] == export_body["last_hash"]
    assert verified_body["problems"] == []

    tampered_snapshot = tmp_path / "exports" / "audit-tampered.json"
    tampered_data = json.loads(export_path.read_text(encoding="utf-8"))
    tampered_data["entries"][0]["details"] = "rewritten export"
    tampered_snapshot.write_text(json.dumps(tampered_data), encoding="utf-8")
    bad_export = http.get(
        "/audit/verify-export", params={"path": str(tampered_snapshot)}
    )
    assert bad_export.status_code == 200
    bad_body = bad_export.json()
    assert bad_body["valid"] is False
    assert bad_body["status"] == "invalid"
    assert bad_body["hash_mismatch_sequences"] == [1]
    assert bad_body["invalid_signature_sequences"] == [1]

    malformed_snapshot = tmp_path / "exports" / "malformed.json"
    malformed_snapshot.write_text("{not json", encoding="utf-8")
    malformed = http.get(
        "/audit/verify-export", params={"path": str(malformed_snapshot)}
    )
    assert malformed.status_code == 400
    assert "not valid JSON" in malformed.json()["detail"]
    missing_snapshot = http.get(
        "/audit/verify-export",
        params={"path": str(tmp_path / "exports" / "missing.json")},
    )
    assert missing_snapshot.status_code == 404

    # Tamper with the SQLite audit row directly; verification must fail.
    import sqlite3

    connection = sqlite3.connect(tmp_path / "api.db")
    try:
        connection.execute(
            "UPDATE user_actions SET details = ? WHERE id = 1",
            ("tampered outside the API",),
        )
        connection.commit()
    finally:
        connection.close()

    tampered = http.get("/audit/status").json()
    assert tampered["verification"]["valid"] is False
    assert tampered["verification"]["status"] == "invalid"
    assert tampered["verification"]["source_intact"] is False
    assert tampered["verification"]["tampered_action_ids"] == [1]
