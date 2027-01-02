"""API tests for batch triage, annotations, duplicate decisions, and case reports."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import sentinel.app.core.audit_ledger as audit_ledger_module
import sentinel.app.core.backup as backup_module
import sentinel.app.core.file_manager as file_manager_module
import sentinel.app.main as main
import sentinel.app.reports.case_report as case_report_module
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
        audit_ledger_module, "AUDIT_KEY_PATH", tmp_path / ".audit_key"
    )
    monkeypatch.setattr(case_report_module, "REPORTS_DIR", tmp_path / "reports")

    original_store = CheckpointStore
    monkeypatch.setattr(
        main, "CheckpointStore", lambda *a, **k: original_store(state_dir)
    )

    with TestClient(main.app) as test_client:
        yield test_client, tmp_path, quarantine


def _scan(http: TestClient, tmp_path: Path) -> dict[str, int]:
    folder = tmp_path / "images"
    folder.mkdir(parents=True, exist_ok=True)
    first = folder / "root.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(first)
    (folder / "copy.png").write_bytes(first.read_bytes())
    payload = folder / "payload.png"
    Image.new("RGB", (64, 64), (200, 100, 40)).save(payload)
    with payload.open("ab") as handle:
        handle.write(b"PK\x03\x04" + b"hidden-api-payload")
    response = http.post("/scan", json={"directory": str(folder)})
    assert response.status_code == 200
    images = http.get("/images", params={"limit": 100}).json()
    return {row["file_name"]: row["id"] for row in images}


def test_triage_review_and_search_api(client):
    http, tmp_path, _quarantine = client
    ids = _scan(http, tmp_path)
    assert set(ids) == {"root.png", "copy.png", "payload.png"}
    root_id, _copy_id, payload_id = ids["root.png"], ids["copy.png"], ids["payload.png"]

    # ---- batch triage -----------------------------------------------------
    first = http.post("/forensics/triage", json={})
    assert first.status_code == 200
    body = first.json()
    assert body["status"] == "completed"
    assert body["total_images"] == 3
    assert body["processed"] == 3
    assert body["skipped"] == 0
    assert sum(body["counts"].values()) == 3

    resumed = http.post("/forensics/triage", json={})
    assert resumed.status_code == 200
    assert resumed.json()["processed"] == 0
    assert resumed.json()["skipped"] == 3

    limited = http.post("/forensics/triage", json={"force": True, "limit": 1})
    assert limited.status_code == 200
    assert limited.json()["processed"] == 1

    overview = http.get("/forensics/triage/overview").json()
    assert overview["indexed_images"] == 3
    assert overview["triaged_images"] == 3
    assert overview["untriaged_images"] == 0
    assert overview["by_payload_level"]["medium"] >= 1
    assert overview["payload_flagged"] >= 1
    assert overview["latest_run"]["status"] == "completed"
    assert len(overview["recent_runs"]) >= 2

    runs = http.get("/forensics/triage/runs").json()
    assert len(runs["runs"]) >= 2

    results = http.get("/forensics/triage/results", params={"limit": 10}).json()
    assert results["total"] == 3
    assert len(results["results"]) == 3
    payload_row = next(r for r in results["results"] if r["image_id"] == payload_id)
    assert payload_row["payload_level"] == "medium"
    assert payload_row["trailing_bytes"] > 0
    assert payload_row["signature_count"] == 1
    assert payload_row["has_appended_data"] is True
    assert "hidden-api-payload" not in json.dumps(payload_row)

    payload_priority = payload_row["review_priority"]
    only_payload = http.get(
        "/forensics/triage/results", params={"priority": payload_priority}
    ).json()
    assert any(r["image_id"] == payload_id for r in only_payload["results"])
    assert all(
        r["review_priority"] == payload_priority for r in only_payload["results"]
    )

    single = http.get(f"/images/{payload_id}/triage").json()
    assert single["triage"]["image_id"] == payload_id
    assert single["triage"]["payload_level"] == "medium"
    assert http.get("/images/999999/triage").status_code == 404

    # Evidence bundle includes triage + default review state.
    evidence = http.get(f"/images/{payload_id}/evidence").json()
    assert evidence["triage"]["payload_level"] == "medium"
    assert evidence["review"]["review_status"] == "unreviewed"
    assert evidence["review"]["tags"] == []

    # ---- review annotations ----------------------------------------------
    review = http.put(
        f"/images/{payload_id}/review",
        json={
            "review_status": "flagged",
            "note": "Investigate appended archive",
            "tags": ["Payload", "#needs-followup", "payload"],
        },
    )
    assert review.status_code == 200
    review_body = review.json()
    assert review_body["review_status"] == "flagged"
    assert review_body["note"] == "Investigate appended archive"
    assert review_body["tags"] == ["needs-followup", "payload"]
    assert review_body["reviewed_at"] is not None

    # Subset update leaves other fields unchanged.
    subset = http.put(
        f"/images/{payload_id}/review", json={"tags": ["payload"]}
    ).json()
    assert subset["review_status"] == "flagged"
    assert subset["note"] == "Investigate appended archive"
    assert subset["tags"] == ["payload"]

    assert http.put(
        f"/images/{payload_id}/review", json={"review_status": "approved"}
    ).status_code == 400
    assert http.put(
        f"/images/{payload_id}/review", json={"note": None}
    ).json()["note"] is None
    assert http.put("/images/999999/review", json={"note": "x"}).status_code == 404
    assert http.put(
        f"/images/{payload_id}/review", json={}
    ).status_code == 400
    assert http.get(f"/images/{payload_id}/review").status_code == 200
    assert http.get("/images/999999/review").status_code == 404

    http.put(f"/images/{root_id}/review", json={"review_status": "cleared"})
    counts = http.get("/review/status-counts").json()
    assert counts["flagged"] == 1
    assert counts["cleared"] == 1
    assert counts["unreviewed"] == 1
    assert counts["total"] == 3
    assert http.get("/tags").json()["tags"] == ["payload"]

    # ---- search filters + evidence ---------------------------------------
    flagged = http.get("/images/search", params={"review_status": "flagged"}).json()
    assert flagged["total"] == 1
    assert flagged["rows"][0]["id"] == payload_id
    assert flagged["rows"][0]["tags"] == ["payload"]
    assert flagged["rows"][0]["review_priority"] == payload_priority

    by_tag = http.get("/images/search", params={"tag": "payload"}).json()
    assert [row["id"] for row in by_tag["rows"]] == [payload_id]
    untriaged = http.get(
        "/images/search", params={"review_priority": "untriaged"}
    ).json()
    assert untriaged["total"] == 0
    by_priority = http.get(
        "/images/search", params={"review_priority": payload_priority}
    ).json()
    assert any(row["id"] == payload_id for row in by_priority["rows"])

    evidence = http.get(f"/images/{payload_id}/evidence").json()
    assert evidence["review"]["review_status"] == "flagged"
    assert evidence["review"]["tags"] == ["payload"]

    # ---- saved searches ---------------------------------------------------
    assert http.get("/searches/saved").json()["searches"] == []
    created = http.post(
        "/searches/saved",
        json={
            "name": "Flagged payload",
            "filters": {
                "tag": "payload",
                "review_status": "flagged",
                "sort_by": "file_name",
                "descending": True,
            },
        },
    )
    assert created.status_code == 200
    saved = created.json()
    assert saved["name"] == "Flagged payload"
    assert saved["filters"]["tag"] == "payload"
    assert saved["filters"]["review_status"] == "flagged"
    assert saved["filters"]["descending"] is True
    listed = http.get("/searches/saved").json()["searches"]
    assert [item["id"] for item in listed] == [saved["id"]]
    assert http.post(
        "/searches/saved", json={"name": "  ", "filters": {}}
    ).status_code == 400
    assert http.delete(f"/searches/saved/{saved['id']}").json()["deleted"] is True
    assert http.delete(f"/searches/saved/{saved['id']}").status_code == 404


def test_duplicate_decisions_and_case_report_api(client):
    http, tmp_path, _quarantine = client
    ids = _scan(http, tmp_path)
    root_id, copy_id, payload_id = ids["root.png"], ids["copy.png"], ids["payload.png"]

    assert http.post("/forensics/triage", json={}).status_code == 200
    http.put(
        f"/images/{payload_id}/review",
        json={"review_status": "flagged", "note": "payload", "tags": ["payload"]},
    )

    groups = http.get("/duplicates/exact").json()
    assert len(groups) == 1
    group = groups[0]
    assert group["decision"] is None
    group_id = group["group_id"]
    member_ids = {m["image_id"] for m in group["members"]}
    assert member_ids == {root_id, copy_id}

    # Default exact plan proposes one loser.
    plan = http.get("/cleanup/plan", params={"scope": "exact"}).json()
    assert plan["total_files"] == 1

    # Dismiss removes the group from the plan.
    dismissed = http.put(
        f"/duplicates/exact/{group_id}/decision",
        json={"decision": "dismiss", "note": "keep both"},
    )
    assert dismissed.status_code == 200
    assert dismissed.json()["decision"] == "dismiss"
    groups = http.get("/duplicates/exact").json()
    assert groups[0]["decision"]["decision"] == "dismiss"
    assert groups[0]["decision"]["note"] == "keep both"
    assert http.get("/cleanup/plan", params={"scope": "exact"}).json()["total_files"] == 0

    # Keep a specific copy -> the other copy is proposed.
    kept = http.put(
        f"/duplicates/exact/{group_id}/decision",
        json={"decision": "keep", "keep_image_id": root_id},
    )
    assert kept.status_code == 200
    assert kept.json()["keep_image_id"] == root_id
    assert kept.json()["keep_file_name"] == "root.png"
    plan = http.get("/cleanup/plan", params={"scope": "exact"}).json()
    assert plan["total_files"] == 1
    assert plan["actions"][0]["image_id"] == copy_id
    assert plan["actions"][0]["keep_image_id"] == root_id

    # Validation errors.
    assert http.put(
        f"/duplicates/exact/{group_id}/decision",
        json={"decision": "delete"},
    ).status_code == 400
    assert http.put(
        f"/duplicates/exact/{group_id}/decision",
        json={"decision": "keep", "keep_image_id": payload_id},
    ).status_code == 400
    assert http.put(
        "/duplicates/exact/999999/decision", json={"decision": "dismiss"}
    ).status_code == 404
    assert http.delete("/duplicates/exact/999999/decision").status_code == 404

    cleared = http.delete(f"/duplicates/exact/{group_id}/decision")
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is True
    assert http.delete(f"/duplicates/exact/{group_id}/decision").json()["cleared"] is False
    assert http.get("/cleanup/plan", params={"scope": "exact"}).json()["total_files"] == 1

    # ---- verifiable case report ------------------------------------------
    case = http.get("/reports/case")
    assert case.status_code == 200
    report = case.json()
    assert report["report_type"] == "sentinel_case_report"
    assert report["summary"]["total_images"] == 3
    assert report["summary"]["payload_finding_count"] >= 1
    assert report["summary"]["triage"]["triaged_images"] == 3
    assert len(report["forensic_triage_results"]) == 3
    assert len(report["payload_findings"]) >= 1
    assert any(a["image_id"] == payload_id for a in report["image_annotations"])
    assert "hidden-api-payload" not in json.dumps(report)
    assert "manifest" in report

    verified = http.post("/reports/case/verify", json={"report": report})
    assert verified.status_code == 200
    assert verified.json()["valid"] is True
    assert verified.json()["content_valid"] is True
    assert verified.json()["sections_valid"] is True

    tampered = copy.deepcopy(report)
    tampered["summary"]["total_images"] = 42
    bad = http.post("/reports/case/verify", json={"report": tampered}).json()
    assert bad["valid"] is False
    assert bad["mismatched_sections"] == ["summary"]

    export_path = tmp_path / "case-report.json"
    exported = http.post("/reports/case/export", json={"path": str(export_path)})
    assert exported.status_code == 200
    export_body = exported.json()
    assert export_body["path"] == str(export_path)
    assert export_path.exists()
    assert len(export_body["content_sha256"]) == 64
    assert export_body["section_count"] == len(report["manifest"]["section_hashes"])

    by_path = http.get(
        "/reports/case/verify", params={"path": str(export_path)}
    )
    assert by_path.status_code == 200
    assert by_path.json()["valid"] is True

    by_post_path = http.post(
        "/reports/case/verify", json={"path": str(export_path)}
    )
    assert by_post_path.status_code == 200
    assert by_post_path.json()["valid"] is True

    tampered_path = tmp_path / "tampered-case.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert http.get(
        "/reports/case/verify", params={"path": str(tampered_path)}
    ).json()["valid"] is False
    assert http.post(
        "/reports/case/verify", json={"path": str(tmp_path / "missing.json")}
    ).status_code == 400
    assert http.post("/reports/case/verify", json={}).status_code == 400
