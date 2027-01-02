"""API tests for resumable batch AI classification."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import sentinel.app.ai_detection.batch as batch_module
import sentinel.app.core.audit_ledger as audit_ledger_module
import sentinel.app.core.backup as backup_module
import sentinel.app.core.file_manager as file_manager_module
import sentinel.app.main as main
import sentinel.app.reports.case_report as case_report_module
from sentinel.app.ai_detection.inference import PredictionResult
from sentinel.app.core.checkpoint import CheckpointStore


class _FakeClassifier:
    """Deterministic local stand-in for the CNN used by API tests."""

    def __init__(self, model_path=None, image_size=128, uncertainty_threshold=0.60):
        self.model_path = model_path
        self.image_size = image_size
        self.uncertainty_threshold = uncertainty_threshold
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def predict_path(self, path) -> PredictionResult:
        file_path = Path(path)
        name = file_path.name.lower()
        if "broken" in name:
            return PredictionResult(
                path=str(file_path),
                label="uncertain",
                confidence=0.0,
                ai_probability=0.5,
                uncertain=True,
                error="Unable to load image: fake failure",
            )
        if name.startswith("ai"):
            return PredictionResult(
                path=str(file_path),
                label="ai_generated",
                confidence=0.93,
                ai_probability=0.93,
                uncertain=False,
            )
        return PredictionResult(
            path=str(file_path),
            label="authentic",
            confidence=0.88,
            ai_probability=0.12,
            uncertain=False,
        )


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "api.db"
    backups = tmp_path / "backups"
    quarantine = tmp_path / "quarantine"
    state_dir = tmp_path / "state"
    model_file = tmp_path / "ai_model.pt"
    model_file.write_bytes(b"fake-model-weights")

    monkeypatch.setattr(main, "DATABASE_PATH", db_path)
    monkeypatch.setattr(backup_module, "DATABASE_PATH", db_path)
    monkeypatch.setattr(backup_module, "BACKUP_DIR", backups)
    monkeypatch.setattr(file_manager_module, "QUARANTINE_DIR", quarantine)
    monkeypatch.setattr(
        audit_ledger_module, "AUDIT_KEY_PATH", tmp_path / ".audit_key"
    )
    monkeypatch.setattr(case_report_module, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(
        batch_module.settings, "ai_model_path", str(model_file), raising=False
    )
    monkeypatch.setattr(batch_module, "AIClassifier", _FakeClassifier)

    original_store = CheckpointStore
    monkeypatch.setattr(
        main, "CheckpointStore", lambda *a, **k: original_store(state_dir)
    )

    with TestClient(main.app) as test_client:
        yield test_client, tmp_path, model_file


def _scan(http: TestClient, tmp_path: Path) -> dict[str, int]:
    folder = tmp_path / "images"
    folder.mkdir(parents=True, exist_ok=True)
    for name, color in (
        ("ai_photo.png", (10, 20, 30)),
        ("real_photo.png", (200, 100, 40)),
        ("broken_photo.png", (40, 200, 100)),
    ):
        Image.new("RGB", (64, 64), color).save(folder / name)
    response = http.post("/scan", json={"directory": str(folder)})
    assert response.status_code == 200
    images = http.get("/images", params={"limit": 100}).json()
    return {row["file_name"]: row["id"] for row in images}


def test_ai_batch_api_workflow(client):
    http, tmp_path, _model_file = client
    ids = _scan(http, tmp_path)
    ai_id, real_id, broken_id = (
        ids["ai_photo.png"],
        ids["real_photo.png"],
        ids["broken_photo.png"],
    )

    before = http.get("/ai/overview").json()
    assert before["indexed_images"] == 3
    assert before["classified_images"] == 0
    assert before["unclassified_images"] == 3
    assert before["batch_results"] == 0
    assert before["by_label"] == {
        "ai_generated": 0,
        "authentic": 0,
        "uncertain": 0,
        "error": 0,
    }
    assert before["latest_run"] is None

    first = http.post("/ai/batch", json={})
    assert first.status_code == 200
    body = first.json()
    assert body["status"] == "completed"
    assert body["total_images"] == 3
    assert body["processed"] == 3
    assert body["skipped"] == 0
    assert body["model_version"] == "lightweight_cnn_v1"
    assert body["counts"] == {
        "ai_generated": 1,
        "authentic": 1,
        "uncertain": 0,
        "error": 1,
    }

    # Unchanged successes are skipped; the error row is retried.
    resumed = http.post("/ai/batch", json={})
    assert resumed.status_code == 200
    resumed_body = resumed.json()
    assert resumed_body["processed"] == 1
    assert resumed_body["skipped"] == 2
    assert resumed_body["counts"]["error"] == 1

    limited = http.post("/ai/batch", json={"force": True, "limit": 1})
    assert limited.status_code == 200
    limited_body = limited.json()
    assert limited_body["processed"] == 1
    assert limited_body["skipped"] == 0

    overview = http.get("/ai/overview").json()
    assert overview["indexed_images"] == 3
    assert overview["classified_images"] == 2
    assert overview["unclassified_images"] == 1
    assert overview["batch_results"] == 3
    assert overview["unbatched_images"] == 0
    assert overview["by_label"] == {
        "ai_generated": 1,
        "authentic": 1,
        "uncertain": 0,
        "error": 1,
    }
    assert overview["current_by_label"] == {
        "ai_generated": 1,
        "authentic": 1,
        "uncertain": 0,
    }
    assert overview["latest_run"]["status"] == "completed"
    assert len(overview["recent_runs"]) >= 3

    runs = http.get("/ai/runs", params={"limit": 10}).json()
    assert len(runs["runs"]) >= 3
    assert runs["runs"][0]["model_version"] == "lightweight_cnn_v1"

    results = http.get("/ai/results", params={"limit": 10}).json()
    assert results["total"] == 3
    assert [row["label"] for row in results["results"]] == [
        "ai_generated",
        "authentic",
        "error",
    ]
    by_id = {row["image_id"]: row for row in results["results"]}
    assert by_id[ai_id]["ai_probability"] == pytest.approx(0.93)
    assert by_id[ai_id]["uncertain"] is False
    assert by_id[real_id]["ai_probability"] == pytest.approx(0.12)
    assert by_id[broken_id]["error"] == "Unable to load image: fake failure"
    assert by_id[broken_id]["analyzed_at"] is not None

    errors = http.get("/ai/results", params={"label": "error"}).json()
    assert errors["total"] == 1
    assert errors["results"][0]["image_id"] == broken_id

    # Per-image inspection returns both the current label and batch state.
    single_ai = http.get(f"/images/{ai_id}/ai").json()
    assert single_ai["ai_result"]["label"] == "ai_generated"
    assert single_ai["ai_result"]["ai_probability"] == pytest.approx(0.93)
    assert single_ai["ai_result"]["uncertain"] is False
    assert single_ai["ai_result"]["source"] == "ai_batch"
    assert single_ai["batch"]["label"] == "ai_generated"
    assert single_ai["batch"]["model_version"] == "lightweight_cnn_v1"

    single_broken = http.get(f"/images/{broken_id}/ai").json()
    assert single_broken["ai_result"] is None
    assert single_broken["batch"]["label"] == "error"
    assert "fake failure" in single_broken["batch"]["error"]
    assert http.get("/images/999999/ai").status_code == 404

    # The evidence bundle and search index both see the current AI label.
    evidence = http.get(f"/images/{ai_id}/evidence").json()
    assert evidence["ai_result"]["label"] == "ai_generated"
    assert evidence["ai_result"]["ai_probability"] == pytest.approx(0.93)
    assert evidence["ai_result"]["uncertain"] is False

    search = http.get(
        "/images/search", params={"ai_label": "ai_generated", "limit": 10}
    ).json()
    assert [row["id"] for row in search["rows"]] == [ai_id]

    # Case reports keep AI batch state separate from forensic triage and other
    # signals, including error rows and current AI probabilities.
    report = http.get("/reports/case").json()
    assert report["summary"]["ai_generated_count"] == 1
    assert report["summary"]["ai_batch"]["by_label"]["error"] == 1
    assert report["summary"]["ai_batch"]["batch_results"] == 3
    assert len(report["ai_batch_results"]) == 3
    assert len(report["ai_detection_results"]) == 2
    report_ai = next(
        row for row in report["ai_detection_results"] if row["image_id"] == ai_id
    )
    assert report_ai["ai_probability"] == pytest.approx(0.93)
    assert report_ai["uncertain"] is False
    assert "ai_batch_results" in report["manifest"]["section_hashes"]

    export = http.post("/reports/case/export", json={})
    assert export.status_code == 200
    verify = http.post(
        "/reports/case/verify", json={"path": export.json()["path"]}
    )
    assert verify.status_code == 200
    assert verify.json()["valid"] is True


def test_ai_batch_api_requires_trained_model(client, monkeypatch):
    http, tmp_path, _model_file = client
    missing = tmp_path / "missing_model.pt"
    monkeypatch.setattr(
        batch_module.settings, "ai_model_path", str(missing), raising=False
    )
    _scan(http, tmp_path)

    response = http.post("/ai/batch", json={})
    assert response.status_code == 400
    assert "No trained model" in response.json()["detail"]

    # Nothing was fabricated and no run row was recorded.
    assert http.get("/ai/runs").json()["runs"] == []
    overview = http.get("/ai/overview").json()
    assert overview["batch_results"] == 0
    assert overview["classified_images"] == 0


def test_ai_batch_api_image_ids_and_empty_index(client):
    http, tmp_path, _model_file = client
    empty = http.post("/ai/batch", json={})
    assert empty.status_code == 200
    assert empty.json()["total_images"] == 0
    assert empty.json()["processed"] == 0
    assert empty.json()["status"] == "completed"

    ids = _scan(http, tmp_path)
    selected = http.post(
        "/ai/batch", json={"image_ids": [ids["real_photo.png"]]}
    )
    assert selected.status_code == 200
    assert selected.json()["total_images"] == 1
    assert selected.json()["processed"] == 1
    assert selected.json()["counts"]["authentic"] == 1

    overview = http.get("/ai/overview").json()
    assert overview["batch_results"] == 1
    assert overview["unbatched_images"] == 2
    assert overview["classified_images"] == 1
