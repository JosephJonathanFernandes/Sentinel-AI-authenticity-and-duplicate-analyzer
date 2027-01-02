"""Smoke tests that render the dashboard pages with Streamlit's AppTest.

These guard against runtime crashes in the Streamlit UI (e.g. eager-load
``unique()`` requirements or widget option mismatches) without needing a
browser. All data is created in ``tmp_path``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

import sentinel.app.core.audit_ledger as audit_ledger_module
import sentinel.app.core.backup as backup_module
import sentinel.app.core.file_manager as file_manager_module
import sentinel.app.ui.audit_page as audit_page_module
import sentinel.app.ui.common as ui_common
from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.database import repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db
from sentinel.app.duplicate_detection.exact_hash import ExactDuplicateEngine


def _run_dashboard():
    from sentinel.app.ui import common
    from sentinel.app.ui.dashboard import main

    common._get_engine.clear()
    main()


def _seed(tmp_path: Path) -> tuple[Path, Path, Path]:
    db = tmp_path / "ui.db"
    backups = tmp_path / "backups"
    quarantine = tmp_path / "quarantine"
    images = tmp_path / "images"
    images.mkdir(parents=True)

    first = images / "one.png"
    Image.new("RGB", (60, 60), (1, 2, 3)).save(first)
    second = images / "two.png"
    second.write_bytes(first.read_bytes())

    engine = create_engine_for(db)
    init_db(engine)
    with get_session(engine) as session:
        for path in (first, second):
            info = get_basic_info(path)
            image = repo.create_image(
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
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                },
            )
            repo.set_ai_result(session, image, "uncertain", 0.55, "v1")
        session.commit()
        ExactDuplicateEngine(session).build_groups()
        repo.add_user_action(
            session,
            "quarantine",
            source_path=str(first),
            destination_path=str(tmp_path / "quarantine" / first.name),
            details="ui smoke seed",
        )
        session.commit()
    engine.dispose()
    return db, backups, quarantine


def test_new_dashboard_pages_render(tmp_path, monkeypatch):
    db, backups, quarantine = _seed(tmp_path)
    monkeypatch.setattr(ui_common, "DATABASE_PATH", db)
    monkeypatch.setattr(backup_module, "DATABASE_PATH", db)
    monkeypatch.setattr(backup_module, "BACKUP_DIR", backups)
    monkeypatch.setattr(file_manager_module, "QUARANTINE_DIR", quarantine)
    monkeypatch.setattr(
        audit_ledger_module, "AUDIT_KEY_PATH", tmp_path / ".audit_key"
    )
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(audit_page_module, "REPORTS_DIR", reports_dir)

    try:
        at = AppTest.from_function(_run_dashboard, default_timeout=60)
        at.run()
        assert not at.exception
        assert at.metric[1].value == "1"  # one exact duplicate group

        # Image Inspector renders search results and evidence.
        at.sidebar.radio[0].set_value("Image Inspector").run()
        assert not at.exception
        assert len(at.selectbox) >= 1

        # Image Lineage renders the derivative family and canonical reference.
        at.sidebar.radio[0].set_value("Image Lineage").run()
        assert not at.exception
        assert any("Canonical reference:" in s.value for s in at.subheader)

        # Bulk Cleanup builds a dry-run plan and protects the keeper.
        at.sidebar.radio[0].set_value("Bulk Cleanup").run()
        assert not at.exception
        build = [b for b in at.button if "Build cleanup plan" in b.label]
        assert build
        build[0].click().run()
        assert not at.exception
        assert at.metric[0].value == "1"  # one file to quarantine

        # Settings creates a verified backup in the temporary folder.
        at.sidebar.radio[0].set_value("Settings").run()
        assert not at.exception
        create = [b for b in at.button if "Create backup now" in b.label]
        assert create
        create[0].click().run()
        assert not at.exception
        assert any("Backup created" in s.value for s in at.success)
        assert list(backups.glob("*.db"))

        # Audit Ledger anchors the seeded action and verifies the chain.
        at.sidebar.radio[0].set_value("Audit Ledger").run()
        assert not at.exception
        sync_buttons = [b for b in at.button if "Sync & verify" in b.label]
        assert sync_buttons
        sync_buttons[0].click().run()
        assert not at.exception
        assert any("Anchored 1 new action" in s.value for s in at.success)
        assert any("Ledger verified" in s.value for s in at.success)

        # Export a snapshot and verify it standalone from the page.
        export_buttons = [
            b for b in at.button if "Export ledger snapshot" in b.label
        ]
        assert export_buttons
        export_buttons[0].click().run()
        assert not at.exception
        assert any("Ledger snapshot exported" in s.value for s in at.success)
        snapshots = sorted(reports_dir.glob("audit-ledger-*.json"))
        assert snapshots
        snapshot_inputs = [
            t for t in at.text_input if t.label == "Snapshot JSON path"
        ]
        assert snapshot_inputs
        snapshot_inputs[0].set_value(str(snapshots[-1])).run()
        verify_buttons = [b for b in at.button if "Verify snapshot" in b.label]
        assert verify_buttons
        verify_buttons[0].click().run()
        assert not at.exception
        assert any("Snapshot verified" in s.value for s in at.success)
    finally:
        ui_common._get_engine.clear()


def test_triage_review_decisions_and_case_report_ui(tmp_path, monkeypatch):
    """Exercise the new triage, annotation, decision, and case-report UI."""
    import sentinel.app.reports.case_report as case_report_module
    import sentinel.app.ui.reports_page as reports_page_module

    db, backups, quarantine = _seed(tmp_path)
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(ui_common, "DATABASE_PATH", db)
    monkeypatch.setattr(backup_module, "DATABASE_PATH", db)
    monkeypatch.setattr(backup_module, "BACKUP_DIR", backups)
    monkeypatch.setattr(file_manager_module, "QUARANTINE_DIR", quarantine)
    monkeypatch.setattr(
        audit_ledger_module, "AUDIT_KEY_PATH", tmp_path / ".audit_key"
    )
    monkeypatch.setattr(reports_page_module, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(case_report_module, "REPORTS_DIR", reports_dir)

    try:
        at = AppTest.from_function(_run_dashboard, default_timeout=90)
        at.run()
        assert not at.exception

        # Forensic Triage runs the batch and renders the review queue.
        at.sidebar.radio[0].set_value("Forensic Triage").run()
        assert not at.exception
        run_buttons = [
            b for b in at.button if "Run or resume forensic triage" in b.label
        ]
        assert run_buttons
        run_buttons[0].click().run()
        assert not at.exception
        assert any("Triage completed" in s.value for s in at.success)
        assert any("Review queue" in s.value for s in at.subheader)

        # Image Inspector review status, tags, note, and saved searches.
        at.sidebar.radio[0].set_value("Image Inspector").run()
        assert not at.exception
        tag_inputs = [
            t for t in at.text_input if t.label == "Tags (comma separated)"
        ]
        assert tag_inputs
        tag_inputs[0].set_value("payload, #review me").run()
        note_inputs = [t for t in at.text_area if t.label == "Investigation note"]
        assert note_inputs
        note_inputs[0].set_value("Check appended payload").run()
        save_review = [b for b in at.button if b.label == "Save review"]
        assert save_review
        save_review[0].click().run()
        assert not at.exception
        assert any("Saved review" in s.value for s in at.success)

        # Filter by the new tag, save the search, clear the filter, reload it.
        tag_filter = [s for s in at.selectbox if s.label == "Tag"]
        assert tag_filter
        tag_filter[0].set_value("payload").run()
        assert not at.exception
        name_inputs = [
            t for t in at.text_input if t.label == "Save current search as"
        ]
        assert name_inputs
        name_inputs[0].set_value("payload review").run()
        save_search_buttons = [
            b for b in at.button if b.label == "Save current search"
        ]
        assert save_search_buttons
        save_search_buttons[0].click().run()
        assert not at.exception
        assert any("Saved search 'payload review'" in s.value for s in at.success)

        tag_filter = [s for s in at.selectbox if s.label == "Tag"]
        tag_filter[0].set_value("Any tag").run()
        assert not at.exception
        tag_filter = [s for s in at.selectbox if s.label == "Tag"]
        assert tag_filter[0].value == "Any tag"
        load_buttons = [b for b in at.button if b.label == "Load saved search"]
        assert load_buttons
        load_buttons[0].click().run()
        assert not at.exception
        tag_filter = [s for s in at.selectbox if s.label == "Tag"]
        assert tag_filter[0].value == "payload"

        # Exact Duplicates persists a keep-all decision.
        at.sidebar.radio[0].set_value("Exact Duplicates").run()
        assert not at.exception
        keep_all = [b for b in at.button if b.label == "Keep all copies"]
        assert keep_all
        keep_all[0].click().run()
        assert not at.exception
        assert any("keep all copies" in c.value for c in at.caption)

        # Reports builds the verifiable case report and verifies an export.
        at.sidebar.radio[0].set_value("Reports").run()
        assert not at.exception
        assert any("Verifiable case report" in s.value for s in at.subheader)
        export_buttons = [
            b for b in at.button if b.label == "Export case report JSON"
        ]
        assert export_buttons
        export_buttons[0].click().run()
        assert not at.exception
        assert any("Case report exported" in s.value for s in at.success)
        exported = sorted(reports_dir.glob("case-report-*.json"))
        assert exported
        path_inputs = [
            t for t in at.text_input if t.label == "Case report JSON path"
        ]
        assert path_inputs
        path_inputs[0].set_value(str(exported[-1])).run()
        verify_buttons = [b for b in at.button if b.label == "Verify case report"]
        assert verify_buttons
        verify_buttons[0].click().run()
        assert not at.exception
        assert any("Case report verified" in s.value for s in at.success)
    finally:
        ui_common._get_engine.clear()


def test_ai_batch_single_inference_and_near_diff_ui(tmp_path, monkeypatch):
    """Exercise batch AI, single-image save, and the near-duplicate diff view."""
    import sentinel.app.ai_detection.batch as batch_module
    import sentinel.app.ui.ai_detection_page as ai_page_module
    from sentinel.app.ai_detection.inference import PredictionResult

    class _FakeClassifier:
        def __init__(
            self, model_path=None, image_size=128, uncertainty_threshold=0.60
        ):
            self.model_path = model_path
            self.image_size = image_size
            self.uncertainty_threshold = uncertainty_threshold

        def load(self) -> None:
            return None

        def predict_path(self, path) -> PredictionResult:
            path = Path(path)
            if path.name == "one.png":
                return PredictionResult(
                    path=str(path),
                    label="authentic",
                    confidence=0.88,
                    ai_probability=0.12,
                    uncertain=False,
                )
            return PredictionResult(
                path=str(path),
                label="uncertain",
                confidence=0.55,
                ai_probability=0.55,
                uncertain=True,
            )

    db, backups, quarantine = _seed(tmp_path)
    images_dir = tmp_path / "images"
    model_file = tmp_path / "ai_model.pt"
    model_file.write_bytes(b"fake-model")

    # Add a near-duplicate pair so the Near Duplicates tab renders.
    engine = create_engine_for(db)
    with get_session(engine) as session:
        one = repo.get_image_by_path(session, str(images_dir / "one.png"))
        two = repo.get_image_by_path(session, str(images_dir / "two.png"))
        repo.add_near_duplicate_edge(
            session,
            one,
            two,
            similarity_score=0.92,
            hamming_distance=2,
            method="phash",
        )
        session.commit()
    engine.dispose()

    monkeypatch.setattr(ui_common, "DATABASE_PATH", db)
    monkeypatch.setattr(backup_module, "DATABASE_PATH", db)
    monkeypatch.setattr(backup_module, "BACKUP_DIR", backups)
    monkeypatch.setattr(file_manager_module, "QUARANTINE_DIR", quarantine)
    monkeypatch.setattr(
        audit_ledger_module, "AUDIT_KEY_PATH", tmp_path / ".audit_key"
    )
    monkeypatch.setattr(
        ai_page_module.settings, "ai_model_path", str(model_file), raising=False
    )
    monkeypatch.setattr(batch_module, "AIClassifier", _FakeClassifier)
    monkeypatch.setattr(ai_page_module, "AIClassifier", _FakeClassifier)

    try:
        at = AppTest.from_function(_run_dashboard, default_timeout=90)
        at.run()
        assert not at.exception

        # AI Image Detection: batch run, updated results, single inference.
        at.sidebar.radio[0].set_value("AI Image Detection").run()
        assert not at.exception
        assert any("Batch classification" in s.value for s in at.subheader)
        run_buttons = [
            b for b in at.button if b.label == "Run or resume batch classification"
        ]
        assert run_buttons
        run_buttons[0].click().run()
        assert not at.exception
        assert any("Batch classification completed" in s.value for s in at.success)
        assert any("Classification results" in s.value for s in at.subheader)

        path_inputs = [t for t in at.text_input if t.label == "Image path"]
        assert path_inputs
        path_inputs[0].set_value(str(images_dir / "one.png")).run()
        assert not at.exception
        classify_buttons = [b for b in at.button if b.label == "Classify"]
        assert classify_buttons
        classify_buttons[0].click().run()
        assert not at.exception
        assert any("Result saved to database." in s.value for s in at.success)
        assert any("AI probability:" in m.value for m in at.markdown)

        # Near Duplicates: lazy pixel-level diff for the matched pair.
        at.sidebar.radio[0].set_value("Near Duplicates").run()
        assert not at.exception
        diff_buttons = [b for b in at.button if b.label == "Compute visual diff"]
        assert diff_buttons
        diff_buttons[0].click().run()
        assert not at.exception
        assert any(m.label == "Pixels differing" for m in at.metric)
        assert any(b.label == "Recompute visual diff" for b in at.button)
    finally:
        ui_common._get_engine.clear()

    # Reclassification upserted the two seeded rows instead of duplicating.
    engine = create_engine_for(db)
    try:
        with get_session(engine) as session:
            rows = repo.get_ai_results(session, limit=100)
            assert len(rows) == 2
            by_name = {row.image.file_name: row for row in rows}
            assert by_name["one.png"].label == "authentic"
            assert by_name["two.png"].label == "uncertain"
            batch_rows = repo.list_ai_batch_results(session)
            assert len(batch_rows) == 2
            assert {row.label for row in batch_rows} == {"authentic", "uncertain"}
    finally:
        engine.dispose()
