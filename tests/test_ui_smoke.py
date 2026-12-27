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
