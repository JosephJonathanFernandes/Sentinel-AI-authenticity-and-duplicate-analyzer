---
name: add-feature-slice
description: Add or extend a Sentinel feature end-to-end across core logic, SQLite persistence, FastAPI endpoints, Streamlit pages, and pytest coverage. Use when adding an analysis capability, API route, database model, management action, or dashboard page.
---

# Add a feature slice

1. **Read the invariants first.** Follow `AGENTS.md`, inspect the nearest existing feature in `app/`, and read its tests in `tests/` before designing changes. Preserve engine independence and local-first/read-only guarantees.
2. **Implement core logic in the right package.** Use `app/core/` for scanning/files/ledger/lineage/backup/search, or the domain package (`app/duplicate_detection/`, `app/ai_detection/`, `app/forensics/`, `app/management/`). Follow existing typed dataclass + `as_dict()` serialization patterns and deterministic ordering.
3. **Persist only when needed.** Add or update SQLAlchemy models in `app/database/models.py` and query helpers in `app/database/repository.py`. Remember there is no migration tool: `init_db` uses `Base.metadata.create_all`, so schema changes must remain compatible with existing `sentinel.db` files or explicitly document the limitation. Never store image bytes.
4. **Expose the API.** Add endpoints and Pydantic request models in `app/main.py` following existing route/response conventions. Keep responses JSON-serializable and metadata-only; destructive routes must keep explicit confirmation and audit logging; payload/forensics responses must not leak raw bytes.
5. **Add the Streamlit page.** Create `app/ui/<feature>_page.py` with a `render_<feature>_page()` function matching neighboring pages, register it in `PAGES` in `app/ui/dashboard.py`, and keep it renderable headlessly for `AppTest`.
6. **Add tests.** Put unit tests in `tests/test_<module>.py`, API tests in `tests/test_<feature>_api.py` or the existing API test module, and add a navigation step in `tests/test_ui_smoke.py` when a page is added. Use `tmp_path` and the monkeypatch targets from `AGENTS.md`; for API tests use `TestClient(main.app)` as a context manager and restore `main.CheckpointStore`; for UI tests use `AppTest.from_function(_run_dashboard, default_timeout=60)` and clear `ui_common._get_engine` in `finally`.
7. **Update documentation.** Update the README feature/architecture/API tables when behavior or endpoints change, and keep the documented test count accurate after adding tests.
8. **Verify.** Load and follow `.agents/skills/verify-changes/SKILL.md`. Do not commit runtime artifacts, and do not silence pre-existing lint failures.
