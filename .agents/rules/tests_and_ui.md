---
trigger: glob
globs: "tests/**, app/ui/**, app/main.py, .github/workflows/**"
description: "Testing, Streamlit UI, FastAPI, and CI conventions for Sentinel changes."
---

# Tests, UI, and CI conventions

- Follow the `tmp_path` and monkeypatch targets in `AGENTS.md`; never depend on the real database, quarantine, backups, reports, or `.audit_key`. Add no network-dependent tests; mock webhooks and metadata sync.
- API tests use FastAPI's `TestClient(main.app)` as a context manager and redirect paths. UI tests use Streamlit `AppTest` and assert `not at.exception`; clear cached engines in `finally`.
- New UI pages need a `render_*_page()` function registered in `PAGES` in `app/ui/dashboard.py`, with a navigation assertion added to `tests/test_ui_smoke.py`.
- API route changes must preserve request validation, explicit confirmation gates, metadata-only payloads, and existing error status contracts; add or update API tests in `tests/test_<feature>_api.py` or `tests/test_api_workflow.py`.
- Keep tests compatible with Python 3.10-3.13 on `windows-latest`; no typechecker is configured. Do not run repo-wide Ruff autofix/format; check touched files and report the pre-existing baseline separately.
