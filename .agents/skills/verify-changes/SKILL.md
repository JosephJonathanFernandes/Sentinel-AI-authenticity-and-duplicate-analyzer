---
name: verify-changes
description: Verify Sentinel edits with scoped pytest runs, Streamlit AppTest coverage, and Ruff checks on touched files while separating the repo's pre-existing lint baseline. Use before claiming a code change is complete or when asked to test, lint, or check a change.
---

# Verify changes

1. **Inspect the change.** Run `git status --short` and `git diff --stat`; list every modified and untracked code/test file so nothing is skipped.
2. **Run the most relevant tests first.**
   - Dashboard/UI changes: `python -m pytest tests/test_ui_smoke.py -q`
   - API/workflow changes: `python -m pytest tests/test_api_workflow.py tests/test_novel_features_api.py -q`
   - Lineage, payload scan, or audit ledger: `python -m pytest tests/test_lineage.py tests/test_payload_scan.py tests/test_audit_ledger.py -q`
   - Then run the full suite: `python -m pytest tests/ -v` (CI command) or `python -m pytest tests/ -q` for a faster local pass.
3. **Lint only touched/new Python files.**
   - `python -m ruff check <changed_py_files>`
   - `python -m ruff format --check <changed_py_files>`
   - Never run repo-wide `ruff check --fix` or `ruff format .` unless the user explicitly asks; the repo has a pre-existing failing lint/format baseline documented in `AGENTS.md`.
   - If the user asks for repo-wide status, `ruff check . --statistics` and `ruff format --check .` are expected to fail for pre-existing reasons; report that separately from new issues.
4. **Handle Windows/PowerShell output carefully.** Apply the pytest/PowerShell caveats in `AGENTS.md`: read the summary line and any `FAILED`/`ERROR` entries before concluding failure, and use `;` instead of `&&`.
5. **Check repository hygiene.** Run `git diff --check` to catch whitespace errors. Confirm no runtime artifacts from the `AGENTS.md` list are staged or newly created.
6. **Report evidence.** List each command actually run, pass/fail counts, touched-file lint results, and any failures with file/line references. Never claim tests or lint passed without command output.
