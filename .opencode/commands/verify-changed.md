---
description: Run scoped pytest and Ruff checks for changed Sentinel files
---

Verify the current Sentinel changes without modifying files. Optional focus or paths from the user: $ARGUMENTS

Follow the shared workflow in `.agents/skills/verify-changes/SKILL.md`:

1. Inspect `git status --short` and `git diff --stat` to list changed files.
2. Run targeted tests for the affected modules, then the full suite with `python -m pytest tests/ -q` when practical (CI uses `python -m pytest tests/ -v`).
3. Run `python -m ruff check <changed_py_files>` and `python -m ruff format --check <changed_py_files>` on touched Python files only. Do not run repo-wide `--fix` or format; repo-wide baseline failures are pre-existing (93 check errors, 59 unformatted files).
4. Run `git diff --check` and confirm no runtime artifacts are staged or newly created: `sentinel.db`, `.audit_key`, `.scan_state/`, `backups/`, `quarantine/`, `reports/`, `models/`, `datasets/`, `build/`, `dist/`, `__pycache__/`.
5. Report each command run, pass/fail counts, and failures separated from pre-existing lint debt. In PowerShell, check the pytest summary because deprecation warnings can produce exit code 1 even when tests pass.
