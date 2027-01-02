# Sentinel — Agent Guide

Local-first, CPU-only Python app for duplicate detection, AI-image classification, forensics, safe file management, reporting, and a Streamlit dashboard. This is a single application, not a monorepo; keep all guidance at the repo root.

## Commands

```powershell
# Setup (Python 3.10+; CI tests 3.10-3.13 on windows-latest)
python -m pip install -r requirements.txt
python -m pip install ruff
python -m pip install pyinstaller

# From the repo root, make sentinel.app.* imports resolve for scripts/Streamlit
$env:PYTHONPATH = (Split-Path (Get-Location))

# Run
python run.py                         # Streamlit dashboard (127.0.0.1:8501)
python run.py --api                   # FastAPI backend (127.0.0.1:8000)
python run.py --api --api-port 8000   # FastAPI with explicit port

# Test / lint
python -m pytest tests/ -v            # CI command (238 tests)
python -m pytest tests/ -q            # fast local run
ruff check .
ruff format --check .
# No typechecker is configured.

# Training / evaluation
python train_ai.py --epochs 10
python train_ai.py --real-data --data-dir ./cifake --epochs 20
python train_ai.py --real-data --data-dir ./cifake --cross-generator --train-gens stable_diffusion dall_e --test-gens midjourney --epochs 20
python train_ai.py --real-data --data-dir ./cifake --robustness --robustness-data-dir ./cifake/test
python benchmark.py
python demo.py

# Build / packaging
python build_exe.py
pyinstaller sentinel.spec --clean --noconfirm
docker-compose up --build
```

## Architecture Map

- `run.py` — CLI launcher for Streamlit (`--host`, `--port`) or FastAPI (`--api`, `--api-port`); bootstraps `sentinel.*` import paths for source and frozen builds.
- `app/main.py` — FastAPI app and request models/endpoints (incl. batch AI classification, triage, review/tags/saved searches, duplicate decisions, case reports).
- `app/config.py` — paths and `SENTINEL_*` settings (`pydantic-settings`).
- `app/core/` — scanner, image loader, file manager/quarantine, checkpoints, watch mode, notifications, metadata sync, search/evidence, review annotations/decisions/saved searches (`review.py`), lineage, audit ledger, backups.
- `app/database/` — SQLAlchemy 2.0 models, session helpers, repository; SQLite `sentinel.db`; new tables are additive via `init_db` (`create_all`).
- `app/duplicate_detection/` — SHA-256 exact hashing, pHash/dHash/aHash, ORB matching, similarity engine, diff viewer.
- `app/ai_detection/` — dataset, preprocessing, LightweightCNN, training, inference (`inference.py`, `MODEL_VERSION`), resumable batch classification/run history (`batch.py`), evaluation, Grad-CAM, fine-tuning, robustness, CIFAKE loaders.
- `app/forensics/` — metadata, frequency/noise analysis, tamper detection, read-only payload scan, forensic engine, resumable batch triage (`triage.py`).
- `app/management/` — recommendations, quarantine, safe deletion, bulk cleanup planner (decision-aware exact group planning).
- `app/reports/` — verifiable case report build/verify/export (`case_report.py`) and CSV/JSON/PDF report generation (`pdf_report.py`).
- `app/ui/` — Streamlit pages registered in `PAGES` in `app/ui/dashboard.py` (15 pages incl. `triage_page.py`).
- `tests/` — pytest unit/API/UI tests; UI tests use Streamlit `AppTest`. `test_packaging.py` guards Dockerfile/spec/README/release consistency.

## Critical Invariants

- Local-first and CPU-only: no paid APIs, no cloud image uploads. Webhooks and metadata sync are opt-in, disabled by default, and metadata-only.
- Duplicate detection and AI detection stay independent. Never merge them into a single authenticity score, and never feed lineage/forensics/payload results into AI labels.
- Never fabricate AI results or claim 100% certainty. Confidence below the threshold (default `0.60`) is `uncertain`; labels stay `authentic`, `ai_generated`, or `uncertain`. Batch AI runs require a real local model checkpoint (missing model raises `AIBatchModelUnavailable` / HTTP 400 before creating a run); per-image failures are stored as batch `error` rows with no label and never overwrite the current `AIDetectionResult`.
- Batch AI classification (`app/ai_detection/batch.py`) is independent of every other signal: only image pixels and the local model decide labels. Resumability is keyed by both `(file_size_bytes, file_mtime_ns)` and `(model_size_bytes, model_mtime_ns, model_version)`; unchanged successes are skipped unless `force=True`, previous `error` rows are retried, commits are incremental with `AIBatchRun` history, and `limit` caps stale images processed per run. Successful predictions upsert `AIDetectionResult` (unique `image_id`); `ai_probability`, `uncertain`, threshold, and source live in `features_used` JSON. AI probability is displayed/exported when present but is not a separate column on `AIDetectionResult`.
- Grad-CAM must use real gradients only; never synthesize a heatmap.
- Never auto-delete files. Quarantine by default; destructive actions require explicit confirmation and audit logging (`user_actions` plus the tamper-evident audit ledger).
- Bulk cleanup is dry-run first, quarantine-only, keeper-protected, and requires explicit confirmation.
- Forensics and payload scanning are read-only. Never return raw embedded payload bytes; appended data and LSB statistics are observations, not verdicts.
- Batch triage is read-only and advisory. Forensic and payload columns stay separate; `review_priority` is the max of independent levels (`high > medium > low > none`, `error` only when no signal could be computed) and orders manual review only. It is never an authenticity score and never feeds AI labels or duplicate detection. Triage resumability is keyed by `(file_size_bytes, file_mtime_ns)`; unchanged files are skipped unless `force=True`, commits are incremental, and a per-file exception records `error` without aborting the batch.
- Review status, notes, tags, saved searches, and duplicate keep/dismiss decisions are reversible local annotations. They never modify image files, AI labels, forensic scores, or duplicate detection, and are not written to the audit ledger. Duplicate decisions are keyed by group content SHA-256 (not group id) so they survive rescans; Bulk Cleanup skips dismissed/keep-all groups and protects an investigator-chosen keeper.
- Case reports embed a self-check SHA-256 manifest (`content_sha256` over canonical JSON without `manifest` plus per-section hashes). Verification flags content, section, manifest, and metadata mismatches; the manifest is not a notarisation, and case reports/triage must never include raw payload bytes. Case reports include current AI results (`ai_detection_results`) and batch AI outcomes (`ai_batch_results`, summary `ai_batch`) as separate sections; batch AI data never merges with triage or duplicate findings.
- Lineage is read-only and advisory. The canonical reference is a best-available heuristic, not a claim about the original or authorship.
- SQLite stores metadata/paths/results only; never image bytes. Schema is created with `Base.metadata.create_all` via `init_db`; there is no Alembic migration system.
- Backups use the SQLite online backup API with checksums/integrity checks; restore requires a verified backup and creates a pre-restore safety backup.
- Fine-tuning saves a new checkpoint; promotion is explicit with a backup. Never silently overwrite the active model.
- Scans are resumable via atomic checkpoints; rescans upsert. `.audit_key` is local and git-ignored.

## Gotchas

- Shell is Windows PowerShell: use `;`, not `&&`. Use `python -m pytest` and `python -m ruff` if console scripts are not on `PATH`.
- Imports use `sentinel.app.*`. `python run.py` now bootstraps its own paths for source checkouts and PyInstaller frozen builds, so it works without `PYTHONPATH`. `train_ai.py`, `benchmark.py`, `demo.py`, and direct Streamlit execution still need the repo's parent directory on `PYTHONPATH` (`$env:PYTHONPATH = (Split-Path (Get-Location))`). Pytest resolves the package parent itself.
- Pre-existing repo lint/format baseline fails: `ruff check .` reports 78 errors (63 F401, 7 F841, 7 E741, 1 F821) and `ruff format --check .` reports 72 files. Verify touched files only; do not run repo-wide `--fix` or format unasked. The count may drift if new code is added; check touched files with `ruff check <files>`.
- In PowerShell, pytest can return exit code 1 from stderr deprecation warnings even when the summary says `238 passed`; read the summary line. Redirecting long pytest output to a temp file (`cmd /c "python -m pytest ... > %TEMP%\\out.txt 2>&1"`) avoids truncated pipeline output.
- Packaging contract (guarded by `tests/test_packaging.py`): `run.py` flags are `--port` for Streamlit and `--api-port` for FastAPI. `Dockerfile` uses `WORKDIR /workspace/sentinel`, `PYTHONPATH=/workspace`, and `python run.py --host 0.0.0.0 --port 8501`; `docker-compose.yml` volumes target `/workspace/sentinel/...`. `sentinel.spec` bundles `run.py` plus `__init__.py` and `app/` under a `sentinel/` data prefix and uses standard `PYZ(a.pure)` / `EXE(pyz, a.scripts, ...)` arguments. The release workflow runs `tests/test_packaging.py` and checks `dist/Sentinel.exe --help` before uploading.
- SQLite drops timezone info on reload; `_iso` helpers in `triage.py`, `batch.py`, `review.py`, and `case_report.py` normalise naive timestamps as UTC so in-memory and reloaded strings match. `normalize_tags` accepts either an iterable of tags or one comma-separated string; `update_review` distinguishes omitted fields (`_UNSET`) from explicit `None`/`[]` (clear).
- Inspector filter widgets use explicit `inspector_f_*` / `inspector_*` keys; loading a saved search sets those session-state keys before widgets are created in `_apply_pending_saved_search`, so keep that ordering when editing the page.
- No trained `models/ai_classifier.pt` is committed; `exiftool` is absent, so metadata uses the Pillow fallback.
- AI batch tests never instantiate the real CNN. Inject a fake classifier exposing `load()`/`predict_path(path)` into `run_ai_batch`, or monkeypatch `batch_module.AIClassifier` / `ai_page_module.AIClassifier` and `settings.ai_model_path` to a temporary model file. Keep `PredictionResult` shape (`label`, `confidence`, `ai_probability`, `uncertain`, `error`).
- Test isolation: use `tmp_path`; monkeypatch `ui_common.DATABASE_PATH`, `backup_module.DATABASE_PATH`/`BACKUP_DIR`, `file_manager_module.QUARANTINE_DIR`, `audit_ledger_module.AUDIT_KEY_PATH`, `case_report_module.REPORTS_DIR` (case-report export tests), and `main.DATABASE_PATH`/`main.CheckpointStore`. Clear `ui_common._get_engine` in `finally`.
- Do not commit runtime artifacts: `sentinel.db`, `.audit_key`, `.scan_state/`, `backups/`, `quarantine/`, `reports/`, `models/`, `datasets/`, `build/`, `dist/`, `__pycache__/`.

## Customizations

Shared workflows live in `.agents/skills/`; Antigravity rules/agents in `.agents/rules/` and `.agents/agents/`; OpenCode agents/commands in `.opencode/agents/` and `.opencode/commands/`.
