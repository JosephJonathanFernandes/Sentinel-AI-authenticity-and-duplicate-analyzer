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
python -m pytest tests/ -v            # CI command (207 tests)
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

- `run.py` — CLI launcher for Streamlit or FastAPI.
- `app/main.py` — FastAPI app and request models/endpoints.
- `app/config.py` — paths and `SENTINEL_*` settings (`pydantic-settings`).
- `app/core/` — scanner, image loader, file manager/quarantine, checkpoints, watch mode, notifications, metadata sync, search/evidence, lineage, audit ledger, backups.
- `app/database/` — SQLAlchemy 2.0 models, session helpers, repository; SQLite `sentinel.db`.
- `app/duplicate_detection/` — SHA-256 exact hashing, pHash/dHash/aHash, ORB matching, similarity engine, diff viewer.
- `app/ai_detection/` — dataset, preprocessing, LightweightCNN, training, inference, evaluation, Grad-CAM, fine-tuning, robustness, CIFAKE loaders.
- `app/forensics/` — metadata, frequency/noise analysis, tamper detection, read-only payload scan, forensic engine.
- `app/management/` — recommendations, quarantine, safe deletion, bulk cleanup planner.
- `app/reports/` — CSV/JSON/PDF reports.
- `app/ui/` — Streamlit pages registered in `PAGES` in `app/ui/dashboard.py`.
- `tests/` — pytest unit/API/UI tests; UI tests use Streamlit `AppTest`.

## Critical Invariants

- Local-first and CPU-only: no paid APIs, no cloud image uploads. Webhooks and metadata sync are opt-in, disabled by default, and metadata-only.
- Duplicate detection and AI detection stay independent. Never merge them into a single authenticity score, and never feed lineage/forensics/payload results into AI labels.
- Never fabricate AI results or claim 100% certainty. Confidence below the threshold (default `0.60`) is `uncertain`; labels stay `authentic`, `ai_generated`, or `uncertain`.
- Grad-CAM must use real gradients only; never synthesize a heatmap.
- Never auto-delete files. Quarantine by default; destructive actions require explicit confirmation and audit logging (`user_actions` plus the tamper-evident audit ledger).
- Bulk cleanup is dry-run first, quarantine-only, keeper-protected, and requires explicit confirmation.
- Forensics and payload scanning are read-only. Never return raw embedded payload bytes; appended data and LSB statistics are observations, not verdicts.
- Lineage is read-only and advisory. The canonical reference is a best-available heuristic, not a claim about the original or authorship.
- SQLite stores metadata/paths/results only; never image bytes. Schema is created with `Base.metadata.create_all` via `init_db`; there is no Alembic migration system.
- Backups use the SQLite online backup API with checksums/integrity checks; restore requires a verified backup and creates a pre-restore safety backup.
- Fine-tuning saves a new checkpoint; promotion is explicit with a backup. Never silently overwrite the active model.
- Scans are resumable via atomic checkpoints; rescans upsert. `.audit_key` is local and git-ignored.

## Gotchas

- Shell is Windows PowerShell: use `;`, not `&&`. Use `python -m pytest` and `python -m ruff` if console scripts are not on `PATH`.
- Imports use `sentinel.app.*`. From the repo root, `python run.py`, `python train_ai.py`, `python benchmark.py`, and `python demo.py` fail with `ModuleNotFoundError: No module named 'sentinel'` unless the repo's parent directory is on `PYTHONPATH` (`$env:PYTHONPATH = (Split-Path (Get-Location))`). Pytest resolves the package parent itself.
- Pre-existing repo lint/format baseline fails: `ruff check .` reports 93 errors (75 F401, 8 F841, 7 E741, 2 F821, 1 F541) and `ruff format --check .` reports 59 files. Verify touched files only; do not run repo-wide `--fix` or format unasked.
- In PowerShell, pytest can return exit code 1 from stderr deprecation warnings even when the summary says `207 passed`; read the summary line.
- README's `python run.py --api --port 8000` is stale: the real flag is `--api-port`. `Dockerfile` CMD passes `--server.address`/`--server.port`, which `run.py` does not define.
- `sentinel.spec` references `sentinel/run.py` and a `sentinel/` package, but this repo root has `run.py` and `app/`. Inspect/fix spec paths before trusting a local or release build.
- No trained `models/ai_classifier.pt` is committed; `exiftool` is absent, so metadata uses the Pillow fallback.
- Test isolation: use `tmp_path`; monkeypatch `ui_common.DATABASE_PATH`, `backup_module.DATABASE_PATH`/`BACKUP_DIR`, `file_manager_module.QUARANTINE_DIR`, `audit_ledger_module.AUDIT_KEY_PATH`, and `main.DATABASE_PATH`/`main.CheckpointStore`. Clear `ui_common._get_engine` in `finally`.
- Do not commit runtime artifacts: `sentinel.db`, `.audit_key`, `.scan_state/`, `backups/`, `quarantine/`, `reports/`, `models/`, `datasets/`, `build/`, `dist/`, `__pycache__/`.

## Customizations

Shared workflows live in `.agents/skills/`; Antigravity rules/agents in `.agents/rules/` and `.agents/agents/`; OpenCode agents/commands in `.opencode/agents/` and `.opencode/commands/`.
