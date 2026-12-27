<div align="center">

# 🛡️ Sentinel

**AI Authenticity & Intelligent Duplicate Image Analyzer**

A local-first, CPU-first Python application for detecting duplicate images,
near-duplicates, and AI-generated imagery — with forensic analysis, smart
retention recommendations, safe quarantine management, and a professional
Streamlit dashboard.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![SQLite](https://img.shields.io/badge/DB-SQLite-blue.svg)](https://www.sqlite.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: 54](https://img.shields.io/badge/Tests-54%20passing-brightgreen.svg)](tests/)
[![Windows 11](https://img.shields.io/badge/OS-Windows%2011-0078D6.svg)](https://www.microsoft.com/windows)
[![CPU Only](https://img.shields.io/badge/Acceleration-CPU%20only-gray.svg)](https://pytorch.org/)

</div>

---

## 📖 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Target Environment](#target-environment)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Dashboard Walkthrough](#dashboard-walkthrough)
- [API Reference](#api-reference)
- [Safety & Ethics](#safety--ethics)
- [Limitations](#limitations)
- [Testing](#testing)
- [Benchmarks](#benchmarks)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## 🔍 Overview

**Sentinel** is an intelligent image analysis and management platform that
combines two independent detection engines:

1. **Duplicate Detection** — finds byte-identical images (SHA-256) and
   visually similar near-duplicates (perceptual hashing + ORB feature
   matching), even across resized, compressed, cropped, rotated, or
   re-encoded variants.

2. **AI-Generated Image Detection** — classifies images as likely authentic,
   likely AI-generated, or uncertain, using a lightweight CNN trained on CPU
   plus image-forensic features (FFT / DCT / noise / metadata).  Includes
   Grad-CAM explainability heatmaps and a transformation-robustness test
   battery for research evaluation.

The two engines are **kept independent**: an image can be AI-generated *and*
have duplicates; an authentic photo can also be edited or compressed. Their
scores are never merged into a single "authenticity" score.

**All processing is local.** No images are uploaded to external servers. No
paid APIs are required. No dedicated GPU is needed.

---

### Research-ready evaluation

Sentinel includes tools for rigorous evaluation:

- **CIFAKE integration** — load real CIFAKE datasets (authentic photos +
  AI-generated images from Stable Diffusion, Midjourney, DALL-E, etc.)
- **Cross-generator evaluation** — train on some generators, test on held-out
  generators you never trained on, measuring generalization
- **Transformation robustness** — test detection accuracy under crop, JPEG
  compression, resize, screenshot simulation, colour adjustment, blur, and
  grayscale; output CSV/JSON reports with accuracy, FPR, FNR per transform


---

## ✨ Key Features

| Capability | Details |
|------------|---------|
| **Exact Duplicate Detection** | SHA-256 byte hashing, cross-directory grouping, redundant-storage calculation, highest-resolution primary recommendation |
| **Near-Duplicate Detection** | pHash / dHash / aHash + Hamming distance, ORB keypoint matching (Lowe's ratio test), weighted combined similarity, configurable threshold |
| **AI-Generated Detection** | Lightweight CNN (~0.5M params), explicit "uncertain" confidence band, accuracy/precision/recall/F1/ROC-AUC metrics, Grad-CAM explainability heatmaps |
| **Smart Retention** | Per-group recommendation scoring (resolution, file size, metadata, sharpness) with human-readable explanations |
| **Safe Management** | Quarantine-by-default, explicit confirmation for permanent deletion, restore from quarantine, full audit logging |
| **Image Inspector** | Search indexed images by text, type, AI label/confidence, size, duplicates or corruption, then review one unified evidence bundle: AI result, forensics, duplicate membership, metadata tampering, audit history |
| **Bulk Cleanup** | Dry-run plan for exact duplicates, near-duplicate copies, and corrupted files; protected keepers; quarantine-only execution with explicit confirmation and per-file audit entries |
| **Image Lineage** | Reconstructs derivative families from exact/near-duplicate links, chooses a canonical reference copy with a documented heuristic, reports per-member scaling, aspect/crop, format, encoding-density, and perceptual-distance observations, and lists shortest-hop discovery links with edge kind/method metadata |
| **Hidden Payload Scanner** | Read-only structural container scan for JPEG/PNG/GIF/classic TIFF (plus declared-length BMP/WebP) for bytes appended after the real trailer, embedded file signatures (archives, PDFs, images, executables, scripts, private keys), and informational LSB entropy/ones statistics |
| **Audit Ledger** | Hash-chained, HMAC-SHA256-signed ledger over `user_actions`; detects edits to anchored actions, ledger tampering, deleted source actions, and unanchored actions; portable JSON snapshot export with standalone offline chain/signature verification |
| **Backup & Restore** | SQLite online-API backups with SHA-256 sidecar checksums and integrity checks; verified restore refuses tampered backups and always creates a pre-restore safety backup |
| **Interactive Dashboard** | Dark-themed Streamlit UI with 14 sections: Overview, Scan Images, Image Inspector, Image Lineage, Exact Duplicates, Near Duplicates, AI Image Detection, Image Forensics, Bulk Cleanup, Fine-Tuning, Automation, Audit Ledger, Reports, Settings |
| **Fine-Tuning UI** | Train the detector on your own labelled images (real/ + fake/), class-balanced loss, validation metrics, one-click promotion with automatic backup |
| **Resumable Scans** | Atomic JSON checkpoints saved during indexing; interrupted scans resume without re-processing finished files; idempotent rescans |
| **Image Forensics** | EXIF/metadata extraction, tampering detection (editing software, timestamp inconsistencies, future dates), FFT/DCT frequency analysis, noise-residual analysis, composite anomaly score |
| **Diff Viewer** | Pixel-level difference heatmaps for near-duplicate pairs (`app/duplicate_detection/diff_viewer.py`) |
| **Watch Mode** | Real-time folder monitoring via filesystem events (watchdog) with debounce and batching, exposed in the Automation page |
| **Webhooks** | Opt-in metadata-only event notifications with HMAC-SHA256 signing, retries with exponential backoff, path redaction by default |
| **Metadata Sync** | Opt-in, pixels-free inventory snapshot to a local/network folder or HTTP endpoint, with SHA-256 checksums; image bytes are never uploaded |
| **Reports** | CSV, JSON, and PDF export of scan summaries, duplicate groups, near-duplicate pairs, and AI results |
| **Database** | SQLite via SQLAlchemy 2.0; paths and metadata only — image binaries are never stored |
| **Performance** | Batched scanning, hash caching, incremental scans, progress indicators, graceful corruption handling |

---

## 🏗️ Architecture

Sentinel follows a modular, layered design. Duplicate detection and AI
detection are completely independent engines.

```
sentinel/
├── app/
│   ├── main.py              # FastAPI application & REST endpoints
│   ├── config.py            # Centralized settings & logging
│   ├── core/                # Scanner, image loader, file manager, watch mode, checkpoints, webhooks, metadata sync, search, lineage, audit ledger, backups
│   ├── database/            # SQLAlchemy models, session, repository
│   ├── duplicate_detection/ # SHA-256, pHash/dHash/aHash, ORB, similarity engine, diff viewer
│   ├── ai_detection/        # Dataset, preprocessing, CNN, training, inference, explainability, fine-tuning
│   ├── forensics/           # Metadata, FFT/DCT, noise, tamper detection, payload scanner, forensic engine
│   ├── management/          # Recommendations, quarantine, safe deletion, bulk cleanup planner
│   ├── reports/             # PDF report generation
│   └── ui/                  # Streamlit dashboard pages (14 sections)
├── train_ai.py              # CLI model training entrypoint
├── benchmark.py             # CPU performance benchmark
├── demo.py                  # End-to-end demonstration
└── tests/                   # 207 unit, API & UI tests
```

**Design principles:**

- **CPU-first** — every component runs on an Intel i5-class laptop with
  8–16 GB RAM; no dedicated GPU required.
- **Memory-bounded** — images are streamed in batches; the full collection
  is never loaded into RAM at once.
- **Data safety** — quarantine by default, explicit confirmation before
  deletion, audit log of all destructive actions.
- **No fabrication** — AI detection reports "uncertain" when confidence is
  low; never claims 100% certainty.

---

## 💻 Target Environment

| Item | Requirement |
|------|-------------|
| OS | Windows 11 (also runs on Linux/macOS) |
| Python | 3.10+ (developed & tested on 3.14.2) |
| CPU | Intel i5-class or equivalent |
| RAM | 8–16 GB |
| GPU | Not required (CPU-only) |
| Paid APIs | None required |

---

## 📦 Installation

```powershell
# 1. Clone the repository
git clone https://github.com/JosephJonathanFernandes/Sentinel-AI-authenticity-and-duplicate-analyzer.git
cd Sentinel-AI-authenticity-and-duplicate-analyzer

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All required wheels are available for Python 3.14 on Windows. If you use a
different Python version and a package lacks a wheel, fall back to
`opencv-python-headless` (no GUI backend needed).

---

## 🚀 Quick Start

```powershell
# From the sentinel/ folder

# Run the full test suite (207 tests)
python -m pytest tests/ -v

# Launch the Streamlit dashboard
python run.py
# Then open: http://127.0.0.1:8501

# Or launch the FastAPI backend only
python run.py --api --port 8000
# Then open: http://127.0.0.1:8000/docs

# Train the AI classifier on synthetic data
python train_ai.py --epochs 10

# Train on real CIFAKE data
python train_ai.py --real-data --data-dir ./cifake --epochs 20

# Download CIFAKE from the web and train on it
python train_ai.py --download-cifake --data-dir ./cifake --epochs 20

# Download from a specific URL, then cross-generator evaluate
python train_ai.py --download-cifake --cifake-url <URL> --data-dir ./cifake \
    --cross-generator --train-gens stable_diffusion dall_e \
    --test-gens midjourney --epochs 20

# Cross-generator: train on Stable Diffusion + DALL-E, test on Midjourney
python train_ai.py --real-data --data-dir ./cifake --cross-generator \
    --train-gens stable_diffusion dall_e --test-gens midjourney --epochs 20

# Run transformation robustness battery after training
python train_ai.py --real-data --data-dir ./cifake --robustness \
    --robustness-data-dir ./cifake/test

# Run an end-to-end demonstration
python demo.py

# Run the CPU performance benchmark
python benchmark.py

# Run with Docker
docker-compose up --build
# Then open: http://localhost:8501

# Build a standalone Windows executable (no Python required on target machine)
python build_exe.py
# Produces dist/Sentinel.exe — run it directly to launch the dashboard

# Or build manually with PyInstaller
pyinstaller sentinel.spec --clean --noconfirm
```

### Optional automation configuration

Webhooks and metadata sync are **off by default** and are never required for
normal use. Configure them with environment variables before launching:

| Variable | Purpose | Default |
|----------|---------|---------|
| `SENTINEL_WEBHOOK_ENABLED` | Master switch for automatic webhook events | `false` |
| `SENTINEL_WEBHOOK_URL` | HTTP(S) endpoint receiving signed JSON events | unset |
| `SENTINEL_WEBHOOK_SECRET` | HMAC-SHA256 signing key (`X-Sentinel-Signature`) | unset |
| `SENTINEL_METADATA_SYNC_DIR` | Default folder for metadata-only snapshots | unset |
| `SENTINEL_METADATA_SYNC_URL` | Default HTTP endpoint for metadata snapshots | unset |
| `SENTINEL_METADATA_SYNC_TOKEN` | Optional bearer token for the endpoint | unset |
| `SENTINEL_METADATA_SYNC_INCLUDE_PATHS` | Include absolute file paths in snapshots | `false` |
| `SENTINEL_METADATA_SYNC_INCLUDE_HASHES` | Include SHA-256 values in snapshots | `true` |

```powershell
# Example: notify a local integration service after each scan
$env:SENTINEL_WEBHOOK_ENABLED = "true"
$env:SENTINEL_WEBHOOK_URL = "http://localhost:9000/hooks/sentinel"
$env:SENTINEL_WEBHOOK_SECRET = "shared-secret"
python run.py
```

```powershell
# Example: nightly metadata-only inventory into a OneDrive folder
$env:SENTINEL_METADATA_SYNC_DIR = "C:\Users\Joseph\OneDrive\sentinel-metadata"
python run.py   # then use Automation → Metadata sync → Export to folder
```

**Webhook events** (`scan_completed`): JSON envelope with `event`,
`delivery_id`, `timestamp`, `schema_version`, and `data` (counts only;
paths redacted unless explicitly included). Failed deliveries are retried on
network errors, HTTP 5xx, and HTTP 429 with exponential backoff.

**Metadata sync** is a metadata-only inventory: image sizes, dimensions,
hashes, AI labels, forensic summaries, and duplicate-group counts. It never
contains image pixels and is written atomically as a timestamped JSON file
plus `sentinel-metadata-latest.json`, each carrying a SHA-256 checksum.

---

## 🖥️ Dashboard Walkthrough

The Streamlit dashboard provides 14 navigation sections:

| Section | Purpose |
|---------|---------|
| **Overview** | Summary cards: total images, exact groups, near-duplicate pairs, storage savings, AI classification counts |
| **Scan Images** | Select a folder, run the scan with progress bar, resume interrupted scans from checkpoints, view indexing and detection results |
| **Image Inspector** | Search indexed images by text, type, AI label/confidence, size, duplicates or corruption; inspect one unified evidence bundle and quarantine a single file |
| **Image Lineage** | Derivative family trees reconstructed from duplicate links; canonical reference copy, depth, discovery links, and relative scaling/crop/format/encoding signals |
| **Exact Duplicates** | Side-by-side previews of byte-identical groups, primary-copy recommendation, quarantine/delete |
| **Near Duplicates** | Visually similar pairs with similarity scores, matching method, Hamming distance |
| **AI Image Detection** | Model status, classification results table, single-image inference with uncertain band, Grad-CAM heatmaps |
| **Image Forensics** | Per-image metadata, FFT/DCT frequency features, noise-residual analysis, composite anomaly score, and hidden-payload/container scan |
| **Bulk Cleanup** | Dry-run cleanup plan for exact/near duplicates and corrupted files; quarantine-only execution after explicit confirmation |
| **Fine-Tuning** | Label-folder preview with class balance, CPU fine-tuning settings, validation metrics, promote-to-active with backup |
| **Automation** | Watch mode (folder monitoring), webhook test delivery, metadata-only sync preview/export/push |
| **Audit Ledger** | Sync and verify the hash-chained, signed ledger over management actions, inspect anchored entries, export JSON snapshots, and verify an exported snapshot offline |
| **Reports** | CSV, JSON, and PDF report generation with download buttons |
| **Settings** | Configuration paths, detection thresholds, quarantine file management, database backups and verified restore |

### Image Inspector workflow

1. Open **Image Inspector** and narrow the index with the search filters
   (name/path text, extension, AI label including `unclassified`, minimum
   confidence, size band, directory prefix, duplicates-only, corrupted-only).
2. Sort by file name, size, extension, AI confidence, or indexing date, and
   page through results.
3. Pick an image to review its evidence tabs:
   - **AI detection** — label, confidence, model version and explanation.
     An `uncertain` label is shown as inconclusive, never as proof.
   - **Forensics** — FFT/DCT energy ratios, noise-residual std, and
     compression estimate.
   - **Duplicates** — exact-duplicate group membership and near-duplicate
     pairs with similarity scores, method, and Hamming distance.
   - **Metadata & tampering** — live EXIF extraction, tampering signals and
     stored metadata fields.
   - **Audit history** — every management action recorded for the image.
4. To remove a single file, tick the confirmation checkbox and click
   **Quarantine file**. The move is logged to `user_actions`.

### Image lineage (derivative families)

**Image Lineage** is a read-only reconstruction over the duplicate graph:

- **Families** are connected components of exact-duplicate groups and
  near-duplicate edges. Isolated images are not families.
- **Canonical reference** is chosen by a documented best-available heuristic:
  non-corrupted, present on disk, largest pixel area, largest byte size, then
  lowest image id. It is a comparison reference — *not* a claim about which
  file was created first.
- **Depth** is the shortest hop count from the reference in the similarity
  graph (exact copies are 1 hop; chained edits can be deeper).
- **Family links** are the deterministic shortest-hop BFS discovery edges from
  the reference, exposed in the UI and as `links` / `link_count` in the API.
  Each link records its kind (`exact` or `near`), method, similarity score, and
  Hamming distance; an exact match wins when the same pair also has a near
  edge.
- **Relative signals** compare each member with the reference: exact SHA-256
  match, dimensions and linear scale, aspect-ratio change (crop/reframe
  hint), container/format change, bytes-per-pixel encoding density, and pHash
  Hamming distance. Signals are observations, not proof of authorship.
- Lineage never feeds into AI classification or the forensic composite score.

### Hidden-payload / container scan

The **Image Forensics** page and `/forensics/payload` run a read-only
structural scan:

- Parses containers **structurally** for files within the scan window: JPEG
  markers and entropy-coded scans to EOI, PNG chunk walk to `IEND`, GIF block
  walk to the trailer, and classic TIFF IFD/strip/tile extents to the highest
  referenced byte. BMP/WebP use their declared length. This prevents
  marker-like bytes inside appended data (`FF D9`, `IEND`, `;`, …) from being
  mistaken for the real trailer.
- Measures **appended bytes** after the structural container end, including
  zero padding of any length (zero padding is reported as one contiguous
  all-zero trailing region, not limited to a small prefix).
- Searches trailing data for embedded file signatures: ZIP/RAR/7-Zip/gzip,
  PDF, PNG/JPEG/GIF, SQLite, PHP/script tags, PEM private keys, ELF, and
  validated Windows PE headers.
- Reports **risk levels**: `none`, `low` (unknown/zero padding), `medium`
  (recognized archive/document/image signature), `high` (executable, script,
  or private-key signature).
- Reports **informational LSB statistics** (ones ratio, per-channel ratios,
  packed entropy) with an explicit warning that near-random LSBs are common
  and are not proof of steganography.
- Never modifies the file and never returns raw payload bytes — only
  offsets, lengths, signature labels, and statistics. Large files are bounded
  to a head/tail window.

### Tamper-evident audit ledger

**Audit Ledger** anchors every `user_actions` row into an append-only chain:

- Each entry stores a snapshot of the action, its sequence number, the
  previous entry's SHA-256 hash, and an HMAC-SHA256 signature over the
  canonical JSON snapshot.
- **Sync & verify** anchors any new actions and then verifies chain links,
  entry hashes, signatures, and that each anchored action row still matches
  its snapshot. Missing source actions and unanchored actions are reported
  separately.
- **Export ledger snapshot** writes a portable JSON file under `reports/`
  (or a chosen path) containing entries, hashes, signatures, and the
  verification result.
- **Verify exported snapshot** (Audit Ledger page or `/audit/verify-export`)
  checks an exported JSON snapshot offline: it recomputes every entry hash and
  HMAC signature, validates sequence numbers and chain links from the genesis
  hash, and checks entry-count/last-hash metadata for consistency. It uses the
  local key and never creates a new one. Source-action integrity still requires
  checking against the live database.
- The HMAC key comes from `SENTINEL_AUDIT_KEY` or a local `.audit_key` file
  generated on first use (git-ignored). This is a local integrity aid, not a
  hardware-backed signature; see Limitations.

### Safe bulk cleanup

**Bulk Cleanup** proposes files to quarantine; it never deletes:

- **Exact duplicates** — the recommendation engine scores each group member
  (resolution, file size, metadata, sharpness). The highest-scoring copy is
  protected as the keeper; only the other existing copies are proposed.
- **Near duplicates** — for every near-duplicate pair, the higher-ranked
  image is protected. A copy that is the recommended keeper in *any* pair
  is never proposed, even if it loses in another pair.
- **Corrupted files** — indexed rows flagged `is_corrupted` whose files still
  exist on disk.

Pipeline:

1. Choose the scope(s) and click **Build cleanup plan (dry run)**. The plan
   shows file, type, size, keeper, and reason, with no filesystem changes.
2. Optionally click **Simulate execution** for a second dry run.
3. Tick the confirmation checkbox and click **Quarantine selected files**.
   Files move to `quarantine/` (restorable from Settings), and each move is
   written to `user_actions` (`bulk_quarantine` per file plus a `bulk_cleanup`
   summary).
4. Missing files at execution time are skipped safely. Re-planning after a
   run proposes nothing for the already-handled groups.

### Database backup & restore

Database backups live in `backups/database/` and are managed from **Settings**:

- **Create backup now** (optional label) takes a consistent snapshot using
  the SQLite online backup API, computes a SHA-256 checksum, runs
  `PRAGMA integrity_check`, and writes a `.db` file plus a `.json` checksum
  sidecar.
- **List** shows size, integrity, checksum, and verification state; every
  listing re-hashes and re-checks the backup.
- **Restore** requires selecting a verified backup and ticking the
  confirmation checkbox. Before replacing the live database, Sentinel
  creates a `pre-restore` safety backup. Tampered backups (checksum or
  integrity failure) are refused and the live database is left untouched.
- **Delete** removes a backup file and its sidecar after confirmation.

Image files themselves are never stored in the database, so backups contain
only index metadata and audit history.

### Resumable scans

Scanning is checkpointed automatically:

- Progress is written atomically to `.scan_state/<scan_id>.json` during
  indexing (every 250 files or 30 seconds, whichever comes first).
- If a scan is interrupted (app closed, crash, power loss), the next scan of
  the same folder resumes from the saved checkpoint and skips finished files.
- Duplicate-detection phases are idempotent and always recomputed over the
  full database, so resumed scans produce the same results as uninterrupted
  ones.
- Rescanning a folder is safe: existing image rows are updated in place
  instead of violating the unique-path constraint.
- The scan page shows saved progress and offers a "Discard saved progress"
  button.

### Fine-tuning workflow

1. Organise labelled images as `real/` + `fake/` (or `authentic/` +
   `ai_generated/`), optionally nested under `train/` with an optional `val/`.
2. Open **Fine-Tuning**, point at the folder, and review class counts and
   balance warnings.
3. Confirm you have the right to use the images, choose epochs / learning
   rate / batch size, and start. Training runs on CPU from the existing
   checkpoint (optional frozen feature extractor).
4. Review validation accuracy, precision, recall, F1, and ROC-AUC.
5. Promote the fine-tuned checkpoint to the active model only if you are
   satisfied. The previous active checkpoint is backed up to
   `models/backups/` first.

### Safety in the UI

- Files are **quarantined by default**, never permanently deleted without explicit action.
- Permanent deletion requires a confirmation dialog.
- All destructive actions are logged to the `user_actions` table in SQLite.
- Bulk cleanup is **quarantine-only** and requires an explicit confirmation
  checkbox (or `confirm=true` via the API); recommended keepers are protected.
- Database restore only accepts verified backups and creates a pre-restore
  safety backup before replacing the live index.
- Webhooks are disabled unless explicitly configured and never include image
  pixels; absolute paths are redacted by default.
- Metadata sync snapshots contain **no image data** and are only written when
  the user clicks export or push.

---

## 🔌 API Reference

Sentinel includes a FastAPI backend. Launch with `python run.py --api` and
visit `http://127.0.0.1:8000/docs` for interactive documentation.

### Key Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health check |
| `/scan` | POST | Scan a directory (`resume` defaults to `true`); uses checkpoints and upserts index rows |
| `/duplicates/exact` | GET | List exact duplicate groups |
| `/duplicates/near` | GET | List near-duplicate pairs |
| `/dashboard/summary` | GET | Aggregate dashboard metrics |
| `/images` | GET | List indexed images |
| `/images/search` | GET | Filtered, sorted, paginated search (`q`, `extension`, `ai_label`, `min_confidence`, `max_confidence`, `min_size`, `max_size`, `directory`, `corrupted_only`, `duplicates_only`, `sort_by`, `descending`, `limit`, `offset`) |
| `/images/{image_id}/evidence` | GET | Unified evidence bundle for one image (AI result, forensics, metadata, exact/near duplicates, audit trail) |
| `/lineage/families` | GET | Derivative families reconstructed from exact/near-duplicate links (`min_size`, `limit`) plus summary statistics; each family includes `links` and `link_count` discovery-edge metadata |
| `/images/{image_id}/lineage` | GET | The derivative family containing one indexed image (`family: null` for isolated images) |
| `/forensics/payload` | GET | Read-only structural container/hidden-payload scan for an on-disk image (`path`, including classic TIFF); returns metadata only, never raw bytes |
| `/images/{image_id}/payload-scan` | GET | Same payload scan applied to the on-disk file of an indexed image |
| `/audit/status` | GET | Audit ledger counts, last hash, and verification status |
| `/audit/sync` | POST | Anchor any unanchored user actions, then verify the chain |
| `/audit/ledger` | GET | List anchored ledger entries (`limit`) with a fresh verification result |
| `/audit/export` | POST | Export a portable JSON ledger snapshot (`path` optional; defaults under `reports/`) |
| `/audit/verify-export` | GET | Verify an exported JSON ledger snapshot offline (`path`): chain links, entry hashes, HMAC signatures, and snapshot metadata |
| `/cleanup/plan` | GET | Dry-run cleanup plan (`scope=exact\|near\|corrupted\|all`); no files moved |
| `/cleanup/execute` | POST | Execute cleanup (`scope`, `confirm`, `dry_run`). Quarantine only; requires `confirm=true` when `dry_run=false` |
| `/backups` | GET | List database backups with verification status |
| `/backups` | POST | Create a verified backup (`label` optional) |
| `/backups/restore` | POST | Restore a verified backup (`path`, `confirm`) with a pre-restore safety backup |
| `/automation/checkpoints` | GET | List saved scan checkpoints and progress |
| `/metadata/snapshot` | GET | Return a metadata-only inventory snapshot (no image bytes) |
| `/metadata/sync` | POST | Export a snapshot to a folder or HTTP endpoint |
| `/notifications/test` | POST | Send a test webhook using configured environment settings |

Example:

```powershell
# Scan (resumable by default) and inspect automation state
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/scan `
  -ContentType application/json `
  -Body '{"directory": "C:\\Users\\Joseph\\Pictures", "resume": true}'

Invoke-RestMethod http://127.0.0.1:8000/automation/checkpoints
Invoke-RestMethod http://127.0.0.1:8000/metadata/snapshot

# Search the index and inspect evidence for image #1
Invoke-RestMethod "http://127.0.0.1:8000/images/search?q=vacation&ai_label=uncertain&sort_by=confidence&descending=true"
Invoke-RestMethod http://127.0.0.1:8000/images/1/evidence

# Derivative lineage families and per-image family
Invoke-RestMethod http://127.0.0.1:8000/lineage/families
Invoke-RestMethod http://127.0.0.1:8000/images/1/lineage

# Read-only payload scan for a file path or an indexed image
Invoke-RestMethod "http://127.0.0.1:8000/forensics/payload?path=C:\Users\Joseph\Pictures\photo.jpg"
Invoke-RestMethod http://127.0.0.1:8000/images/1/payload-scan

# Audit ledger: status, anchor + verify, list entries, export snapshot
Invoke-RestMethod http://127.0.0.1:8000/audit/status
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/audit/sync
Invoke-RestMethod http://127.0.0.1:8000/audit/ledger
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/audit/export `
  -ContentType application/json -Body '{"path": "C:\\temp\\audit-ledger.json"}'

# Safe cleanup: plan, simulate, then quarantine after explicit confirmation
Invoke-RestMethod "http://127.0.0.1:8000/cleanup/plan?scope=exact"
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/cleanup/execute `
  -ContentType application/json `
  -Body '{"scope": "exact", "dry_run": true, "confirm": false}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/cleanup/execute `
  -ContentType application/json `
  -Body '{"scope": "exact", "dry_run": false, "confirm": true}'

# Backup, inspect, and (only when needed) restore with confirmation
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/backups?label=before-cleanup"
Invoke-RestMethod http://127.0.0.1:8000/backups
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/backups/restore `
  -ContentType application/json `
  -Body '{"path": "C:\\...\\backups\\database\\sentinel-....db", "confirm": true}'
```

---

## 🛡️ Safety & Ethics

- **Local-first:** All image processing happens on your machine. Nothing is
  uploaded to external servers or paid APIs.
- **No silent deletion:** Files are quarantined, not deleted, by default.
- **Explicit confirmation:** Permanent deletion requires user confirmation.
  Bulk cleanup is quarantine-only and refuses to run without explicit
  confirmation; the recommended keeper of every duplicate group is protected.
- **Verified restore:** Database restores only accept backups whose checksum
  and SQLite integrity check pass, and always create a pre-restore safety
  backup first.
- **Audit trail:** All destructive actions (quarantine, delete, restore,
  bulk cleanup) are logged in the database.
- **Tamper-evident ledger:** The Audit Ledger hash-chains and HMAC-signs those
  action rows so edits, deleted actions, and unanchored actions are detected;
  JSON snapshots can be exported for off-machine custody.
- **Read-only payload scanner:** The container/payload scanner never modifies
  files and never returns embedded bytes — only offsets, lengths, signature
  labels, and statistics. Its findings are structural observations, not proof
  of malicious intent.
- **Lineage is advisory:** Derivative families describe relative differences
  from a best-available reference copy; they do not claim which file is the
  original and never affect AI authenticity labels.
- **No false certainty:** AI detection results are probabilistic. Low
  confidence yields an "uncertain" label — never a forced guess.
- **Missing metadata ≠ AI-generated:** EXIF absence is treated as supporting
  forensic evidence only, never as proof of AI generation.
- **Opt-in network features only:** webhooks and metadata sync are disabled
  until configured and explicitly triggered. They carry metadata only — never
  image pixels or binaries.
- **Fine-tuning is explicit:** labelled data must be confirmed by the user,
  and promoting a fine-tuned checkpoint never silently overwrites the active
  model (the previous checkpoint is backed up first).

---

## ⚠️ Limitations

- **AI detection needs a real dataset for production use.** The classifier
  trains on procedurally generated synthetic images (fast, no download). For
  research-grade results, point `load_directory_dataset` at a CIFAKE-extracted
  folder and run `python train_ai.py`.
- **Metadata analysis is supporting evidence only.** Missing or unusual EXIF
  is flagged as suspicious but is never definitive proof of AI generation.
- **pHash limitation:** Solid/flat-colour images hash identically — a known
  perceptual-hashing artifact. Real photographic content distinguishes normally.
- **Near-duplicate comparison is O(n²)** with a pHash prefilter. Very large
  collections (100k+ images) would benefit from a FAISS index
  (`faiss-cpu` is already installed as an option).
- **`exiftool` is not installed.** Metadata extraction uses Pillow only.
  Install exiftool separately for richer EXIF parsing.
- **AI inference runs on CPU only.** The model is small (~0.5M parameters at
  128×128) so latency is acceptable on an i5-class laptop.
- **Recommendation scoring is heuristic** (resolution + file size + metadata +
  sharpness) and advisory only — the user always makes the final decision.
- **CI** — GitHub Actions runs the full test suite on Python 3.10–3.13 for
  every push and pull request (`.github/workflows/test.yml`).
- **Docker** — `Dockerfile` and `docker-compose.yml` for containerized
  deployment (`docker-compose up --build`).
- **Grad-CAM** — Gradient-based explainability heatmaps show which image
  regions influenced the AI detection prediction
  (`app/ai_detection/explainability.py`).
- **Fine-tuning quality depends on your labels.** Class-balanced loss helps
  with imbalance, but a small or noisy personal dataset can overfit. Validation
  metrics on a tiny split are noisy — review predictions on fresh images.
- **Checkpoints store processed path lists.** This is fine for personal or
  medium collections; for millions of files the JSON checkpoint grows large
  (though it remains far smaller than the images themselves).
- **Watch mode records detections; it does not scan in the background.** The
  Automation page shows new files and links to a resumable scan of the folder.
- **Metadata sync and webhooks are metadata-only by design.** They cannot and
  do not transmit image pixels. Snapshots are JSON and can be verified with
  their SHA-256 checksum.
- **Image search is filename/path text plus indexed metadata, not semantic
  visual search.** Use duplicate detection or AI detection pages for visual
  similarity and classification.
- **Database backups cover the index, not your images.** Backups contain the
  SQLite index and audit trail only; back up image folders and trained model
  files separately if needed, and protect backup files like the database.
- **The audit ledger key is local.** The HMAC key lives in `.audit_key` or
  `SENTINEL_AUDIT_KEY` on the same machine. It detects accidental or
  DB-level edits, but an attacker who can rewrite both the database and the
  key file can forge a fresh chain. Export snapshots off-machine for stronger
  custody guarantees.
- **Lineage needs duplicate links.** Families are built only from exact
  groups and near-duplicate edges already in the index; images that are not
  linked are not placed in a family. The canonical reference is a heuristic,
  not an authorship claim.
- **Payload scan is bounded and structural.** Files larger than the scan
  window (default 64 MB) are inspected as head + tail; classic TIFF end-of-file
  estimation requires full-file IFD parsing and is skipped for tail-only
  windows. Trailing data is searched for known signatures, so unknown custom
  payloads are reported as low-risk appended data rather than identified by
  name. LSB statistics are informational and not a steganography verdict.

---

## 🧪 Testing

```powershell
python -m pytest tests/ -v
```

**207 tests** covering:

- SHA-256 exact duplicates across directories
- Resized, compressed, cropped, rotated near-duplicate detection
- Unrelated-image rejection
- ORB keypoint matching
- Synthetic dataset generation (AI module)
- CNN forward pass, training, inference
- Corrupt and missing file handling
- Evaluation metrics (accuracy, precision, recall, F1, ROC-AUC)
- Recommendation scoring and ranking
- Quarantine, restore, and safe deletion
- Forensic metadata, frequency, and noise analysis
- CIFAKE dataset loading and generator normalization
- Cross-generator train/test splits
- Transformation robustness (crop, JPEG, resize, screenshot, colour, blur, grayscale)
- CIFAKE download, archive extraction, and structure reorganization
- Watch mode debounce and event filtering
- Pixel-level diff computation (identical, different, partial)
- Metadata tampering signals (editing software, timestamp inconsistency, future dates)
- Scan checkpoint round-trip, progress, resumable lookup, corruption handling, sanitised ids
- Image upsert preserving cached hashes on rescans
- Fine-tuning dataset discovery, train/val splits, class checks, CPU training, promotion with backup
- Webhook envelope signing, path redaction, retries, client-error handling, async delivery
- Metadata-only snapshots (no paths/hashes unless opted in), checksums, folder export, HTTP push
- FastAPI scan resume, idempotent rescan, metadata snapshot/sync, webhook test, invalid-directory handling
- Image search filters (text, extension, AI label/confidence, size, duplicates, corruption), sorting, pagination, and duplicate counts
- Unified evidence bundle (AI result, forensics, metadata, exact/near duplicates, audit trail) and missing-image handling
- Bulk cleanup dry-run planning, keeper protection across exact and near-duplicate groups, confirmation gate, quarantine execution, missing-file skipping, and audit logging
- Database backup creation, checksum sidecars, integrity verification, tamper detection, confirmed restore with pre-restore safety backup, and backup deletion
- Image lineage family reconstruction, canonical root selection, exact-copy/downscale/crop/same-dimension relations, depth, pHash distance, shortest-hop discovery links with edge metadata (exact-over-near preference), serialization, and singleton exclusion
- Payload scanner clean containers (including classic TIFF), appended archives/PDF/images, marker-like bytes in appended data, zero padding of any length, bounded tail-window offset accuracy, PE/ELF/private-key signatures, risk levels, bounded LSB statistics, metadata-only output, and missing-file handling
- Audit ledger sync/verify, chain-link and entry-hash checks, HMAC signature tampering, source-action edits, deleted actions, unanchored actions, wrong-key detection, key-file reuse, export snapshots, standalone offline snapshot verification (tampered entries/metadata, missing key without creating one, unreadable input), and status helper
- API endpoints for lineage (including link metadata), payload scan, and audit ledger sync/verify/export plus `/audit/verify-export`, including direct SQLite tamper detection
- Streamlit `AppTest` UI smoke test rendering Overview, Image Inspector, Image Lineage, Bulk Cleanup (plan), Settings (backup), and Audit Ledger (sync, export, and standalone snapshot verification) without exceptions

---

## 📊 Benchmarks

Run `python benchmark.py` for CPU performance numbers. Typical results on an
Intel i5-1235U:

| Benchmark | Result |
|-----------|--------|
| SHA-256 hashing | ~472 MB/s |
| Perceptual hashing | ~17 ms/image |
| ORB descriptors | ~24 ms/image |
| ORB matching | ~1 ms/pair |
| End-to-end scan | ~73 ms/image |
| Grad-CAM heatmap | ~100 ms/image |

---

## 📁 Project Structure

```
sentinel/
├── LICENSE
├── README.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── requirements.txt
├── run.py
├── train_ai.py
├── benchmark.py
├── demo.py
├── Dockerfile
├── docker-compose.yml
├── build_exe.py
├── sentinel.spec
├── .gitignore
├── sentinel.db           # created at runtime (SQLite)
├── quarantine/           # created at runtime
├── reports/              # created at runtime
├── .scan_state/          # created at runtime (resumable scan checkpoints)
├── .audit_key            # created at runtime (local HMAC key for audit ledger; git-ignored)
├── backups/database/     # created at runtime (verified SQLite backups)
├── app/
│   ├── main.py           # FastAPI app + REST endpoints
│   ├── config.py         # settings, paths, logging
│   ├── core/
│   │   ├── scanner.py
│   │   ├── image_loader.py
│   │   ├── file_manager.py
│   │   ├── watch.py          # filesystem watcher (watch mode)
│   │   ├── checkpoint.py     # resumable scan checkpoints
│   │   ├── http_utils.py     # JSON POST with retry/backoff
│   │   ├── notifications.py  # signed metadata-only webhooks
│   │   ├── metadata_sync.py  # metadata-only snapshot export/push
│   │   ├── search.py         # image search + unified evidence bundle
│   │   ├── lineage.py        # derivative family reconstruction (read-only)
│   │   ├── audit_ledger.py   # hash-chained, HMAC-signed audit ledger
│   │   └── backup.py         # verified SQLite backup/restore
│   ├── database/
│   │   ├── models.py
│   │   ├── database.py
│   │   └── repository.py
│   ├── duplicate_detection/
│   │   ├── exact_hash.py
│   │   ├── perceptual_hash.py
│   │   ├── feature_matching.py
│   │   ├── similarity_engine.py
│   │   └── diff_viewer.py
│   ├── ai_detection/
│   │   ├── dataset.py
│   │   ├── cifake.py
│   │   ├── download.py
│   │   ├── preprocessing.py
│   │   ├── classifier.py
│   │   ├── training.py
│   │   ├── inference.py
│   │   ├── evaluation.py
│   │   ├── explainability.py
│   │   ├── robustness.py
│   │   └── finetune.py       # user-driven fine-tuning + promotion
│   ├── forensics/
│   │   ├── metadata.py
│   │   ├── frequency_analysis.py
│   │   ├── noise_analysis.py
│   │   ├── forensic_engine.py
│   │   ├── payload_scan.py   # container / hidden-payload scanner
│   │   └── tamper_detection.py
│   ├── management/
│   │   ├── recommendations.py
│   │   ├── quarantine.py
│   │   ├── bulk.py           # quarantine-only bulk cleanup planner/executor
│   │   └── deletion.py
│   ├── reports/
│   │   └── pdf_report.py
│   └── ui/
│       ├── common.py
│       ├── dashboard.py
│       ├── scan_page.py
│       ├── duplicate_page.py
│       ├── ai_detection_page.py
│       ├── forensic_page.py
│       ├── inspector_page.py  # searchable image inspector + evidence tabs
│       ├── lineage_page.py    # derivative family tree UI
│       ├── finetune_page.py
│       ├── automation_page.py
│       ├── cleanup_page.py    # bulk cleanup plan/execute UI
│       ├── audit_page.py      # audit ledger sync/verify/export UI
│       ├── reports_page.py
│       └── settings_page.py   # paths, quarantine, backup & restore
├── models/               # trained AI models (runtime)
├── datasets/             # training datasets (runtime)
├── tests/
│   ├── test_exact_duplicate.py
│   ├── test_near_duplicate.py
│   ├── test_ai_dataset.py
│   ├── test_ai_classifier.py
│   ├── test_ai_evaluation.py
│   ├── test_forensics_metadata.py
│   ├── test_forensics_frequency_noise.py
│   ├── test_forensic_engine.py
│   ├── test_management_recommendations.py
│   ├── test_management_quarantine.py
│   ├── test_management_deletion.py
│   ├── test_cifake.py
│   ├── test_robustness.py
│   ├── test_download.py
│   ├── test_watch.py
│   ├── test_diff_viewer.py
│   ├── test_tamper_detection.py
│   ├── test_checkpoint.py
│   ├── test_notifications.py
│   ├── test_metadata_sync.py
│   ├── test_finetune.py
│   ├── test_repository_upsert.py
│   ├── test_api_scan.py
│   ├── test_search.py
│   ├── test_bulk_cleanup.py
│   ├── test_backup.py
│   ├── test_lineage.py
│   ├── test_payload_scan.py
│   ├── test_audit_ledger.py
│   ├── test_api_workflow.py
│   ├── test_novel_features_api.py
│   └── test_ui_smoke.py
├── sample_images/
└── ...
```

---

## 🗺️ Roadmap

- [x] Milestone 1 — Project foundation
- [x] Milestone 2 — Exact & near-duplicate detection
- [x] Milestone 5 — AI-generated image detection (baseline)
- [x] Milestone 6 — Image forensics (metadata, FFT/DCT, noise)
- [x] Milestone 7 — Streamlit dashboard UI
- [x] Milestone 8 — Image management (recommendations, quarantine, safe deletion)
- [x] Milestone 9 — Reports (CSV, JSON, PDF)
- [x] Milestone 10 — Final validation, benchmarking, documentation, demonstration
- [x] CI — GitHub Actions workflow (`.github/workflows/test.yml`)
- [x] Docker — `Dockerfile` + `docker-compose.yml`
- [x] Grad-CAM — Explainability heatmaps for AI detection (`app/ai_detection/explainability.py`)
- [x] CIFAKE integration — Real dataset loader with generator metadata (`app/ai_detection/cifake.py`)
- [x] Cross-generator evaluation — Train on held-out generators, test on unseen ones
- [x] Robustness battery — Transformation testing (crop, JPEG, resize, screenshot, colour, blur, grayscale)
- [x] CIFAKE download — Automated download, extraction, and reorganization (`app/ai_detection/download.py`)
- [x] Windows executable — PyInstaller spec + build script (`sentinel.spec`, `build_exe.py`)
- [x] Release CI — GitHub Actions builds `.exe` on version tags (`.github/workflows/release.yml`)
- [x] Watch mode — Real-time folder monitoring with auto-scan (`app/core/watch.py`)
- [x] Diff viewer — Pixel-level difference visualization for near-duplicates (`app/duplicate_detection/diff_viewer.py`)
- [x] Metadata tampering — EXIF tampering detection with risk scoring (`app/forensics/tamper_detection.py`)
- [x] Fine-tuning UI — Train on user-labelled images with promotion + backup (`app/ai_detection/finetune.py`, `app/ui/finetune_page.py`)
- [x] Resumable scans — Atomic checkpoints, resume support, idempotent rescans (`app/core/checkpoint.py`)
- [x] Webhooks — Opt-in signed metadata-only events with retry/backoff (`app/core/notifications.py`)
- [x] Metadata sync — Opt-in pixels-free inventory export/push (`app/core/metadata_sync.py`)
- [x] Automation page - Watch mode, webhook testing, metadata sync UI (`app/ui/automation_page.py`)
- [x] Image Inspector - Searchable index with unified AI/forensic/duplicate/tamper/audit evidence (`app/core/search.py`, `app/ui/inspector_page.py`)
- [x] Bulk Cleanup - Dry-run quarantine-only planner with keeper protection and confirmed execution (`app/management/bulk.py`, `app/ui/cleanup_page.py`)
- [x] Backup & Restore - Checksummed SQLite backups, verified restore with pre-restore safety backup (`app/core/backup.py`, Settings page, `/backups` API)
- [x] Image Lineage - Derivative family reconstruction with canonical reference, depth, and relative scaling/crop/format/encoding signals (`app/core/lineage.py`, `app/ui/lineage_page.py`, `/lineage` API)
- [x] Hidden Payload Scanner - Read-only container anomaly scan for appended data, embedded signatures, and informational LSB statistics (`app/forensics/payload_scan.py`, Forensics page, `/forensics/payload` API)
- [x] Audit Ledger - Hash-chained, HMAC-signed ledger over user actions with sync, verification, tamper detection, and JSON export (`app/core/audit_ledger.py`, `app/ui/audit_page.py`, `/audit` API)

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for
details on how to submit bugs, propose features, and send pull requests.

All contributors are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

---

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/), [FastAPI](https://fastapi.tiangolo.com/),
  [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/),
  [Pillow](https://python-pillow.org/), [ImageHash](https://github.com/JohannesBuchner/imagehash),
  [SQLAlchemy](https://www.sqlalchemy.org/), [scikit-learn](https://scikit-learn.org/),
  [ReportLab](https://www.reportlab.com/), and [FAISS](https://github.com/facebookresearch/faiss).
- Dataset guidance: CIFAKE and related real-vs-synthetic image collections
  (verify licences before use).
