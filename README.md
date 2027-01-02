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
[![Tests: 238](https://img.shields.io/badge/Tests-238%20passing-brightgreen.svg)](tests/)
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
| **AI-Generated Detection** | Lightweight CNN (~0.5M params), explicit "uncertain" confidence band, AI probability, accuracy/precision/recall/F1/ROC-AUC metrics, Grad-CAM explainability heatmaps |
| **Batch AI Classification** | Resumable local-model classification over every indexed image with persisted per-image outcomes, run history, coverage/label filters, and error isolation; skips unchanged file+model fingerprints unless forced, retries previous errors, and refuses to run when no trained model exists |
| **Smart Retention** | Per-group recommendation scoring (resolution, file size, metadata, sharpness) with human-readable explanations |
| **Safe Management** | Quarantine-by-default, explicit confirmation for permanent deletion, restore from quarantine, full audit logging |
| **Image Inspector** | Search indexed images by text, type, AI label/confidence, size, duplicates, corruption, review status, tag, or triage priority; save/load named searches; review one unified evidence bundle: review status/notes/tags, AI result, forensics, duplicates, metadata tampering, audit history |
| **Batch Forensic Triage** | Resumable batch run of the read-only forensic engine and payload/container scanner across every indexed image, persisted per-image results, and a manual-review queue ordered by advisory priority (`high`/`medium`/`low`/`none`/`error`); unchanged files are skipped unless forced |
| **Tags, Notes & Review Status** | Reversible per-image review status (`unreviewed`/`in_review`/`cleared`/`flagged`), free-text investigation note, normalized tags, and named saved searches; annotations never change AI labels, forensic scores, duplicate results, or files |
| **Duplicate Group Decisions** | Persist per-group `keep` (a chosen copy or all copies) or `dismiss` decisions keyed by group content SHA-256 so they survive rescans; Bulk Cleanup respects them and never touches an investigator-chosen keeper |
| **Verifiable Case Reports** | Export a JSON case report (plus CSV/PDF) covering duplicate groups and decisions, near pairs, current AI results and batch AI outcomes, lineage, triage, payload findings, annotations/tags, and audit-ledger state with an embedded SHA-256 integrity manifest and per-section hashes; verify offline by dict or file path |
| **Bulk Cleanup** | Dry-run plan for exact duplicates, near-duplicate copies, and corrupted files; protected keepers; honours keep/dismiss group decisions; quarantine-only execution with explicit confirmation and per-file audit entries |
| **Image Lineage** | Reconstructs derivative families from exact/near-duplicate links, chooses a canonical reference copy with a documented heuristic, reports per-member scaling, aspect/crop, format, encoding-density, and perceptual-distance observations, and lists shortest-hop discovery links with edge kind/method metadata |
| **Hidden Payload Scanner** | Read-only structural container scan for JPEG/PNG/GIF/classic TIFF (plus declared-length BMP/WebP) for bytes appended after the real trailer, embedded file signatures (archives, PDFs, images, executables, scripts, private keys), and informational LSB entropy/ones statistics |
| **Audit Ledger** | Hash-chained, HMAC-SHA256-signed ledger over `user_actions`; detects edits to anchored actions, ledger tampering, deleted source actions, and unanchored actions; portable JSON snapshot export with standalone offline chain/signature verification |
| **Backup & Restore** | SQLite online-API backups with SHA-256 sidecar checksums and integrity checks; verified restore refuses tampered backups and always creates a pre-restore safety backup |
| **Interactive Dashboard** | Dark-themed Streamlit UI with 15 sections: Overview, Scan Images, Image Inspector, Image Lineage, Exact Duplicates, Near Duplicates, AI Image Detection, Image Forensics, Forensic Triage, Bulk Cleanup, Fine-Tuning, Automation, Audit Ledger, Reports, Settings |
| **Fine-Tuning UI** | Train the detector on your own labelled images (real/ + fake/), class-balanced loss, validation metrics, one-click promotion with automatic backup |
| **Resumable Scans** | Atomic JSON checkpoints saved during indexing; interrupted scans resume without re-processing finished files; idempotent rescans |
| **Image Forensics** | EXIF/metadata extraction, tampering detection (editing software, timestamp inconsistencies, future dates), FFT/DCT frequency analysis, noise-residual analysis, composite anomaly score |
| **Diff Viewer** | On-demand pixel-level difference heatmap for near-duplicate pairs in the Near Duplicates page, with percent differing, mean absolute difference, structural-similarity proxy, and PNG download (`app/duplicate_detection/diff_viewer.py`) |
| **Watch Mode** | Real-time folder monitoring via filesystem events (watchdog) with debounce and batching, exposed in the Automation page |
| **Webhooks** | Opt-in metadata-only event notifications with HMAC-SHA256 signing, retries with exponential backoff, path redaction by default |
| **Metadata Sync** | Opt-in, pixels-free inventory snapshot to a local/network folder or HTTP endpoint, with SHA-256 checksums; image bytes are never uploaded |
| **Reports** | CSV, JSON, and PDF export of scan summaries, duplicate groups, near-duplicate pairs, and AI results, plus verifiable case-report JSON/CSV/PDF export and manifest verification |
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
│   ├── core/                # Scanner, image loader, file manager, watch mode, checkpoints, webhooks, metadata sync, search, review annotations, lineage, audit ledger, backups
│   ├── database/            # SQLAlchemy models, session, repository
│   ├── duplicate_detection/ # SHA-256, pHash/dHash/aHash, ORB, similarity engine, diff viewer
│   ├── ai_detection/        # Dataset, preprocessing, CNN, training, inference, batch classification, explainability, fine-tuning
│   ├── forensics/           # Metadata, FFT/DCT, noise, tamper detection, payload scanner, forensic engine, batch triage
│   ├── management/          # Recommendations, quarantine, safe deletion, decision-aware bulk cleanup planner
│   ├── reports/             # PDF report generation and verifiable case reports
│   └── ui/                  # Streamlit dashboard pages (15 sections)
├── train_ai.py              # CLI model training entrypoint
├── benchmark.py             # CPU performance benchmark
├── demo.py                  # End-to-end demonstration
└── tests/                   # 238 unit, API & UI tests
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

# Run the full test suite (238 tests)
python -m pytest tests/ -v

# Launch the Streamlit dashboard
python run.py
# Then open: http://127.0.0.1:8501

# Or launch the FastAPI backend only
python run.py --api --api-port 8000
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

The Streamlit dashboard provides 15 navigation sections:

| Section | Purpose |
|---------|---------|
| **Overview** | Summary cards: total images, exact groups, near-duplicate pairs, storage savings, AI classification counts |
| **Scan Images** | Select a folder, run the scan with progress bar, resume interrupted scans from checkpoints, view indexing and detection results |
| **Image Inspector** | Search indexed images by text, type, AI label/confidence, size, duplicates, corruption, review status, tag, or triage priority; save/load named searches; inspect one unified evidence bundle, edit review status/notes/tags, and quarantine a single file |
| **Image Lineage** | Derivative family trees reconstructed from duplicate links; canonical reference copy, depth, discovery links, and relative scaling/crop/format/encoding signals |
| **Exact Duplicates** | Side-by-side previews of byte-identical groups, primary-copy recommendation, quarantine/delete, and persistent keep/dismiss cleanup decisions |
| **Near Duplicates** | Visually similar pairs with similarity scores, matching method, Hamming distance, and an on-demand pixel-level visual diff (heatmap, metrics, PNG download) |
| **AI Image Detection** | Model status, resumable batch classification (coverage metrics, run/resume/force/limit controls, recent runs, error retry list), filterable results with AI probability, single-image inference with uncertain band, Grad-CAM heatmaps |
| **Image Forensics** | Per-image metadata, FFT/DCT frequency features, noise-residual analysis, composite anomaly score, and hidden-payload/container scan |
| **Forensic Triage** | Resumable batch triage over all indexed images with coverage/priority metrics, run/resume/force controls, recent run history, filterable review queue, and per-image forensic/payload details |
| **Bulk Cleanup** | Dry-run cleanup plan for exact/near duplicates and corrupted files; honours saved keep/dismiss decisions; quarantine-only execution after explicit confirmation |
| **Fine-Tuning** | Label-folder preview with class balance, CPU fine-tuning settings, validation metrics, promote-to-active with backup |
| **Automation** | Watch mode (folder monitoring), webhook test delivery, metadata-only sync preview/export/push |
| **Audit Ledger** | Sync and verify the hash-chained, signed ledger over management actions, inspect anchored entries, export JSON snapshots, and verify an exported snapshot offline |
| **Reports** | CSV, JSON, and PDF scan report generation, plus verifiable case report export (JSON/CSV/PDF) and offline manifest verification |
| **Settings** | Configuration paths, detection thresholds, quarantine file management, database backups and verified restore |

### Image Inspector workflow

1. Open **Image Inspector** and narrow the index with the search filters
   (name/path text, extension, AI label including `unclassified`, minimum
   confidence, size band, directory prefix, duplicates-only, corrupted-only,
   review status, tag, and triage priority including `untriaged`).
2. Sort by file name, size, extension, AI confidence, or indexing date, and
   page through results. Results show review status, tags, and triage
   priority alongside detection data.
3. Use **Saved searches** to name and store the current filter view, reload
   it later, or delete it. Saved filters round-trip (including sort settings)
   and are clamped when loaded so older or hand-edited entries cannot crash
   the page.
4. Pick an image to review its evidence tabs:
   - **Review & tags** — set `unreviewed` / `in_review` / `cleared` /
     `flagged`, edit an investigation note, and enter comma-separated tags.
     Annotations are reversible working notes and never change AI labels,
     forensic scores, duplicate results, or image files.
   - **AI detection** — label, confidence, AI probability (when stored),
     model version and explanation. An `uncertain` label is shown as
     inconclusive, never as proof.
   - **Forensics** — batch triage summary (when run), FFT/DCT energy ratios,
     noise-residual std, and compression estimate.
   - **Duplicates** — exact-duplicate group membership and near-duplicate
     pairs with similarity scores, method, and Hamming distance.
   - **Metadata & tampering** — live EXIF extraction, tampering signals and
     stored metadata fields.
   - **Audit history** — every management action recorded for the image.
5. To remove a single file, tick the confirmation checkbox and click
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

### Batch AI classification

**AI Image Detection** can classify a whole collection locally on CPU and
resume safely across interruptions:

- **Trained model required.** Batch classification loads the active local
  model (`models/ai_classifier.pt` by default). If no trained model exists the
  UI disables the action and `POST /ai/batch` returns HTTP 400; no labels are
  invented and no run is recorded.
- Each image gets a persisted `AIBatchResult` with label
  (`ai_generated` / `authentic` / `uncertain` / `error`), confidence, AI
  probability, model version, and file/model fingerprints. Successful
  predictions are also upserted into the current `AIDetectionResult` used by
  the Inspector, evidence bundle, search, dashboard, and reports. AI
  probability and source are stored in the result's `features_used` JSON.
- **Honest uncertainty and failures.** Predictions below the uncertainty
  threshold (default 60%) are stored as `uncertain` even if a predictor
  returns a binary label. A file that cannot be read or inferred becomes an
  `error` row with the failure message; it never becomes an authentic or
  AI-generated label, and no current AI result is written for it.
- **Resumable by file and model.** Each processed image and its fingerprints
  `(file_size_bytes, file_mtime_ns)` plus `(model_size_bytes, model_mtime_ns)`
  and model version are committed incrementally with the run row
  (`AIBatchRun`). Re-running skips unchanged files classified by the same
  model, retries previous `error` rows, and resumes an interrupted run with
  the remaining files. Updating or promoting a model automatically
  invalidates stale rows. `force=true` reclassifies everything; `limit` caps
  how many stale images one run processes; `image_ids` restricts the run to
  selected images.
- **One bad file never aborts the run.** Per-image failures are isolated and
  recorded; run history keeps the processed/skipped counts, per-label counts,
  timestamps, status (`completed` / `interrupted`), and error message.
- The page shows coverage metrics, run history, an error retry list, a
  filterable results table, and single-image inference with Grad-CAM. Batch
  AI labels depend only on image pixels and the local model — duplicate,
  lineage, forensic, payload, and triage findings never influence them. The UI
  runs the batch sequentially in the Streamlit process, so large collections
  can take time; rerunning resumes where it stopped.

### Batch forensic triage

**Forensic Triage** runs the read-only forensic engine and the read-only
payload/container scanner over every indexed image and builds a manual-review
queue:

- Each image gets one persisted `ForensicTriageResult` with **separate**
  forensic columns (level, composite, metadata/frequency/noise features) and
  payload columns (format, trailer offset, trailing bytes, signature counts,
  LSB statistics, errors). The two signal families are never merged into an
  authenticity score.
- `review_priority` is the highest of the independent forensic and payload
  levels (`high > medium > low > none`); `error` is recorded only when no
  signal could be computed at all, and a per-file exception is isolated so one
  bad file never aborts the batch.
- **Resumable:** results are committed incrementally together with the run
  row (`ForensicTriageRun`). A later run skips files whose size and mtime
  fingerprint are unchanged; `force=true` (or the UI checkbox) re-analyses
  everything, and `limit` caps how many stale images a single run processes.
- Priority orders manual review only. It is advisory supporting evidence, not
  a verdict or probability, and never feeds AI classification or duplicate
  detection.
- The page shows coverage metrics, priority counts, recent runs, a filterable
  review queue, and per-image forensic/payload details (signatures are
  metadata only — raw embedded bytes are never stored or shown).

### Review annotations, tags & duplicate decisions

- **Review status & notes** — per-image status (`unreviewed`, `in_review`,
  `cleared`, `flagged`), a free-text note, and normalized tags (trimmed,
  collapsed whitespace, lowercase, no `#`, at most 64 characters). Updating
  only one field leaves the others untouched; `cleared`/`flagged` stamp
  `reviewed_at`, other statuses clear it.
- **Saved searches** — named Inspector filter/sort combinations persisted in
  SQLite and reusable from the Inspector or the API.
- **Duplicate group decisions** — exact-duplicate groups can be marked
  **keep recommended**, **keep all copies**, or **dismiss** from the Exact
  Duplicates page. Decisions are keyed by the group content SHA-256 (not the
  group row id), so they survive rescans and group renumbering, and are
  reversible. Bulk Cleanup skips dismissed/keep-all groups, protects an
  investigator-chosen keeper in every scope, and otherwise uses the default
  recommendation. Annotations and decisions are not destructive actions and
  are not written to the audit ledger.

### Verifiable case reports

The **Reports** page and `/reports/case` build a JSON case report containing:

- Summary metrics, duplicate groups (with their persisted decisions), near
  duplicate pairs, current AI results (with AI probability when available),
  batch AI outcomes and coverage/error counts, lineage families, forensic
  triage rows, derived payload findings (metadata only, never raw bytes),
  image annotations/tags, audit-ledger verification plus entries, and a
  disclaimer. AI batch outcomes remain a separate section from triage and
  duplicate findings.
- A `manifest` with `algorithm: "sha256"`, a `content_sha256` over the
  canonical JSON of the report without the manifest, and per-section
  `section_hashes`.
- `verify_case_report` (and `/reports/case/verify`) recomputes the content
  hash and each section hash and reports content mismatch, mismatched,
  missing, or extra sections, plus manifest/report metadata mismatches.
  Verification accepts a parsed dict or a path to an exported JSON file and
  can be run offline.
- Export writes `case-report-<timestamp>.json` under `reports/` by default;
  CSV and PDF versions are available from the Reports page.

The manifest is a **self-check**, not a notarisation: anyone who can edit the
report can recompute the hashes. It detects accidental or unsophisticated
edits; use the audit-ledger snapshot and off-machine custody for stronger
integrity claims.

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
  Persisted group decisions override the default: `dismiss` or `keep all
  copies` skips the group, and `keep` with a chosen copy protects that copy
  and proposes only the others.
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
| `/duplicates/exact` | GET | List exact duplicate groups (each includes its persisted `decision`, if any) |
| `/duplicates/exact/{group_id}/decision` | PUT | Set an exact-group decision (`decision`: `keep` or `dismiss`, optional `keep_image_id`, `note`); keyed by group content SHA-256 so it survives rescans |
| `/duplicates/exact/{group_id}/decision` | DELETE | Clear a persisted exact-group decision |
| `/duplicates/near` | GET | List near-duplicate pairs |
| `/dashboard/summary` | GET | Aggregate dashboard metrics |
| `/images` | GET | List indexed images |
| `/images/search` | GET | Filtered, sorted, paginated search (`q`, `extension`, `ai_label`, `min_confidence`, `max_confidence`, `min_size`, `max_size`, `directory`, `corrupted_only`, `duplicates_only`, `review_status`, `tag`, `review_priority` including `untriaged`, `sort_by`, `descending`, `limit`, `offset`) |
| `/images/{image_id}/evidence` | GET | Unified evidence bundle for one image (current AI result including AI probability/`uncertain` when stored, forensics, triage, metadata, exact/near duplicates, review state/tags, audit trail) |
| `/ai/batch` | POST | Run/resume local batch AI classification (`force`, `limit`, optional `image_ids`); skips unchanged file+model fingerprints, retries error rows, commits incrementally; HTTP 400 when no trained model exists |
| `/ai/overview` | GET | Batch AI coverage, batch/current label counts, latest and recent runs |
| `/ai/results` | GET | Persisted batch AI results ordered for review (`ai_generated` first; optional `label`, `limit`, `offset`) |
| `/ai/runs` | GET | Recent batch AI run history (`limit`) |
| `/images/{image_id}/ai` | GET | Current AI result (label, confidence, AI probability, source) and last batch outcome for one image |
| `/images/{image_id}/review` | GET | Review status, note, tags, and timestamps for one image |
| `/images/{image_id}/review` | PUT | Update any subset of `review_status`, `note`, `tags` (omitted fields are unchanged; explicit `null`/`[]` clears) |
| `/review/status-counts` | GET | Counts per review status, including implicit `unreviewed` images and `total` |
| `/tags` | GET | Distinct normalized investigator tags across the index |
| `/searches/saved` | GET | List named saved Inspector searches |
| `/searches/saved` | POST | Create or update a saved search (`name`, `filters` dict incl. optional `sort_by`/`descending`) |
| `/searches/saved/{search_id}` | DELETE | Delete a saved search |
| `/forensics/triage` | POST | Run/resume batch forensic + payload triage (`force`, `limit`, optional `image_ids`); skips unchanged files and commits incrementally |
| `/forensics/triage/overview` | GET | Triage coverage, priority counts, payload-level counts, latest/recent runs |
| `/forensics/triage/results` | GET | Persisted triage results ordered by advisory review priority (`priority`, `limit`, `offset`) |
| `/forensics/triage/runs` | GET | Recent triage run history (`limit`) |
| `/images/{image_id}/triage` | GET | Persisted triage result for one image (or `triage: null`) |
| `/reports/case` | GET | Build the verifiable case report JSON with SHA-256 manifest and section hashes |
| `/reports/case/export` | POST | Write the case report JSON to disk (`path` optional; defaults under `reports/`) |
| `/reports/case/verify` | GET | Verify an exported case report file by `path` (manifest, content hash, section hashes) |
| `/reports/case/verify` | POST | Verify a case report by `path` or by posting the report dict as `report` |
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

# Batch forensic triage (run/resume, then inspect the queue)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/forensics/triage `
  -ContentType application/json -Body '{"force": false}'
Invoke-RestMethod http://127.0.0.1:8000/forensics/triage/overview
Invoke-RestMethod "http://127.0.0.1:8000/forensics/triage/results?priority=high"

# Batch AI classification (requires a trained local model; run/resume, inspect)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ai/batch `
  -ContentType application/json -Body '{"force": false}'
Invoke-RestMethod http://127.0.0.1:8000/ai/overview
Invoke-RestMethod "http://127.0.0.1:8000/ai/results?label=ai_generated"
Invoke-RestMethod http://127.0.0.1:8000/images/1/ai

# Review status, note, tags, and saved searches
Invoke-RestMethod -Method Put -Uri http://127.0.0.1:8000/images/1/review `
  -ContentType application/json `
  -Body '{"review_status": "flagged", "note": "check appended archive", "tags": ["payload", "needs-followup"]}'
Invoke-RestMethod "http://127.0.0.1:8000/images/search?review_status=flagged&tag=payload"
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/searches/saved `
  -ContentType application/json -Body '{"name": "Flagged payload", "filters": {"tag": "payload", "review_status": "flagged"}}'

# Exact-group cleanup decision: dismiss (skip) or keep a chosen copy
Invoke-RestMethod -Method Put -Uri http://127.0.0.1:8000/duplicates/exact/1/decision `
  -ContentType application/json -Body '{"decision": "dismiss"}'

# Verifiable case report: build, export, and verify offline
Invoke-RestMethod http://127.0.0.1:8000/reports/case
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/reports/case/export `
  -ContentType application/json -Body '{"path": "C:\\temp\\case-report.json"}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/reports/case/verify `
  -ContentType application/json -Body '{"path": "C:\\temp\\case-report.json"}'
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
- **Triage is advisory:** Batch forensic triage orders a manual-review queue.
  Its priority bucket is not an authenticity score or probability, forensic
  and payload signals stay independent, and triage never feeds AI labels or
  duplicate detection. Triage is read-only and stores metadata only.
- **Batch AI classification is honest by construction:** It runs only with a
  trained local model, labels low-confidence predictions `uncertain`, records
  unreadable or failed files as `error` (never as a label), and never invokes
  forensics, payload scans, lineage, triage, or duplicate findings when
  producing AI labels. Batch results are probabilistic and never a claim of
  100% certainty.
- **Annotations are reversible notes:** Review status, notes, tags, saved
  searches, and duplicate keep/dismiss decisions never modify image files,
  AI results, forensic scores, or duplicate detection. Decisions are honoured
  by Bulk Cleanup (dismissed/keep-all groups are skipped; a chosen keeper is
  protected).
- **Case-report manifests are self-checks:** The embedded SHA-256 manifest and
  section hashes detect edits to an exported report, but they are not a
  notarisation or signature by a trusted third party. Combine with audit
  ledger snapshots and off-machine custody when stronger guarantees matter.
- **No raw payload bytes:** Triage, case reports, and the payload scanner store
  and return offsets, lengths, labels, and statistics only — never the
  embedded payload content.
- **No false certainty:** AI detection results are probabilistic. Low
  confidence yields an "uncertain" label — never a forced guess. A failed or
  unreadable image is an explicit `error` in batch runs, not an AI label.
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
- **Triage priorities are heuristic buckets.** Forensic levels use fixed
  composite thresholds (`>= 0.50` high, `>= 0.25` medium, `> 0` low) and the
  payload level comes from the structural scanner's risk level; the review
  priority is the higher of the two. These thresholds are advisory triage
  aids, not calibrated probabilities, and real PNG/JPEG noise or metadata can
  place ordinary images in higher buckets. Re-run with `force=true` after
  updating scanners or files; unchanged files are skipped by fingerprint
  (size + mtime).
- **Case-report verification is offline and self-contained.** The manifest is
  computed over the report content and can be recomputed by anyone who edits
  the file; it catches accidental/unsophisticated tampering and integrity
  drift, not a determined forger. It does not prove when or by whom a report
  was produced.
- **Review annotations, saved searches, and duplicate decisions live in the
  local SQLite index.** They are covered by database backups, not by the audit
  ledger. Duplicate decisions are keyed by group content SHA-256, so a changed
  file constitutes a new group and will not inherit the old decision.
- **Batch AI classification needs a trained model and is sequential.** No
  checkpoint is bundled, so the batch refuses to run until one is trained or
  fine-tuned and promoted. The UI processes images one at a time on CPU, which
  is deliberate for memory use but slow on very large collections; rerunning
  resumes automatically. Only unchanged files classified by the same model
  fingerprint are skipped, error rows are retried on every run, and
  `force=true` is required after upgrading preprocessing or model code without
  changing the checkpoint file.
- **Docker image layout.** The app imports itself as the `sentinel` package, so
  the container keeps the repository at `/workspace/sentinel` with
  `PYTHONPATH=/workspace`; the compose volume mounts target that path. The
  dashboard runs via `python run.py --host 0.0.0.0 --port 8501`.

---

## 🧪 Testing

```powershell
python -m pytest tests/ -v
```

**238 tests** covering:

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
- Batch forensic triage: priority combination and error fallback, separate forensic/payload fields, metadata-only payload output, resumable unchanged-file skipping, `force` and `limit`, incremental commits with simulated interruption/resume, and per-file error isolation
- Batch AI classification: uncertainty-band enforcement, AI probability and `features_used` persistence, upserting the current AI result without duplicates, resumable skipping by file and model fingerprints, `force`/`limit`/`image_ids`, simulated interruption/resume, retrying previous errors, per-file error isolation with no label written, model-unavailable refusal before any run row, overview/run serialisation, and no image bytes stored
- AI batch API endpoints (`/ai/batch`, `/ai/overview`, `/ai/results`, `/ai/runs`, `/images/{id}/ai`): run/resume, filters and ordering, model-missing HTTP 400, evidence/search integration, and case-report/export/verify inclusion of batch outcomes
- Review annotations: status/note/tag normalization and validation, subset updates, `reviewed_at` stamping, status counts, tag listing, search/evidence filters (`review_status`, `tag`, `review_priority`), and saved-search round-trip/clamping
- Duplicate group decisions: dismiss/keep recommendations honoured by Bulk Cleanup, chosen-keeper protection, validation errors, clearing decisions, and survival across a group rebuild/rescan (keyed by content SHA-256)
- Verifiable case reports: manifest content and section hashes, tampered content/section/extra-section/missing-manifest detection, JSON/CSV/PDF export, offline file verification, and no raw payload bytes in any output
- Packaging configuration checks: Dockerfile `CMD` uses real `run.py` flags and importable layout, compose volumes match the image workdir, PyInstaller spec paths/`PYZ` arguments, README examples use real flags, `run.py --help` without `PYTHONPATH`, and release workflow verification
- Streamlit `AppTest` UI smoke tests rendering Overview, Image Inspector (review/note/tag save and saved-search load), Image Lineage, Exact Duplicates (keep-all decision), Near Duplicates (on-demand visual diff), AI Image Detection (batch run, results, single-image inference save, AI probability), Bulk Cleanup (plan), Settings (backup), Audit Ledger (sync, export, and standalone snapshot verification), Forensic Triage (batch run), and Reports (case report export and verification) without exceptions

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
│   │   ├── review.py         # review status, notes, tags, saved searches, duplicate decisions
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
│   │   ├── batch.py           # resumable batch AI classification + run history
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
│   │   ├── triage.py         # resumable batch forensic + payload triage
│   │   └── tamper_detection.py
│   ├── management/
│   │   ├── recommendations.py
│   │   ├── quarantine.py
│   │   ├── bulk.py           # quarantine-only bulk cleanup planner/executor
│   │   └── deletion.py
│   ├── reports/
│   │   ├── case_report.py    # verifiable case report build/export/verify
│   │   └── pdf_report.py     # scan + case report PDF generation
│   └── ui/
│       ├── common.py
│       ├── dashboard.py
│       ├── scan_page.py
│       ├── duplicate_page.py
│       ├── ai_detection_page.py
│       ├── forensic_page.py
│       ├── triage_page.py     # batch forensic triage queue UI
│       ├── inspector_page.py  # search, saved searches, review/tags + evidence tabs
│       ├── lineage_page.py    # derivative family tree UI
│       ├── finetune_page.py
│       ├── automation_page.py
│       ├── cleanup_page.py    # bulk cleanup plan/execute UI
│       ├── audit_page.py      # audit ledger sync/verify/export UI
│       ├── reports_page.py    # scan + verifiable case report UI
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
│   ├── test_triage.py            # batch triage runner/serialisation
│   ├── test_review_and_reports.py # annotations, decisions, case reports
│   ├── test_triage_review_api.py # triage/review/decision/case-report API
│   ├── test_ai_batch.py          # batch AI runner/resume/serialisation
│   ├── test_ai_batch_api.py      # AI batch + evidence/report API
│   ├── test_packaging.py         # Dockerfile/spec/README/release checks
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
- [x] Batch Forensic Triage - Resumable batch forensic + payload triage over all indexed images with a priority review queue (`app/forensics/triage.py`, `app/ui/triage_page.py`, `/forensics/triage` API)
- [x] Tags, Notes, Saved Searches & Review Status - Reversible investigator annotations with filters and named saved searches (`app/core/review.py`, Inspector page, `/images/{id}/review`, `/searches/saved` API)
- [x] Duplicate Group Decisions - Persistent keep/dismiss decisions keyed by group content SHA-256, honoured by Bulk Cleanup (`app/core/review.py`, Exact Duplicates page, `/duplicates/exact/{id}/decision` API)
- [x] Verifiable Case Reports - SHA-256 manifest over full case content with per-section hashes and offline verification, exported as JSON/CSV/PDF (`app/reports/case_report.py`, Reports page, `/reports/case` API)
- [x] Packaging Fixes - Working Docker `CMD`/importable layout, corrected PyInstaller spec paths/`PYZ`, accurate launcher docs, and release-workflow executable verification (`Dockerfile`, `sentinel.spec`, `run.py`, `tests/test_packaging.py`)
- [x] Resumable Batch AI Classification - Local-model batch classification over indexed images with persisted outcomes, run history, file+model fingerprint skipping, `force`/`limit`/`image_ids`, error retry, and API/UI/case-report integration (`app/ai_detection/batch.py`, AI Image Detection page, `/ai` API)
- [x] Near-Duplicate Visual Diff - On-demand pixel-level difference heatmap with pixel-diff percent, mean absolute difference, structural-similarity proxy, and PNG download on the Near Duplicates page (`app/ui/duplicate_page.py`)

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
