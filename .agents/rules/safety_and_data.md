---
trigger: glob
globs: "app/core/**, app/management/**, app/database/**, app/config.py"
description: "Domain checks for Sentinel persistence, quarantine/cleanup, backup/restore, audit-ledger, and automation code."
---

# Safety and data checks

Apply the safety invariants in `AGENTS.md`; these are the implementation-specific checks for these paths:

- Destructive paths must use the existing confirmation gates (`confirm=True`) and record `user_actions`; bulk cleanup keeps keeper protection and a dry-run plan before execution.
- `app/config.py` resolves paths from the repo root (`DATABASE_PATH`, `QUARANTINE_DIR`, `BACKUP_DIR`, `SCAN_STATE_DIR`, `AUDIT_KEY_PATH`). Keep them monkeypatchable and never hardcode runtime paths elsewhere.
- SQLAlchemy model changes must tolerate existing `sentinel.db` files because `init_db` only calls `Base.metadata.create_all`; there is no migration step. Call out breaking schema changes explicitly.
- Backup/restore code in `app/core/backup.py` must preserve checksum sidecars, integrity verification, and the pre-restore safety backup. Audit code in `app/core/audit_ledger.py` must preserve hash-chain/HMAC verification and report tampered, deleted, or unanchored actions instead of hiding them.
- Webhooks (`app/core/notifications.py`) and metadata sync (`app/core/metadata_sync.py`) stay opt-in and metadata-only; never add image-byte payloads. Checkpoints (`app/core/checkpoint.py`) stay atomic and resumable.
- Never log or commit `.audit_key` or `SENTINEL_AUDIT_KEY`.
