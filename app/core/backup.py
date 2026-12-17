"""Verified SQLite database backup and restore.

Sentinel stores all index data (never image binaries) in a single SQLite
database. This module provides:

* **Atomic backups** via the SQLite online backup API, so a backup is a
  consistent snapshot even while the app is running.
* **Checksums + integrity checks** for every backup, stored in a JSON sidecar.
* **Verified restore** that refuses to touch the live database unless the
  backup passes both checks, and always creates a pre-restore safety backup.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..config import BACKUP_DIR, DATABASE_PATH

_LABEL_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


class BackupError(RuntimeError):
    """Raised when a backup or restore cannot be performed safely."""


@dataclass
class BackupInfo:
    """Metadata and verification state for one backup file."""

    path: Path
    size_bytes: int
    checksum: str
    created_at: datetime
    integrity_ok: bool
    checksum_ok: bool
    error: Optional[str] = None

    @property
    def verified(self) -> bool:
        return self.integrity_ok and self.checksum_ok and self.error is None

    def as_dict(self) -> dict:
        return {
            "name": self.path.name,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "created_at": self.created_at.isoformat(),
            "integrity_ok": self.integrity_ok,
            "checksum_ok": self.checksum_ok,
            "verified": self.verified,
            "error": self.error,
        }


@dataclass
class RestoreResult:
    """Outcome of a verified restore operation."""

    success: bool
    restored_from: Path
    safety_backup: Optional[BackupInfo]
    message: str

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "restored_from": str(self.restored_from),
            "safety_backup": (
                self.safety_backup.as_dict() if self.safety_backup else None
            ),
            "message": self.message,
        }


class DatabaseBackupManager:
    """Create, verify, list, and restore SQLite database backups."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        backup_dir: Path | str | None = None,
    ):
        self.db_path = Path(db_path) if db_path is not None else Path(DATABASE_PATH)
        self.backup_dir = (
            Path(backup_dir) if backup_dir is not None else Path(BACKUP_DIR)
        )
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _integrity_check(path: Path) -> bool:
        try:
            connection = sqlite3.connect(str(path))
            try:
                row = connection.execute("PRAGMA integrity_check").fetchone()
                return bool(row and str(row[0]).lower() == "ok")
            finally:
                connection.close()
        except sqlite3.DatabaseError:
            return False

    @staticmethod
    def _copy_database(source: Path, target: Path) -> None:
        """Copy a SQLite database using the online backup API."""
        source_conn = sqlite3.connect(str(source))
        target_conn = sqlite3.connect(str(target))
        try:
            with target_conn:
                source_conn.backup(target_conn)
        finally:
            target_conn.close()
            source_conn.close()

    def _sidecar_path(self, backup_path: Path) -> Path:
        return backup_path.with_name(backup_path.name + ".json")

    def _write_sidecar(self, info: BackupInfo) -> None:
        payload = {
            "checksum": info.checksum,
            "size_bytes": info.size_bytes,
            "created_at": info.created_at.isoformat(),
            "source_database": str(self.db_path),
        }
        self._sidecar_path(info.path).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def _read_sidecar(self, backup_path: Path) -> Optional[dict]:
        sidecar = self._sidecar_path(backup_path)
        if not sidecar.exists():
            return None
        try:
            return json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    # ---- create / verify / list ------------------------------------------
    def create_backup(self, label: Optional[str] = None) -> BackupInfo:
        """Create a consistent, checksummed backup of the live database."""
        if not self.db_path.exists():
            raise BackupError(f"Database not found: {self.db_path}")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        suffix = ""
        if label:
            safe = _LABEL_SAFE.sub("-", str(label)).strip("-")[:40]
            if safe:
                suffix = f"-{safe}"
        target = self.backup_dir / f"sentinel-{stamp}{suffix}.db"

        try:
            self._copy_database(self.db_path, target)
        except (sqlite3.DatabaseError, OSError) as exc:
            raise BackupError(f"Backup failed: {exc}") from exc

        checksum = self._sha256(target)
        integrity_ok = self._integrity_check(target)
        info = BackupInfo(
            path=target,
            size_bytes=target.stat().st_size,
            checksum=checksum,
            created_at=datetime.now(timezone.utc),
            integrity_ok=integrity_ok,
            checksum_ok=True,
            error=None if integrity_ok else "SQLite integrity check failed",
        )
        self._write_sidecar(info)
        if not info.verified:
            raise BackupError(f"Backup verification failed: {info.error}")
        return info

    def verify_backup(self, path: Path | str) -> BackupInfo:
        """Re-hash and integrity-check an existing backup."""
        backup_path = Path(path)
        if not backup_path.exists():
            return BackupInfo(
                path=backup_path,
                size_bytes=0,
                checksum="",
                created_at=datetime.now(timezone.utc),
                integrity_ok=False,
                checksum_ok=False,
                error="Backup not found",
            )

        stat = backup_path.stat()
        created_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        checksum = self._sha256(backup_path)
        integrity_ok = self._integrity_check(backup_path)

        sidecar = self._read_sidecar(backup_path)
        checksum_ok = True
        error: Optional[str] = None
        if sidecar is not None:
            expected = sidecar.get("checksum")
            checksum_ok = bool(expected) and expected == checksum
            if not checksum_ok:
                error = "Checksum mismatch: backup may be corrupted or modified"
        if not integrity_ok:
            error = error or "SQLite integrity check failed"

        return BackupInfo(
            path=backup_path,
            size_bytes=stat.st_size,
            checksum=checksum,
            created_at=created_at,
            integrity_ok=integrity_ok,
            checksum_ok=checksum_ok,
            error=error,
        )

    def list_backups(self) -> list[BackupInfo]:
        """Return all backups, newest first, each verified on read."""
        paths = sorted(
            self.backup_dir.glob("*.db"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [self.verify_backup(path) for path in paths]

    # ---- restore / delete -------------------------------------------------
    def restore_backup(
        self, path: Path | str, *, confirm: bool = False
    ) -> RestoreResult:
        """Restore the live database from a verified backup.

        A pre-restore safety backup is always created first, so a restore is
        itself reversible. Requires ``confirm=True``.
        """
        if not confirm:
            raise PermissionError("Restoring a backup requires confirm=True")

        backup_path = Path(path)
        info = self.verify_backup(backup_path)
        if not info.verified:
            raise BackupError(
                f"Backup failed verification and was not restored: {info.error}"
            )

        safety: Optional[BackupInfo] = None
        if self.db_path.exists():
            safety = self.create_backup(label="pre-restore")

        try:
            self._copy_database(backup_path, self.db_path)
        except (sqlite3.DatabaseError, OSError) as exc:
            raise BackupError(f"Restore failed: {exc}") from exc

        if not self._integrity_check(self.db_path):
            raise BackupError(
                "Restored database failed its integrity check. "
                "Use the pre-restore safety backup to recover."
            )

        return RestoreResult(
            success=True,
            restored_from=backup_path,
            safety_backup=safety,
            message=f"Restored database from {backup_path.name}",
        )

    def delete_backup(self, path: Path | str) -> bool:
        """Delete a backup file and its checksum sidecar."""
        backup_path = Path(path)
        removed = False
        if backup_path.exists():
            backup_path.unlink()
            removed = True
        sidecar = self._sidecar_path(backup_path)
        if sidecar.exists():
            sidecar.unlink()
        return removed
