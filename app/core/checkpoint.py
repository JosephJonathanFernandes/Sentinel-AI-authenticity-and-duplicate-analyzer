"""Resumable scan checkpoints.

Large collections (100k+ images) can take a long time to index.  If the app
is closed, the machine reboots, or a scan fails halfway through, the user
should be able to continue where they left off instead of starting over.

A :class:`ScanCheckpoint` is a small JSON document stored under
``.scan_state/``.  It records which files have already been processed for a
given directory.  Checkpoints contain **paths only** — never image bytes.

Design notes
------------
* Writes are atomic (temporary file + ``os.replace``) so a crash mid-write
  cannot corrupt an existing checkpoint.
* Paths are normalised with :func:`os.path.normcase` / ``abspath`` before
  being stored, so ``C:\\Pics\\A.JPG`` and ``c:\\pics\\a.jpg`` are treated as
  the same file on Windows.
* Completed checkpoints are retained for auditing but are never offered as
  resumable.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from ..config import SCAN_STATE_DIR

CHECKPOINT_VERSION = 1

# Only these characters are allowed in a scan id used as a file name.
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_path(path: Path | str) -> str:
    """Return a case-normalised absolute path used as the checkpoint key."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


@dataclass
class ScanCheckpoint:
    """Progress of one scan, persisted between runs."""

    scan_id: str
    directory: str
    created_at: str = field(default_factory=_utcnow_iso)
    updated_at: str = field(default_factory=_utcnow_iso)
    total: int = 0
    processed_paths: set[str] = field(default_factory=set)
    valid_images: int = 0
    status: str = "running"  # running | completed | interrupted | failed
    version: int = CHECKPOINT_VERSION

    # ---- progress helpers -------------------------------------------------
    @property
    def processed_count(self) -> int:
        return len(self.processed_paths)

    @property
    def progress_fraction(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(len(self.processed_paths) / self.total, 1.0)

    @property
    def resumable(self) -> bool:
        return self.status in {"running", "interrupted"}

    def is_processed(self, path: Path | str) -> bool:
        return _normalise_path(path) in self.processed_paths

    def mark_processed(self, path: Path | str) -> None:
        """Record a path as processed (idempotent)."""
        self.processed_paths.add(_normalise_path(path))

    def mark_many_processed(self, paths: Iterable[Path | str]) -> None:
        for path in paths:
            self.mark_processed(path)

    # ---- serialisation ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "scan_id": self.scan_id,
            "directory": self.directory,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "total": self.total,
            "processed_paths": sorted(self.processed_paths),
            "valid_images": self.valid_images,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScanCheckpoint":
        if not isinstance(data, dict):
            raise ValueError("Checkpoint data must be a JSON object")
        scan_id = str(data["scan_id"])
        directory = str(data["directory"])
        processed = data.get("processed_paths", [])
        if not isinstance(processed, list):
            processed = []
        return cls(
            scan_id=scan_id,
            directory=directory,
            created_at=str(data.get("created_at") or _utcnow_iso()),
            updated_at=str(data.get("updated_at") or _utcnow_iso()),
            total=int(data.get("total") or 0),
            processed_paths={str(p) for p in processed},
            valid_images=int(data.get("valid_images") or 0),
            status=str(data.get("status") or "running"),
            version=int(data.get("version") or CHECKPOINT_VERSION),
        )


class CheckpointStore:
    """Filesystem-backed store for :class:`ScanCheckpoint` documents."""

    def __init__(self, base_dir: Path | str | None = None):
        self.base_dir = Path(base_dir) if base_dir is not None else Path(SCAN_STATE_DIR)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ---- paths ------------------------------------------------------------
    def path_for(self, scan_id: str) -> Path:
        safe = _SAFE_ID.sub("_", str(scan_id))[:128] or uuid.uuid4().hex
        # Collapse dot runs so a hostile id can never look like traversal.
        safe = safe.replace("..", "__")
        return self.base_dir / f"{safe}.json"

    # ---- CRUD -------------------------------------------------------------
    def save(self, checkpoint: ScanCheckpoint) -> Path:
        """Atomically persist ``checkpoint`` and return the file path."""
        checkpoint.updated_at = _utcnow_iso()
        path = self.path_for(checkpoint.scan_id)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(checkpoint.to_dict(), indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return path

    def load(self, scan_id: str) -> Optional[ScanCheckpoint]:
        """Load a checkpoint by id, returning ``None`` when absent/corrupt."""
        path = self.path_for(scan_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return ScanCheckpoint.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError):
            # Corrupt checkpoints must never crash a scan; move them aside so
            # the user can inspect them if desired.
            try:
                path.replace(path.with_suffix(".json.corrupt"))
            except OSError:
                pass
            return None

    def delete(self, scan_id: str) -> bool:
        path = self.path_for(scan_id)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False

    def list_checkpoints(self) -> list[ScanCheckpoint]:
        """Return all readable checkpoints, newest first."""
        items: list[ScanCheckpoint] = []
        for path in self.base_dir.glob("*.json"):
            checkpoint = self.load(path.stem)
            if checkpoint is not None:
                items.append(checkpoint)
        items.sort(key=lambda c: c.updated_at, reverse=True)
        return items

    # ---- lookups ----------------------------------------------------------
    def find_resumable(self, directory: Path | str) -> Optional[ScanCheckpoint]:
        """Return the newest unfinished checkpoint for ``directory``."""
        target = _normalise_path(directory)
        candidates = [
            c
            for c in self.list_checkpoints()
            if c.resumable and _normalise_path(c.directory) == target
        ]
        return candidates[0] if candidates else None

    def cleanup_completed(self, keep: int = 5) -> int:
        """Delete old completed checkpoints, keeping the newest ``keep``.

        Returns the number of files removed.
        """
        completed = [c for c in self.list_checkpoints() if c.status == "completed"]
        removed = 0
        for checkpoint in completed[keep:]:
            if self.delete(checkpoint.scan_id):
                removed += 1
        return removed


def new_checkpoint(directory: Path | str, scan_id: str | None = None) -> ScanCheckpoint:
    """Create a fresh checkpoint for ``directory``."""
    return ScanCheckpoint(
        scan_id=scan_id or uuid.uuid4().hex,
        directory=str(Path(directory)),
    )
