"""Tamper-evident audit ledger built on top of ``user_actions``.

Every logged user action (quarantine, bulk cleanup, restore, delete, …) is
copied into an append-only ledger where each entry contains:

* a **sequence number** and the **previous entry hash** (hash chain), and
* an **HMAC-SHA256 signature** over a canonical JSON snapshot of the action.

Verification recomputes both the hashes and signatures and compares each
ledger snapshot with the current ``user_actions`` row.  This detects:

* edits to a logged ``user_actions`` row after it was anchored,
* edits to a ledger entry (hash or signature mismatch),
* deleted source actions (the ledger entry survives and reports a gap),
* new actions that have not been anchored yet.

Honest limitations
------------------

* The HMAC key lives on the same machine (``.audit_key`` or the
  ``SENTINEL_AUDIT_KEY`` environment variable).  This is a local integrity
  aid, **not** a hardware-backed signature: an attacker who can rewrite both
  the database and the key file can forge a fresh chain.
* Exporting a ledger to JSON is a snapshot, not a notarisation.  Store the
  export somewhere outside the machine if stronger guarantees are needed.
* The ledger records management actions only; it does not store image bytes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from ..config import AUDIT_KEY_PATH
from ..database import models, repository as repo

GENESIS_HASH = "0" * 64


# ---------------------------------------------------------------------------
# Canonical serialisation
# ---------------------------------------------------------------------------
def _iso(value) -> Optional[str]:
    if value is None:
        return None
    try:
        return value.isoformat()
    except AttributeError:
        return str(value)


def _canonical_values(
    *,
    sequence: int,
    action_id: int,
    action_type: str,
    image_id: Optional[int],
    source_path: Optional[str],
    destination_path: Optional[str],
    details: Optional[str],
    action_created_at: Optional[str],
    prev_hash: str,
) -> str:
    payload = {
        "sequence": int(sequence),
        "action_id": int(action_id),
        "action_type": action_type,
        "image_id": image_id,
        "source_path": source_path,
        "destination_path": destination_path,
        "details": details,
        "action_created_at": action_created_at,
        "prev_hash": prev_hash,
    }
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _canonical_action(action: models.UserAction, sequence: int, prev_hash: str) -> str:
    return _canonical_values(
        sequence=sequence,
        action_id=action.id,
        action_type=action.action_type,
        image_id=action.image_id,
        source_path=action.source_path,
        destination_path=action.destination_path,
        details=action.details,
        action_created_at=_iso(action.created_at),
        prev_hash=prev_hash,
    )


def _canonical_entry(entry: models.AuditLedgerEntry) -> str:
    return _canonical_values(
        sequence=entry.sequence,
        action_id=entry.action_id,
        action_type=entry.action_type,
        image_id=entry.image_id,
        source_path=entry.source_path,
        destination_path=entry.destination_path,
        details=entry.details,
        action_created_at=entry.action_created_at,
        prev_hash=entry.prev_hash,
    )


def _digest(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sign(secret: bytes, canonical: str) -> str:
    return hmac.new(secret, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def _action_snapshot(action: models.UserAction) -> dict:
    return {
        "action_type": action.action_type,
        "image_id": action.image_id,
        "source_path": action.source_path,
        "destination_path": action.destination_path,
        "details": action.details,
        "action_created_at": _iso(action.created_at),
    }


def _entry_snapshot(entry: models.AuditLedgerEntry) -> dict:
    return {
        "action_type": entry.action_type,
        "image_id": entry.image_id,
        "source_path": entry.source_path,
        "destination_path": entry.destination_path,
        "details": entry.details,
        "action_created_at": entry.action_created_at,
    }


def _resolve_secret(
    secret: Optional[bytes], key_path: Optional[Path] = None
) -> bytes:
    """Resolve the signing key from argument, environment, or local key file."""
    if secret is not None:
        return bytes(secret)
    env_value = os.environ.get("SENTINEL_AUDIT_KEY")
    if env_value:
        return env_value.encode("utf-8")
    path = Path(key_path) if key_path is not None else AUDIT_KEY_PATH
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_bytes(32)
    path.write_bytes(value)
    try:
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - best effort on Windows
        pass
    return value


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class LedgerSyncResult:
    appended: int
    total_entries: int
    last_hash: str

    def as_dict(self) -> dict:
        return {
            "appended": self.appended,
            "total_entries": self.total_entries,
            "last_hash": self.last_hash,
        }


@dataclass
class LedgerVerification:
    """Result of verifying the ledger against the current action table."""

    chain_valid: bool = True
    signatures_valid: bool = True
    source_intact: bool = True
    complete: bool = True
    entries_checked: int = 0
    actions_checked: int = 0
    last_hash: str = GENESIS_HASH
    problems: list[str] = field(default_factory=list)
    unanchored_action_ids: list[int] = field(default_factory=list)
    missing_action_ids: list[int] = field(default_factory=list)
    tampered_action_ids: list[int] = field(default_factory=list)
    invalid_signature_sequences: list[int] = field(default_factory=list)
    hash_mismatch_sequences: list[int] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when anchored entries and their source rows are intact.

        Newly logged actions that have not been anchored yet do not make the
        ledger invalid; they make it incomplete (``complete`` is False).
        """
        return (
            self.chain_valid
            and self.signatures_valid
            and self.source_intact
            and not self.missing_action_ids
        )

    @property
    def status(self) -> str:
        if not self.valid:
            return "invalid"
        if not self.complete:
            return "needs_sync"
        return "verified"

    def as_dict(self) -> dict:
        return {
            "valid": self.valid,
            "status": self.status,
            "chain_valid": self.chain_valid,
            "signatures_valid": self.signatures_valid,
            "source_intact": self.source_intact,
            "complete": self.complete,
            "entries_checked": self.entries_checked,
            "actions_checked": self.actions_checked,
            "last_hash": self.last_hash,
            "problems": list(self.problems),
            "unanchored_action_ids": list(self.unanchored_action_ids),
            "missing_action_ids": list(self.missing_action_ids),
            "tampered_action_ids": list(self.tampered_action_ids),
            "invalid_signature_sequences": list(self.invalid_signature_sequences),
            "hash_mismatch_sequences": list(self.hash_mismatch_sequences),
        }


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
class AuditLedger:
    """Append-only, hash-chained, HMAC-signed ledger over user actions."""

    def __init__(
        self,
        session: Session,
        *,
        secret: Optional[bytes] = None,
        key_path: Optional[Path] = None,
    ):
        self.session = session
        self._secret = _resolve_secret(secret, key_path)

    # ---- sync --------------------------------------------------------------
    def sync(self, *, commit: bool = True) -> LedgerSyncResult:
        """Anchor every user action not yet present in the ledger."""
        actions = repo.get_user_actions(self.session)
        entries = repo.get_audit_entries(self.session)
        anchored = {entry.action_id for entry in entries}

        last_entry = entries[-1] if entries else None
        sequence = last_entry.sequence if last_entry is not None else 0
        prev_hash = last_entry.entry_hash if last_entry is not None else GENESIS_HASH

        appended = 0
        for action in actions:
            if action.id in anchored:
                continue
            sequence += 1
            canonical = _canonical_action(action, sequence, prev_hash)
            entry = models.AuditLedgerEntry(
                sequence=sequence,
                action_id=action.id,
                action_type=action.action_type,
                image_id=action.image_id,
                source_path=action.source_path,
                destination_path=action.destination_path,
                details=action.details,
                action_created_at=_iso(action.created_at),
                prev_hash=prev_hash,
                entry_hash=_digest(canonical),
                signature=_sign(self._secret, canonical),
            )
            self.session.add(entry)
            self.session.flush()
            prev_hash = entry.entry_hash
            appended += 1

        if appended and commit:
            self.session.commit()

        return LedgerSyncResult(
            appended=appended,
            total_entries=len(entries) + appended,
            last_hash=prev_hash,
        )

    # ---- verify ------------------------------------------------------------
    def verify(self) -> LedgerVerification:
        """Verify chain links, signatures, and source-action integrity."""
        entries = repo.get_audit_entries(self.session)
        actions = repo.get_user_actions(self.session)
        actions_by_id = {action.id: action for action in actions}
        anchored_ids = {entry.action_id for entry in entries}

        verification = LedgerVerification(
            entries_checked=len(entries),
            actions_checked=len(actions),
        )

        prev_hash = GENESIS_HASH
        for expected_sequence, entry in enumerate(entries, start=1):
            if entry.sequence != expected_sequence:
                verification.chain_valid = False
                verification.problems.append(
                    f"Sequence gap: expected {expected_sequence}, "
                    f"found {entry.sequence}."
                )
            if entry.prev_hash != prev_hash:
                verification.chain_valid = False
                verification.problems.append(
                    f"Broken chain link at sequence {entry.sequence}."
                )

            canonical = _canonical_entry(entry)
            expected_hash = _digest(canonical)
            if not hmac.compare_digest(entry.entry_hash, expected_hash):
                verification.chain_valid = False
                verification.hash_mismatch_sequences.append(entry.sequence)
                verification.problems.append(
                    f"Entry hash mismatch at sequence {entry.sequence}."
                )

            expected_signature = _sign(self._secret, canonical)
            if not hmac.compare_digest(entry.signature, expected_signature):
                verification.signatures_valid = False
                verification.invalid_signature_sequences.append(entry.sequence)
                verification.problems.append(
                    f"Invalid signature at sequence {entry.sequence}."
                )

            action = actions_by_id.get(entry.action_id)
            if action is None:
                verification.complete = False
                verification.missing_action_ids.append(entry.action_id)
                verification.problems.append(
                    f"Ledger entry {entry.sequence} references missing "
                    f"user action {entry.action_id}."
                )
            elif _action_snapshot(action) != _entry_snapshot(entry):
                verification.source_intact = False
                if entry.action_id not in verification.tampered_action_ids:
                    verification.tampered_action_ids.append(entry.action_id)
                verification.problems.append(
                    f"User action {entry.action_id} was modified after it "
                    f"was anchored (sequence {entry.sequence})."
                )

            prev_hash = entry.entry_hash

        for action in actions:
            if action.id not in anchored_ids:
                verification.complete = False
                verification.unanchored_action_ids.append(action.id)
                verification.problems.append(
                    f"User action {action.id} is not anchored in the ledger yet."
                )

        verification.last_hash = prev_hash
        return verification

    # ---- export ------------------------------------------------------------
    def export(self, path: Path | str) -> tuple[Path, dict]:
        """Write a portable JSON snapshot of the ledger and its verification."""
        target = Path(path)
        verification = self.verify()
        entries = repo.get_audit_entries(self.session)
        payload = {
            "exported_at": _iso(datetime.now(timezone.utc)),
            "genesis_hash": GENESIS_HASH,
            "last_hash": verification.last_hash,
            "entry_count": len(entries),
            "verification": verification.as_dict(),
            "entries": [
                {
                    "sequence": entry.sequence,
                    "action_id": entry.action_id,
                    "action_type": entry.action_type,
                    "image_id": entry.image_id,
                    "source_path": entry.source_path,
                    "destination_path": entry.destination_path,
                    "details": entry.details,
                    "action_created_at": entry.action_created_at,
                    "prev_hash": entry.prev_hash,
                    "entry_hash": entry.entry_hash,
                    "signature": entry.signature,
                    "created_at": _iso(entry.created_at),
                }
                for entry in entries
            ],
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target, payload

    # ---- status ------------------------------------------------------------
    def status(self) -> dict:
        verification = self.verify()
        return {
            "action_count": verification.actions_checked,
            "entry_count": verification.entries_checked,
            "last_hash": verification.last_hash,
            "verification": verification.as_dict(),
        }


def ledger_status(session: Session, *, secret: Optional[bytes] = None) -> dict:
    """Convenience helper for API/UI status calls."""
    return AuditLedger(session, secret=secret).status()
