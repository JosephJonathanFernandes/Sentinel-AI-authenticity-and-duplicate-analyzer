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


class AuditSnapshotError(ValueError):
    """Raised when an exported audit-ledger snapshot cannot be verified."""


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


@dataclass
class SnapshotVerification:
    """Result of verifying an exported ledger snapshot offline."""

    valid: bool = True
    chain_valid: bool = True
    signatures_valid: bool = True
    metadata_valid: bool = True
    entries_checked: int = 0
    last_hash: str = GENESIS_HASH
    exported_at: Optional[str] = None
    claimed_status: Optional[str] = None
    claimed_valid: Optional[bool] = None
    problems: list[str] = field(default_factory=list)
    invalid_signature_sequences: list[int] = field(default_factory=list)
    hash_mismatch_sequences: list[int] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "verified" if self.valid else "invalid"

    def as_dict(self) -> dict:
        return {
            "valid": self.valid,
            "status": self.status,
            "chain_valid": self.chain_valid,
            "signatures_valid": self.signatures_valid,
            "metadata_valid": self.metadata_valid,
            "entries_checked": self.entries_checked,
            "last_hash": self.last_hash,
            "exported_at": self.exported_at,
            "claimed_status": self.claimed_status,
            "claimed_valid": self.claimed_valid,
            "problems": list(self.problems),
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


# ---------------------------------------------------------------------------
# Standalone snapshot verification
# ---------------------------------------------------------------------------
def _verification_secret(
    secret: Optional[bytes], key_path: Optional[Path] = None
) -> bytes:
    """Resolve a signing key for offline verification without creating one."""
    if secret is not None:
        return bytes(secret)
    env_value = os.environ.get("SENTINEL_AUDIT_KEY")
    if env_value:
        return env_value.encode("utf-8")
    path = Path(key_path) if key_path is not None else AUDIT_KEY_PATH
    if path.exists():
        return path.read_bytes()
    raise AuditSnapshotError(
        "No audit key is available to verify snapshot signatures. Provide "
        "SENTINEL_AUDIT_KEY or the local .audit_key file used at export time."
    )


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_optional_str(value) -> bool:
    return value is None or isinstance(value, str)


_SNAPSHOT_REQUIRED_KEYS = (
    "sequence",
    "action_id",
    "action_type",
    "image_id",
    "source_path",
    "destination_path",
    "details",
    "action_created_at",
    "prev_hash",
    "entry_hash",
    "signature",
)


def verify_exported_ledger(
    source: Path | str | dict,
    *,
    secret: Optional[bytes] = None,
    key_path: Optional[Path] = None,
) -> SnapshotVerification:
    """Verify an exported ledger JSON snapshot without the live database.

    Recomputes every entry's canonical hash and HMAC signature, checks
    sequence numbers and chain links from the genesis hash, and checks the
    snapshot's own metadata (entry count, last hash, genesis hash, and the
    embedded verification block) for consistency.  Source-action integrity
    cannot be checked offline because exported snapshots do not contain the
    ``user_actions`` table.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise AuditSnapshotError(f"Snapshot file not found: {path}")
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise AuditSnapshotError(f"Could not read snapshot: {exc}") from exc
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise AuditSnapshotError(f"Snapshot is not valid JSON: {exc}") from exc
    else:
        payload = source

    if not isinstance(payload, dict):
        raise AuditSnapshotError("Snapshot root must be a JSON object.")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise AuditSnapshotError("Snapshot must contain an 'entries' list.")

    verification = SnapshotVerification(
        entries_checked=len(entries),
        exported_at=(
            payload.get("exported_at")
            if isinstance(payload.get("exported_at"), str)
            else None
        ),
    )
    signing_key = _verification_secret(secret, key_path)

    if payload.get("genesis_hash") != GENESIS_HASH:
        verification.metadata_valid = False
        verification.problems.append(
            "Snapshot genesis_hash does not match the expected genesis hash."
        )

    entry_count = payload.get("entry_count")
    if not _is_int(entry_count) or entry_count != len(entries):
        verification.metadata_valid = False
        verification.problems.append(
            f"Snapshot entry_count ({entry_count!r}) does not match the "
            f"{len(entries)} entries present."
        )

    embedded = payload.get("verification")
    if not isinstance(embedded, dict):
        verification.metadata_valid = False
        verification.problems.append(
            "Snapshot is missing its embedded verification block."
        )
    else:
        claimed_status = embedded.get("status")
        if isinstance(claimed_status, str):
            verification.claimed_status = claimed_status
        claimed_valid = embedded.get("valid")
        if isinstance(claimed_valid, bool):
            verification.claimed_valid = claimed_valid
        embedded_checked = embedded.get("entries_checked")
        if not _is_int(embedded_checked) or embedded_checked != len(entries):
            verification.metadata_valid = False
            verification.problems.append(
                "Embedded verification entries_checked does not match the "
                f"{len(entries)} entries present."
            )

    running_prev = GENESIS_HASH
    for index, raw_entry in enumerate(entries):
        expected_sequence = index + 1
        if not isinstance(raw_entry, dict):
            verification.chain_valid = False
            verification.signatures_valid = False
            verification.problems.append(
                f"Snapshot entry {expected_sequence} is not a JSON object."
            )
            running_prev = ""
            continue
        missing = [
            key for key in _SNAPSHOT_REQUIRED_KEYS if key not in raw_entry
        ]
        if missing:
            verification.chain_valid = False
            verification.signatures_valid = False
            verification.problems.append(
                f"Malformed snapshot entry {expected_sequence}: missing "
                f"{', '.join(missing)}."
            )
            candidate = raw_entry.get("entry_hash")
            running_prev = candidate if isinstance(candidate, str) else ""
            continue

        sequence = raw_entry["sequence"]
        action_id = raw_entry["action_id"]
        action_type = raw_entry["action_type"]
        image_id = raw_entry["image_id"]
        source_path = raw_entry["source_path"]
        destination_path = raw_entry["destination_path"]
        details = raw_entry["details"]
        action_created_at = raw_entry["action_created_at"]
        prev_hash = raw_entry["prev_hash"]
        entry_hash = raw_entry["entry_hash"]
        signature = raw_entry["signature"]
        well_typed = (
            _is_int(sequence)
            and _is_int(action_id)
            and isinstance(action_type, str)
            and (image_id is None or _is_int(image_id))
            and _is_optional_str(source_path)
            and _is_optional_str(destination_path)
            and _is_optional_str(details)
            and _is_optional_str(action_created_at)
            and isinstance(prev_hash, str)
            and isinstance(entry_hash, str)
            and isinstance(signature, str)
        )
        if not well_typed:
            verification.chain_valid = False
            verification.signatures_valid = False
            verification.problems.append(
                f"Malformed snapshot entry {expected_sequence}: field types "
                "are invalid."
            )
            running_prev = entry_hash if isinstance(entry_hash, str) else ""
            continue

        if sequence != expected_sequence:
            verification.chain_valid = False
            verification.problems.append(
                f"Sequence gap: expected {expected_sequence}, found {sequence}."
            )
        if prev_hash != running_prev:
            verification.chain_valid = False
            verification.problems.append(
                f"Broken chain link at sequence {sequence}."
            )

        canonical = _canonical_values(
            sequence=sequence,
            action_id=action_id,
            action_type=action_type,
            image_id=image_id,
            source_path=source_path,
            destination_path=destination_path,
            details=details,
            action_created_at=action_created_at,
            prev_hash=prev_hash,
        )
        expected_hash = _digest(canonical)
        if not hmac.compare_digest(
            entry_hash.encode("utf-8"), expected_hash.encode("utf-8")
        ):
            verification.chain_valid = False
            verification.hash_mismatch_sequences.append(sequence)
            verification.problems.append(
                f"Entry hash mismatch at sequence {sequence}."
            )
        expected_signature = _sign(signing_key, canonical)
        if not hmac.compare_digest(
            signature.encode("utf-8"), expected_signature.encode("utf-8")
        ):
            verification.signatures_valid = False
            verification.invalid_signature_sequences.append(sequence)
            verification.problems.append(
                f"Invalid signature at sequence {sequence}."
            )
        running_prev = entry_hash

    verification.last_hash = running_prev
    if payload.get("last_hash") != running_prev:
        verification.metadata_valid = False
        verification.problems.append(
            "Snapshot last_hash does not match the final entry hash."
        )
    if isinstance(embedded, dict) and embedded.get("last_hash") != running_prev:
        verification.metadata_valid = False
        verification.problems.append(
            "Embedded verification last_hash does not match the final entry hash."
        )

    verification.valid = (
        verification.chain_valid
        and verification.signatures_valid
        and verification.metadata_valid
    )
    return verification
