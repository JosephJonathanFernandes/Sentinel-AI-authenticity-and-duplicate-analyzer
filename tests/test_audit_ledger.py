"""Tests for the tamper-evident audit ledger."""

from __future__ import annotations

import json

import pytest

from sentinel.app.core.audit_ledger import (
    GENESIS_HASH,
    AuditLedger,
    ledger_status,
)
from sentinel.app.database import models, repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db

SECRET = b"unit-test-secret-key"


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "audit.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def _add_actions(session, count: int = 2) -> list[int]:
    ids = []
    for index in range(count):
        action = repo.add_user_action(
            session,
            "quarantine" if index % 2 == 0 else "bulk_quarantine",
            source_path=f"C:/images/img_{index}.png",
            destination_path=f"C:/quarantine/img_{index}.png",
            details=f"test action {index}",
        )
        ids.append(action.id)
    session.commit()
    return ids


def test_sync_anchors_actions_and_verifies(engine):
    with get_session(engine) as session:
        action_ids = _add_actions(session, 3)

    with get_session(engine) as session:
        ledger = AuditLedger(session, secret=SECRET)
        before = ledger.verify()
        assert before.valid is True
        assert before.complete is False
        assert before.status == "needs_sync"
        assert before.unanchored_action_ids == action_ids
        assert before.entries_checked == 0

        result = ledger.sync()
        assert result.appended == 3
        assert result.total_entries == 3
        assert len(result.last_hash) == 64

        again = ledger.sync()
        assert again.appended == 0
        assert again.total_entries == 3

        after = ledger.verify()
        assert after.valid is True
        assert after.complete is True
        assert after.status == "verified"
        assert after.chain_valid is True
        assert after.signatures_valid is True
        assert after.source_intact is True
        assert after.actions_checked == 3
        assert after.entries_checked == 3
        assert after.problems == []
        assert after.unanchored_action_ids == []
        assert after.missing_action_ids == []
        assert after.tampered_action_ids == []

        entries = repo.get_audit_entries(session)
        assert [e.sequence for e in entries] == [1, 2, 3]
        assert [e.action_id for e in entries] == action_ids
        assert entries[0].prev_hash == GENESIS_HASH
        assert entries[1].prev_hash == entries[0].entry_hash
        assert entries[2].prev_hash == entries[1].entry_hash
        assert after.last_hash == entries[-1].entry_hash


def test_sync_only_anchors_new_actions(engine):
    with get_session(engine) as session:
        first_id = _add_actions(session, 1)[0]

    with get_session(engine) as session:
        ledger = AuditLedger(session, secret=SECRET)
        ledger.sync()
        new_action = repo.add_user_action(session, "restore", details="new")
        session.commit()
        new_id = new_action.id
        state = ledger.verify()
        assert state.valid is True
        assert state.complete is False
        assert state.status == "needs_sync"
        assert state.unanchored_action_ids == [new_id]
        synced = ledger.sync()
        assert synced.appended == 1
        assert synced.total_entries == 2
        final = ledger.verify()
        assert final.status == "verified"
        assert final.complete is True
        assert first_id in {e.action_id for e in repo.get_audit_entries(session)}


def test_source_action_edit_is_detected(engine):
    with get_session(engine) as session:
        action_ids = _add_actions(session, 2)

    with get_session(engine) as session:
        ledger = AuditLedger(session, secret=SECRET)
        ledger.sync()
        action = session.get(models.UserAction, action_ids[0])
        action.details = "edited after anchoring"
        session.commit()

    with get_session(engine) as session:
        result = AuditLedger(session, secret=SECRET).verify()

    assert result.source_intact is False
    assert result.valid is False
    assert result.status == "invalid"
    assert action_ids[0] in result.tampered_action_ids
    assert result.chain_valid is True  # the ledger itself was untouched
    assert result.signatures_valid is True
    assert any("modified after it was anchored" in p for p in result.problems)


def test_ledger_entry_hash_tamper_is_detected(engine):
    with get_session(engine) as session:
        _add_actions(session, 2)

    with get_session(engine) as session:
        AuditLedger(session, secret=SECRET).sync()
        entries = repo.get_audit_entries(session)
        entries[0].entry_hash = "f" * 64
        session.commit()

    with get_session(engine) as session:
        result = AuditLedger(session, secret=SECRET).verify()

    assert result.chain_valid is False
    assert result.valid is False
    assert 1 in result.hash_mismatch_sequences
    assert 2 in result.hash_mismatch_sequences or any(
        "Broken chain link at sequence 2" in p for p in result.problems
    )
    assert any("hash mismatch" in p.lower() for p in result.problems)


def test_ledger_entry_signature_tamper_is_detected(engine):
    with get_session(engine) as session:
        _add_actions(session, 1)

    with get_session(engine) as session:
        AuditLedger(session, secret=SECRET).sync()
        entry = repo.get_audit_entries(session)[0]
        entry.signature = "0" * 64
        session.commit()

    with get_session(engine) as session:
        result = AuditLedger(session, secret=SECRET).verify()

    assert result.signatures_valid is False
    assert result.valid is False
    assert result.invalid_signature_sequences == [1]
    assert result.chain_valid is True
    assert any("Invalid signature" in p for p in result.problems)


def test_ledger_entry_field_tamper_breaks_hash_and_signature(engine):
    with get_session(engine) as session:
        _add_actions(session, 1)

    with get_session(engine) as session:
        AuditLedger(session, secret=SECRET).sync()
        entry = repo.get_audit_entries(session)[0]
        entry.details = "rewritten ledger details"
        session.commit()

    with get_session(engine) as session:
        result = AuditLedger(session, secret=SECRET).verify()

    assert result.chain_valid is False
    assert result.signatures_valid is False
    assert result.valid is False
    assert result.hash_mismatch_sequences == [1]
    assert result.invalid_signature_sequences == [1]


def test_deleted_source_action_is_detected_as_missing(engine):
    with get_session(engine) as session:
        action_ids = _add_actions(session, 2)

    with get_session(engine) as session:
        AuditLedger(session, secret=SECRET).sync()
        victim = session.get(models.UserAction, action_ids[0])
        session.delete(victim)
        session.commit()

    with get_session(engine) as session:
        result = AuditLedger(session, secret=SECRET).verify()

    assert result.complete is False
    assert result.missing_action_ids == [action_ids[0]]
    assert result.valid is False
    assert result.status == "invalid"
    assert result.chain_valid is True
    assert any("missing user action" in p for p in result.problems)


def test_wrong_key_invalidates_all_signatures(engine):
    with get_session(engine) as session:
        _add_actions(session, 2)

    with get_session(engine) as session:
        AuditLedger(session, secret=SECRET).sync()

    with get_session(engine) as session:
        result = AuditLedger(session, secret=b"different-key").verify()

    assert result.signatures_valid is False
    assert result.valid is False
    assert result.invalid_signature_sequences == [1, 2]


def test_key_file_is_created_and_reused(engine, tmp_path):
    key_path = tmp_path / "nested" / ".audit_key"
    with get_session(engine) as session:
        _add_actions(session, 1)

    with get_session(engine) as session:
        AuditLedger(session, key_path=key_path).sync()

    assert key_path.exists()
    assert len(key_path.read_bytes()) == 32

    with get_session(engine) as session:
        result = AuditLedger(session, key_path=key_path).verify()
    assert result.valid is True
    assert result.complete is True


def test_export_contains_verification_and_chain(engine, tmp_path):
    with get_session(engine) as session:
        _add_actions(session, 2)

    export_path = tmp_path / "exports" / "ledger.json"
    with get_session(engine) as session:
        ledger = AuditLedger(session, secret=SECRET)
        ledger.sync()
        written, payload = ledger.export(export_path)

    assert written == export_path
    assert export_path.exists()
    data = json.loads(export_path.read_text(encoding="utf-8"))
    assert data["entry_count"] == 2
    assert data["genesis_hash"] == GENESIS_HASH
    assert data["verification"]["valid"] is True
    assert data["last_hash"] == payload["last_hash"]
    entries = data["entries"]
    assert [e["sequence"] for e in entries] == [1, 2]
    assert entries[0]["prev_hash"] == GENESIS_HASH
    assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
    assert all(len(e["signature"]) == 64 for e in entries)
    assert "secret" not in json.dumps(data["verification"]).lower()


def test_ledger_status_helper(engine):
    with get_session(engine) as session:
        _add_actions(session, 1)

    with get_session(engine) as session:
        ledger_status_before = ledger_status(session, secret=SECRET)
        assert ledger_status_before["action_count"] == 1
        assert ledger_status_before["entry_count"] == 0
        assert ledger_status_before["verification"]["status"] == "needs_sync"
        AuditLedger(session, secret=SECRET).sync()
        ledger_status_after = ledger_status(session, secret=SECRET)
        assert ledger_status_after["entry_count"] == 1
        assert ledger_status_after["verification"]["status"] == "verified"
        assert ledger_status_after["last_hash"] != GENESIS_HASH
