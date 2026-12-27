"""Audit Ledger page — tamper-evident chain over management actions.

Each logged ``user_actions`` row is anchored in an append-only, hash-chained
HMAC ledger.  The page lets the operator sync (anchor new actions), verify
integrity, inspect entries, and export a portable JSON snapshot.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import streamlit as st

from sentinel.app.config import REPORTS_DIR
from sentinel.app.core.audit_ledger import (
    AuditLedger,
    AuditSnapshotError,
    verify_exported_ledger,
)
from sentinel.app.database import repository as repo
from sentinel.app.database.database import get_session
from .common import _get_engine


def render_audit_page() -> None:
    st.title("Audit Ledger")
    st.markdown(
        "Every management action (quarantine, bulk cleanup, restore, delete) "
        "is written to `user_actions`. The ledger **anchors** those rows in an "
        "append-only chain: each entry stores a snapshot of the action, the "
        "previous entry's hash, and an HMAC-SHA256 signature. Verification "
        "detects edits to anchored actions, edits to ledger entries, deleted "
        "actions, and actions that have not been anchored yet."
    )
    st.caption(
        "The local HMAC key (`.audit_key` or `SENTINEL_AUDIT_KEY`) is an "
        "integrity aid on this machine, not a hardware-backed signature. "
        "Export snapshots off-machine if you need stronger custody guarantees."
    )

    flash = st.session_state.pop("_audit_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    engine = _get_engine()

    with get_session(engine) as session:
        ledger = AuditLedger(session)
        verification = ledger.verify()
        entries = repo.get_audit_entries(session, limit=200)

    status_label = {
        "verified": "Verified",
        "needs_sync": "Needs sync",
        "invalid": "Invalid",
    }.get(verification.status, verification.status)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Logged actions", verification.actions_checked)
    c2.metric("Anchored entries", verification.entries_checked)
    c3.metric("Ledger status", status_label)
    c4.metric(
        "Unanchored actions",
        len(verification.unanchored_action_ids),
    )

    if verification.status == "verified":
        st.success("Ledger verified: chain links, signatures, and source actions are intact.")
    elif verification.status == "needs_sync":
        st.warning(
            "Existing entries are intact, but some logged actions have not "
            "been anchored yet. Use 'Sync & verify' to anchor them."
        )
    else:
        st.error(
            "Ledger verification FAILED. Review the problems below before "
            "trusting the audit trail."
        )

    if verification.problems:
        with st.expander("Verification details", expanded=True):
            for problem in verification.problems:
                st.markdown(f"- {problem}")

    st.caption(f"Last entry hash: `{verification.last_hash}`")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Sync & verify", type="primary", use_container_width=True):
            with get_session(engine) as session:
                result = AuditLedger(session).sync()
                after = AuditLedger(session).verify()
            st.session_state["_audit_flash"] = (
                "success" if after.valid else "error",
                f"Anchored {result.appended} new action(s); "
                f"{result.total_entries} ledger entr"
                f"{'y' if result.total_entries == 1 else 'ies'} total. "
                f"Verification status: {after.status}.",
            )
            st.rerun()
    with col_b:
        if st.button("Export ledger snapshot", use_container_width=True):
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y%m%d-%H%M%S"
            )
            target = Path(REPORTS_DIR) / f"audit-ledger-{stamp}.json"
            with get_session(engine) as session:
                written, _payload = AuditLedger(session).export(target)
            st.session_state["_audit_flash"] = (
                "success",
                f"Ledger snapshot exported to {written}",
            )
            st.rerun()

    st.divider()
    st.subheader("Verify exported snapshot")
    st.caption(
        "Verify a previously exported JSON snapshot offline: recomputes the "
        "hash chain and HMAC signatures using the local key. Source-action "
        "integrity can only be checked against the live database."
    )
    snapshot_path = st.text_input(
        "Snapshot JSON path",
        key="audit_snapshot_path",
        placeholder="e.g. reports\\audit-ledger-YYYYMMDD-HHMMSS.json",
    )
    if st.button("Verify snapshot", use_container_width=False):
        st.session_state.pop("_audit_snapshot_check", None)
        candidate = snapshot_path.strip()
        if not candidate:
            st.warning("Enter the path of an exported snapshot JSON file.")
        else:
            try:
                snapshot_result = verify_exported_ledger(Path(candidate))
            except AuditSnapshotError as exc:
                st.error(f"Snapshot could not be verified: {exc}")
            else:
                st.session_state["_audit_snapshot_check"] = {
                    "path": candidate,
                    "result": snapshot_result.as_dict(),
                }

    snapshot_check = st.session_state.get("_audit_snapshot_check")
    if snapshot_check:
        snap = snapshot_check["result"]
        if snap["valid"]:
            st.success(
                f"Snapshot verified: {snap['entries_checked']} entries, chain "
                f"and signatures intact. Last hash: {snap['last_hash'][:12]}..."
            )
        else:
            st.error(
                "Snapshot verification FAILED. Review the problems below "
                "before trusting this export."
            )
        st.caption(
            f"Snapshot: {snapshot_check['path']} · claimed status: "
            f"{snap.get('claimed_status') or '—'} · entries: "
            f"{snap['entries_checked']}"
        )
        if snap["problems"]:
            with st.expander(
                "Snapshot verification details",
                expanded=not snap["valid"],
            ):
                for problem in snap["problems"]:
                    st.markdown(f"- {problem}")

    st.divider()
    st.subheader("Anchored entries")
    if not entries:
        st.info(
            "No ledger entries yet. Logged actions appear here after you run "
            "'Sync & verify'."
        )
        return

    rows = [
        {
            "Seq": entry.sequence,
            "Action": entry.action_type,
            "Action ID": entry.action_id,
            "Image ID": entry.image_id if entry.image_id is not None else "—",
            "Source": entry.source_path or "—",
            "Destination": entry.destination_path or "—",
            "Hash (first 12)": entry.entry_hash[:12],
            "Anchored (UTC)": (
                entry.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if entry.created_at
                else "—"
            ),
        }
        for entry in entries
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)
