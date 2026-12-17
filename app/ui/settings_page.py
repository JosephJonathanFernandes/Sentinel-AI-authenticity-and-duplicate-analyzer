"""Settings page — configuration, quarantine management, model info."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sentinel.app.config import (
    DATABASE_PATH,
    MODELS_DIR,
    QUARANTINE_DIR,
    REPORTS_DIR,
    SAMPLE_IMAGES_DIR,
    settings,
)
from sentinel.app.core.backup import BackupError, DatabaseBackupManager
from sentinel.app.core.file_manager import FileManager
from .common import _get_engine, format_size


def render_settings_page() -> None:
    st.title("Settings")
    st.markdown("Configure Sentinel paths, thresholds, and manage quarantined files.")

    flash = st.session_state.pop("_settings_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    st.subheader("Application paths")
    st.caption(f"Database: `{DATABASE_PATH}`")
    st.caption(f"Models directory: `{MODELS_DIR}`")
    st.caption(f"Quarantine directory: `{QUARANTINE_DIR}`")
    st.caption(f"Sample images: `{SAMPLE_IMAGES_DIR}`")
    st.caption(f"Reports: `{REPORTS_DIR}`")

    st.divider()

    st.subheader("Detection thresholds")
    st.number_input(
        "pHash / dHash / aHash size",
        min_value=4,
        max_value=32,
        value=settings.hash_size,
        disabled=True,
        help="Change in app/config.py and restart.",
    )
    st.number_input(
        "Near-duplicate combined similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=settings.similarity_combined_threshold,
        step=0.05,
        disabled=True,
        help="Change in app/config.py and restart.",
    )
    st.number_input(
        "AI uncertainty threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        disabled=True,
        help="Change in app/ai_detection/inference.py and restart.",
    )
    st.caption(
        "Thresholds are read from app/config.py at startup. Edit the file and restart the app to change them."
    )

    st.divider()

    st.subheader("Quarantine management")
    st.caption(
        "Files quarantined instead of deleted are moved here. "
        "You can restore them or permanently delete them from this page."
    )

    fm = FileManager()
    quarantined = fm.list_quarantined()
    q_size = fm.quarantine_size_bytes()

    c1, c2 = st.columns(2)
    c1.metric("Quarantined files", len(quarantined))
    c2.metric("Quarantine size", format_size(q_size))

    if quarantined:
        st.markdown("### Quarantined files")
        for qp in quarantined:
            col1, col2, col3 = st.columns([4, 2, 2])
            with col1:
                st.caption(qp.name)
                st.caption(str(qp))
            with col2:
                st.caption(format_size(qp.stat().st_size))
            with col3:
                if st.button(
                    "Restore", key=f"restore_{qp.name}", use_container_width=True
                ):
                    result = fm.restore(qp, destination_dir=Path.cwd())
                    if result.success:
                        st.success(f"Restored to {result.destination_path}")
                    else:
                        st.error(f"Restore failed: {result.message}")
                    st.rerun()
                if st.button(
                    "Delete permanently",
                    key=f"delq_{qp.name}",
                    type="secondary",
                    use_container_width=True,
                ):
                    try:
                        qp.unlink()
                        st.success("Deleted from quarantine.")
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")
                    st.rerun()
            st.divider()
    else:
        st.info("No files in quarantine.")

    st.divider()

    _render_backup_section()

    st.divider()

    st.subheader("Safety reminders")
    st.markdown(
        "- Files are **quarantined by default**, never permanently deleted without explicit action.\n"
        "- All destructive actions are logged to the database (`user_actions` table).\n"
        "- No images are uploaded to external servers; all processing is local.\n"
        "- AI detection results are never 100% certain — always review manually."
    )


def _render_backup_section() -> None:
    """Database backup, verification, and confirmed restore."""
    st.subheader("Database backup & restore")
    st.caption(
        "Backups are consistent SQLite snapshots with a SHA-256 checksum and "
        "integrity check. Restoring verifies the backup first and always "
        "creates a pre-restore safety backup of the current database."
    )
    manager = DatabaseBackupManager()
    st.caption(f"Backup folder: `{manager.backup_dir}`")

    label = st.text_input(
        "Backup label (optional)",
        placeholder="e.g. before-cleanup",
        key="backup_label",
    )
    if st.button("Create backup now", type="primary"):
        try:
            info = manager.create_backup(label=label.strip() or None)
            st.session_state["_settings_flash"] = (
                "success",
                f"Backup created and verified: {info.path.name} "
                f"({format_size(info.size_bytes)})",
            )
        except BackupError as exc:
            st.session_state["_settings_flash"] = ("error", str(exc))
        st.rerun()

    backups = manager.list_backups()
    if not backups:
        st.info("No database backups yet.")
        return

    total_size = sum(info.size_bytes for info in backups)
    c1, c2 = st.columns(2)
    c1.metric("Backups", len(backups))
    c2.metric("Total backup size", format_size(total_size))

    rows = [
        {
            "Backup": info.path.name,
            "Created (UTC)": info.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "Size": format_size(info.size_bytes),
            "Integrity": "OK" if info.integrity_ok else "FAILED",
            "Checksum": "OK" if info.checksum_ok else "MISMATCH",
            "Verified": "YES" if info.verified else "NO",
        }
        for info in backups
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    verified_options = {info.path.name: info for info in backups if info.verified}
    if not verified_options:
        st.error("No backup passed verification. Restore is disabled.")
        return

    selected_name = st.selectbox(
        "Select a verified backup", list(verified_options.keys())
    )
    selected = verified_options[selected_name]
    st.caption(f"Path: `{selected.path}`")

    restore_confirm = st.checkbox(
        "I understand restoring replaces the current index with this backup "
        "(a pre-restore safety backup is created first).",
        key="restore_confirm",
    )
    if st.button(
        "Restore selected backup",
        type="secondary",
        disabled=not restore_confirm,
    ):
        engine = _get_engine()
        engine.dispose()
        try:
            result = manager.restore_backup(selected.path, confirm=True)
            safety = (
                f" Pre-restore safety backup: {result.safety_backup.path.name}."
                if result.safety_backup
                else ""
            )
            message = f"Restored database from {selected.path.name}.{safety}"
            kind = "success"
        except BackupError as exc:
            message = f"Restore failed: {exc}"
            kind = "error"
        finally:
            _get_engine.clear()
        st.session_state["_settings_flash"] = (kind, message)
        st.rerun()

    st.divider()
    st.markdown("**Delete a backup**")
    delete_confirm = st.checkbox(
        f"Confirm deleting backup `{selected.path.name}` permanently",
        key="backup_delete_confirm",
    )
    if st.button(
        "Delete selected backup",
        disabled=not delete_confirm,
    ):
        manager.delete_backup(selected.path)
        st.session_state["_settings_flash"] = (
            "success",
            f"Deleted backup {selected.path.name}.",
        )
        st.rerun()
