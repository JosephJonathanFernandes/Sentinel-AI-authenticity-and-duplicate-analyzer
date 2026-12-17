"""Automation page — watch mode, webhook notifications, and metadata sync.

This page exposes the three opt-in automation features:

* **Watch mode** — monitor a folder and record newly added images.
* **Webhooks** — send metadata-only events to an HTTP endpoint.
* **Metadata sync** — export a pixels-free snapshot to a folder or endpoint.

Everything remains local by default.  Nothing is sent anywhere until the user
configures a destination and presses a button.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sentinel.app.core.watch import WatchManager
from sentinel.app.core.notifications import (
    WebhookConfig,
    WebhookNotifier,
)
from sentinel.app.core.metadata_sync import (
    MetadataSyncClient,
    MetadataSyncConfig,
    build_snapshot,
)
from sentinel.app.database.database import get_session
from .common import format_size


def _get_watch_manager() -> WatchManager:
    manager = st.session_state.get("watch_manager")
    if manager is None:
        manager = WatchManager()
        st.session_state["watch_manager"] = manager
    return manager


def render_automation_page() -> None:
    st.title("Automation")
    st.markdown(
        "Optional integrations for larger workflows: folder watching, webhook "
        "events, and metadata-only sync. **No image pixels are ever uploaded** "
        "and every integration is disabled until configured."
    )

    tab_watch, tab_webhook, tab_sync = st.tabs(
        ["👁️ Watch mode", "🔔 Webhooks", "☁️ Metadata sync"]
    )

    with tab_watch:
        _render_watch_section()

    with tab_webhook:
        _render_webhook_section()

    with tab_sync:
        _render_sync_section()


# ---------------------------------------------------------------------------
# Watch mode
# ---------------------------------------------------------------------------
def _render_watch_section() -> None:
    st.subheader("Watch a folder for new images")
    st.markdown(
        "Watch mode uses filesystem events (not polling) to detect new or "
        "modified images. Detected files are recorded here; use the button to "
        "jump to a scan of the watched folder."
    )

    manager = _get_watch_manager()
    stats = manager.get_stats()

    col1, col2 = st.columns([4, 1])
    with col1:
        directory = st.text_input(
            "Folder to watch",
            value=st.session_state.get("watch_directory", ""),
            placeholder="e.g. C:\\Users\\Joseph\\Pictures\\Inbox",
        )
    with col2:
        st.write("")
        if stats["running"]:
            if st.button("Stop watching", type="secondary", use_container_width=True):
                manager.stop()
                st.rerun()
        else:
            if st.button("Start watching", type="primary", use_container_width=True):
                if not directory:
                    st.error("Enter a folder path first.")
                elif not Path(directory).is_dir():
                    st.error(f"Directory not found: {directory}")
                else:
                    st.session_state["watch_directory"] = directory
                    manager.add_watch(directory)
                    manager.start()
                    st.rerun()

    c1, c2, c3 = st.columns(3)
    c1.metric("Status", "Watching" if stats["running"] else "Stopped")
    c2.metric("New images detected", stats["total_detected"])
    c3.metric("Batches processed", stats["processed_batches"])

    if stats["watch_dirs"]:
        st.caption(
            "Watched folders: " + ", ".join(f"`{d}`" for d in stats["watch_dirs"])
        )

    if stats["pending_events"]:
        st.caption(f"{stats['pending_events']} event(s) waiting for debounce.")

    if stats["recent_paths"]:
        st.markdown("**Recent detections**")
        st.dataframe(
            [
                {"File": Path(p).name, "Path": p}
                for p in reversed(stats["recent_paths"][-20:])
            ],
            use_container_width=True,
            hide_index=True,
        )

    if st.button("Refresh", type="secondary"):
        st.rerun()

    if stats["watch_dirs"]:
        if st.button("Open Scan Images for this folder"):
            st.session_state["scan_directory"] = stats["watch_dirs"][0]
            st.session_state["_nav_target"] = "Scan Images"
            st.rerun()

    st.info(
        "Watch mode records detections only. Start a scan on the watched folder "
        "to index new files and update duplicate/AI results. Scanning resumes "
        "from the last checkpoint automatically."
    )


# ---------------------------------------------------------------------------
# Webhooks
# ---------------------------------------------------------------------------
def _render_webhook_section() -> None:
    st.subheader("Webhook notifications")
    configured = WebhookConfig.from_settings()

    c1, c2, c3 = st.columns(3)
    c1.metric("Auto events", "Enabled" if configured.enabled else "Disabled")
    c2.metric("Endpoint", "Configured" if configured.url else "Not set")
    c3.metric("Signing", "HMAC-SHA256" if configured.secret else "Unsigned")

    st.markdown(
        "Enable automatic events with environment variables before launching "
        "Sentinel:\n\n"
        "```powershell\n"
        '$env:SENTINEL_WEBHOOK_ENABLED = "true"\n'
        '$env:SENTINEL_WEBHOOK_URL = "https://example.internal/hooks/sentinel"\n'
        '$env:SENTINEL_WEBHOOK_SECRET = "shared-secret"\n'
        "```\n\n"
        "Payloads contain counts and labels only. Absolute paths are redacted "
        "by default. Failed deliveries are retried with exponential backoff."
    )

    st.divider()
    st.markdown("**Send a test event**")
    test_url = st.text_input(
        "Test endpoint URL",
        value=configured.url,
        placeholder="http://localhost:9000/hook",
    )
    test_secret = st.text_input(
        "Signing secret (optional)",
        value=configured.secret,
        type="password",
    )
    if st.button("Send test notification", type="primary", disabled=not test_url):
        config = WebhookConfig(
            url=test_url,
            secret=test_secret,
            enabled=True,
            timeout=configured.timeout,
            max_attempts=configured.max_attempts,
        )
        result = WebhookNotifier(config).send_test()
        if result.success:
            st.success(
                f"Delivered in {result.attempts} attempt(s) "
                f"(HTTP {result.status_code})."
            )
        else:
            st.error(f"Delivery failed: {result.error}")

    st.caption(
        "Signature header: `X-Sentinel-Signature: sha256=<hex>`. Delivery id: "
        "`X-Sentinel-Delivery`. Event name: `X-Sentinel-Event`."
    )


# ---------------------------------------------------------------------------
# Metadata sync
# ---------------------------------------------------------------------------
def _render_sync_section() -> None:
    st.subheader("Metadata-only sync")
    st.markdown(
        "Export an inventory of what Sentinel has already analysed — sizes, "
        "hashes, AI labels, forensic summaries, and duplicate-group counts. "
        "**No image bytes are included.**"
    )

    config = MetadataSyncConfig.from_settings()
    if config.destination_dir:
        st.caption(f"Configured folder: `{config.destination_dir}`")
    if config.endpoint_url:
        st.caption(f"Configured endpoint: `{config.endpoint_url}`")

    col1, col2 = st.columns(2)
    with col1:
        include_paths = st.checkbox(
            "Include absolute file paths",
            value=config.include_paths,
            help="Off by default. Paths can reveal usernames and folder names.",
        )
    with col2:
        include_hashes = st.checkbox(
            "Include SHA-256 hashes",
            value=config.include_hashes,
            help="Hashes let receivers match files without seeing paths.",
        )

    destination = st.text_input(
        "Destination folder",
        value=config.destination_dir,
        placeholder="e.g. C:\\Users\\Joseph\\OneDrive\\sentinel-metadata",
    )
    endpoint = st.text_input(
        "HTTP endpoint (optional)",
        value=config.endpoint_url,
        placeholder="https://inventory.example.internal/sentinel",
    )
    token = st.text_input(
        "Bearer token (optional)",
        value=config.token,
        type="password",
    )

    engine = __import__(
        "sentinel.app.ui.common", fromlist=["_get_engine"]
    )._get_engine()

    col_preview, col_export, col_push = st.columns(3)
    with col_preview:
        preview_btn = st.button("Preview snapshot", use_container_width=True)
    with col_export:
        export_btn = st.button(
            "Export to folder",
            type="primary",
            use_container_width=True,
            disabled=not destination,
        )
    with col_push:
        push_btn = st.button(
            "Push to endpoint",
            type="secondary",
            use_container_width=True,
            disabled=not endpoint,
        )

    def _build():
        with get_session(engine) as session:
            return build_snapshot(
                session,
                include_paths=include_paths,
                include_hashes=include_hashes,
            )

    if preview_btn:
        snapshot = _build()
        summary = snapshot.summary
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images", summary["total_images"])
        c2.metric("Exact groups", summary["exact_duplicate_groups"])
        c3.metric("Near-duplicate pairs", summary["near_duplicate_pairs"])
        c4.metric("Inventory size", format_size(summary["total_size_bytes"]))
        st.json(summary)
        st.caption(f"Snapshot checksum: `{snapshot.checksum}`")

    if export_btn:
        snapshot = _build()
        client = MetadataSyncClient(
            MetadataSyncConfig(
                destination_dir=destination,
                endpoint_url=endpoint,
                token=token,
                include_paths=include_paths,
                include_hashes=include_hashes,
            )
        )
        result = client.export_to_directory(snapshot, directory=destination)
        if result.success:
            st.success(f"Snapshot written to `{result.destination}`")
            st.caption(
                f"{format_size(result.bytes_written)} · checksum "
                f"`{result.checksum[:16]}…`"
            )
        else:
            st.error(result.error or "Export failed.")

    if push_btn:
        snapshot = _build()
        client = MetadataSyncClient(
            MetadataSyncConfig(
                destination_dir=destination,
                endpoint_url=endpoint,
                token=token,
                include_paths=include_paths,
                include_hashes=include_hashes,
            )
        )
        result = client.push_to_http(snapshot, url=endpoint, token=token)
        if result.success:
            st.success(f"Snapshot delivered to `{result.destination}`")
        else:
            st.error(result.error or "Delivery failed.")

    st.caption(
        "Snapshots are written atomically as timestamped JSON plus a stable "
        "`sentinel-metadata-latest.json`. Each snapshot carries a SHA-256 "
        "checksum of its canonical payload."
    )
