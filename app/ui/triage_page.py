"""Forensic Triage — resumable batch triage of forensic + payload signals.

Runs the read-only forensic engine and read-only payload/container scanner
over indexed images, persists a compact result per image, and presents a
review queue ordered by priority.  Results are advisory supporting evidence
only: the review priority orders manual review and is never an authenticity
score or an AI label.
"""

from __future__ import annotations

import streamlit as st

from sentinel.app.database import repository as repo
from sentinel.app.database.database import get_session
from sentinel.app.forensics.triage import (
    PRIORITIES,
    run_triage,
    triage_overview,
    triage_result_as_dict,
)
from .common import _get_engine, format_size


_PRIORITY_FILTERS = {
    "Any priority": None,
    "High": "high",
    "Medium": "medium",
    "Low": "low",
    "None": "none",
    "Error": "error",
}


def render_triage_page() -> None:
    st.title("Forensic Triage")
    st.markdown(
        "Run **read-only** forensic and payload/container analysis over every "
        "indexed image and sort a manual-review queue. Findings are advisory "
        "supporting observations, not verdicts, and never change AI labels. "
        "Re-running skips unchanged files, so interrupted batches resume."
    )

    flash = st.session_state.pop("_triage_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    engine = _get_engine()
    with get_session(engine) as session:
        overview = triage_overview(session, run_limit=5)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed images", overview["indexed_images"])
    c2.metric("Triaged images", overview["triaged_images"])
    c3.metric("Untriaged images", overview["untriaged_images"])
    c4.metric("Payload flagged (medium/high)", overview["payload_flagged"])

    by_priority = overview.get("by_priority", {})
    cols = st.columns(len(PRIORITIES))
    for col, priority in zip(cols, PRIORITIES):
        col.metric(priority.title(), by_priority.get(priority, 0))

    with st.expander("Run options", expanded=False):
        force = st.checkbox(
            "Re-analyse files even if unchanged (force)",
            value=False,
            key="triage_force",
        )
        limit = st.number_input(
            "Maximum files to process this run (0 = all)",
            min_value=0,
            value=0,
            step=10,
            key="triage_limit",
        )

    if st.button("Run or resume forensic triage", type="primary"):
        with get_session(engine) as session:
            try:
                summary = run_triage(
                    session,
                    force=force,
                    limit=int(limit) if limit and limit > 0 else None,
                )
            except Exception as exc:  # pragma: no cover - defensive UI guard
                st.session_state["_triage_flash"] = (
                    "error",
                    f"Triage failed: {exc}",
                )
            else:
                st.session_state["_triage_flash"] = (
                    "success",
                    f"Triage {summary.status}: processed {summary.processed}, "
                    f"skipped {summary.skipped} unchanged, "
                    f"total {summary.total_images} indexed.",
                )
        st.rerun()

    recent_runs = overview.get("recent_runs") or []
    if recent_runs:
        with st.expander("Recent triage runs", expanded=False):
            st.dataframe(
                [
                    {
                        "Run": run["run_id"][:12],
                        "Status": run["status"],
                        "Started": run.get("started_at") or "",
                        "Completed": run.get("completed_at") or "",
                        "Indexed": run.get("total_images", 0),
                        "Processed": run.get("processed", 0),
                        "Skipped": run.get("skipped", 0),
                        "High": (run.get("counts") or {}).get("high", 0),
                        "Medium": (run.get("counts") or {}).get("medium", 0),
                        "Error": run.get("error_message") or "",
                    }
                    for run in recent_runs
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    st.subheader("Review queue")

    selected_filter = st.selectbox(
        "Filter by review priority",
        options=list(_PRIORITY_FILTERS.keys()),
        index=0,
        key="triage_priority_filter",
    )
    priority = _PRIORITY_FILTERS[selected_filter]

    with get_session(engine) as session:
        rows = repo.list_triage_results(session, priority=priority, limit=250)
        results = [triage_result_as_dict(row) for row in rows]

    if not results:
        if overview["triaged_images"] == 0:
            st.info(
                "No triage results yet. Click **Run or resume forensic triage** "
                "to analyse indexed images."
            )
        else:
            st.info("No triage results match this priority filter.")
        return

    st.caption(
        "Priority is the highest of the independent forensic and payload "
        "levels (high > medium > low > none). It orders manual review only."
    )
    st.dataframe(
        [
            {
                "Image": row.get("file_name"),
                "Priority": row.get("review_priority"),
                "Forensic": row.get("forensic_level"),
                "Payload": row.get("payload_level"),
                "Format": row.get("detected_format") or "—",
                "Trailing bytes": row.get("trailing_bytes", 0),
                "Signatures": row.get("signature_count", 0),
                "Dangerous sigs": row.get("dangerous_signature_count", 0),
                "Analyzed": row.get("analyzed_at") or "",
            }
            for row in results
        ],
        use_container_width=True,
        hide_index=True,
    )

    options = {
        f"#{row['image_id']} · {row.get('file_name')} · {row.get('review_priority')}": row["image_id"]
        for row in results
    }
    selected_label = st.selectbox(
        "Inspect a triage result", list(options.keys()), key="triage_inspect"
    )
    selected_id = options[selected_label]
    selected = next(row for row in results if row["image_id"] == selected_id)
    _render_result_details(selected)


def _render_result_details(result: dict) -> None:
    st.markdown(f"#### #{result['image_id']} · {result.get('file_name')}")
    st.caption(f"**Path:** `{result.get('path')}`")
    st.caption(
        f"**Priority:** {result.get('review_priority')} · "
        f"**Forensic level:** {result.get('forensic_level')} · "
        f"**Payload level:** {result.get('payload_level')} · "
        f"**Analyzed:** {result.get('analyzed_at')}"
    )

    f1, f2, f3, f4 = st.columns(4)
    composite = result.get("forensic_composite")
    f1.metric("Forensic composite", f"{composite:.2f}" if composite is not None else "—")
    freq = result.get("frequency_anomaly_score")
    f2.metric("Frequency anomaly", f"{freq:.2f}" if freq is not None else "—")
    noise = result.get("noise_anomaly_score")
    f3.metric("Noise anomaly", f"{noise:.2f}" if noise is not None else "—")
    f4.metric("Metadata suspicious", "Yes" if result.get("metadata_suspicious") else "No")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Trailing bytes", result.get("trailing_bytes", 0))
    p2.metric("Trailer offset", result.get("trailer_offset") if result.get("trailer_offset") is not None else "—")
    p3.metric("Signatures", result.get("signature_count", 0))
    p4.metric("Dangerous signatures", result.get("dangerous_signature_count", 0))

    if result.get("compression_estimate"):
        st.caption(f"Compression estimate: {result['compression_estimate']}")
    if result.get("detected_format"):
        st.caption(
            f"Detected container format: {result['detected_format']} · "
            f"trailing zero padding: {'yes' if result.get('trailing_zero_padding') else 'no'} · "
            f"scan truncated: {'yes' if result.get('scan_truncated') else 'no'}"
        )
    if result.get("lsb_ones_ratio") is not None:
        st.caption(
            f"LSB statistics (informational, not a steganography verdict): "
            f"ones ratio {result.get('lsb_ones_ratio')}, "
            f"entropy {result.get('lsb_entropy_bits')} bits"
        )

    reasons = result.get("reasons") or []
    if reasons:
        st.markdown("**Review reasons**")
        for reason in reasons:
            st.caption(f"• {reason}")
    else:
        st.caption("No advisory review reasons recorded for this image.")

    errors = result.get("errors") or []
    if result.get("payload_error"):
        st.error(f"Payload scanner error: {result['payload_error']}")
    if errors:
        with st.expander("Errors recorded during analysis", expanded=False):
            for error in errors:
                st.caption(f"• {error}")

    signatures = result.get("signatures") or []
    if signatures:
        st.markdown("**Embedded signatures (metadata only, no raw bytes)**")
        st.dataframe(signatures, use_container_width=True, hide_index=True)

    anomalies = result.get("payload_anomalies") or []
    if anomalies:
        st.markdown("**Payload / container anomalies**")
        for anomaly in anomalies:
            st.caption(f"• {anomaly}")

    notes = result.get("payload_notes") or []
    if notes:
        with st.expander("Payload scanner notes", expanded=False):
            for note in notes:
                st.caption(f"• {note}")

    st.caption(
        f"File size at analysis: {format_size(result.get('file_size_bytes'))}. "
        "Triage is read-only; quarantine/delete remain explicit separate actions."
    )
