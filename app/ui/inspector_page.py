"""Image Inspector — searchable evidence review for one image at a time.

Combines the search index with every piece of evidence Sentinel holds:
AI classification, forensic features, duplicate membership, metadata
tampering signals, and the audit trail. Detection engines stay independent;
the page presents them side by side and never computes a single
"authenticity score".
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sentinel.app.core.file_manager import FileManager
from sentinel.app.core.search import (
    ImageSearchFilters,
    available_extensions,
    get_image_evidence,
    search_images,
)
from sentinel.app.database import repository as repo
from sentinel.app.database.database import get_session
from sentinel.app.database import models
from sentinel.app.forensics.tamper_detection import MetadataTamperDetector
from .common import (
    _get_engine,
    format_dimensions,
    format_size,
    load_preview_image,
    status_badge,
)

_SORT_OPTIONS = {
    "File name": "file_name",
    "File size": "size_bytes",
    "Extension": "extension",
    "AI confidence": "confidence",
    "Date indexed": "created_at",
}

_AI_LABEL_OPTIONS = [
    "Any",
    "authentic",
    "ai_generated",
    "uncertain",
    "unclassified",
]


def render_inspector_page() -> None:
    st.title("Image Inspector")
    st.markdown(
        "Search every indexed image, then review its full evidence bundle: "
        "AI classification, forensic features, duplicates, metadata tampering, "
        "and audit history. Everything runs locally."
    )

    flash = st.session_state.pop("_inspector_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    engine = _get_engine()

    with get_session(engine) as session:
        extensions = available_extensions(session)

    filters, sort_by, descending, page, page_size = _render_filters(extensions)

    with get_session(engine) as session:
        results = search_images(
            session,
            filters,
            sort_by=sort_by,
            descending=descending,
            limit=page_size,
            offset=(page - 1) * page_size,
        )

    _render_results_summary(results)
    if not results.rows:
        st.info(
            "No images match these filters. Scan a folder first or relax the filters."
        )
        return

    _render_results_table(results)

    options = {
        f"#{row.image.id} · {row.image.file_name} · {row.image.extension}": row.image.id
        for row in results.rows
    }
    selected_label = st.selectbox("Inspect an image", list(options.keys()))
    selected_id = options[selected_label]

    with get_session(engine) as session:
        evidence = get_image_evidence(session, selected_id)

    if evidence is None:
        st.warning("That image is no longer indexed.")
        return

    st.divider()
    _render_evidence(engine, evidence)


# ---------------------------------------------------------------------------
# Filters / results
# ---------------------------------------------------------------------------
def _render_filters(extensions):
    with st.expander("Search filters", expanded=True):
        col1, col2 = st.columns([2, 2])
        with col1:
            query = st.text_input(
                "Search file name or path",
                placeholder="e.g. sunset, vacation, .jpg",
            )
        with col2:
            directory = st.text_input(
                "Directory prefix (optional)",
                placeholder=r"C:\Users\You\Pictures",
            )

        col3, col4, col5 = st.columns(3)
        with col3:
            selected_ext = st.multiselect(
                "File types",
                options=extensions,
                default=[],
                help="Leave empty for all extensions.",
            )
        with col4:
            ai_choice = st.selectbox(
                "AI label",
                options=_AI_LABEL_OPTIONS,
                index=0,
                help="AI labels are one engine's output, never proof.",
            )
        with col5:
            min_conf = st.number_input(
                "Minimum AI confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                format="%.2f",
            )

        col6, col7, col8 = st.columns(3)
        with col6:
            min_mb = st.number_input(
                "Min size (MB)", min_value=0.0, value=0.0, step=0.5
            )
        with col7:
            max_mb = st.number_input(
                "Max size (MB)",
                min_value=0.0,
                value=0.0,
                step=0.5,
                help="0 = no upper limit.",
            )
        with col8:
            duplicates_only = st.checkbox("Only images with duplicates", value=False)

        col9, col10, col11, col12 = st.columns(4)
        with col9:
            corrupted_only = st.checkbox("Only corrupted", value=False)
        with col10:
            sort_label = st.selectbox("Sort by", list(_SORT_OPTIONS.keys()))
        with col11:
            descending = st.checkbox("Descending", value=False)
        with col12:
            page = st.number_input("Page", min_value=1, value=1, step=1)

        page_size = st.select_slider(
            "Results per page", options=[10, 25, 50, 100, 250], value=25
        )

    ai_label = None if ai_choice == "Any" else ai_choice
    filters = ImageSearchFilters(
        query=query,
        extensions=tuple(selected_ext),
        ai_label=ai_label,
        min_confidence=min_conf if min_conf > 0 else None,
        min_size_bytes=int(min_mb * 1024 * 1024) if min_mb > 0 else None,
        max_size_bytes=int(max_mb * 1024 * 1024) if max_mb > 0 else None,
        directory=directory,
        corrupted_only=corrupted_only,
        duplicates_only=duplicates_only,
    )
    return filters, _SORT_OPTIONS[sort_label], descending, int(page), int(page_size)


def _render_results_summary(results) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Matching images", results.total)
    c2.metric("Shown on this page", len(results.rows))
    with_dupes = sum(1 for row in results.rows if row.has_duplicates)
    c3.metric("With duplicates (page)", with_dupes)


def _render_results_table(results) -> None:
    rows = []
    for row in results.rows:
        img = row.image
        rows.append(
            {
                "File": img.file_name,
                "Type": img.extension,
                "Size": format_size(img.size_bytes),
                "Dimensions": format_dimensions(img.width, img.height),
                "AI label": (row.ai_label or "unclassified").replace("_", " ").title(),
                "AI confidence": (
                    f"{row.ai_confidence:.0%}" if row.ai_confidence is not None else "—"
                ),
                "Exact copies": row.exact_duplicate_count,
                "Near pairs": row.near_duplicate_count,
                "Status": "Corrupted" if img.is_corrupted else "OK",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Evidence rendering
# ---------------------------------------------------------------------------
def _render_evidence(engine, evidence) -> None:
    image = evidence.image

    st.subheader(f"Evidence — {image.file_name}")
    header_left, header_right = st.columns([1, 2])
    with header_left:
        preview = load_preview_image(image.path, max_size=360)
        if preview is not None:
            st.image(preview, caption=image.file_name, use_container_width=True)
        else:
            st.warning("Preview unavailable (file missing or unreadable).")
    with header_right:
        st.caption(f"**Path:** `{image.path}`")
        st.caption(
            f"**Size:** {format_size(image.size_bytes)} · "
            f"**Dimensions:** {format_dimensions(image.width, image.height)} · "
            f"**Format:** {image.format or image.extension}"
        )
        st.caption(f"**SHA-256:** `{image.sha256 or 'not computed'}`")
        if not evidence.file_exists:
            st.error("The file is no longer present at this path.")
        if image.is_corrupted:
            status_badge("CORRUPTED", "error")
        else:
            status_badge("INDEXED", "ok")

        _render_quarantine_control(engine, image)

    tabs = st.tabs(
        [
            "AI detection",
            "Forensics",
            "Duplicates",
            "Metadata & tampering",
            "Audit history",
        ]
    )

    with tabs[0]:
        _render_ai(evidence)
    with tabs[1]:
        _render_forensics(evidence)
    with tabs[2]:
        _render_duplicates(evidence)
    with tabs[3]:
        _render_metadata(evidence)
    with tabs[4]:
        _render_audit(evidence)


def _render_ai(evidence) -> None:
    result = evidence.ai_result
    if result is None:
        st.info("No AI classification stored for this image.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Label", result.label.replace("_", " ").title())
    c2.metric("Confidence", f"{result.confidence:.1%}")
    c3.metric("Model", result.model_version or "unknown")

    if result.label == "uncertain":
        st.warning(
            "The classifier is not confident enough to call this image. "
            "Treat this as inconclusive, not as evidence of authenticity."
        )
    else:
        st.caption(
            "This is a statistical model output, not proof. Review the image "
            "and the forensic signals before drawing conclusions."
        )
    if result.explanation:
        st.markdown(f"**Model explanation:** {result.explanation}")


def _render_forensics(evidence) -> None:
    forensic = evidence.forensic
    if forensic is None:
        st.info("No forensic features stored for this image.")
        return

    c1, c2 = st.columns(2)
    c1.metric(
        "FFT energy ratio",
        f"{forensic.fft_energy_ratio:.4f}"
        if forensic.fft_energy_ratio is not None
        else "—",
    )
    c2.metric(
        "DCT energy ratio",
        f"{forensic.dct_energy_ratio:.4f}"
        if forensic.dct_energy_ratio is not None
        else "—",
    )
    c3, c4 = st.columns(2)
    c3.metric(
        "Noise residual std",
        f"{forensic.noise_residual_std:.4f}"
        if forensic.noise_residual_std is not None
        else "—",
    )
    c4.metric("Compression estimate", forensic.compression_estimate or "—")
    st.caption(
        "Frequency and noise features are supporting evidence only. They can "
        "shift with resizing, compression, and post-processing."
    )


def _render_duplicates(evidence) -> None:
    if not evidence.exact_groups and not evidence.near_edges:
        st.info("No duplicate relationships recorded for this image.")
        return

    if evidence.exact_groups:
        st.markdown(
            f"**Exact duplicate groups:** {len(evidence.exact_groups)} "
            f"({evidence.exact_duplicate_count} other copies)"
        )
        for group in evidence.exact_groups:
            with st.expander(
                f"Group {group.id} · {group.file_count} files · "
                f"{format_size(group.total_size_bytes)} total"
            ):
                for member in group.members:
                    label = member.image.file_name
                    if member.image_id == evidence.image.id:
                        label += "  ← this image"
                    st.caption(f"• {label} — `{member.image.path}`")

    if evidence.near_edges:
        st.markdown(f"**Near-duplicate pairs:** {len(evidence.near_edges)}")
        for edge in evidence.near_edges:
            other = (
                edge.image_b if edge.image_a_id == evidence.image.id else edge.image_a
            )
            with st.expander(
                f"Pair {edge.id} · similarity {edge.similarity_score:.0%} · "
                f"method {edge.method}"
            ):
                st.caption(f"Other image: **{other.file_name}**")
                st.caption(f"`{other.path}`")
                if edge.hamming_distance is not None:
                    st.caption(f"Hamming distance: {edge.hamming_distance}")


def _render_metadata(evidence) -> None:
    image = evidence.image
    if not evidence.file_exists:
        st.info("Tamper analysis needs the file on disk; it is missing.")
        return

    report = MetadataTamperDetector().analyze(Path(image.path))
    c1, c2, c3 = st.columns(3)
    c1.metric("EXIF present", "Yes" if report.has_exif else "No")
    c2.metric("EXIF tags", report.exif_tag_count)
    c3.metric("Tamper risk", report.risk_level.title())

    if report.error:
        st.caption(report.error)
    if report.signals:
        st.markdown("**Signals**")
        for signal in report.signals:
            st.caption(
                f"• **{signal.signal}** ({signal.severity}) — {signal.description}"
                + (f" — {signal.evidence}" if signal.evidence else "")
            )
    else:
        st.caption("No metadata tampering signals detected.")

    if evidence.metadata_rows:
        st.markdown("**Stored metadata**")
        meta = evidence.metadata_rows[0]
        rows = {
            "Camera make": meta.camera_make,
            "Camera model": meta.camera_model,
            "Software": meta.software,
            "DateTime": meta.date_time,
            "DateTimeOriginal": meta.date_time_original,
            "DateTimeDigitized": meta.date_time_digitized,
            "Orientation": meta.orientation,
            "Flash": meta.flash,
            "Focal length": meta.focal_length,
            "Exposure": meta.exposure_time,
            "F-number": meta.f_number,
            "ISO": meta.iso_speed,
            "Metadata complete": meta.metadata_complete,
            "Suspicious": meta.suspicious,
        }
        st.dataframe(
            [{"Field": k, "Value": v} for k, v in rows.items() if v not in (None, "")],
            use_container_width=True,
            hide_index=True,
        )
        if meta.suspicious_reason:
            st.caption(f"Suspicious reason: {meta.suspicious_reason}")
    else:
        st.caption("No stored metadata rows for this image.")


def _render_audit(evidence) -> None:
    if not evidence.user_actions:
        st.info("No management actions recorded for this image.")
        return
    rows = [
        {
            "Action": action.action_type,
            "Source": action.source_path,
            "Destination": action.destination_path,
            "Details": action.details,
            "When": action.created_at.isoformat() if action.created_at else "",
        }
        for action in evidence.user_actions
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Quarantine action
# ---------------------------------------------------------------------------
def _render_quarantine_control(engine, image) -> None:
    if not Path(image.path).exists():
        return

    confirm = st.checkbox(
        "I want to move this file to quarantine",
        key=f"inspector_confirm_{image.id}",
    )
    if st.button(
        "Quarantine file",
        key=f"inspector_quarantine_{image.id}",
        disabled=not confirm,
        type="secondary",
    ):
        result = FileManager().quarantine(image.path)
        if result.success:
            with get_session(engine) as session:
                db_image = session.get(models.Image, image.id)
                repo.add_user_action(
                    session,
                    action_type="quarantine",
                    image=db_image,
                    source_path=image.path,
                    destination_path=result.destination_path,
                    details="Quarantined via Image Inspector",
                )
                session.commit()
            st.session_state["_inspector_flash"] = (
                "success",
                f"Quarantined to {result.destination_path}",
            )
        else:
            st.session_state["_inspector_flash"] = (
                "error",
                f"Quarantine failed: {result.message}",
            )
        st.rerun()
