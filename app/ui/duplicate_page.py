"""Duplicate pages — Exact Duplicates and Near Duplicates."""

from __future__ import annotations

import streamlit as st

from sentinel.app.database.database import get_session
from sentinel.app.database import repository as repo
from sentinel.app.core.file_manager import FileManager
from sentinel.app.core.review import (
    clear_group_decision,
    get_group_decisions,
    set_group_decision,
)
from sentinel.app.duplicate_detection.diff_viewer import compute_pixel_diff
from sentinel.app.management.recommendations import RecommendationEngine
from .common import (
    format_size,
    format_dimensions,
    load_preview_image,
    status_badge,
    init_session_state,
)


def render_duplicate_page() -> None:
    """Render either Exact Duplicates or Near Duplicates based on query param."""
    # Determine which sub-section from sidebar label context is unreliable;
    # instead show both sections on one page with tabs.
    init_session_state()

    st.title("Duplicate Detection")
    tab_exact, tab_near = st.tabs(["Exact Duplicates", "Near Duplicates"])

    with tab_exact:
        _render_exact_duplicates()

    with tab_near:
        _render_near_duplicates()


def _render_exact_duplicates() -> None:
    st.subheader("Exact Duplicates (byte-identical, SHA-256)")
    st.caption(
        "Groups of images that are byte-for-byte identical. "
        "One copy is recommended as primary (highest resolution)."
    )

    engine = __import__("sentinel.app.ui.common", fromlist=["_get_engine"])._get_engine()
    with get_session(engine) as session:
        groups = repo.get_exact_groups(session)
        if not groups:
            st.info("No exact duplicate groups found. Run a scan first.")
            return
        decisions = get_group_decisions(session)
        engine_rec = RecommendationEngine(session)
        group_recommendations = {
            g.id: engine_rec.recommend_for_exact_group(g) for g in groups
        }

    total_savings = sum(g.redundant_size_bytes for g in groups)
    st.metric("Total redundant storage", format_size(total_savings))
    st.caption(
        "Keep/dismiss decisions are stored by group content hash, survive "
        "rescans, and are respected by Bulk Cleanup. They are reversible."
    )

    fm = FileManager()

    for g in groups:
        gr = group_recommendations[g.id]
        with st.expander(
            f"Group {g.id} — {g.file_count} images · "
            f"{format_size(g.total_size_bytes)} total · "
            f"{format_size(g.redundant_size_bytes)} redundant",
            expanded=False,
        ):
            members = sorted(g.members, key=lambda m: (not m.is_primary, m.image.file_name))

            # Show members in columns
            cols = st.columns(min(len(members), 4))
            for idx, m in enumerate(members):
                col = cols[idx % len(cols)]
                rec = next((r for r in gr.images if r.image.id == m.image.id), None)
                with col:
                    img = load_preview_image(m.image.path, max_size=200)
                    if img:
                        st.image(img, caption=m.image.file_name, use_container_width=True)
                    else:
                        st.caption(m.image.file_name)
                        st.caption("(preview unavailable)")

                    st.caption(format_dimensions(m.image.width, m.image.height))
                    st.caption(format_size(m.image.size_bytes))
                    if rec and rec.is_recommended:
                        status_badge("RECOMMENDED", "ok")
                    elif m.is_primary:
                        status_badge("PRIMARY", "info")
                    else:
                        status_badge("duplicate", "info")

                    if rec:
                        st.caption(f"Score: {rec.score:.1f}/100")
                        with st.expander("Why this score?", expanded=False):
                            for reason in rec.reasons:
                                st.caption(f"• {reason}")

                    # Action buttons
                    b_col1, b_col2 = st.columns(2)
                    with b_col1:
                        if st.button(
                            "Quarantine", key=f"q_exact_{m.id}", use_container_width=True
                        ):
                            _quarantine_image(fm, m.image)
                    with b_col2:
                        if st.button(
                            "Delete permanently",
                            key=f"d_exact_{m.id}",
                            type="secondary",
                            use_container_width=True,
                        ):
                            _confirm_delete(fm, m.image)

            st.divider()

            # Group-level recommendation
            rec = gr.primary
            if rec:
                st.markdown(
                    f"**Recommended to keep:** `{rec.image.file_name}` "
                    f"(score {rec.score:.1f}/100) — "
                    f"{format_dimensions(rec.image.width, rec.image.height)}, "
                    f"{format_size(rec.image.size_bytes)}."
                )
                if rec.reasons:
                    st.caption("Reasons: " + "; ".join(rec.reasons))

            _render_group_decision(engine, g, decisions.get(g.sha256), rec)


def _render_group_decision(engine, group, decision, rec) -> None:
    """Show and edit the keep/dismiss decision for one exact group."""
    if decision is None:
        st.caption("**Cleanup decision:** none — bulk cleanup uses the recommendation.")
    elif decision.decision == "dismiss":
        st.caption("**Cleanup decision:** dismissed — Bulk Cleanup skips this group.")
    elif decision.keep_file_name:
        st.caption(
            f"**Cleanup decision:** keep `{decision.keep_file_name}` — "
            "Bulk Cleanup only proposes the other copies."
        )
    else:
        st.caption(
            "**Cleanup decision:** keep all copies — Bulk Cleanup skips this group."
        )
    if decision is not None and decision.note:
        st.caption(f"Decision note: {decision.note}")

    col_keep, col_all, col_dismiss, col_clear = st.columns(4)
    with col_keep:
        keep_rec_clicked = st.button(
            "Keep recommended",
            key=f"keep_rec_group_{group.id}",
            disabled=rec is None,
            use_container_width=True,
        )
    with col_all:
        keep_all_clicked = st.button(
            "Keep all copies",
            key=f"keep_all_group_{group.id}",
            use_container_width=True,
        )
    with col_dismiss:
        dismiss_clicked = st.button(
            "Dismiss group",
            key=f"dismiss_group_{group.id}",
            use_container_width=True,
        )
    with col_clear:
        clear_clicked = st.button(
            "Clear decision",
            key=f"clear_group_{group.id}",
            disabled=decision is None,
            use_container_width=True,
        )

    try:
        if keep_rec_clicked and rec is not None:
            with get_session(engine) as session:
                set_group_decision(
                    session,
                    group.id,
                    "keep",
                    keep_image_id=rec.image.id,
                    note="Investigator chose the recommended keeper",
                )
                session.commit()
            st.rerun()
        if keep_all_clicked:
            with get_session(engine) as session:
                set_group_decision(
                    session,
                    group.id,
                    "keep",
                    note="Investigator chose to keep all copies",
                )
                session.commit()
            st.rerun()
        if dismiss_clicked:
            with get_session(engine) as session:
                set_group_decision(
                    session,
                    group.id,
                    "dismiss",
                    note="Investigator dismissed this duplicate group",
                )
                session.commit()
            st.rerun()
        if clear_clicked:
            with get_session(engine) as session:
                clear_group_decision(session, group.id)
                session.commit()
            st.rerun()
    except (LookupError, ValueError) as exc:
        st.error(f"Could not save decision: {exc}")


def _render_near_duplicates() -> None:
    st.subheader("Near Duplicates (visually similar)")
    st.caption(
        "Pairs of images that look similar despite different file contents "
        "(resized, compressed, cropped, rotated, brightness/contrast adjusted, etc.). "
        "Matched using perceptual hashing + ORB feature matching."
    )

    engine = __import__("sentinel.app.ui.common", fromlist=["_get_engine"])._get_engine()
    with get_session(engine) as session:
        edges = repo.get_near_duplicate_edges(session, limit=500)
        if not edges:
            st.info("No near-duplicate pairs found. Run a scan first.")
            return
        rec_engine = RecommendationEngine(session)
        near_recommendations = {
            e.id: rec_engine.recommend_for_near_duplicate_pair(e.image_a, e.image_b)
            for e in edges
        }

    st.metric("Near-duplicate pairs", len(edges))

    fm = FileManager()

    for e in edges:
        gr = near_recommendations[e.id]
        recommended = gr.primary

        with st.expander(
            f"Pair {e.id} — {e.method} · similarity {e.similarity_score:.0%}"
            + (f" (Hamming {e.hamming_distance})" if e.hamming_distance is not None else ""),
            expanded=False,
        ):
            for col, img_obj, label in zip(
                st.columns(2),
                (e.image_a, e.image_b),
                ("Image A", "Image B"),
            ):
                rec = next((r for r in gr.images if r.image.id == img_obj.id), None)
                with col:
                    is_rec = rec and rec.is_recommended
                    st.markdown(f"**{label}**")
                    prev = load_preview_image(img_obj.path, max_size=250)
                    if prev:
                        st.image(prev, caption=img_obj.file_name, use_container_width=True)
                    else:
                        st.caption(img_obj.file_name)
                        st.caption("(preview unavailable)")
                    st.caption(format_dimensions(img_obj.width, img_obj.height))
                    st.caption(format_size(img_obj.size_bytes))
                    st.caption(img_obj.path)

                    if is_rec:
                        status_badge("RECOMMENDED", "ok")
                    else:
                        status_badge("alternative", "info")

                    if rec:
                        st.caption(f"Score: {rec.score:.1f}/100")

                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button(
                            "Quarantine", key=f"q_near_{e.id}_{img_obj.id}",
                            use_container_width=True,
                        ):
                            _quarantine_image(fm, img_obj)
                    with b2:
                        if st.button(
                            "Delete permanently",
                            key=f"d_near_{e.id}_{img_obj.id}",
                            type="secondary",
                            use_container_width=True,
                        ):
                            _confirm_delete(fm, img_obj)

            _render_near_diff(e)

            st.divider()
            st.caption(
                f"Matching method: {e.method} · "
                f"Combined similarity score: {e.similarity_score:.2f}"
            )
            if recommended:
                st.caption(
                    f"🏆 Recommended to keep: **{recommended.image.file_name}** "
                    f"(score {recommended.score:.1f}/100)"
                )

    # Render any pending delete confirmation
    render_delete_confirmation()


def _render_near_diff(edge) -> None:
    """Lazily compute and render a pixel-level diff for one near-duplicate pair."""
    key = f"_near_diff_{edge.id}"
    label = "Recompute visual diff" if key in st.session_state else "Compute visual diff"
    if st.button(label, key=f"diff_near_{edge.id}", use_container_width=True):
        with st.spinner("Computing pixel-level difference..."):
            st.session_state[key] = compute_pixel_diff(
                edge.image_a.path, edge.image_b.path
            )
        st.rerun()

    result = st.session_state.get(key)
    if result is None:
        return
    if result.error:
        st.error(result.error)
        return

    import cv2

    diff_rgb = cv2.cvtColor(result.diff_image, cv2.COLOR_BGR2RGB)
    st.image(
        diff_rgb,
        caption="Image A | Difference heatmap (red = above threshold) | Image B",
        use_container_width=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Pixels differing", f"{result.pixel_diff_percent:.1f}%")
    c2.metric("Mean absolute difference", f"{result.mean_abs_diff:.1f}/255")
    c3.metric(
        "Structural similarity (proxy)",
        f"{result.ssim_score:.3f}" if result.ssim_score is not None else "—",
    )
    png_bytes = _diff_png_bytes(result.diff_image)
    if png_bytes:
        st.download_button(
            "Download diff image",
            data=png_bytes,
            file_name=f"sentinel-diff-pair-{edge.id}.png",
            mime="image/png",
            key=f"diff_download_{edge.id}",
            use_container_width=True,
        )
    st.caption(
        "Both images are resized to a common size before comparison. The "
        "heatmap is an illustrative aid for reviewing why a pair was matched, "
        "not proof of manipulation or authorship."
    )


def _diff_png_bytes(diff_image) -> bytes:
    """Encode a BGR diff composite as PNG bytes for download."""
    try:
        import cv2

        ok, buffer = cv2.imencode(".png", diff_image)
        return buffer.tobytes() if ok else b""
    except Exception:
        return b""


def _quarantine_image(fm: FileManager, image) -> None:
    """Quarantine an image and record the action."""
    result = fm.quarantine(image.path)
    if result.success:
        st.success(f"Quarantined: {result.destination_path}")
    else:
        st.error(f"Quarantine failed: {result.message}")
    st.rerun()


def _confirm_delete(fm: FileManager, image) -> None:
    """Show a confirmation before permanent deletion."""
    st.session_state["_pending_delete"] = {
        "image_id": image.id,
        "path": image.path,
        "file_name": image.file_name,
    }
    st.rerun()


# Render pending delete confirmation if set
def render_delete_confirmation() -> None:
    """Render a delete confirmation dialog if one is pending."""
    pending = st.session_state.get("_pending_delete")
    if not pending:
        return

    st.warning(
        f"⚠️ Permanently delete **{pending['file_name']}**?\n\n"
        f"Path: `{pending['path']}`\n\n"
        "This action cannot be undone. Consider quarantining instead."
    )
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        if st.button("Yes, delete", type="secondary", key="confirm_delete_yes"):
            _execute_delete(pending)
    with col2:
        if st.button("Cancel", key="confirm_delete_no"):
            st.session_state["_pending_delete"] = None
            st.rerun()


def _execute_delete(pending: dict) -> None:
    from sentinel.app.database.database import get_session
    from sentinel.app.database import repository as repo
    from sentinel.app.core.file_manager import FileManager

    fm = FileManager()
    result = fm.delete_permanent(pending["path"])
    if result.success:
        st.success(f"Deleted: {pending['file_name']}")
    else:
        st.error(f"Delete failed: {result.message}")

    # Log the action in the DB
    engine = __import__("sentinel.app.ui.common", fromlist=["_get_engine"])._get_engine()
    with get_session(engine) as session:
        image = repo.get_image_by_path(session, pending["path"])
        repo.add_user_action(
            session,
            action_type="delete",
            image=image,
            source_path=pending["path"],
            details="Permanent deletion via dashboard",
        )
        session.commit()

    st.session_state["_pending_delete"] = None
    st.rerun()
