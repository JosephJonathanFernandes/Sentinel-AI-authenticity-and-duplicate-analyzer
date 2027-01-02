"""Bulk Cleanup — plan, preview, and quarantine redundant or corrupted files.

Every run is quarantine-only: nothing is permanently deleted here. Plans are
built as a dry run and must be explicitly confirmed before any file moves.
"""

from __future__ import annotations

import streamlit as st

from sentinel.app.database.database import get_session
from sentinel.app.management.bulk import (
    BulkCleanupPlanner,
    CleanupPlan,
    execute_plan,
)
from .common import _get_engine, format_size


_SCOPE_OPTIONS = {
    "Exact duplicates (keep best copy)": "exact",
    "Near-duplicate copies": "near",
    "Corrupted files": "corrupted",
}


def render_cleanup_page() -> None:
    st.title("Bulk Cleanup")
    st.markdown(
        "Build a **quarantine-only** cleanup plan for redundant or corrupted "
        "files. Nothing is deleted: files move to the quarantine folder where "
        "you can restore them from Settings."
    )

    flash = st.session_state.pop("_cleanup_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    engine = _get_engine()

    st.subheader("1. Choose what to plan")
    selected = st.multiselect(
        "Cleanup scope",
        options=list(_SCOPE_OPTIONS.keys()),
        default=[
            "Exact duplicates (keep best copy)",
            "Near-duplicate copies",
        ],
        help=(
            "Exact and near-duplicate planning always protects the recommended "
            "keeper of every group. Corrupted files are files indexed as "
            "unreadable that still exist on disk."
        ),
    )
    st.caption(
        "Exact-duplicate groups marked **dismiss** (or **keep all copies**) on "
        "the Exact Duplicates page are skipped, and an investigator-chosen "
        "keeper is protected from every cleanup scope."
    )

    if st.button("Build cleanup plan (dry run)", type="primary"):
        scope_keys = [_SCOPE_OPTIONS[label] for label in selected]
        if not scope_keys:
            st.warning("Select at least one scope.")
        else:
            with get_session(engine) as session:
                planner = BulkCleanupPlanner(session)
                plans = [planner.plan(scope=scope) for scope in scope_keys]
            plan = _merge_plans(plans)
            st.session_state["_cleanup_plan"] = plan
            st.session_state.pop("_cleanup_result", None)

    plan: CleanupPlan | None = st.session_state.get("_cleanup_plan")
    if plan is None:
        st.info(
            "No plan built yet. Choose a scope and build a dry-run plan to see "
            "which files would be quarantined."
        )
        return

    st.divider()
    st.subheader("2. Review the plan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Files to quarantine", plan.total_files)
    c2.metric("Space reclaimed", format_size(plan.total_bytes))
    c3.metric("Groups involved", plan.group_count)

    for warning in plan.warnings:
        st.warning(warning)

    if not plan.actions:
        return

    st.dataframe(
        plan.as_rows(),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "The recommended keeper of each group is never in this list. If a "
        "file is missing by execution time it is skipped safely."
    )

    st.divider()
    st.subheader("3. Execute (quarantine only)")
    st.caption("No files are permanently deleted. All actions are audit-logged.")

    if st.button("Simulate execution (no files moved)"):
        with get_session(engine) as session:
            result = execute_plan(session, plan, dry_run=True)
        st.session_state["_cleanup_result"] = result
        st.info(
            f"Dry run: {result.skipped} file(s) missing; "
            f"{len(result.details) - result.skipped} would be quarantined."
        )

    confirm = st.checkbox(
        "I understand these files will be moved to quarantine, not deleted "
        "(restorable from Settings).",
        key="cleanup_confirm",
    )
    if st.button(
        "Quarantine selected files",
        type="secondary",
        disabled=not confirm,
    ):
        with get_session(engine) as session:
            result = execute_plan(session, plan, confirm=True)
        st.session_state["_cleanup_result"] = result
        st.session_state.pop("_cleanup_plan", None)
        st.session_state["_cleanup_flash"] = (
            "success" if result.failed == 0 else "error",
            f"Quarantined {result.quarantined} file(s), reclaiming "
            f"{format_size(result.bytes_freed)}. "
            f"Failed: {result.failed}, skipped: {result.skipped}.",
        )
        st.rerun()

    result = st.session_state.get("_cleanup_result")
    if result is not None:
        st.subheader("Last execution result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Quarantined", result.quarantined)
        r2.metric("Failed", result.failed)
        r3.metric("Skipped", result.skipped)
        if result.details:
            st.dataframe(result.details, use_container_width=True, hide_index=True)


def _merge_plans(plans: list[CleanupPlan]) -> CleanupPlan:
    """Merge per-scope plans, deduplicating by image id and path."""
    merged = CleanupPlan(scope="+".join(p.scope for p in plans))
    seen_ids: set[int] = set()
    seen_paths: set[str] = set()
    for plan in plans:
        merged.warnings.extend(plan.warnings)
        for action in plan.actions:
            if action.image_id in seen_ids or action.path in seen_paths:
                continue
            seen_ids.add(action.image_id)
            seen_paths.add(action.path)
            merged.actions.append(action)
    if not merged.actions and not merged.warnings:
        merged.warnings.append("No safe cleanup actions found for this scope.")
    return merged
