"""Image Lineage page — derivative family trees from duplicate links.

Read-only view over exact-duplicate groups and near-duplicate edges.  It shows
each connected family, a canonical reference copy chosen by a documented
best-available heuristic, and the observable differences between members.
The root is a reference for comparison, not a claim about which file was
created first.
"""

from __future__ import annotations

import streamlit as st

from sentinel.app.core.lineage import build_families
from sentinel.app.database.database import get_session
from .common import (
    _get_engine,
    format_dimensions,
    format_size,
    load_preview_image,
)


def render_lineage_page() -> None:
    st.title("Image Lineage")
    st.markdown(
        "Reconstruct **derivative families**: groups of files connected by "
        "exact-duplicate or near-duplicate links. Each family gets a "
        "**canonical reference** chosen by a best-available-copy heuristic "
        "(healthy, on disk, largest pixel area, largest file). Relative "
        "differences — scaling, aspect changes, re-encoding density, format "
        "changes, perceptual distance — are reported as observations, not "
        "proof of which file came first."
    )

    with get_session(_get_engine()) as session:
        families = build_families(session)

    if not families:
        st.info(
            "No derivative families yet. Scan a folder containing duplicate or "
            "near-duplicate images first."
        )
        return

    total_members = sum(f.member_count for f in families)
    total_bytes = sum(f.total_bytes for f in families)
    redundant_bytes = sum(f.redundant_bytes for f in families)
    max_depth = max(f.max_depth for f in families)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Derivative families", len(families))
    c2.metric("Images in families", total_members)
    c3.metric("Potential redundant bytes", format_size(redundant_bytes))
    c4.metric("Deepest chain (hops)", max_depth)

    st.caption(
        f"Families cover {format_size(total_bytes)} in total. "
        "Lineage is computed only from duplicate links and indexed metadata; "
        "it never affects AI classification."
    )
    st.divider()

    labels = [
        f"{family.root_file_name} — {family.member_count} member(s), "
        f"depth {family.max_depth}, {format_size(family.total_bytes)}"
        for family in families
    ]
    selected_label = st.selectbox("Select a family", labels, key="lineage_family")
    family = families[labels.index(selected_label)]
    root = family.root

    st.subheader(f"Canonical reference: {root.file_name}")
    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Dimensions", format_dimensions(root.width, root.height))
    rc2.metric("Size", format_size(root.size_bytes))
    rc3.metric("Format", (root.format or root.extension or "—").upper())
    rc4.metric("Members", family.member_count)

    st.caption(
        f"Family `{family.family_id}` · root image id {family.root_image_id} · "
        f"near-duplicate edges {family.near_edge_count} · "
        f"exact copies {family.exact_copy_count} · "
        f"formats {', '.join(family.formats) or '—'}"
    )
    st.caption(
        "Canonical reference heuristic: non-corrupted, file present on disk, "
        "largest pixel area, largest byte size, then lowest image id. "
        "This is not a claim of original authorship."
    )

    st.markdown("### Members")
    st.dataframe(family.as_rows(), use_container_width=True, hide_index=True)

    if family.links:
        st.markdown("### Family links")
        st.caption(
            "Discovery edges used to traverse the family from the canonical "
            "reference (shortest-hop BFS tree, exact matches preferred when "
            "both exact and near links exist for a pair)."
        )
        st.dataframe(
            family.as_link_rows(),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Relative signal details")
    for member in family.members:
        title = (
            f"{member.file_name} — {member.relation.replace('_', ' ')} "
            f"(depth {member.depth})"
        )
        with st.expander(title, expanded=member.is_root):
            if not member.signals:
                st.caption("No relative signals recorded.")
            for signal in member.signals:
                st.markdown(f"- {signal}")
            if member.path:
                st.caption(f"Path: `{member.path}`")

    previewable = [m for m in family.members if m.file_exists][:6]
    if previewable:
        st.markdown("### Preview")
        columns = st.columns(min(3, len(previewable)))
        for index, member in enumerate(previewable):
            image = load_preview_image(member.path, max_size=260)
            if image is None:
                continue
            with columns[index % len(columns)]:
                st.image(image, caption=member.file_name)
