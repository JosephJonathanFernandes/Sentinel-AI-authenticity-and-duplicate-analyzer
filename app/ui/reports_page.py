"""Reports page — CSV/JSON export and scan summaries."""

from __future__ import annotations

from pathlib import Path
import csv
import io
import json
from datetime import datetime, timezone

import streamlit as st

from sentinel.app.config import REPORTS_DIR
from sentinel.app.database.database import get_session
from sentinel.app.database import repository as repo
from sentinel.app.reports.case_report import (
    CaseReportError,
    build_case_report,
    case_report_to_csv_bytes,
    case_report_to_json_bytes,
    export_case_report,
    verify_case_report,
)
from sentinel.app.reports.pdf_report import (
    generate_case_report_pdf,
    generate_pdf_report,
)
from .common import format_size


def render_reports_page() -> None:
    st.title("Reports")
    st.markdown(
        "Export scan results as CSV or JSON, or generate a **verifiable case "
        "report** with lineage, forensic triage, payload findings, tags/notes, "
        "audit-ledger state, and a SHA-256 integrity manifest."
    )

    flash = st.session_state.pop("_reports_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    engine = __import__("sentinel.app.ui.common", fromlist=["_get_engine"])._get_engine()

    with get_session(engine) as session:
        total_images = repo.count_images(session)
        exact_groups = repo.get_exact_groups(session)
        near_edges = repo.get_near_duplicate_edges(session, limit=10000)
        ai_results = repo.get_ai_results(session, limit=10000)
        report = _build_report(
            session,
            exact_groups,
            near_edges,
            ai_results,
            savings=sum(g.redundant_size_bytes for g in exact_groups),
            total_images=total_images,
        )
        case_report = build_case_report(session)

    savings = sum(g.redundant_size_bytes for g in exact_groups)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Images in database", total_images)
    c2.metric("Exact duplicate groups", len(exact_groups))
    c3.metric("Near-duplicate pairs", len(near_edges))
    c4.metric("AI results", len(ai_results))
    c5.metric("Potential storage savings", format_size(savings))

    st.divider()
    st.subheader("Scan report export")
    col_csv, col_json, col_pdf = st.columns(3)
    with col_csv:
        csv_bytes = _report_to_csv(report)
        st.download_button(
            "Download CSV report",
            data=csv_bytes,
            file_name=f"sentinel_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_json:
        json_bytes = _report_to_json(report)
        st.download_button(
            "Download JSON report",
            data=json_bytes,
            file_name=f"sentinel_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_pdf:
        try:
            pdf_bytes = generate_pdf_report(report)
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"sentinel_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as exc:
            st.button(
                "PDF report unavailable",
                disabled=True,
                use_container_width=True,
                help=str(exc),
            )

    st.divider()
    _render_case_report_section(engine, case_report)

    st.divider()
    st.subheader("Report preview (JSON)")
    st.json(report, expanded=False)


def _render_case_report_section(engine, case_report: dict) -> None:
    st.subheader("Verifiable case report")
    manifest = case_report.get("manifest") or {}
    st.caption(
        "Includes duplicate groups, near pairs, AI results, lineage families, "
        "forensic triage, payload findings, tags/notes/review status, and "
        "audit-ledger state. The embedded SHA-256 manifest detects edits to "
        "the exported JSON; it is a self-check, not a notarisation."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Triaged images", len(case_report.get("forensic_triage_results", [])))
    m2.metric("Payload findings", len(case_report.get("payload_findings", [])))
    m3.metric(
        "Audit ledger",
        (case_report.get("summary") or {}).get("audit_status", "unknown"),
    )
    st.caption(f"**Manifest content SHA-256:** `{manifest.get('content_sha256', '')}`")

    col_json, col_csv, col_pdf, col_export = st.columns(4)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    with col_json:
        st.download_button(
            "Download case report (JSON)",
            data=case_report_to_json_bytes(case_report),
            file_name=f"sentinel_case_{stamp}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_csv:
        st.download_button(
            "Download case report (CSV)",
            data=case_report_to_csv_bytes(case_report),
            file_name=f"sentinel_case_{stamp}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_pdf:
        try:
            pdf_bytes = generate_case_report_pdf(case_report)
            st.download_button(
                "Download case report (PDF)",
                data=pdf_bytes,
                file_name=f"sentinel_case_{stamp}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as exc:
            st.button(
                "Case PDF unavailable",
                disabled=True,
                use_container_width=True,
                help=str(exc),
            )
    with col_export:
        if st.button("Export case report JSON", use_container_width=True):
            with get_session(engine) as session:
                written, report = export_case_report(session)
            st.session_state["_reports_flash"] = (
                "success",
                f"Case report exported to {written} "
                f"(content SHA-256 {report['manifest']['content_sha256'][:16]}…)",
            )
            st.rerun()

    st.markdown("**Verify an exported case report**")
    path = st.text_input(
        "Case report JSON path",
        placeholder=str(Path(REPORTS_DIR) / "case-report-YYYYMMDD-HHMMSS.json"),
        key="case_report_verify_path",
    )
    if st.button("Verify case report"):
        try:
            verification = verify_case_report(path)
        except CaseReportError as exc:
            st.error(f"Cannot verify: {exc}")
        else:
            if verification.valid:
                st.success(
                    "Case report verified: manifest, content hash, and all "
                    "section hashes match "
                    f"(content SHA-256 {verification.actual_content_sha256[:16]}…)."
                )
            else:
                st.error("Case report verification FAILED.")
                for problem in verification.problems:
                    st.error(f"• {problem}")
            st.json(verification.as_dict(), expanded=False)


def _build_report(
    session,
    exact_groups,
    near_edges,
    ai_results,
    savings,
    *,
    total_images: int | None = None,
) -> dict:
    """Assemble a report dictionary from database contents."""
    if total_images is None:
        total_images = repo.count_images(session)
    exact_group_list = []
    for g in exact_groups:
        members = []
        for m in g.members:
            members.append(
                {
                    "image_id": m.image_id,
                    "file_name": m.image.file_name,
                    "path": m.image.path,
                    "size_bytes": m.image.size_bytes,
                    "width": m.image.width,
                    "height": m.image.height,
                    "format": m.image.format,
                    "sha256": m.image.sha256,
                    "is_primary": m.is_primary,
                }
            )
        exact_group_list.append(
            {
                "group_id": g.id,
                "sha256": g.sha256,
                "file_count": g.file_count,
                "total_size_bytes": g.total_size_bytes,
                "redundant_size_bytes": g.redundant_size_bytes,
                "members": members,
            }
        )

    near_dup_list = []
    for e in near_edges:
        near_dup_list.append(
            {
                "edge_id": e.id,
                "image_a": {
                    "image_id": e.image_a.id,
                    "file_name": e.image_a.file_name,
                    "path": e.image_a.path,
                },
                "image_b": {
                    "image_id": e.image_b.id,
                    "file_name": e.image_b.file_name,
                    "path": e.image_b.path,
                },
                "similarity_score": e.similarity_score,
                "hamming_distance": e.hamming_distance,
                "method": e.method,
            }
        )

    ai_list = []
    for r in ai_results:
        ai_list.append(
            {
                "image_id": r.image_id,
                "file_name": r.image.file_name,
                "path": r.image.path,
                "label": r.label,
                "confidence": r.confidence,
                "model_version": r.model_version,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_images": total_images,
            "exact_duplicate_groups": len(exact_group_list),
            "near_duplicate_pairs": len(near_dup_list),
            "potential_savings_bytes": savings,
            "ai_generated_count": sum(1 for r in ai_results if r.label == "ai_generated"),
            "ai_authentic_count": sum(1 for r in ai_results if r.label == "authentic"),
            "ai_uncertain_count": sum(1 for r in ai_results if r.label == "uncertain"),
        },
        "exact_duplicate_groups": exact_group_list,
        "near_duplicate_pairs": near_dup_list,
        "ai_detection_results": ai_list,
    }


def _report_to_csv(report: dict) -> bytes:
    """Flatten the report into CSV bytes."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["SENTINEL Scan Report"])
    writer.writerow(["Generated at", report["generated_at"]])
    writer.writerow([])

    writer.writerow(["Summary"])
    for k, v in report["summary"].items():
        writer.writerow([k, v])
    writer.writerow([])

    writer.writerow(["Exact Duplicate Groups"])
    writer.writerow(
        ["group_id", "sha256", "file_count", "total_size_bytes", "redundant_size_bytes"]
    )
    for g in report["exact_duplicate_groups"]:
        writer.writerow(
            [
                g["group_id"],
                g["sha256"],
                g["file_count"],
                g["total_size_bytes"],
                g["redundant_size_bytes"],
            ]
        )
    writer.writerow([])

    writer.writerow(["Exact Duplicate Members"])
    writer.writerow(
        ["group_id", "image_id", "file_name", "path", "size_bytes", "width", "height", "format", "sha256", "is_primary"]
    )
    for g in report["exact_duplicate_groups"]:
        for m in g["members"]:
            writer.writerow(
                [
                    g["group_id"],
                    m["image_id"],
                    m["file_name"],
                    m["path"],
                    m["size_bytes"],
                    m["width"],
                    m["height"],
                    m["format"],
                    m["sha256"],
                    m["is_primary"],
                ]
            )
    writer.writerow([])

    writer.writerow(["Near Duplicate Pairs"])
    writer.writerow(
        ["edge_id", "image_a", "image_b", "similarity_score", "hamming_distance", "method"]
    )
    for p in report["near_duplicate_pairs"]:
        writer.writerow(
            [
                p["edge_id"],
                p["image_a"]["file_name"],
                p["image_b"]["file_name"],
                p["similarity_score"],
                p["hamming_distance"],
                p["method"],
            ]
        )
    writer.writerow([])

    writer.writerow(["AI Detection Results"])
    writer.writerow(["image_id", "file_name", "path", "label", "confidence", "model_version"])
    for r in report["ai_detection_results"]:
        writer.writerow(
            [r["image_id"], r["file_name"], r["path"], r["label"], r["confidence"], r["model_version"]]
        )

    return output.getvalue().encode("utf-8")


def _report_to_json(report: dict) -> bytes:
    return json.dumps(report, indent=2, default=str).encode("utf-8")
