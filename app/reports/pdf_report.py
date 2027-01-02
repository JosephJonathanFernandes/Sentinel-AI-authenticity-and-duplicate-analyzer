"""PDF report generation for Sentinel.

Uses ReportLab (already installed) to produce a self-contained PDF scan
report containing the summary, exact duplicate groups, near-duplicate pairs,
and AI detection results.  This is an optional extension to the CSV/JSON
reports already provided by reports_page.py.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

from sentinel.app.config import REPORTS_DIR


def _styles() -> dict:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#1a1a2e"),
            spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "H2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#16213e"),
            spaceBefore=14, spaceAfter=6,
        ),
        "body": styles["BodyText"],
        "small": ParagraphStyle(
            "Small", parent=styles["BodyText"], fontSize=8, leading=10,
            textColor=colors.HexColor("#4a4a4a"),
        ),
    }


def _header_footer(canvas, doc):
    """Draw a simple header/footer on each page."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(0.75 * inch, 0.5 * inch, "SENTINEL — Scan Report")
    canvas.drawRightString(
        letter[0] - 0.75 * inch, 0.5 * inch,
        f"Page {doc.page} | Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
    )
    canvas.restoreState()


def generate_pdf_report(report: dict) -> bytes:
    """Generate a PDF report from a report dictionary (same shape as the JSON report).

    Parameters
    ----------
    report : dict
        Output of `_build_report` from reports_page.py — contains
        ``summary``, ``exact_duplicate_groups``, ``near_duplicate_pairs``,
        ``ai_detection_results``, and ``generated_at``.

    Returns
    -------
    bytes
        PDF document bytes.
    """
    styles = _styles()
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.75 * inch, bottomMargin=0.85 * inch,
        title="SENTINEL Scan Report",
        author="Sentinel — Image Authenticity & Duplicate Analyzer",
    )

    story: list = []

    # ---- Title block ----
    story.append(Paragraph("SENTINEL — Scan Report", styles["title"]))
    story.append(
        Paragraph(
            f"Generated: {report.get('generated_at', datetime.now(timezone.utc).isoformat())}",
            styles["small"],
        )
    )
    story.append(Spacer(1, 8))

    # ---- Summary section ----
    story.append(Paragraph("1. Scan Summary", styles["h2"]))
    summary = report.get("summary", {})
    summary_rows = [
        ["Metric", "Value"],
        ["Total images scanned", str(summary.get("total_images", 0))],
        ["Exact duplicate groups", str(summary.get("exact_duplicate_groups", 0))],
        ["Near-duplicate pairs", str(summary.get("near_duplicate_pairs", 0))],
        ["Potential savings (bytes)", str(summary.get("potential_savings_bytes", 0))],
        ["AI-generated count", str(summary.get("ai_generated_count", 0))],
        ["AI authentic count", str(summary.get("ai_authentic_count", 0))],
        ["AI inconclusive count", str(summary.get("ai_uncertain_count", 0))],
    ]
    summary_table = Table(summary_rows, colWidths=[2.6 * inch, 3.4 * inch])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # ---- Exact duplicates ----
    story.append(Paragraph("2. Exact Duplicate Groups", styles["h2"]))
    exact_groups = report.get("exact_duplicate_groups", [])
    if not exact_groups:
        story.append(Paragraph("No exact duplicate groups found.", styles["body"]))
    else:
        exact_rows = [
            ["Group ID", "SHA-256 (prefix)", "Files", "Total (bytes)", "Redundant (bytes)"]
        ]
        for g in exact_groups:
            exact_rows.append([
                str(g["group_id"]),
                (g.get("sha256") or "")[:16] + "...",
                str(g["file_count"]),
                str(g["total_size_bytes"]),
                str(g["redundant_size_bytes"]),
            ])
        exact_table = Table(
            exact_rows,
            colWidths=[0.7 * inch, 1.6 * inch, 0.5 * inch, 1.0 * inch, 1.2 * inch],
            repeatRows=1,
        )
        exact_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(exact_table)
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                "Total redundant storage: "
                f"{sum(g.get('redundant_size_bytes', 0) for g in exact_groups):,} bytes",
                styles["small"],
            )
        )

    # ---- Near duplicates ----
    story.append(PageBreak())
    story.append(Paragraph("3. Near-Duplicate Pairs", styles["h2"]))
    near_pairs = report.get("near_duplicate_pairs", [])
    if not near_pairs:
        story.append(Paragraph("No near-duplicate pairs found.", styles["body"]))
    else:
        near_rows = [
            ["Pair ID", "Method", "Similarity", "Hamming", "Image A", "Image B"]
        ]
        for p in near_pairs[:50]:  # cap rows for readability
            near_rows.append([
                str(p["edge_id"]),
                p.get("method", "—"),
                f"{p.get('similarity_score', 0):.0%}",
                str(p.get("hamming_distance") or "—"),
                p["image_a"]["file_name"][:28],
                p["image_b"]["file_name"][:28],
            ])
        near_table = Table(
            near_rows,
            colWidths=[0.55 * inch, 0.75 * inch, 0.85 * inch, 0.6 * inch, 1.5 * inch, 1.5 * inch],
            repeatRows=1,
        )
        near_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(near_table)
        if len(near_pairs) > 50:
            story.append(Paragraph(
                f"Showing first 50 of {len(near_pairs)} pairs.", styles["small"]
            ))

    # ---- AI detection ----
    story.append(Spacer(1, 12))
    story.append(Paragraph("4. AI Detection Results", styles["h2"]))
    ai_results = report.get("ai_detection_results", [])
    if not ai_results:
        story.append(Paragraph("No AI detection results available.", styles["body"]))
    else:
        ai_rows = [
            ["Image", "Label", "Confidence", "Model version"]
        ]
        for r in ai_results[:50]:
            ai_rows.append([
                r["file_name"][:34],
                r.get("label", "—").replace("_", " ").title(),
                f"{r.get('confidence', 0):.0%}",
                r.get("model_version") or "—",
            ])
        ai_table = Table(
            ai_rows,
            colWidths=[2.2 * inch, 1.5 * inch, 0.9 * inch, 1.4 * inch],
            repeatRows=1,
        )
        ai_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(ai_table)
        if len(ai_results) > 50:
            story.append(Paragraph(
                f"Showing first 50 of {len(ai_results)} results.", styles["small"]
            ))

    # ---- Footer note ----
    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "Sentinel — AI Authenticity & Intelligent Duplicate Image Analyzer. "
        "All processing performed locally. AI detection results are probabilistic "
        "and should be reviewed manually; they are not 100% certain.",
        styles["small"],
    ))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    pdf_bytes = buf.getvalue()
    buf.close()
    return pdf_bytes


def _xml_escape(value) -> str:
    """Escape text for ReportLab Paragraph markup."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _case_table(rows: list[list[str]], col_widths: list[float], font_size: float = 7.5):
    """Build a styled report table for the case report PDF."""
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#f2f2f2")],
                ),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def generate_case_report_pdf(report: dict) -> bytes:
    """Generate a PDF from a verifiable case report dictionary.

    Includes the integrity manifest (content and section SHA-256 hashes),
    summary, review/triage status, duplicate groups, near pairs, AI results,
    lineage summary, forensic triage findings, payload findings, annotations,
    and audit-ledger state.  Rows are capped for readability; the JSON export
    remains the complete machine-verifiable artefact.
    """
    styles = _styles()
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.85 * inch,
        title=report.get("title") or "SENTINEL Case Report",
        author="Sentinel — Image Authenticity & Duplicate Analyzer",
    )

    story: list = []
    story.append(
        Paragraph(
            _xml_escape(report.get("title") or "SENTINEL — Case Report"),
            styles["title"],
        )
    )
    story.append(
        Paragraph(
            f"Generated: {_xml_escape(report.get('generated_at', ''))} · "
            f"Report version: {_xml_escape(report.get('report_version', ''))}",
            styles["small"],
        )
    )
    story.append(Spacer(1, 8))

    # ---- Integrity manifest ----
    story.append(Paragraph("1. Integrity Manifest", styles["h2"]))
    manifest = report.get("manifest") or {}
    story.append(
        Paragraph(
            "SHA-256 digest of the canonical JSON report content (excluding the "
            "manifest). Verify the exported JSON with verify_case_report() or "
            "any SHA-256 tool. This is a self-check, not a notarisation.",
            styles["small"],
        )
    )
    story.append(Spacer(1, 4))
    manifest_rows = [
        ["Field", "Value"],
        ["Algorithm", str(manifest.get("algorithm", ""))],
        ["Report type", str(manifest.get("report_type", ""))],
        ["Report version", str(manifest.get("report_version", ""))],
        ["Content SHA-256", str(manifest.get("content_sha256", ""))],
    ]
    story.append(
        _case_table(manifest_rows, [1.5 * inch, 5.0 * inch], font_size=7.5)
    )
    story.append(Spacer(1, 6))
    section_hashes = manifest.get("section_hashes") or {}
    if section_hashes:
        section_rows = [["Section", "SHA-256"]]
        for section, digest in sorted(section_hashes.items()):
            section_rows.append([str(section), str(digest)])
        story.append(
            _case_table(section_rows, [1.8 * inch, 4.7 * inch], font_size=6.5)
        )
    story.append(Spacer(1, 8))

    # ---- Summary ----
    story.append(Paragraph("2. Case Summary", styles["h2"]))
    summary = report.get("summary") or {}
    triage = summary.get("triage") or {}
    ai_batch = summary.get("ai_batch") or {}
    review_counts = summary.get("review_status_counts") or {}
    summary_rows = [
        ["Metric", "Value"],
        ["Total images", str(summary.get("total_images", 0))],
        ["Exact duplicate groups", str(summary.get("exact_duplicate_groups", 0))],
        ["Near-duplicate pairs", str(summary.get("near_duplicate_pairs", 0))],
        [
            "Potential savings (bytes)",
            str(summary.get("potential_savings_bytes", 0)),
        ],
        ["AI generated", str(summary.get("ai_generated_count", 0))],
        ["AI authentic", str(summary.get("ai_authentic_count", 0))],
        ["AI uncertain", str(summary.get("ai_uncertain_count", 0))],
        [
            "AI batch coverage",
            f"{ai_batch.get('batch_results', 0)} / "
            f"{ai_batch.get('indexed_images', 0)} indexed",
        ],
        [
            "AI batch errors",
            str((ai_batch.get("by_label") or {}).get("error", 0)),
        ],
        ["Annotated images", str(summary.get("annotated_images", 0))],
        [
            "Review statuses",
            ", ".join(f"{k}: {v}" for k, v in sorted(review_counts.items())),
        ],
        [
            "Triage coverage",
            f"{triage.get('triaged_images', 0)} / "
            f"{triage.get('indexed_images', 0)} indexed",
        ],
        [
            "Triage priorities",
            ", ".join(
                f"{k}: {v}" for k, v in sorted((triage.get("by_priority") or {}).items())
            ),
        ],
        ["Payload findings", str(summary.get("payload_finding_count", 0))],
        ["Audit ledger status", str(summary.get("audit_status", "unknown"))],
    ]
    story.append(_case_table(summary_rows, [2.2 * inch, 4.3 * inch], font_size=8))
    story.append(Spacer(1, 8))

    # ---- Exact duplicates ----
    story.append(Paragraph("3. Exact Duplicate Groups", styles["h2"]))
    groups = report.get("exact_duplicate_groups") or []
    if not groups:
        story.append(Paragraph("No exact duplicate groups recorded.", styles["body"]))
    else:
        group_rows = [
            ["Group", "Files", "Redundant (bytes)", "Decision", "Keeper"]
        ]
        for group in groups[:50]:
            decision = group.get("decision") or {}
            group_rows.append(
                [
                    str(group.get("group_id")),
                    str(group.get("file_count")),
                    str(group.get("redundant_size_bytes")),
                    str(decision.get("decision") or "—"),
                    str(decision.get("keep_file_name") or "—"),
                ]
            )
        story.append(
            _case_table(
                group_rows,
                [0.6 * inch, 0.6 * inch, 1.4 * inch, 1.0 * inch, 2.0 * inch],
                font_size=7.5,
            )
        )
        if len(groups) > 50:
            story.append(
                Paragraph(
                    f"Showing first 50 of {len(groups)} groups (see JSON for all).",
                    styles["small"],
                )
            )
    story.append(Spacer(1, 8))

    # ---- AI results ----
    story.append(Paragraph("4. AI Detection Results (independent engine)", styles["h2"]))
    ai_results = report.get("ai_detection_results") or []
    if not ai_results:
        story.append(Paragraph("No AI detection results recorded.", styles["body"]))
    else:
        ai_rows = [["Image", "Label", "Confidence", "Model version"]]
        for result in ai_results[:50]:
            ai_rows.append(
                [
                    str(result.get("file_name", ""))[:32],
                    str(result.get("label", "")).replace("_", " ").title(),
                    f"{float(result.get('confidence') or 0):.0%}",
                    str(result.get("model_version") or "—"),
                ]
            )
        story.append(
            _case_table(
                ai_rows,
                [2.1 * inch, 1.3 * inch, 0.9 * inch, 1.5 * inch],
                font_size=7.5,
            )
        )
        if len(ai_results) > 50:
            story.append(
                Paragraph(
                    f"Showing first 50 of {len(ai_results)} results (see JSON for all).",
                    styles["small"],
                )
            )
    ai_batch_rows = report.get("ai_batch_results") or []
    if ai_batch_rows:
        batch_errors = [
            row for row in ai_batch_rows if row.get("label") == "error"
        ]
        coverage = (
            f"Batch AI coverage: {len(ai_batch_rows)} images processed "
            f"({len(ai_batch_rows) - len(batch_errors)} classified, "
            f"{len(batch_errors)} errors). Labels are probabilistic model "
            "outputs, independent of forensic and duplicate findings."
        )
        story.append(Paragraph(coverage, styles["small"]))
        if batch_errors:
            error_rows = [["Image", "Error"]]
            for row in batch_errors[:10]:
                error_rows.append(
                    [
                        str(row.get("file_name") or row.get("image_id") or "")[:32],
                        str(row.get("error") or "")[:110],
                    ]
                )
            story.append(Spacer(1, 4))
            story.append(
                _case_table(
                    error_rows,
                    [1.8 * inch, 4.7 * inch],
                    font_size=7,
                )
            )
    story.append(Spacer(1, 8))

    # ---- Triage findings ----
    story.append(Paragraph("5. Forensic Triage Findings (advisory)", styles["h2"]))
    triage_rows = report.get("forensic_triage_results") or []
    if not triage_rows:
        story.append(
            Paragraph("No batch forensic triage results recorded.", styles["body"])
        )
    else:
        rows = [["Image", "Priority", "Forensic", "Payload", "Trailing", "Sigs"]]
        for row in triage_rows[:50]:
            rows.append(
                [
                    str(row.get("file_name") or "")[:30],
                    str(row.get("review_priority") or ""),
                    str(row.get("forensic_level") or ""),
                    str(row.get("payload_level") or ""),
                    str(row.get("trailing_bytes") or 0),
                    str(row.get("signature_count") or 0),
                ]
            )
        story.append(
            _case_table(
                rows,
                [1.7 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch, 0.8 * inch, 0.5 * inch],
                font_size=7.5,
            )
        )
        if len(triage_rows) > 50:
            story.append(
                Paragraph(
                    f"Showing first 50 of {len(triage_rows)} triage rows (see JSON for all).",
                    styles["small"],
                )
            )
    story.append(Spacer(1, 8))

    # ---- Payload findings ----
    story.append(Paragraph("6. Payload / Container Findings", styles["h2"]))
    findings = report.get("payload_findings") or []
    if not findings:
        story.append(
            Paragraph("No payload or container anomalies recorded.", styles["body"])
        )
    else:
        rows = [["Image", "Level", "Format", "Trailing", "Signatures", "Error"]]
        for finding in findings[:50]:
            rows.append(
                [
                    str(finding.get("file_name") or "")[:28],
                    str(finding.get("payload_level") or ""),
                    str(finding.get("detected_format") or "—"),
                    str(finding.get("trailing_bytes") or 0),
                    str(finding.get("signature_count") or 0),
                    str(finding.get("payload_error") or "—")[:24],
                ]
            )
        story.append(
            _case_table(
                rows,
                [1.6 * inch, 0.6 * inch, 0.7 * inch, 0.7 * inch, 0.8 * inch, 1.5 * inch],
                font_size=7.5,
            )
        )
        story.append(
            Paragraph(
                "Payload findings describe appended data and embedded signatures "
                "read-only; raw embedded bytes are never included.",
                styles["small"],
            )
        )
    story.append(Spacer(1, 8))

    # ---- Annotations ----
    story.append(Paragraph("7. Investigator Annotations", styles["h2"]))
    annotations = report.get("image_annotations") or []
    if not annotations:
        story.append(Paragraph("No review notes, tags, or statuses recorded.", styles["body"]))
    else:
        rows = [["Image", "Status", "Tags", "Note"]]
        for annotation in annotations[:50]:
            rows.append(
                [
                    str(annotation.get("file_name") or "")[:26],
                    str(annotation.get("review_status") or ""),
                    ", ".join(annotation.get("tags") or [])[:30],
                    str(annotation.get("note") or "")[:60],
                ]
            )
        story.append(
            _case_table(
                rows,
                [1.5 * inch, 0.8 * inch, 1.3 * inch, 2.4 * inch],
                font_size=7,
            )
        )
        if len(annotations) > 50:
            story.append(
                Paragraph(
                    f"Showing first 50 of {len(annotations)} annotations (see JSON for all).",
                    styles["small"],
                )
            )
    story.append(Spacer(1, 8))

    # ---- Lineage ----
    story.append(Paragraph("8. Image Lineage (advisory)", styles["h2"]))
    lineage = report.get("lineage") or {}
    lineage_summary = lineage.get("summary") or {}
    line = ", ".join(f"{key}: {value}" for key, value in sorted(lineage_summary.items()))
    story.append(
        Paragraph(
            _xml_escape(line or "No derivative families reconstructed."),
            styles["small"],
        )
    )
    story.append(Spacer(1, 8))

    # ---- Audit ledger ----
    story.append(Paragraph("9. Audit Ledger State", styles["h2"]))
    audit = report.get("audit_ledger") or {}
    verification = audit.get("verification") or {}
    audit_rows = [
        ["Field", "Value"],
        ["Status", str(verification.get("status", "unknown"))],
        ["Valid", str(verification.get("valid", ""))],
        ["Entries", str(audit.get("entry_count", verification.get("entries_checked", 0)))],
        ["Actions checked", str(verification.get("actions_checked", 0))],
        ["Last hash", str(audit.get("last_hash", ""))],
    ]
    story.append(_case_table(audit_rows, [1.7 * inch, 4.8 * inch], font_size=7.5))
    if verification.get("problems"):
        story.append(
            Paragraph(
                _xml_escape(
                    "Problems: " + "; ".join(str(p) for p in verification["problems"])
                ),
                styles["small"],
            )
        )
    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            _xml_escape(
                report.get("disclaimer")
                or "All processing performed locally. AI results are probabilistic."
            ),
            styles["small"],
        )
    )

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    pdf_bytes = buf.getvalue()
    buf.close()
    return pdf_bytes


def save_pdf_report(report: dict, output_path: Optional[str] = None) -> str:
    """Generate a PDF report and save it to disk.

    Returns the path to the saved PDF file.
    """
    from pathlib import Path
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = str(REPORTS_DIR / f"sentinel_report_{ts}.pdf")
    pdf_bytes = generate_pdf_report(report)
    Path(output_path).write_bytes(pdf_bytes)
    return output_path
