"""Verifiable case reports with an embedded SHA-256 integrity manifest.

A case report is a self-contained, local export of everything Sentinel holds
about a review: duplicates, AI results (each engine's output kept separate),
forensic triage findings, payload/container observations, lineage families,
investigator annotations, and the state of the tamper-evident audit ledger.

Integrity manifest
------------------

The report embeds a ``manifest`` block containing:

* ``content_sha256`` — SHA-256 over the canonical JSON of the full report
  with the ``manifest`` key removed;
* ``section_hashes`` — SHA-256 of each top-level section's canonical JSON, so
  tampering can be localised;
* format/version metadata.

Because the manifest lives inside the exported JSON, anyone can recompute the
hashes offline with :func:`verify_case_report` (or any JSON + SHA-256 tool)
and detect edits.  The manifest is a self-check, not a notarisation: an
attacker who rewrites the whole report can recompute the hashes.  Pair the
export with an audit-ledger snapshot and store it off-machine when stronger
assurance is needed.

The report contains metadata, paths, and findings only — never image bytes
and never raw embedded payload bytes.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import REPORTS_DIR
from ..ai_detection.batch import (
    ai_batch_overview,
    ai_batch_result_as_dict,
    parse_ai_features,
)
from ..core.audit_ledger import AuditLedger
from ..core.lineage import build_families, summarize_families
from ..core.review import (
    get_group_decisions,
    review_status_counts,
)
from ..database import models, repository as repo
from ..forensics.triage import triage_overview, triage_result_as_dict

REPORT_TYPE = "sentinel_case_report"
REPORT_VERSION = "1.0"
MANIFEST_ALGORITHM = "sha256"


class CaseReportError(ValueError):
    """Raised when a case report cannot be read or verified."""


# ---------------------------------------------------------------------------
# Canonical JSON / hashing helpers
# ---------------------------------------------------------------------------
def canonical_json(value) -> str:
    """Deterministic JSON used for hashing (sorted keys, compact separators)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _report_content(report: dict) -> dict:
    """Return the report content covered by the manifest."""
    return {key: value for key, value in report.items() if key != "manifest"}


def content_digest(report: dict) -> str:
    """SHA-256 over the canonical report content (excluding the manifest)."""
    return sha256_text(canonical_json(_report_content(report)))


def _section_hashes(content: dict) -> dict[str, str]:
    return {
        str(key): sha256_text(canonical_json(value))
        for key, value in sorted(content.items())
    }


def _iso(value) -> Optional[str]:
    if value is None:
        return None
    try:
        return value.isoformat()
    except AttributeError:
        return str(value)


# ---------------------------------------------------------------------------
# Building a case report
# ---------------------------------------------------------------------------
def _exact_groups(session: Session, decisions) -> list[dict]:
    groups = repo.get_exact_groups(session)
    rows: list[dict] = []
    for group in groups:
        members = [
            {
                "image_id": member.image_id,
                "file_name": member.image.file_name,
                "path": member.image.path,
                "size_bytes": member.image.size_bytes,
                "width": member.image.width,
                "height": member.image.height,
                "format": member.image.format,
                "sha256": member.image.sha256,
                "is_primary": bool(member.is_primary),
            }
            for member in group.members
            if member.image is not None
        ]
        decision = decisions.get(group.sha256)
        rows.append(
            {
                "group_id": group.id,
                "sha256": group.sha256,
                "file_count": group.file_count,
                "total_size_bytes": group.total_size_bytes,
                "redundant_size_bytes": group.redundant_size_bytes,
                "members": members,
                "decision": decision.as_dict() if decision is not None else None,
            }
        )
    return rows


def _near_pairs(session: Session) -> list[dict]:
    edges = repo.get_near_duplicate_edges(session, limit=100000)
    return [
        {
            "edge_id": edge.id,
            "image_a": {
                "image_id": edge.image_a.id,
                "file_name": edge.image_a.file_name,
                "path": edge.image_a.path,
            },
            "image_b": {
                "image_id": edge.image_b.id,
                "file_name": edge.image_b.file_name,
                "path": edge.image_b.path,
            },
            "similarity_score": edge.similarity_score,
            "hamming_distance": edge.hamming_distance,
            "method": edge.method,
        }
        for edge in edges
    ]


def _ai_results(session: Session) -> list[dict]:
    results = repo.get_ai_results(session, limit=100000)
    rows: list[dict] = []
    for result in results:
        if result.image is None:
            continue
        features = parse_ai_features(result.features_used)
        probability = features.get("ai_probability")
        rows.append(
            {
                "image_id": result.image_id,
                "file_name": result.image.file_name,
                "path": result.image.path,
                "label": result.label,
                "confidence": result.confidence,
                "ai_probability": (
                    float(probability)
                    if isinstance(probability, (int, float))
                    else None
                ),
                "uncertain": result.label == "uncertain",
                "model_version": result.model_version,
                "explanation": result.explanation,
            }
        )
    return rows


def _ai_batch_results(session: Session) -> list[dict]:
    return [
        ai_batch_result_as_dict(row)
        for row in repo.list_ai_batch_results(session, limit=100000)
    ]


def _annotations(session: Session) -> list[dict]:
    rows = session.execute(
        select(models.ImageAnnotation, models.Image)
        .join(models.Image, models.Image.id == models.ImageAnnotation.image_id)
        .order_by(models.Image.id.asc())
    ).all()
    annotations: list[dict] = []
    for annotation, image in rows:
        tags = repo.list_image_tags(session, image.id)
        if (
            annotation.review_status == "unreviewed"
            and not annotation.note
            and not tags
        ):
            continue
        annotations.append(
            {
                "image_id": image.id,
                "file_name": image.file_name,
                "path": image.path,
                "review_status": annotation.review_status,
                "note": annotation.note,
                "tags": tags,
                "reviewed_at": _iso(annotation.reviewed_at),
                "updated_at": _iso(annotation.updated_at),
            }
        )
    return annotations


def _tagged_images_without_annotation(session: Session) -> list[dict]:
    """Tagged images whose annotation row is the implicit default."""
    annotated_ids = set(
        session.execute(select(models.ImageAnnotation.image_id)).scalars().all()
    )
    tag_rows = session.execute(
        select(models.ImageTag.image_id, models.ImageTag.tag)
        .order_by(models.ImageTag.image_id.asc(), models.ImageTag.tag.asc())
    ).all()
    tags_by_image: dict[int, list[str]] = {}
    for image_id, tag in tag_rows:
        tags_by_image.setdefault(int(image_id), []).append(str(tag))
    rows: list[dict] = []
    for image_id in sorted(tags_by_image):
        if image_id in annotated_ids:
            continue
        image = session.get(models.Image, image_id)
        if image is None:
            continue
        rows.append(
            {
                "image_id": image.id,
                "file_name": image.file_name,
                "path": image.path,
                "review_status": "unreviewed",
                "note": None,
                "tags": tags_by_image[image_id],
                "reviewed_at": None,
                "updated_at": None,
            }
        )
    return rows


def _triage_results(session: Session) -> list[dict]:
    return [
        triage_result_as_dict(row)
        for row in repo.list_triage_results(session)
    ]


def _payload_findings(triage_results: list[dict]) -> list[dict]:
    """Extract payload/container findings from triage rows.

    Only metadata about appended data is included (offsets, lengths, labels,
    statistics) — never raw payload bytes.
    """
    findings: list[dict] = []
    for row in triage_results:
        if (
            row.get("payload_level") in ("low", "medium", "high", "error")
            or int(row.get("trailing_bytes") or 0) > 0
            or int(row.get("signature_count") or 0) > 0
            or row.get("payload_error")
        ):
            findings.append(
                {
                    "image_id": row["image_id"],
                    "file_name": row.get("file_name"),
                    "path": row.get("path"),
                    "payload_level": row.get("payload_level"),
                    "detected_format": row.get("detected_format"),
                    "trailer_offset": row.get("trailer_offset"),
                    "trailing_bytes": row.get("trailing_bytes", 0),
                    "trailing_zero_padding": row.get("trailing_zero_padding", False),
                    "signature_count": row.get("signature_count", 0),
                    "dangerous_signature_count": row.get(
                        "dangerous_signature_count", 0
                    ),
                    "signatures": row.get("signatures", []),
                    "anomalies": row.get("payload_anomalies", []),
                    "notes": row.get("payload_notes", []),
                    "lsb_ones_ratio": row.get("lsb_ones_ratio"),
                    "lsb_entropy_bits": row.get("lsb_entropy_bits"),
                    "scan_truncated": row.get("scan_truncated", False),
                    "payload_error": row.get("payload_error"),
                    "analyzed_at": row.get("analyzed_at"),
                }
            )
    return findings


def _audit_entries(session: Session) -> list[dict]:
    return [
        {
            "sequence": entry.sequence,
            "action_id": entry.action_id,
            "action_type": entry.action_type,
            "image_id": entry.image_id,
            "source_path": entry.source_path,
            "destination_path": entry.destination_path,
            "details": entry.details,
            "action_created_at": entry.action_created_at,
            "prev_hash": entry.prev_hash,
            "entry_hash": entry.entry_hash,
            "signature": entry.signature,
            "created_at": _iso(entry.created_at),
        }
        for entry in repo.get_audit_entries(session)
    ]


def attach_manifest(report: dict) -> dict:
    """Attach (or refresh) the integrity manifest on a report dictionary."""
    content = _report_content(report)
    report["manifest"] = {
        "algorithm": MANIFEST_ALGORITHM,
        "report_type": report.get("report_type", REPORT_TYPE),
        "report_version": report.get("report_version", REPORT_VERSION),
        "generated_at": report.get("generated_at"),
        "content_sha256": sha256_text(canonical_json(content)),
        "section_hashes": _section_hashes(content),
        "scope": (
            "SHA-256 over the canonical JSON (sorted keys, compact separators) "
            "of the report without this manifest block, plus per-section hashes "
            "for tamper localisation. This is a self-check, not a notarisation."
        ),
    }
    return report


def build_case_report(
    session: Session,
    *,
    generated_at: Optional[str] = None,
    title: str = "Sentinel Case Report",
) -> dict:
    """Assemble a complete case report (with integrity manifest) from the DB."""
    exact_groups = _exact_groups(session, get_group_decisions(session))
    near_pairs = _near_pairs(session)
    ai_results = _ai_results(session)
    ai_batch_rows = _ai_batch_results(session)
    triage_rows = _triage_results(session)
    payload_findings = _payload_findings(triage_rows)
    annotations = _annotations(session) + _tagged_images_without_annotation(session)
    annotations.sort(key=lambda row: int(row["image_id"]))

    families = build_families(session)
    lineage_summary = summarize_families(families)
    lineage_families = [family.as_dict() for family in families]

    ledger = AuditLedger(session)
    audit_verification = ledger.verify()
    audit_entries = _audit_entries(session)
    audit_status = ledger.status()

    try:
        triage_info = triage_overview(session)
        triage_summary = {
            "indexed_images": triage_info["indexed_images"],
            "triaged_images": triage_info["triaged_images"],
            "untriaged_images": triage_info["untriaged_images"],
            "by_priority": triage_info["by_priority"],
            "by_payload_level": triage_info["by_payload_level"],
            "payload_flagged": triage_info["payload_flagged"],
        }
    except Exception:  # pragma: no cover - defensive, never fail the report
        triage_summary = {}

    try:
        ai_info = ai_batch_overview(session, run_limit=1)
        ai_batch_summary = {
            "indexed_images": ai_info["indexed_images"],
            "classified_images": ai_info["classified_images"],
            "unclassified_images": ai_info["unclassified_images"],
            "batch_results": ai_info["batch_results"],
            "by_label": ai_info["by_label"],
            "latest_run": ai_info["latest_run"],
        }
    except Exception:  # pragma: no cover - defensive, never fail the report
        ai_batch_summary = {}

    review_counts = review_status_counts(session)
    total_images = int(review_counts.get("total", repo.count_images(session)))

    report: dict = {
        "report_type": REPORT_TYPE,
        "report_version": REPORT_VERSION,
        "title": title,
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_images": total_images,
            "exact_duplicate_groups": len(exact_groups),
            "near_duplicate_pairs": len(near_pairs),
            "potential_savings_bytes": sum(
                int(group["redundant_size_bytes"] or 0) for group in exact_groups
            ),
            "ai_generated_count": sum(
                1 for result in ai_results if result["label"] == "ai_generated"
            ),
            "ai_authentic_count": sum(
                1 for result in ai_results if result["label"] == "authentic"
            ),
            "ai_uncertain_count": sum(
                1 for result in ai_results if result["label"] == "uncertain"
            ),
            "ai_batch": ai_batch_summary,
            "review_status_counts": {
                key: int(value)
                for key, value in review_counts.items()
                if key != "total"
            },
            "annotated_images": len(annotations),
            "triage": triage_summary,
            "payload_finding_count": len(payload_findings),
            "audit_status": audit_status.get("verification", {}).get(
                "status", "unknown"
            ),
        },
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_pairs": near_pairs,
        "ai_detection_results": ai_results,
        "ai_batch_results": ai_batch_rows,
        "lineage": {
            "summary": lineage_summary,
            "families": lineage_families,
        },
        "forensic_triage_results": triage_rows,
        "payload_findings": payload_findings,
        "image_annotations": annotations,
        "audit_ledger": {
            "verification": audit_verification.as_dict(),
            "entry_count": len(audit_entries),
            "last_hash": audit_verification.last_hash,
            "entries": audit_entries,
        },
        "disclaimer": (
            "Sentinel keeps duplicate detection and AI classification "
            "independent and never blends them into an authenticity score. "
            "AI labels are probabilistic and may be 'uncertain'. Forensic and "
            "payload findings are advisory supporting observations, not "
            "verdicts. No file was modified, moved, or deleted by generating "
            "this report."
        ),
    }
    return attach_manifest(report)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
@dataclass
class CaseReportVerification:
    """Result of verifying a case report's integrity manifest."""

    valid: bool = False
    manifest_present: bool = False
    algorithm_valid: bool = False
    content_valid: bool = False
    sections_valid: bool = False
    algorithm: Optional[str] = None
    report_type: Optional[str] = None
    report_version: Optional[str] = None
    generated_at: Optional[str] = None
    expected_content_sha256: Optional[str] = None
    actual_content_sha256: Optional[str] = None
    mismatched_sections: list[str] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)
    extra_sections: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "verified" if self.valid else "invalid"

    def as_dict(self) -> dict:
        return {
            "valid": self.valid,
            "status": self.status,
            "manifest_present": self.manifest_present,
            "algorithm_valid": self.algorithm_valid,
            "content_valid": self.content_valid,
            "sections_valid": self.sections_valid,
            "algorithm": self.algorithm,
            "report_type": self.report_type,
            "report_version": self.report_version,
            "generated_at": self.generated_at,
            "expected_content_sha256": self.expected_content_sha256,
            "actual_content_sha256": self.actual_content_sha256,
            "mismatched_sections": list(self.mismatched_sections),
            "missing_sections": list(self.missing_sections),
            "extra_sections": list(self.extra_sections),
            "problems": list(self.problems),
        }


def verify_case_report(
    source: Path | str | dict,
    *,
    require_manifest: bool = True,
) -> CaseReportVerification:
    """Verify a case report's embedded SHA-256 manifest offline.

    Accepts a path to an exported JSON report or an already-parsed dict.
    Raises :class:`CaseReportError` only when the source cannot be read or is
    not a JSON object; tampering is reported through the returned result.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise CaseReportError(f"Case report file not found: {path}")
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CaseReportError(f"Could not read case report: {exc}") from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CaseReportError(f"Case report is not valid JSON: {exc}") from exc
    else:
        payload = source

    if not isinstance(payload, dict):
        raise CaseReportError("Case report root must be a JSON object.")

    result = CaseReportVerification(
        report_type=(
            payload.get("report_type")
            if isinstance(payload.get("report_type"), str)
            else None
        ),
        report_version=(
            payload.get("report_version")
            if isinstance(payload.get("report_version"), str)
            else None
        ),
        generated_at=(
            payload.get("generated_at")
            if isinstance(payload.get("generated_at"), str)
            else None
        ),
    )

    manifest = payload.get("manifest")
    if not isinstance(manifest, dict):
        result.problems.append("Report is missing its integrity manifest.")
        if require_manifest:
            return result
        result.content_valid = True
        result.sections_valid = True
        result.valid = True
        return result

    result.manifest_present = True
    algorithm = manifest.get("algorithm")
    result.algorithm = algorithm if isinstance(algorithm, str) else None
    if algorithm != MANIFEST_ALGORITHM:
        result.problems.append(
            f"Unsupported manifest algorithm {algorithm!r}; expected "
            f"{MANIFEST_ALGORITHM!r}."
        )
    else:
        result.algorithm_valid = True

    content = _report_content(payload)
    expected = manifest.get("content_sha256")
    actual = sha256_text(canonical_json(content))
    result.expected_content_sha256 = expected if isinstance(expected, str) else None
    result.actual_content_sha256 = actual
    if not isinstance(expected, str):
        result.problems.append("Manifest is missing content_sha256.")
    elif hmac.compare_digest(expected, actual):
        result.content_valid = True
    else:
        result.problems.append(
            "Content hash mismatch: the report content does not match its "
            "manifest (the report was modified after export or is corrupted)."
        )

    section_hashes = manifest.get("section_hashes")
    if not isinstance(section_hashes, dict):
        result.problems.append("Manifest is missing section_hashes.")
    else:
        expected_sections = {
            str(key): value for key, value in sorted(content.items())
        }
        declared_sections = {str(key): value for key, value in section_hashes.items()}
        missing = sorted(set(expected_sections) - set(declared_sections))
        extra = sorted(set(declared_sections) - set(expected_sections))
        result.missing_sections = missing
        result.extra_sections = extra
        for section in missing:
            result.problems.append(
                f"Manifest has no hash for section {section!r}."
            )
        for section in extra:
            result.problems.append(
                f"Manifest lists section {section!r}, which is not in the report."
            )
        mismatched: list[str] = []
        for section, value in expected_sections.items():
            declared = declared_sections.get(section)
            recomputed = sha256_text(canonical_json(value))
            if not isinstance(declared, str) or not hmac.compare_digest(
                declared, recomputed
            ):
                mismatched.append(section)
                result.problems.append(
                    f"Section {section!r} does not match its manifest hash."
                )
        result.mismatched_sections = mismatched
        result.sections_valid = not (missing or extra or mismatched)

    declared_type = manifest.get("report_type")
    if declared_type is not None and declared_type != payload.get("report_type"):
        result.sections_valid = False
        result.problems.append(
            "Manifest report_type does not match the report."
        )
    declared_version = manifest.get("report_version")
    if declared_version is not None and declared_version != payload.get(
        "report_version"
    ):
        result.sections_valid = False
        result.problems.append(
            "Manifest report_version does not match the report."
        )
    declared_generated = manifest.get("generated_at")
    if declared_generated is not None and declared_generated != payload.get(
        "generated_at"
    ):
        result.sections_valid = False
        result.problems.append(
            "Manifest generated_at does not match the report."
        )

    result.valid = (
        result.manifest_present
        and result.algorithm_valid
        and result.content_valid
        and result.sections_valid
    )
    return result


# ---------------------------------------------------------------------------
# Serialisation and export
# ---------------------------------------------------------------------------
def case_report_to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=str)


def case_report_to_json_bytes(report: dict) -> bytes:
    return case_report_to_json(report).encode("utf-8")


def export_case_report(
    session: Session, path: Path | str | None = None
) -> tuple[Path, dict]:
    """Build and write a case report JSON file, returning ``(path, report)``."""
    report = build_case_report(session)
    if path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        target = Path(REPORTS_DIR) / f"case-report-{stamp}.json"
    else:
        target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(case_report_to_json(report), encoding="utf-8")
    return target, report


def case_report_to_csv_bytes(report: dict) -> bytes:
    """Flatten the case report into CSV bytes (one section after another)."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["SENTINEL Case Report"])
    writer.writerow(["Report type", report.get("report_type", REPORT_TYPE)])
    writer.writerow(["Report version", report.get("report_version", REPORT_VERSION)])
    writer.writerow(["Generated at", report.get("generated_at", "")])
    writer.writerow([])

    writer.writerow(["Integrity Manifest"])
    manifest = report.get("manifest") or {}
    writer.writerow(["algorithm", manifest.get("algorithm", "")])
    writer.writerow(["content_sha256", manifest.get("content_sha256", "")])
    writer.writerow(["report_type", manifest.get("report_type", "")])
    writer.writerow(["report_version", manifest.get("report_version", "")])
    for section, digest in sorted((manifest.get("section_hashes") or {}).items()):
        writer.writerow([f"section_sha256:{section}", digest])
    writer.writerow([])

    writer.writerow(["Summary"])
    for key, value in (report.get("summary") or {}).items():
        writer.writerow([key, json.dumps(value, default=str) if isinstance(value, (dict, list)) else value])
    writer.writerow([])

    writer.writerow(["Exact Duplicate Groups"])
    writer.writerow(
        [
            "group_id",
            "sha256",
            "file_count",
            "total_size_bytes",
            "redundant_size_bytes",
            "decision",
            "keep_file_name",
            "decision_note",
        ]
    )
    for group in report.get("exact_duplicate_groups", []):
        decision = group.get("decision") or {}
        writer.writerow(
            [
                group.get("group_id"),
                group.get("sha256"),
                group.get("file_count"),
                group.get("total_size_bytes"),
                group.get("redundant_size_bytes"),
                decision.get("decision", ""),
                decision.get("keep_file_name", ""),
                decision.get("note", ""),
            ]
        )
    writer.writerow([])

    writer.writerow(["Exact Duplicate Members"])
    writer.writerow(
        [
            "group_id",
            "image_id",
            "file_name",
            "path",
            "size_bytes",
            "width",
            "height",
            "format",
            "sha256",
            "is_primary",
        ]
    )
    for group in report.get("exact_duplicate_groups", []):
        for member in group.get("members", []):
            writer.writerow(
                [
                    group.get("group_id"),
                    member.get("image_id"),
                    member.get("file_name"),
                    member.get("path"),
                    member.get("size_bytes"),
                    member.get("width"),
                    member.get("height"),
                    member.get("format"),
                    member.get("sha256"),
                    member.get("is_primary"),
                ]
            )
    writer.writerow([])

    writer.writerow(["Near Duplicate Pairs"])
    writer.writerow(
        ["edge_id", "image_a", "image_b", "similarity_score", "hamming_distance", "method"]
    )
    for pair in report.get("near_duplicate_pairs", []):
        writer.writerow(
            [
                pair.get("edge_id"),
                pair.get("image_a", {}).get("file_name"),
                pair.get("image_b", {}).get("file_name"),
                pair.get("similarity_score"),
                pair.get("hamming_distance"),
                pair.get("method"),
            ]
        )
    writer.writerow([])

    writer.writerow(["AI Detection Results"])
    writer.writerow(
        [
            "image_id",
            "file_name",
            "path",
            "label",
            "confidence",
            "model_version",
            "ai_probability",
            "uncertain",
        ]
    )
    for result in report.get("ai_detection_results", []):
        writer.writerow(
            [
                result.get("image_id"),
                result.get("file_name"),
                result.get("path"),
                result.get("label"),
                result.get("confidence"),
                result.get("model_version"),
                result.get("ai_probability"),
                result.get("uncertain"),
            ]
        )
    writer.writerow([])

    writer.writerow(["AI Batch Results"])
    writer.writerow(
        [
            "image_id",
            "file_name",
            "path",
            "label",
            "confidence",
            "ai_probability",
            "uncertain",
            "model_version",
            "error",
            "analyzed_at",
        ]
    )
    for result in report.get("ai_batch_results", []):
        writer.writerow(
            [
                result.get("image_id"),
                result.get("file_name"),
                result.get("path"),
                result.get("label"),
                result.get("confidence"),
                result.get("ai_probability"),
                result.get("uncertain"),
                result.get("model_version"),
                result.get("error") or "",
                result.get("analyzed_at") or "",
            ]
        )
    writer.writerow([])

    writer.writerow(["Forensic Triage Results"])
    writer.writerow(
        [
            "image_id",
            "file_name",
            "path",
            "review_priority",
            "forensic_level",
            "forensic_composite",
            "metadata_suspicious",
            "frequency_anomaly_score",
            "noise_anomaly_score",
            "payload_level",
            "detected_format",
            "trailing_bytes",
            "trailing_zero_padding",
            "signature_count",
            "dangerous_signature_count",
            "scan_truncated",
            "payload_error",
            "reasons",
            "analyzed_at",
        ]
    )
    for row in report.get("forensic_triage_results", []):
        writer.writerow(
            [
                row.get("image_id"),
                row.get("file_name"),
                row.get("path"),
                row.get("review_priority"),
                row.get("forensic_level"),
                row.get("forensic_composite"),
                row.get("metadata_suspicious"),
                row.get("frequency_anomaly_score"),
                row.get("noise_anomaly_score"),
                row.get("payload_level"),
                row.get("detected_format"),
                row.get("trailing_bytes"),
                row.get("trailing_zero_padding"),
                row.get("signature_count"),
                row.get("dangerous_signature_count"),
                row.get("scan_truncated"),
                row.get("payload_error"),
                " | ".join(str(reason) for reason in row.get("reasons", [])),
                row.get("analyzed_at"),
            ]
        )
    writer.writerow([])

    writer.writerow(["Payload Findings"])
    writer.writerow(
        [
            "image_id",
            "file_name",
            "path",
            "payload_level",
            "detected_format",
            "trailer_offset",
            "trailing_bytes",
            "trailing_zero_padding",
            "signature_count",
            "dangerous_signature_count",
            "signatures",
            "anomalies",
            "payload_error",
            "lsb_ones_ratio",
            "lsb_entropy_bits",
            "scan_truncated",
            "analyzed_at",
        ]
    )
    for finding in report.get("payload_findings", []):
        signatures = "; ".join(
            f"{sig.get('kind')}@{sig.get('offset')} ({sig.get('severity')})"
            for sig in finding.get("signatures", [])
        )
        writer.writerow(
            [
                finding.get("image_id"),
                finding.get("file_name"),
                finding.get("path"),
                finding.get("payload_level"),
                finding.get("detected_format"),
                finding.get("trailer_offset"),
                finding.get("trailing_bytes"),
                finding.get("trailing_zero_padding"),
                finding.get("signature_count"),
                finding.get("dangerous_signature_count"),
                signatures,
                " | ".join(str(item) for item in finding.get("anomalies", [])),
                finding.get("payload_error"),
                finding.get("lsb_ones_ratio"),
                finding.get("lsb_entropy_bits"),
                finding.get("scan_truncated"),
                finding.get("analyzed_at"),
            ]
        )
    writer.writerow([])

    writer.writerow(["Image Annotations"])
    writer.writerow(
        ["image_id", "file_name", "path", "review_status", "tags", "note", "reviewed_at", "updated_at"]
    )
    for annotation in report.get("image_annotations", []):
        writer.writerow(
            [
                annotation.get("image_id"),
                annotation.get("file_name"),
                annotation.get("path"),
                annotation.get("review_status"),
                ", ".join(annotation.get("tags", [])),
                annotation.get("note") or "",
                annotation.get("reviewed_at") or "",
                annotation.get("updated_at") or "",
            ]
        )
    writer.writerow([])

    writer.writerow(["Audit Ledger Verification"])
    verification = (report.get("audit_ledger") or {}).get("verification") or {}
    for key in (
        "valid",
        "status",
        "chain_valid",
        "signatures_valid",
        "source_intact",
        "complete",
        "entries_checked",
        "actions_checked",
        "last_hash",
    ):
        writer.writerow([key, verification.get(key, "")])
    writer.writerow([])

    writer.writerow(["Audit Ledger Entries"])
    writer.writerow(
        ["sequence", "action_type", "image_id", "source_path", "destination_path", "entry_hash", "signature"]
    )
    for entry in (report.get("audit_ledger") or {}).get("entries", []):
        writer.writerow(
            [
                entry.get("sequence"),
                entry.get("action_type"),
                entry.get("image_id"),
                entry.get("source_path"),
                entry.get("destination_path"),
                entry.get("entry_hash"),
                entry.get("signature"),
            ]
        )

    return output.getvalue().encode("utf-8")
