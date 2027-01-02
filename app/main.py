"""Sentinel FastAPI application.

Provides a small REST API backing the Streamlit dashboard. All processing is
local; no image bytes are sent over the network beyond the local loopback.
Endpoints are intentionally limited to scan / duplicate / forensic / AI /
management operations on user-selected directories.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import datetime

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .config import DATABASE_PATH, REPORTS_DIR
from .database.database import create_engine_for, init_db, get_session
from .database import models, repository as repo
from .core.scanner import Scanner
from .core.image_loader import get_basic_info
from .core.backup import BackupError, DatabaseBackupManager
from .core.checkpoint import CheckpointStore, new_checkpoint
from .core.notifications import WebhookNotifier, scan_completed_payload
from .core.search import ImageSearchFilters, get_image_evidence, search_images
from .core.lineage import build_families, family_for_image, summarize_families
from .core.audit_ledger import (
    AuditLedger,
    AuditSnapshotError,
    verify_exported_ledger,
)
from .forensics.payload_scan import scan_payload
from .forensics.triage import (
    run_triage,
    triage_overview,
    triage_result_as_dict,
    triage_run_as_dict,
)
from .ai_detection.batch import (
    AIBatchModelUnavailable,
    ai_batch_overview,
    ai_batch_result_as_dict,
    ai_batch_run_as_dict,
    ai_result_as_dict,
    run_ai_batch,
)
from .core.review import (
    clear_group_decision,
    delete_saved_search,
    filters_from_dict,
    get_group_decisions,
    get_review_state,
    list_saved_searches,
    review_status_counts,
    save_search,
    set_group_decision,
    update_review,
)
from .reports.case_report import (
    CaseReportError,
    build_case_report,
    export_case_report,
    verify_case_report,
)
from .management.bulk import BulkCleanupPlanner, execute_plan
from .core.metadata_sync import (
    MetadataSyncClient,
    MetadataSyncConfig,
    build_snapshot,
)
from .duplicate_detection.exact_hash import ExactDuplicateEngine
from .duplicate_detection.similarity_engine import SimilarityEngine

# ---------------------------------------------------------------------------
# Application state (engine instances are created at startup)
# ---------------------------------------------------------------------------
_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    _engine = create_engine_for(DATABASE_PATH)
    init_db(_engine)
    yield
    _engine = None


app = FastAPI(
    title="Sentinel — AI Authenticity & Duplicate Image Analyzer",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_engine():
    if _engine is None:
        raise RuntimeError("Database engine not initialised")
    return _engine


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ScanRequest(BaseModel):
    directory: str
    resume: bool = True


class ScanResponse(BaseModel):
    scan_id: str
    status: str
    images_found: int
    images_processed: int
    exact_groups: int
    near_duplicate_pairs: int
    potential_savings_bytes: int


class MetadataSyncRequest(BaseModel):
    destination: str = ""
    include_paths: bool = False
    include_hashes: bool = True


class CleanupExecuteRequest(BaseModel):
    scope: str = "all"
    confirm: bool = False
    dry_run: bool = True


class BackupRestoreRequest(BaseModel):
    path: str
    confirm: bool = False


class AuditExportRequest(BaseModel):
    path: Optional[str] = None


class TriageRunRequest(BaseModel):
    force: bool = False
    limit: Optional[int] = None
    image_ids: Optional[list[int]] = None


class AIBatchRequest(BaseModel):
    force: bool = False
    limit: Optional[int] = None
    image_ids: Optional[list[int]] = None


class ReviewUpdateRequest(BaseModel):
    review_status: Optional[str] = None
    note: Optional[str] = None
    tags: Optional[list[str]] = None


class SavedSearchRequest(BaseModel):
    name: str
    filters: dict = {}


class GroupDecisionRequest(BaseModel):
    decision: str
    keep_image_id: Optional[int] = None
    note: Optional[str] = None


class CaseReportExportRequest(BaseModel):
    path: Optional[str] = None


class CaseReportVerifyRequest(BaseModel):
    path: Optional[str] = None
    report: Optional[dict] = None


class DuplicateGroupOut(BaseModel):
    group_id: int
    sha256: str
    file_count: int
    total_size_bytes: int
    redundant_size_bytes: int
    members: list[dict]
    decision: Optional[dict] = None


class NearDuplicatePairOut(BaseModel):
    edge_id: int
    image_a: dict
    image_b: dict
    similarity_score: float
    hamming_distance: Optional[int]
    method: str


class AIResultOut(BaseModel):
    image_id: int
    label: str
    confidence: float
    model_version: Optional[str]
    explanation: Optional[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "service": "sentinel"}


@app.post("/scan", response_model=ScanResponse)
def scan_images(request: ScanRequest):
    directory = Path(request.directory)
    if not directory.exists() or not directory.is_dir():
        raise HTTPException(status_code=400, detail=f"Invalid directory: {directory}")

    engine = _get_engine()
    store = CheckpointStore()
    checkpoint = store.find_resumable(directory) if request.resume else None
    if checkpoint is None:
        checkpoint = new_checkpoint(directory)
    scan_id = checkpoint.scan_id
    processed = checkpoint.valid_images

    with get_session(engine) as session:
        history = repo.create_scan_history(
            session,
            {
                "scan_id": scan_id,
                "directory": str(directory),
                "status": "running",
            },
        )

        scanner = Scanner()
        found = 0

        try:
            paths = list(scanner.discover(directory))
            total = len(paths)
            checkpoint.total = total

            for index, path in enumerate(paths, start=1):
                found += 1
                if checkpoint.is_processed(path):
                    continue

                info = get_basic_info(path)
                checkpoint.mark_processed(path)
                if info["is_corrupted"]:
                    continue

                repo.upsert_image(
                    session,
                    {
                        "path": info["path"],
                        "file_name": info["file_name"],
                        "directory": info["directory"],
                        "extension": info["extension"],
                        "size_bytes": info["size_bytes"],
                        "width": info["width"],
                        "height": info["height"],
                        "color_mode": info["mode"],
                        "format": info["format"],
                        "scanned_at": datetime.datetime.now(datetime.timezone.utc),
                    },
                )
                processed += 1
                checkpoint.valid_images = processed

                # Commit and checkpoint incrementally so a crash is resumable.
                if index % 250 == 0 or index == total:
                    session.commit()
                    store.save(checkpoint)

            session.commit()
            store.save(checkpoint)

            # Run exact duplicate detection over everything just scanned.
            exact_groups = ExactDuplicateEngine(session).build_groups()
            near_pairs = SimilarityEngine(session).find_near_duplicates()

            savings = sum(g.redundant_size_bytes for g in exact_groups)

            repo.update_scan_history(
                session,
                history,
                {
                    "images_found": found,
                    "images_processed": processed,
                    "exact_groups": len(exact_groups),
                    "near_dup_pairs": len(near_pairs),
                    "potential_savings_bytes": savings,
                    "completed_at": datetime.datetime.now(datetime.timezone.utc),
                    "status": "completed",
                },
            )
            session.commit()

            checkpoint.status = "completed"
            checkpoint.valid_images = processed
            store.save(checkpoint)
            store.cleanup_completed(keep=5)
        except Exception as exc:  # pragma: no cover - safety net
            try:
                checkpoint.status = "interrupted"
                store.save(checkpoint)
            except OSError:
                pass
            # Record the failure in a fresh session: the original transaction
            # is rolled back when the context manager exits.
            try:
                with get_session(engine) as err_session:
                    repo.create_scan_history(
                        err_session,
                        {
                            "scan_id": scan_id,
                            "directory": str(directory),
                            "status": "failed",
                            "error_message": str(exc),
                        },
                    )
                    err_session.commit()
            except Exception:
                pass
            raise HTTPException(status_code=500, detail=str(exc))

    notifier = WebhookNotifier()
    if notifier.is_configured:
        notifier.send_async(
            "scan_completed",
            scan_completed_payload(
                scan_id=scan_id,
                directory=str(directory),
                images_found=found,
                images_processed=processed,
                exact_groups=len(exact_groups),
                near_duplicate_pairs=len(near_pairs),
                potential_savings_bytes=savings,
            ),
        )

    return ScanResponse(
        scan_id=scan_id,
        status="completed",
        images_found=found,
        images_processed=processed,
        exact_groups=len(exact_groups),
        near_duplicate_pairs=len(near_pairs),
        potential_savings_bytes=savings,
    )


@app.get("/duplicates/exact", response_model=list[DuplicateGroupOut])
def list_exact_duplicates():
    engine = _get_engine()
    with get_session(engine) as session:
        groups = repo.get_exact_groups(session)
        decisions = get_group_decisions(session)
        result = []
        for g in groups:
            members = [
                {
                    "member_id": m.id,
                    "image_id": m.image_id,
                    "path": m.image.path,
                    "file_name": m.image.file_name,
                    "size_bytes": m.image.size_bytes,
                    "width": m.image.width,
                    "height": m.image.height,
                    "is_primary": m.is_primary,
                }
                for m in g.members
            ]
            decision = decisions.get(g.sha256)
            result.append(
                DuplicateGroupOut(
                    group_id=g.id,
                    sha256=g.sha256,
                    file_count=g.file_count,
                    total_size_bytes=g.total_size_bytes,
                    redundant_size_bytes=g.redundant_size_bytes,
                    members=members,
                    decision=decision.as_dict() if decision is not None else None,
                )
            )
        return result


@app.get("/duplicates/near", response_model=list[NearDuplicatePairOut])
def list_near_duplicates(limit: int = Query(200, ge=1, le=1000)):
    engine = _get_engine()
    with get_session(engine) as session:
        edges = repo.get_near_duplicate_edges(session, limit=limit)
        result = []
        for e in edges:
            result.append(
                NearDuplicatePairOut(
                    edge_id=e.id,
                    image_a={
                        "image_id": e.image_a.id,
                        "path": e.image_a.path,
                        "file_name": e.image_a.file_name,
                    },
                    image_b={
                        "image_id": e.image_b.id,
                        "path": e.image_b.path,
                        "file_name": e.image_b.file_name,
                    },
                    similarity_score=e.similarity_score,
                    hamming_distance=e.hamming_distance,
                    method=e.method,
                )
            )
        return result


@app.get("/dashboard/summary")
def dashboard_summary():
    engine = _get_engine()
    with get_session(engine) as session:
        total_images = repo.count_images(session)
        by_ext = repo.count_by_extension(session)
        exact_groups = repo.get_exact_groups(session)
        near_edges = repo.get_near_duplicate_edges(session, limit=10000)
        savings = sum(g.redundant_size_bytes for g in exact_groups)
        ai_results = repo.get_ai_results(session, limit=10000)

        ai_generated = sum(1 for r in ai_results if r.label == "ai_generated")
        inconclusive = sum(1 for r in ai_results if r.label == "uncertain")

    return {
        "total_images": total_images,
        "by_extension": by_ext,
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_pairs": len(near_edges),
        "potential_savings_bytes": savings,
        "potential_savings_mb": round(savings / (1024 * 1024), 2),
        "ai_generated_count": ai_generated,
        "inconclusive_count": inconclusive,
    }


@app.get("/images")
def list_images(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
    engine = _get_engine()
    with get_session(engine) as session:
        images = repo.list_images(session, limit=limit, offset=offset)
        return [
            {
                "id": i.id,
                "path": i.path,
                "file_name": i.file_name,
                "extension": i.extension,
                "size_bytes": i.size_bytes,
                "width": i.width,
                "height": i.height,
                "format": i.format,
                "sha256": i.sha256,
                "is_corrupted": i.is_corrupted,
            }
            for i in images
        ]


# ---------------------------------------------------------------------------
# Automation: metadata sync + webhooks + checkpoints
# ---------------------------------------------------------------------------
@app.get("/metadata/snapshot")
def metadata_snapshot(
    include_paths: bool = False,
    include_hashes: bool = True,
    max_images: Optional[int] = Query(None, ge=0),
):
    """Return a metadata-only inventory snapshot (never image bytes)."""
    engine = _get_engine()
    with get_session(engine) as session:
        snapshot = build_snapshot(
            session,
            include_paths=include_paths,
            include_hashes=include_hashes,
            max_images=max_images,
        )
    return snapshot.to_dict()


@app.post("/metadata/sync")
def metadata_sync(request: MetadataSyncRequest):
    """Export the metadata snapshot to a folder or HTTP endpoint."""
    if not request.destination:
        raise HTTPException(status_code=400, detail="A destination is required")

    engine = _get_engine()
    with get_session(engine) as session:
        snapshot = build_snapshot(
            session,
            include_paths=request.include_paths,
            include_hashes=request.include_hashes,
        )

    client = MetadataSyncClient(
        MetadataSyncConfig(
            destination_dir=request.destination,
            endpoint_url=request.destination,
            include_paths=request.include_paths,
            include_hashes=request.include_hashes,
        )
    )
    result = client.sync(snapshot, destination=request.destination)
    return {
        "success": result.success,
        "destination": result.destination,
        "bytes_written": result.bytes_written,
        "checksum": result.checksum,
        "status_code": result.status_code,
        "error": result.error,
    }


@app.post("/notifications/test")
def notifications_test():
    """Send a test webhook using the configured environment settings."""
    result = WebhookNotifier().send_test()
    return {
        "success": result.success,
        "attempts": result.attempts,
        "status_code": result.status_code,
        "error": result.error,
        "skipped": result.skipped,
        "delivery_id": result.delivery_id,
    }


@app.get("/automation/checkpoints")
def automation_checkpoints():
    """List saved scan checkpoints (paths and counts only)."""
    store = CheckpointStore()
    return [
        {
            "scan_id": checkpoint.scan_id,
            "directory": checkpoint.directory,
            "status": checkpoint.status,
            "total": checkpoint.total,
            "processed": checkpoint.processed_count,
            "valid_images": checkpoint.valid_images,
            "progress": round(checkpoint.progress_fraction, 4),
            "updated_at": checkpoint.updated_at,
        }
        for checkpoint in store.list_checkpoints()
    ]


# ---------------------------------------------------------------------------
# Image Inspector: search + unified evidence
# ---------------------------------------------------------------------------
@app.get("/images/search")
def search_images_endpoint(
    q: str = "",
    extension: list[str] = Query(default=[]),
    ai_label: Optional[str] = None,
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    max_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    min_size: Optional[int] = Query(None, ge=0),
    max_size: Optional[int] = Query(None, ge=0),
    directory: str = "",
    corrupted_only: bool = False,
    duplicates_only: bool = False,
    review_status: Optional[str] = None,
    tag: str = "",
    review_priority: Optional[str] = None,
    sort_by: str = "file_name",
    descending: bool = False,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Search indexed images with filters, sorting, and pagination."""
    engine = _get_engine()
    filters = ImageSearchFilters(
        query=q,
        extensions=tuple(extension),
        ai_label=ai_label,
        min_confidence=min_confidence,
        max_confidence=max_confidence,
        min_size_bytes=min_size,
        max_size_bytes=max_size,
        directory=directory,
        corrupted_only=corrupted_only,
        duplicates_only=duplicates_only,
        review_status=review_status,
        tag=tag,
        review_priority=review_priority,
    )
    with get_session(engine) as session:
        results = search_images(
            session,
            filters,
            sort_by=sort_by,
            descending=descending,
            limit=limit,
            offset=offset,
        )
        rows = [row.as_dict() for row in results.rows]
    return {
        "total": results.total,
        "limit": results.limit,
        "offset": results.offset,
        "has_more": results.has_more,
        "rows": rows,
    }


@app.get("/images/{image_id}/evidence")
def image_evidence(image_id: int):
    """Return the full evidence bundle for one indexed image."""
    engine = _get_engine()
    with get_session(engine) as session:
        evidence = get_image_evidence(session, image_id)
        if evidence is None:
            raise HTTPException(status_code=404, detail="Image not found")

        image = evidence.image
        ai = evidence.ai_result
        forensic = evidence.forensic
        return {
            "image": {
                "id": image.id,
                "path": image.path,
                "file_name": image.file_name,
                "directory": image.directory,
                "extension": image.extension,
                "size_bytes": image.size_bytes,
                "width": image.width,
                "height": image.height,
                "format": image.format,
                "sha256": image.sha256,
                "is_corrupted": image.is_corrupted,
            },
            "file_exists": evidence.file_exists,
            "ai_result": ai_result_as_dict(ai) if ai is not None else None,
            "forensic": (
                {
                    "fft_energy_ratio": forensic.fft_energy_ratio,
                    "dct_energy_ratio": forensic.dct_energy_ratio,
                    "noise_residual_std": forensic.noise_residual_std,
                    "compression_estimate": forensic.compression_estimate,
                }
                if forensic is not None
                else None
            ),
            "metadata": [
                {
                    "camera_make": meta.camera_make,
                    "camera_model": meta.camera_model,
                    "software": meta.software,
                    "date_time": meta.date_time,
                    "date_time_original": meta.date_time_original,
                    "metadata_complete": meta.metadata_complete,
                    "suspicious": meta.suspicious,
                    "suspicious_reason": meta.suspicious_reason,
                }
                for meta in evidence.metadata_rows
            ],
            "exact_duplicate_count": evidence.exact_duplicate_count,
            "exact_groups": [
                {
                    "group_id": group.id,
                    "sha256": group.sha256,
                    "file_count": group.file_count,
                    "total_size_bytes": group.total_size_bytes,
                    "redundant_size_bytes": group.redundant_size_bytes,
                    "members": [
                        {
                            "image_id": member.image_id,
                            "file_name": member.image.file_name,
                            "path": member.image.path,
                            "is_primary": member.is_primary,
                        }
                        for member in group.members
                    ],
                }
                for group in evidence.exact_groups
            ],
            "near_duplicates": [
                {
                    "edge_id": edge.id,
                    "other_image_id": (
                        edge.image_b_id
                        if edge.image_a_id == image_id
                        else edge.image_a_id
                    ),
                    "similarity_score": edge.similarity_score,
                    "hamming_distance": edge.hamming_distance,
                    "method": edge.method,
                }
                for edge in evidence.near_edges
            ],
            "user_actions": [
                {
                    "action_type": action.action_type,
                    "source_path": action.source_path,
                    "destination_path": action.destination_path,
                    "details": action.details,
                    "created_at": (
                        action.created_at.isoformat() if action.created_at else None
                    ),
                }
                for action in evidence.user_actions
            ],
            "review": get_review_state(session, image_id).as_dict(),
            "triage": (
                triage_result_as_dict(evidence.triage)
                if evidence.triage is not None
                else None
            ),
        }


# ---------------------------------------------------------------------------
# Bulk cleanup (quarantine only)
# ---------------------------------------------------------------------------
@app.get("/cleanup/plan")
def cleanup_plan_endpoint(scope: str = "all"):
    """Return a dry-run cleanup plan (no files are moved)."""
    engine = _get_engine()
    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope=scope)
    return plan.as_dict()


@app.post("/cleanup/execute")
def cleanup_execute_endpoint(request: CleanupExecuteRequest):
    """Execute a cleanup plan by quarantining files (never deleting)."""
    if not request.dry_run and not request.confirm:
        raise HTTPException(
            status_code=400,
            detail="Bulk cleanup requires confirm=true unless dry_run is true",
        )
    engine = _get_engine()
    with get_session(engine) as session:
        plan = BulkCleanupPlanner(session).plan(scope=request.scope)
        result = execute_plan(
            session,
            plan,
            confirm=request.confirm,
            dry_run=request.dry_run,
        )
    return {"plan": plan.as_dict(), "result": result.as_dict()}


# ---------------------------------------------------------------------------
# Database backup & restore
# ---------------------------------------------------------------------------
@app.get("/backups")
def list_backups_endpoint():
    """List database backups with verification status."""
    manager = DatabaseBackupManager()
    return {
        "backup_dir": str(manager.backup_dir),
        "backups": [info.as_dict() for info in manager.list_backups()],
    }


@app.post("/backups")
def create_backup_endpoint(label: Optional[str] = Query(None)):
    """Create and verify a new database backup."""
    try:
        info = DatabaseBackupManager().create_backup(label=label)
    except BackupError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return info.as_dict()


@app.post("/backups/restore")
def restore_backup_endpoint(request: BackupRestoreRequest):
    """Restore the database from a verified backup with explicit confirmation."""
    if not request.confirm:
        raise HTTPException(
            status_code=400,
            detail="Restoring a backup requires confirm=true",
        )
    global _engine
    manager = DatabaseBackupManager()
    if _engine is not None:
        _engine.dispose()
    try:
        result = manager.restore_backup(request.path, confirm=True)
    except BackupError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result.as_dict()


# ---------------------------------------------------------------------------
# Image Lineage: derivative family reconstruction (read-only)
# ---------------------------------------------------------------------------
@app.get("/lineage/families")
def lineage_families_endpoint(
    min_size: int = Query(2, ge=2, le=100),
    limit: int = Query(100, ge=1, le=1000),
):
    """List derivative families reconstructed from duplicate links."""
    engine = _get_engine()
    with get_session(engine) as session:
        families = build_families(session, min_size=min_size)
    return {
        "summary": summarize_families(families),
        "families": [family.as_dict() for family in families[:limit]],
    }


@app.get("/images/{image_id}/lineage")
def image_lineage_endpoint(image_id: int):
    """Return the derivative family containing one indexed image."""
    engine = _get_engine()
    with get_session(engine) as session:
        if session.get(models.Image, image_id) is None:
            raise HTTPException(status_code=404, detail="Image not found")
        family = family_for_image(session, image_id)
    return {
        "image_id": image_id,
        "family": family.as_dict() if family is not None else None,
    }


# ---------------------------------------------------------------------------
# Hidden-payload / container scan (read-only)
# ---------------------------------------------------------------------------
@app.get("/forensics/payload")
def payload_scan_endpoint(path: str = Query(..., min_length=1)):
    """Scan one image file on disk for appended data / embedded signatures."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return scan_payload(target).as_dict()


@app.get("/images/{image_id}/payload-scan")
def image_payload_scan_endpoint(image_id: int):
    """Scan the on-disk file of an indexed image for payload anomalies."""
    engine = _get_engine()
    with get_session(engine) as session:
        image = session.get(models.Image, image_id)
        if image is None:
            raise HTTPException(status_code=404, detail="Image not found")
        image_path = Path(image.path)
    if not image_path.exists():
        raise HTTPException(
            status_code=404, detail="Indexed image file is not present on disk"
        )
    result = scan_payload(image_path)
    return {"image_id": image_id, **result.as_dict()}


# ---------------------------------------------------------------------------
# Tamper-evident audit ledger
# ---------------------------------------------------------------------------
def _audit_entry_dict(entry: models.AuditLedgerEntry) -> dict:
    return {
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
        "created_at": entry.created_at.isoformat() if entry.created_at else None,
    }


@app.get("/audit/status")
def audit_status_endpoint():
    """Return ledger counts, last hash, and current verification state."""
    engine = _get_engine()
    with get_session(engine) as session:
        ledger = AuditLedger(session)
        status = ledger.status()
    return status


@app.post("/audit/sync")
def audit_sync_endpoint():
    """Anchor any unanchored user actions, then verify the full ledger."""
    engine = _get_engine()
    with get_session(engine) as session:
        ledger = AuditLedger(session)
        sync = ledger.sync()
        verification = ledger.verify()
    return {"sync": sync.as_dict(), "verification": verification.as_dict()}


@app.get("/audit/ledger")
def audit_ledger_endpoint(limit: int = Query(100, ge=1, le=1000)):
    """List anchored ledger entries with a fresh verification result."""
    engine = _get_engine()
    with get_session(engine) as session:
        ledger = AuditLedger(session)
        verification = ledger.verify()
        entries = repo.get_audit_entries(session, limit=limit)
    return {
        "verification": verification.as_dict(),
        "entries": [_audit_entry_dict(entry) for entry in entries],
    }


@app.post("/audit/export")
def audit_export_endpoint(request: AuditExportRequest):
    """Export a portable JSON snapshot of the audit ledger."""
    if request.path:
        target = Path(request.path)
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y%m%d-%H%M%S"
        )
        target = Path(REPORTS_DIR) / f"audit-ledger-{stamp}.json"
    engine = _get_engine()
    with get_session(engine) as session:
        written, payload = AuditLedger(session).export(target)
    return {
        "path": str(written),
        "entry_count": payload["entry_count"],
        "last_hash": payload["last_hash"],
        "verification": payload["verification"],
    }


@app.get("/audit/verify-export")
def audit_verify_export_endpoint(path: str = Query(..., min_length=1)):
    """Verify an exported ledger snapshot offline (chain, hashes, signatures)."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Snapshot file not found")
    try:
        result = verify_exported_ledger(target)
    except AuditSnapshotError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result.as_dict()


# ---------------------------------------------------------------------------
# Batch forensic triage (advisory, read-only, resumable)
# ---------------------------------------------------------------------------
@app.post("/forensics/triage")
def triage_run_endpoint(request: TriageRunRequest):
    """Run or resume batch forensic + payload triage over indexed images.

    Re-running skips images whose file size and mtime are unchanged unless
    ``force=true``; an interrupted run continues with the remaining images.
    Results are advisory review-queue entries, never authenticity verdicts.
    """
    engine = _get_engine()
    try:
        with get_session(engine) as session:
            summary = run_triage(
                session,
                force=request.force,
                image_ids=request.image_ids,
                limit=request.limit,
            )
    except Exception as exc:  # pragma: no cover - defensive API guard
        raise HTTPException(status_code=500, detail=str(exc))
    return summary.as_dict()


@app.get("/forensics/triage/overview")
def triage_overview_endpoint():
    """Return triage coverage, review-priority counts, and recent runs."""
    engine = _get_engine()
    with get_session(engine) as session:
        return triage_overview(session)


@app.get("/forensics/triage/results")
def triage_results_endpoint(
    priority: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """List persisted triage results ordered by review priority."""
    engine = _get_engine()
    with get_session(engine) as session:
        rows = repo.list_triage_results(
            session, priority=priority, limit=limit, offset=offset
        )
        total = repo.count_triage_results(session, priority=priority)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "results": [triage_result_as_dict(row) for row in rows],
        }


@app.get("/forensics/triage/runs")
def triage_runs_endpoint(limit: int = Query(10, ge=1, le=100)):
    """List recent batch triage runs (progress and counts)."""
    engine = _get_engine()
    with get_session(engine) as session:
        runs = repo.list_triage_runs(session, limit=limit)
        return {
            "runs": [triage_run_as_dict(run) for run in runs],
        }


@app.get("/images/{image_id}/triage")
def image_triage_endpoint(image_id: int):
    """Return the persisted triage result for one image (or null if untriaged)."""
    engine = _get_engine()
    with get_session(engine) as session:
        if session.get(models.Image, image_id) is None:
            raise HTTPException(status_code=404, detail="Image not found")
        row = repo.get_triage_result(session, image_id)
        return {
            "image_id": image_id,
            "triage": triage_result_as_dict(row) if row is not None else None,
        }


# ---------------------------------------------------------------------------
# Resumable batch AI classification (independent, local model only)
# ---------------------------------------------------------------------------
@app.post("/ai/batch")
def ai_batch_run_endpoint(request: AIBatchRequest):
    """Run or resume batch AI classification over indexed images.

    Re-running skips images whose file fingerprint and model fingerprint are
    unchanged unless ``force=true``.  Predictions below the uncertainty
    threshold stay ``uncertain``; per-image failures are recorded as ``error``
    and never become a label.  Requires a trained local model (HTTP 400 when
    none exists) — results are never fabricated.
    """
    engine = _get_engine()
    try:
        with get_session(engine) as session:
            summary = run_ai_batch(
                session,
                force=request.force,
                image_ids=request.image_ids,
                limit=request.limit,
            )
    except AIBatchModelUnavailable as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover - defensive API guard
        raise HTTPException(status_code=500, detail=str(exc))
    return summary.as_dict()


@app.get("/ai/overview")
def ai_overview_endpoint():
    """Return batch classification coverage, label counts, and recent runs."""
    engine = _get_engine()
    with get_session(engine) as session:
        return ai_batch_overview(session)


@app.get("/ai/results")
def ai_results_endpoint(
    label: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """List persisted batch AI results ordered for review (AI-generated first)."""
    engine = _get_engine()
    with get_session(engine) as session:
        rows = repo.list_ai_batch_results(
            session, label=label, limit=limit, offset=offset
        )
        total = repo.count_ai_batch_results(session, label=label)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "results": [ai_batch_result_as_dict(row) for row in rows],
        }


@app.get("/ai/runs")
def ai_runs_endpoint(limit: int = Query(10, ge=1, le=100)):
    """List recent batch AI classification runs (progress, counts, model)."""
    engine = _get_engine()
    with get_session(engine) as session:
        runs = repo.list_ai_batch_runs(session, limit=limit)
        return {
            "runs": [ai_batch_run_as_dict(run) for run in runs],
        }


@app.get("/images/{image_id}/ai")
def image_ai_endpoint(image_id: int):
    """Return the current AI result and last batch outcome for one image."""
    engine = _get_engine()
    with get_session(engine) as session:
        if session.get(models.Image, image_id) is None:
            raise HTTPException(status_code=404, detail="Image not found")
        current = repo.get_ai_result(session, image_id)
        batch = repo.get_ai_batch_result(session, image_id)
        return {
            "image_id": image_id,
            "ai_result": ai_result_as_dict(current) if current is not None else None,
            "batch": ai_batch_result_as_dict(batch) if batch is not None else None,
        }


# ---------------------------------------------------------------------------
# Investigator annotations: review status, notes, tags, saved searches
# ---------------------------------------------------------------------------
@app.get("/images/{image_id}/review")
def get_image_review_endpoint(image_id: int):
    """Return the review status, note, and tags for one image."""
    engine = _get_engine()
    with get_session(engine) as session:
        if session.get(models.Image, image_id) is None:
            raise HTTPException(status_code=404, detail="Image not found")
        return get_review_state(session, image_id).as_dict()


@app.put("/images/{image_id}/review")
def update_image_review_endpoint(image_id: int, request: ReviewUpdateRequest):
    """Update a subset of review status, note, and tags for one image."""
    fields = request.model_fields_set
    kwargs: dict = {}
    if "review_status" in fields:
        kwargs["review_status"] = request.review_status
    if "note" in fields:
        kwargs["note"] = request.note
    if "tags" in fields:
        kwargs["tags"] = request.tags or []
    if not kwargs:
        raise HTTPException(status_code=400, detail="No review fields supplied")

    engine = _get_engine()
    with get_session(engine) as session:
        try:
            state = update_review(session, image_id, **kwargs)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        session.commit()
        return state.as_dict()


@app.get("/review/status-counts")
def review_status_counts_endpoint():
    """Count images per review status (including implicit unreviewed)."""
    engine = _get_engine()
    with get_session(engine) as session:
        return review_status_counts(session)


@app.get("/tags")
def tags_endpoint():
    """List distinct investigator tags across the index."""
    engine = _get_engine()
    with get_session(engine) as session:
        return {"tags": repo.list_distinct_tags(session)}


@app.get("/searches/saved")
def saved_searches_endpoint():
    """List persisted Image Inspector searches."""
    engine = _get_engine()
    with get_session(engine) as session:
        return {
            "searches": [search.as_dict() for search in list_saved_searches(session)]
        }


@app.post("/searches/saved")
def save_search_endpoint(request: SavedSearchRequest):
    """Create or update a named saved search."""
    engine = _get_engine()
    try:
        filters, sort_by, descending = filters_from_dict(request.filters)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid filters: {exc}")
    with get_session(engine) as session:
        try:
            saved = save_search(
                session,
                request.name,
                filters,
                sort_by=sort_by,
                descending=descending,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        session.commit()
        return saved.as_dict()


@app.delete("/searches/saved/{search_id}")
def delete_saved_search_endpoint(search_id: int):
    """Delete a saved search by id."""
    engine = _get_engine()
    with get_session(engine) as session:
        if not delete_saved_search(session, search_id):
            raise HTTPException(status_code=404, detail="Saved search not found")
        session.commit()
        return {"deleted": True, "id": search_id}


# ---------------------------------------------------------------------------
# Exact duplicate-group keep / dismiss decisions
# ---------------------------------------------------------------------------
@app.put("/duplicates/exact/{group_id}/decision")
def set_group_decision_endpoint(group_id: int, request: GroupDecisionRequest):
    """Persist a keep/dismiss decision for an exact-duplicate group.

    Decisions are keyed by the group's content SHA-256 so they survive
    rescans. ``dismiss`` removes the group from bulk cleanup plans; ``keep``
    with a ``keep_image_id`` protects that copy and proposes the others.
    """
    engine = _get_engine()
    with get_session(engine) as session:
        try:
            decision = set_group_decision(
                session,
                group_id,
                request.decision,
                keep_image_id=request.keep_image_id,
                note=request.note,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        session.commit()
        return decision.as_dict()


@app.delete("/duplicates/exact/{group_id}/decision")
def clear_group_decision_endpoint(group_id: int):
    """Clear a persisted decision for an exact-duplicate group."""
    engine = _get_engine()
    with get_session(engine) as session:
        try:
            cleared = clear_group_decision(session, group_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        session.commit()
        return {"cleared": cleared, "group_id": group_id}


# ---------------------------------------------------------------------------
# Verifiable case reports (with SHA-256 integrity manifest)
# ---------------------------------------------------------------------------
@app.get("/reports/case")
def case_report_endpoint():
    """Build and return a verifiable case report (JSON, with manifest)."""
    engine = _get_engine()
    with get_session(engine) as session:
        return build_case_report(session)


@app.post("/reports/case/export")
def case_report_export_endpoint(request: CaseReportExportRequest):
    """Write a verifiable case report JSON to disk (defaults under reports/)."""
    engine = _get_engine()
    with get_session(engine) as session:
        written, report = export_case_report(session, request.path)
    manifest = report["manifest"]
    return {
        "path": str(written),
        "report_type": report["report_type"],
        "report_version": report["report_version"],
        "generated_at": report["generated_at"],
        "content_sha256": manifest["content_sha256"],
        "section_count": len(manifest["section_hashes"]),
        "summary": report["summary"],
    }


@app.get("/reports/case/verify")
def case_report_verify_path_endpoint(path: str = Query(..., min_length=1)):
    """Verify an exported case report JSON file offline."""
    try:
        verification = verify_case_report(path)
    except CaseReportError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return verification.as_dict()


@app.post("/reports/case/verify")
def case_report_verify_endpoint(request: CaseReportVerifyRequest):
    """Verify an exported case report by path or by posting the JSON report."""
    if request.path:
        source = request.path
    elif request.report is not None:
        source = request.report
    else:
        raise HTTPException(
            status_code=400, detail="Provide either 'path' or 'report'"
        )
    try:
        verification = verify_case_report(source)
    except CaseReportError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return verification.as_dict()
