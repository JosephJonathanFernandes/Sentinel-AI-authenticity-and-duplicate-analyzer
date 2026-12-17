"""Metadata-only export and sync.

Sentinel is local-first: image pixels never leave the machine.  This module
lets users back up or sync the *metadata* they have already produced — hashes,
AI labels, forensic summaries, and duplicate-group counts — to a folder or an
HTTP endpoint.

Typical uses
------------
* Drop a nightly snapshot into a OneDrive/Dropbox/network folder.
* POST a snapshot to a team dashboard or asset-management system.
* Keep an auditable inventory without copying gigabytes of images.

Privacy guarantees
------------------
* The snapshot builder emits JSON only; there is no code path that reads or
  embeds image bytes.
* Absolute paths are omitted unless ``include_paths=True``.
* SHA-256 values are omitted unless ``include_hashes=True``.
* Snapshots carry a SHA-256 checksum of their canonical payload so receivers
  can verify integrity.

This is explicitly **not** a cloud upload of images, and it is disabled until
the user configures a destination.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from ..database import models
from .http_utils import HttpResult, post_json

SCHEMA_VERSION = 1
SNAPSHOT_PREFIX = "sentinel-metadata"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class MetadataSyncConfig:
    """Destination configuration for metadata sync."""

    destination_dir: str = ""
    endpoint_url: str = ""
    token: str = ""
    include_paths: bool = False
    include_hashes: bool = True
    timeout: float = 10.0

    @classmethod
    def from_settings(cls, settings_obj: Any | None = None) -> "MetadataSyncConfig":
        if settings_obj is None:
            from ..config import settings as settings_obj  # local import avoids cycle
        return cls(
            destination_dir=getattr(settings_obj, "metadata_sync_dir", "") or "",
            endpoint_url=getattr(settings_obj, "metadata_sync_url", "") or "",
            token=getattr(settings_obj, "metadata_sync_token", "") or "",
            include_paths=bool(
                getattr(settings_obj, "metadata_sync_include_paths", False)
            ),
            include_hashes=bool(
                getattr(settings_obj, "metadata_sync_include_hashes", True)
            ),
        )

    @property
    def configured(self) -> bool:
        return bool(self.destination_dir or self.endpoint_url)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------
@dataclass
class MetadataSnapshot:
    """A point-in-time, metadata-only view of the database."""

    generated_at: str
    images: list[dict] = field(default_factory=list)
    duplicate_groups: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def canonical_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "summary": self.summary,
            "images": self.images,
            "duplicate_groups": self.duplicate_groups,
        }

    @property
    def checksum(self) -> str:
        canonical = json.dumps(
            self.canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        payload = self.canonical_dict()
        payload["checksum"] = self.checksum
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


def _iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return value.isoformat()
    except AttributeError:
        return str(value)


def build_snapshot(
    session: Session,
    *,
    include_paths: bool = False,
    include_hashes: bool = True,
    max_images: int | None = None,
) -> MetadataSnapshot:
    """Build a metadata-only snapshot from the database.

    The query eager-loads AI and forensic results so building a snapshot for
    thousands of images does not trigger N+1 queries.
    """
    query = (
        select(models.Image)
        .options(
            joinedload(models.Image.ai_result),
            joinedload(models.Image.forensic),
        )
        .order_by(models.Image.id.asc())
        .execution_options(populate_existing=True)
    )
    if max_images is not None:
        query = query.limit(max(0, int(max_images)))

    images = session.execute(query).scalars().all()

    image_rows: list[dict] = []
    ai_counts: dict[str, int] = {}
    total_size = 0
    corrupted = 0

    for image in images:
        total_size += int(image.size_bytes or 0)
        if image.is_corrupted:
            corrupted += 1

        row: dict = {
            "image_id": image.id,
            "extension": image.extension,
            "format": image.format,
            "size_bytes": image.size_bytes,
            "width": image.width,
            "height": image.height,
            "color_mode": image.color_mode,
            "is_corrupted": bool(image.is_corrupted),
            "scanned_at": _iso(image.scanned_at),
        }
        if include_paths:
            row["path"] = image.path
            row["file_name"] = image.file_name
            row["directory"] = image.directory
        if include_hashes:
            row["sha256"] = image.sha256

        if image.ai_result is not None:
            result = image.ai_result
            label = result.label
            ai_counts[label] = ai_counts.get(label, 0) + 1
            row["ai"] = {
                "label": label,
                "confidence": round(float(result.confidence), 6),
                "model_version": result.model_version,
            }
        if image.forensic is not None:
            forensic = image.forensic
            row["forensics"] = {
                "fft_energy_ratio": forensic.fft_energy_ratio,
                "dct_energy_ratio": forensic.dct_energy_ratio,
                "noise_residual_std": forensic.noise_residual_std,
                "compression_estimate": forensic.compression_estimate,
            }
        image_rows.append(row)

    # Duplicate groups (counts and membership ids only; no paths).
    group_rows: list[dict] = []
    exact_groups = (
        session.execute(
            select(models.ExactDuplicateGroup).options(
                joinedload(models.ExactDuplicateGroup.members)
            )
        )
        .unique()
        .scalars()
        .all()
    )
    for group in exact_groups:
        row = {
            "group_id": group.id,
            "file_count": group.file_count,
            "total_size_bytes": group.total_size_bytes,
            "redundant_size_bytes": group.redundant_size_bytes,
            "member_image_ids": sorted(m.image_id for m in group.members),
        }
        if include_hashes:
            row["sha256"] = group.sha256
        group_rows.append(row)

    near_pair_count = (
        session.execute(select(func.count(models.NearDuplicateEdge.id))).scalar() or 0
    )

    summary = {
        "total_images": len(images),
        "corrupted_images": corrupted,
        "total_size_bytes": total_size,
        "total_size_mb": round(total_size / (1024 * 1024), 2),
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_pairs": int(near_pair_count),
        "ai_labels": ai_counts,
        "includes_paths": bool(include_paths),
        "includes_hashes": bool(include_hashes),
    }

    return MetadataSnapshot(
        generated_at=datetime.now(timezone.utc).isoformat(),
        images=image_rows,
        duplicate_groups=group_rows,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Sync client
# ---------------------------------------------------------------------------
@dataclass
class SyncResult:
    """Outcome of a metadata export / push."""

    success: bool
    destination: str
    bytes_written: int = 0
    checksum: str = ""
    error: Optional[str] = None
    skipped: bool = False
    status_code: Optional[int] = None


class MetadataSyncClient:
    """Write metadata snapshots to a folder or POST them to an endpoint."""

    def __init__(self, config: MetadataSyncConfig | None = None):
        self.config = config or MetadataSyncConfig.from_settings()

    # ---- local export -----------------------------------------------------
    def export_to_directory(
        self,
        snapshot: MetadataSnapshot,
        directory: Path | str | None = None,
    ) -> SyncResult:
        raw = directory if directory is not None else self.config.destination_dir
        if not str(raw).strip():
            return SyncResult(
                success=False,
                destination="",
                skipped=True,
                error="No destination directory configured",
            )
        target = Path(raw)

        try:
            target.mkdir(parents=True, exist_ok=True)
            text = snapshot.to_json()
            data = text.encode("utf-8")

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            file_path = target / f"{SNAPSHOT_PREFIX}-{stamp}.json"
            latest_path = target / f"{SNAPSHOT_PREFIX}-latest.json"

            # Write atomically so a reader never sees a partial file.
            tmp = file_path.with_suffix(".json.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, file_path)

            # Keep both a timestamped copy and a stable "latest" pointer.
            latest_tmp = latest_path.with_suffix(".json.tmp")
            latest_tmp.write_bytes(data)
            os.replace(latest_tmp, latest_path)

            return SyncResult(
                success=True,
                destination=str(file_path),
                bytes_written=len(data),
                checksum=snapshot.checksum,
            )
        except OSError as exc:
            return SyncResult(
                success=False,
                destination=str(target),
                error=f"Could not write snapshot: {exc}",
                checksum=snapshot.checksum,
            )

    # ---- HTTP push --------------------------------------------------------
    def push_to_http(
        self,
        snapshot: MetadataSnapshot,
        url: str | None = None,
        token: str | None = None,
    ) -> SyncResult:
        endpoint = url or self.config.endpoint_url
        if not endpoint:
            return SyncResult(
                success=False,
                destination="",
                skipped=True,
                error="No endpoint URL configured",
            )

        headers = {
            "X-Sentinel-Schema": str(SCHEMA_VERSION),
            "X-Sentinel-Checksum": snapshot.checksum,
        }
        token = token if token is not None else self.config.token
        if token:
            headers["Authorization"] = f"Bearer {token}"

        result: HttpResult = post_json(
            endpoint,
            snapshot.to_json(),
            headers=headers,
            timeout=self.config.timeout,
        )
        return SyncResult(
            success=result.success,
            destination=endpoint,
            checksum=snapshot.checksum,
            error=result.error,
            status_code=result.status_code,
        )

    # ---- dispatch ---------------------------------------------------------
    def sync(
        self,
        snapshot: MetadataSnapshot,
        destination: str | None = None,
    ) -> SyncResult:
        """Export locally or push over HTTP based on the destination."""
        destination = (
            destination or self.config.destination_dir or self.config.endpoint_url
        )
        if not destination:
            return SyncResult(
                success=False,
                destination="",
                skipped=True,
                error="No sync destination configured",
            )
        if destination.startswith(("http://", "https://")):
            return self.push_to_http(snapshot, url=destination)
        return self.export_to_directory(snapshot, directory=destination)
