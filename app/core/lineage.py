"""Derivative lineage reconstruction ("image family tree").

Exact-duplicate groups and near-duplicate edges already answer *which files
are related*.  This module answers the next question: **how is a family of
related files structured, and what observable differences separate each
member from the best available reference copy?**

Design rules
------------

* **Read-only.** No files are moved, modified, or opened for pixel analysis;
  only indexed metadata and duplicate links are used.
* **No claims of original authorship.** The "root" is the best available
  canonical reference under a documented heuristic (healthy, on disk, largest
  pixel area, largest file, lowest id).  Downscale/crop signals are
  *observations about relative differences*, not proof of which file came
  first.
* **Independent of AI detection.** Lineage never influences AI labels or
  authenticity scores.
* **Deterministic.** The same database state produces the same families and
  ordering, which keeps API responses and tests stable.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from ..database import models
from ..duplicate_detection.perceptual_hash import hamming_distance

# Exact duplicate groups larger than this are linked as a star around their
# first member instead of a clique to avoid a quadratic adjacency blow-up.
_CLIQUE_LIMIT = 64


# ---------------------------------------------------------------------------
# Plain-data results
# ---------------------------------------------------------------------------
@dataclass
class LineageMember:
    """One member of a derivative family, relative to the canonical root."""

    image_id: int
    file_name: str
    path: str
    extension: str
    format: Optional[str]
    width: Optional[int]
    height: Optional[int]
    size_bytes: int
    sha256: Optional[str]
    is_corrupted: bool
    file_exists: bool

    depth: int
    relation: str
    scale_ratio: Optional[float] = None       # linear scale, member / root
    aspect_delta: Optional[float] = None      # relative aspect-ratio change
    bytes_per_pixel_ratio: Optional[float] = None
    perceptual_distance: Optional[int] = None  # pHash Hamming bits vs root
    signals: list[str] = field(default_factory=list)

    @property
    def is_root(self) -> bool:
        return self.relation == "canonical_root"

    def as_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "file_name": self.file_name,
            "path": self.path,
            "extension": self.extension,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "is_corrupted": self.is_corrupted,
            "file_exists": self.file_exists,
            "depth": self.depth,
            "relation": self.relation,
            "scale_ratio": (
                round(self.scale_ratio, 4) if self.scale_ratio is not None else None
            ),
            "aspect_delta": (
                round(self.aspect_delta, 4) if self.aspect_delta is not None else None
            ),
            "bytes_per_pixel_ratio": (
                round(self.bytes_per_pixel_ratio, 4)
                if self.bytes_per_pixel_ratio is not None
                else None
            ),
            "perceptual_distance": self.perceptual_distance,
            "signals": list(self.signals),
        }


@dataclass
class LineageLink:
    """One discovery edge in the family tree rooted at the canonical copy."""

    source_image_id: int
    source_file_name: str
    target_image_id: int
    target_file_name: str
    kind: str  # "exact" | "near"
    method: str
    similarity_score: Optional[float] = None
    hamming_distance: Optional[int] = None

    def as_dict(self) -> dict:
        return {
            "source_image_id": self.source_image_id,
            "source_file_name": self.source_file_name,
            "target_image_id": self.target_image_id,
            "target_file_name": self.target_file_name,
            "kind": self.kind,
            "method": self.method,
            "similarity_score": (
                round(self.similarity_score, 4)
                if self.similarity_score is not None
                else None
            ),
            "hamming_distance": self.hamming_distance,
        }


@dataclass
class LineageFamily:
    """A connected component of exact/near duplicate links."""

    family_id: str
    root_image_id: int
    root_file_name: str
    members: list[LineageMember] = field(default_factory=list)
    links: list[LineageLink] = field(default_factory=list)
    total_bytes: int = 0
    redundant_bytes: int = 0
    max_depth: int = 0
    exact_copy_count: int = 0
    near_edge_count: int = 0
    formats: list[str] = field(default_factory=list)

    @property
    def member_count(self) -> int:
        return len(self.members)

    @property
    def root(self) -> LineageMember:
        return self.members[0]

    def as_dict(self) -> dict:
        return {
            "family_id": self.family_id,
            "root_image_id": self.root_image_id,
            "root_file_name": self.root_file_name,
            "member_count": self.member_count,
            "total_bytes": self.total_bytes,
            "redundant_bytes": self.redundant_bytes,
            "max_depth": self.max_depth,
            "exact_copy_count": self.exact_copy_count,
            "near_edge_count": self.near_edge_count,
            "formats": list(self.formats),
            "link_count": len(self.links),
            "links": [link.as_dict() for link in self.links],
            "members": [member.as_dict() for member in self.members],
        }

    def as_link_rows(self) -> list[dict]:
        """Compact table rows for the family-tree discovery links."""
        return [
            {
                "From": link.source_file_name,
                "To": link.target_file_name,
                "Kind": link.kind,
                "Method": link.method,
                "Similarity": (
                    f"{link.similarity_score:.2f}"
                    if link.similarity_score is not None
                    else "—"
                ),
                "Hamming": (
                    link.hamming_distance
                    if link.hamming_distance is not None
                    else "—"
                ),
            }
            for link in self.links
        ]

    def as_rows(self) -> list[dict]:
        """Compact table rows for the dashboard."""
        rows = []
        for member in self.members:
            rows.append(
                {
                    "File": member.file_name,
                    "Role": member.relation.replace("_", " ").title(),
                    "Hops from root": member.depth,
                    "Dimensions": (
                        f"{member.width}×{member.height}"
                        if member.width and member.height
                        else "—"
                    ),
                    "Size": member.size_bytes,
                    "Scale vs root": (
                        f"{member.scale_ratio:.2f}×"
                        if member.scale_ratio is not None
                        else "—"
                    ),
                    "pHash distance": (
                        member.perceptual_distance
                        if member.perceptual_distance is not None
                        else "—"
                    ),
                    "Signals": "; ".join(member.signals) if member.signals else "Reference",
                }
            )
        return rows


# ---------------------------------------------------------------------------
# Union-Find
# ---------------------------------------------------------------------------
class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def add(self, item: int) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: int, b: int) -> None:
        self.add(a)
        self.add(b)
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            # Keep the smaller id as the component representative for stability.
            if root_a < root_b:
                self.parent[root_b] = root_a
            else:
                self.parent[root_a] = root_b


def _connect(adjacency: dict[int, set[int]], a: int, b: int) -> None:
    if a == b:
        return
    adjacency.setdefault(a, set()).add(b)
    adjacency.setdefault(b, set()).add(a)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _iso(value) -> Optional[str]:
    if value is None:
        return None
    try:
        return value.isoformat()
    except AttributeError:
        return str(value)


def _area(image: models.Image) -> int:
    return int(image.width or 0) * int(image.height or 0)


def _root_sort_key(image: models.Image, exists: bool) -> tuple:
    """Higher key wins. Healthy, present, larger, heavier, lower id."""
    return (
        0 if image.is_corrupted else 1,
        1 if exists else 0,
        _area(image),
        int(image.size_bytes or 0),
        -int(image.id),
    )


def _classify_member(
    root: models.Image,
    member: models.Image,
    depth: int,
    root_exists: bool,
    member_exists: bool,
) -> LineageMember:
    """Compute relative observations for a member versus the canonical root."""
    root_area = _area(root)
    member_area = _area(member)

    scale_ratio: Optional[float] = None
    if root_area > 0 and member_area > 0:
        scale_ratio = (member_area / root_area) ** 0.5

    aspect_delta: Optional[float] = None
    if root.width and root.height and member.width and member.height:
        root_aspect = root.width / root.height
        member_aspect = member.width / member.height
        if root_aspect > 0:
            aspect_delta = abs(member_aspect - root_aspect) / root_aspect

    bpp_ratio: Optional[float] = None
    if root_area > 0 and member_area > 0 and root.size_bytes and member.size_bytes:
        root_bpp = root.size_bytes / root_area
        member_bpp = member.size_bytes / member_area
        if root_bpp > 0:
            bpp_ratio = member_bpp / root_bpp

    perceptual_distance: Optional[int] = None
    if root.phash and member.phash:
        try:
            perceptual_distance = hamming_distance(root.phash, member.phash)
        except Exception:
            perceptual_distance = None

    same_digest = bool(
        root.sha256 and member.sha256 and root.sha256 == member.sha256
    )
    same_dimensions = (
        root.width == member.width and root.height == member.height
    )

    signals: list[str] = []
    if member.id == root.id:
        relation = "canonical_root"
        signals.append(
            "Canonical reference chosen by the documented best-available-copy heuristic."
        )
        if not member_exists:
            signals.append("Reference file is not currently present on disk.")
        if member.is_corrupted:
            signals.append("Reference row is flagged as corrupted.")
        return LineageMember(
            image_id=member.id,
            file_name=member.file_name,
            path=member.path,
            extension=member.extension,
            format=member.format,
            width=member.width,
            height=member.height,
            size_bytes=int(member.size_bytes or 0),
            sha256=member.sha256,
            is_corrupted=bool(member.is_corrupted),
            file_exists=member_exists,
            depth=0,
            relation=relation,
            scale_ratio=1.0,
            aspect_delta=0.0,
            bytes_per_pixel_ratio=1.0,
            perceptual_distance=0,
            signals=signals,
        )

    if same_digest:
        relation = "exact_copy"
        signals.append("Byte-identical SHA-256 digest to the canonical reference.")
    elif same_dimensions:
        relation = "same_dimensions"
        signals.append(
            "Different SHA-256 digest but identical dimensions "
            "(re-encoded, metadata-edited, or visually altered)."
        )
    elif aspect_delta is not None and aspect_delta > 0.02:
        relation = "cropped_or_reframed"
        signals.append(
            f"Aspect ratio differs by {aspect_delta:.1%} from the reference "
            "(consistent with a crop or reframe)."
        )
    elif scale_ratio is not None and scale_ratio < 0.98:
        relation = "downscaled"
        signals.append(f"Linear scale is {scale_ratio:.2f}× the reference area.")
    elif scale_ratio is not None and scale_ratio > 1.02:
        relation = "upscaled"
        signals.append(f"Linear scale is {scale_ratio:.2f}× the reference area.")
    else:
        relation = "resized_or_variant"
        signals.append("Dimensions differ slightly from the reference.")

    if not same_dimensions and root.width and root.height and member.width and member.height:
        signals.append(
            f"Dimensions {root.width}×{root.height} → "
            f"{member.width}×{member.height}."
        )
    if scale_ratio is not None and relation != "downscaled":
        signals.append(f"Relative linear scale: {scale_ratio:.2f}×.")
    if aspect_delta is not None and aspect_delta > 0.005:
        signals.append(f"Aspect-ratio change: {aspect_delta:.1%}.")
    if root.format != member.format or root.extension != member.extension:
        signals.append(
            "Container/format differs: "
            f"{root.format or root.extension or '?'} → "
            f"{member.format or member.extension or '?'}."
        )
    if bpp_ratio is not None:
        if bpp_ratio < 0.8:
            signals.append(
                f"Encodes {bpp_ratio:.2f}× the bytes per pixel of the reference "
                "(heavier compression or simpler content)."
            )
        elif bpp_ratio > 1.25:
            signals.append(
                f"Encodes {bpp_ratio:.2f}× the bytes per pixel of the reference "
                "(lighter compression or added detail)."
            )
        else:
            signals.append(
                f"Similar bytes-per-pixel density ({bpp_ratio:.2f}× the reference)."
            )
    if perceptual_distance is not None:
        signals.append(f"pHash Hamming distance: {perceptual_distance} bit(s) from the reference.")
    signals.append(f"{depth} hop(s) from the reference in the similarity graph.")
    if not member_exists:
        signals.append("File is not currently present on disk.")

    return LineageMember(
        image_id=member.id,
        file_name=member.file_name,
        path=member.path,
        extension=member.extension,
        format=member.format,
        width=member.width,
        height=member.height,
        size_bytes=int(member.size_bytes or 0),
        sha256=member.sha256,
        is_corrupted=bool(member.is_corrupted),
        file_exists=member_exists,
        depth=depth,
        relation=relation,
        scale_ratio=scale_ratio,
        aspect_delta=aspect_delta,
        bytes_per_pixel_ratio=bpp_ratio,
        perceptual_distance=perceptual_distance,
        signals=signals,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_families(
    session: Session,
    *,
    min_size: int = 2,
    limit: Optional[int] = None,
) -> list[LineageFamily]:
    """Reconstruct derivative families from exact groups and near edges."""
    min_size = max(2, int(min_size))
    images = list(session.execute(select(models.Image)).scalars().all())
    if len(images) < min_size:
        return []
    images_by_id = {image.id: image for image in images}

    groups = (
        session.execute(
            select(models.ExactDuplicateGroup).options(
                joinedload(models.ExactDuplicateGroup.members)
            )
        )
        .unique()
        .scalars()
        .all()
    )
    edges = (
        session.execute(
            select(models.NearDuplicateEdge).options(
                joinedload(models.NearDuplicateEdge.image_a),
                joinedload(models.NearDuplicateEdge.image_b),
            )
        )
        .unique()
        .scalars()
        .all()
    )

    adjacency: dict[int, set[int]] = defaultdict(set)
    edge_meta: dict[tuple[int, int], dict] = {}
    uf = _UnionFind()

    def record_edge(
        a: int,
        b: int,
        *,
        kind: str,
        method: str,
        similarity_score: float,
        hamming_distance: Optional[int],
    ) -> None:
        _connect(adjacency, a, b)
        key = (a, b) if a < b else (b, a)
        # An exact byte match is stronger evidence than a near-duplicate edge
        # for the same pair, so it wins regardless of iteration order.
        if key not in edge_meta or kind == "exact":
            edge_meta[key] = {
                "kind": kind,
                "method": method,
                "similarity_score": similarity_score,
                "hamming_distance": hamming_distance,
            }

    for group in groups:
        member_ids = [
            member.image_id
            for member in group.members
            if member.image_id in images_by_id
        ]
        if len(member_ids) < 2:
            continue
        for image_id in member_ids:
            uf.add(image_id)
        if len(member_ids) <= _CLIQUE_LIMIT:
            for i, a in enumerate(member_ids):
                for b in member_ids[i + 1:]:
                    record_edge(
                        a,
                        b,
                        kind="exact",
                        method="sha256",
                        similarity_score=1.0,
                        hamming_distance=0,
                    )
                    uf.union(a, b)
        else:
            anchor = member_ids[0]
            for other in member_ids[1:]:
                record_edge(
                    anchor,
                    other,
                    kind="exact",
                    method="sha256",
                    similarity_score=1.0,
                    hamming_distance=0,
                )
                uf.union(anchor, other)

    for edge in edges:
        a, b = edge.image_a_id, edge.image_b_id
        if a in images_by_id and b in images_by_id and a != b:
            uf.add(a)
            uf.add(b)
            record_edge(
                a,
                b,
                kind="near",
                method=edge.method,
                similarity_score=float(edge.similarity_score),
                hamming_distance=edge.hamming_distance,
            )
            uf.union(a, b)

    components: dict[int, list[int]] = defaultdict(list)
    for image_id in uf.parent:
        components[uf.find(image_id)].append(image_id)

    component_of = {image_id: uf.find(image_id) for image_id in uf.parent}
    edge_counts: Counter[int] = Counter()
    for edge in edges:
        a, b = edge.image_a_id, edge.image_b_id
        if a in component_of and b in component_of and component_of[a] == component_of[b]:
            edge_counts[component_of[a]] += 1

    families: list[LineageFamily] = []
    for root_key, member_ids in components.items():
        if len(member_ids) < min_size:
            continue

        exists_cache = {
            image_id: Path(images_by_id[image_id].path).exists()
            for image_id in member_ids
        }
        root_image = max(
            (images_by_id[i] for i in member_ids),
            key=lambda img: _root_sort_key(img, exists_cache[img.id]),
        )

        # Shortest-hop distance from the canonical root, recording the
        # deterministic BFS discovery edge for each reachable member.
        depths: dict[int, int] = {root_image.id: 0}
        links: list[LineageLink] = []
        queue: deque[int] = deque([root_image.id])
        while queue:
            current = queue.popleft()
            for neighbor in sorted(adjacency.get(current, ())):
                if neighbor in images_by_id and neighbor not in depths:
                    depths[neighbor] = depths[current] + 1
                    meta = edge_meta.get(
                        (current, neighbor)
                        if current < neighbor
                        else (neighbor, current)
                    )
                    if meta is not None:
                        links.append(
                            LineageLink(
                                source_image_id=current,
                                source_file_name=images_by_id[current].file_name,
                                target_image_id=neighbor,
                                target_file_name=images_by_id[neighbor].file_name,
                                kind=meta["kind"],
                                method=meta["method"],
                                similarity_score=meta["similarity_score"],
                                hamming_distance=meta["hamming_distance"],
                            )
                        )
                    queue.append(neighbor)

        members: list[LineageMember] = []
        for image_id in member_ids:
            image = images_by_id[image_id]
            members.append(
                _classify_member(
                    root_image,
                    image,
                    depths.get(image_id, 0),
                    exists_cache[root_image.id],
                    exists_cache[image_id],
                )
            )

        # Root first, then nearest hop, then stable name/id order.
        members.sort(key=lambda m: (m.depth, m.image_id))
        members.sort(key=lambda m: 0 if m.is_root else 1)

        root_member = members[0]
        total_bytes = sum(m.size_bytes for m in members)
        redundant_bytes = max(0, total_bytes - root_member.size_bytes)
        near_count = int(edge_counts.get(root_key, 0))
        exact_count = sum(1 for m in members if m.relation == "exact_copy")
        formats = sorted(
            {
                (m.format or m.extension or "unknown").upper()
                for m in members
            }
        )

        families.append(
            LineageFamily(
                family_id=f"family-{root_member.image_id}",
                root_image_id=root_member.image_id,
                root_file_name=root_member.file_name,
                members=members,
                links=links,
                total_bytes=total_bytes,
                redundant_bytes=redundant_bytes,
                max_depth=max(m.depth for m in members),
                exact_copy_count=exact_count,
                near_edge_count=near_count,
                formats=formats,
            )
        )

    families.sort(
        key=lambda fam: (
            -fam.member_count,
            -fam.total_bytes,
            fam.root_image_id,
        )
    )
    if limit is not None:
        families = families[: max(0, int(limit))]
    return families


def family_for_image(
    session: Session, image_id: int
) -> Optional[LineageFamily]:
    """Return the lineage family containing ``image_id``, or ``None``."""
    for family in build_families(session):
        if any(member.image_id == image_id for member in family.members):
            return family
    return None


def summarize_families(families: list[LineageFamily]) -> dict:
    """Aggregate statistics from an already-built family list."""
    return {
        "families": len(families),
        "images_in_families": sum(f.member_count for f in families),
        "exact_copies": sum(f.exact_copy_count for f in families),
        "max_depth": max((f.max_depth for f in families), default=0),
        "total_bytes": sum(f.total_bytes for f in families),
        "redundant_bytes": sum(f.redundant_bytes for f in families),
    }


def lineage_summary(session: Session) -> dict:
    """Aggregate statistics for the dashboard."""
    return summarize_families(build_families(session))
