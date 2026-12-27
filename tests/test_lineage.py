"""Tests for derivative lineage / image family reconstruction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.core.lineage import (
    build_families,
    family_for_image,
    lineage_summary,
    summarize_families,
)
from sentinel.app.database import repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db


def _save(path: Path, size: tuple[int, int], color=(40, 80, 120)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _store(session, path: Path, phash: str | None = None, sha: str | None = None):
    info = get_basic_info(path)
    data = {
        "path": str(path),
        "file_name": path.name,
        "directory": str(path.parent),
        "extension": path.suffix.lower(),
        "size_bytes": info["size_bytes"],
        "width": info["width"],
        "height": info["height"],
        "color_mode": info["mode"],
        "format": info["format"],
        "sha256": sha or hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    if phash is not None:
        data["phash"] = phash
    return repo.create_image(session, data)


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "lineage.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def _seed_family(engine, tmp_path):
    folder = tmp_path / "images"
    root_path = _save(folder / "root.png", (400, 400), (10, 20, 30))
    copy_path = folder / "copy.png"
    copy_path.write_bytes(root_path.read_bytes())
    down_path = _save(folder / "down_200.png", (200, 200), (10, 20, 30))
    crop_path = _save(folder / "crop_wide.png", (400, 200), (10, 20, 30))
    lonely_path = _save(folder / "lonely.png", (50, 50), (200, 10, 10))

    with get_session(engine) as session:
        root = _store(session, root_path, phash="0000000000000000")
        copy = _store(session, copy_path, phash="0000000000000000")
        down = _store(session, down_path, phash="0000000000000003")
        crop = _store(session, crop_path, phash="00000000000000ff")
        lonely = _store(session, lonely_path, phash="ffffffffffffffff")

        group = repo.create_exact_group(
            session,
            sha256=root.sha256,
            file_count=2,
            total_size_bytes=root.size_bytes + copy.size_bytes,
            redundant_size_bytes=copy.size_bytes,
        )
        repo.add_exact_member(session, group, root, is_primary=True)
        repo.add_exact_member(session, group, copy, is_primary=False)

        # copy -> downscaled makes the downscaled copy a 2-hop derivative;
        # root -> cropped is a direct near-duplicate.
        repo.add_near_duplicate_edge(
            session, copy, down, similarity_score=0.93,
            hamming_distance=2, method="phash+orb",
        )
        repo.add_near_duplicate_edge(
            session, root, crop, similarity_score=0.82,
            hamming_distance=8, method="phash",
        )
        session.commit()

        return {
            "root": root.id,
            "copy": copy.id,
            "down": down.id,
            "crop": crop.id,
            "lonely": lonely.id,
        }


def test_family_reconstruction_and_root_selection(engine, tmp_path):
    ids = _seed_family(engine, tmp_path)

    with get_session(engine) as session:
        families = build_families(session)

    assert len(families) == 1
    family = families[0]
    assert family.member_count == 4
    assert family.root_image_id == ids["root"]
    assert family.root.file_name == "root.png"
    assert family.exact_copy_count == 1
    assert family.near_edge_count == 2
    assert family.max_depth == 2
    assert family.total_bytes > 0
    assert family.redundant_bytes == family.total_bytes - family.root.size_bytes
    # The isolated image is not a family.
    assert ids["lonely"] not in {m.image_id for m in family.members}

    # Discovery links follow the shortest-hop BFS tree from the root and
    # carry the edge kind/method metadata.
    link_triples = {
        (link.source_file_name, link.target_file_name, link.kind)
        for link in family.links
    }
    assert link_triples == {
        ("root.png", "copy.png", "exact"),
        ("root.png", "crop_wide.png", "near"),
        ("copy.png", "down_200.png", "near"),
    }
    exact_link = next(link for link in family.links if link.kind == "exact")
    assert exact_link.method == "sha256"
    assert exact_link.similarity_score == 1.0
    assert exact_link.hamming_distance == 0
    near_link = next(
        link
        for link in family.links
        if link.source_file_name == "copy.png"
        and link.target_file_name == "down_200.png"
    )
    assert near_link.method == "phash+orb"
    assert near_link.similarity_score == pytest.approx(0.93)
    assert near_link.hamming_distance == 2


def test_member_relations_depth_and_signals(engine, tmp_path):
    ids = _seed_family(engine, tmp_path)

    with get_session(engine) as session:
        family = build_families(session)[0]

    by_id = {m.image_id: m for m in family.members}
    root = by_id[ids["root"]]
    copy = by_id[ids["copy"]]
    down = by_id[ids["down"]]
    crop = by_id[ids["crop"]]

    assert root.relation == "canonical_root"
    assert root.depth == 0
    assert copy.relation == "exact_copy"
    assert copy.depth == 1
    assert copy.perceptual_distance == 0

    assert down.relation == "downscaled"
    assert down.depth == 2
    assert down.scale_ratio == pytest.approx(0.5, abs=1e-6)
    assert down.perceptual_distance == 2  # 0x...0003 has two set bits
    assert any("Linear scale" in s for s in down.signals)

    assert crop.relation == "cropped_or_reframed"
    assert crop.depth == 1
    assert crop.aspect_delta == pytest.approx(1.0, abs=1e-6)
    assert any("Aspect ratio differs" in s for s in crop.signals)


def test_family_for_image_and_summary(engine, tmp_path):
    ids = _seed_family(engine, tmp_path)

    with get_session(engine) as session:
        family = family_for_image(session, ids["copy"])
        assert family is not None
        assert family.root_image_id == ids["root"]
        assert family_for_image(session, ids["lonely"]) is None

        summary = lineage_summary(session)
        assert summary["families"] == 1
        assert summary["images_in_families"] == 4
        assert summary["exact_copies"] == 1
        assert summary["max_depth"] == 2
        assert summary["redundant_bytes"] > 0

        rebuilt = summarize_families(build_families(session))
        assert rebuilt == summary


def test_family_serialisation_and_limit(engine, tmp_path):
    _seed_family(engine, tmp_path)

    with get_session(engine) as session:
        families = build_families(session, limit=1)
        payload = families[0].as_dict()
        rows = families[0].as_rows()
        no_family_match = build_families(session, min_size=50)

    assert len(families) == 1
    assert payload["member_count"] == 4
    assert payload["root_image_id"] == families[0].root_image_id
    assert len(payload["members"]) == 4
    assert payload["members"][0]["relation"] == "canonical_root"
    assert payload["link_count"] == len(payload["links"]) == 3
    assert set(payload["links"][0]) >= {
        "source_image_id",
        "target_image_id",
        "kind",
        "method",
        "similarity_score",
        "hamming_distance",
    }
    link_rows = families[0].as_link_rows()
    assert len(link_rows) == 3
    assert {"From", "To", "Kind", "Method", "Similarity", "Hamming"} <= set(
        link_rows[0]
    )
    assert len(rows) == 4
    assert rows[0]["Role"] == "Canonical Root"
    assert no_family_match == []


def test_exact_link_wins_over_near_edge_for_same_pair(engine, tmp_path):
    folder = tmp_path / "pair"
    first_path = _save(folder / "first.png", (80, 80), (5, 6, 7))
    second_path = folder / "second.png"
    second_path.write_bytes(first_path.read_bytes())

    with get_session(engine) as session:
        first = _store(session, first_path)
        second = _store(session, second_path)
        group = repo.create_exact_group(
            session,
            sha256=first.sha256,
            file_count=2,
            total_size_bytes=first.size_bytes + second.size_bytes,
            redundant_size_bytes=second.size_bytes,
        )
        repo.add_exact_member(session, group, first, is_primary=True)
        repo.add_exact_member(session, group, second, is_primary=False)
        repo.add_near_duplicate_edge(
            session,
            first,
            second,
            similarity_score=0.75,
            hamming_distance=9,
            method="phash",
        )
        session.commit()

    with get_session(engine) as session:
        family = build_families(session)[0]

    assert len(family.links) == 1
    link = family.links[0]
    assert link.kind == "exact"
    assert link.method == "sha256"
    assert link.similarity_score == 1.0
    assert link.hamming_distance == 0


def test_same_dimensions_format_change_and_smaller_variant(engine, tmp_path):
    import numpy as np

    folder = tmp_path / "more"
    folder.mkdir(parents=True)

    # Noisy PNG is larger on disk than a flat JPEG of the same dimensions, so
    # the root heuristic picks it as the canonical reference.
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    base_path = folder / "base.png"
    Image.fromarray(noise, mode="RGB").save(base_path, "PNG")
    reenc_path = folder / "reenc.jpg"
    Image.new("RGB", (200, 200), (10, 20, 30)).save(reenc_path, "JPEG", quality=85)
    small_path = _save(folder / "small.png", (100, 100), (10, 20, 30))

    with get_session(engine) as session:
        base = _store(session, base_path)
        reenc = _store(session, reenc_path)
        small = _store(session, small_path)
        repo.add_near_duplicate_edge(session, base, reenc, 0.95)
        repo.add_near_duplicate_edge(session, base, small, 0.9)
        session.commit()
        base_id = base.id

    with get_session(engine) as session:
        family = family_for_image(session, base_id)
        assert family is not None
        by_id = {m.image_id: m for m in family.members}
        assert len(by_id) == 3
        assert family.root_image_id == base_id
        reenc_member = by_id[reenc.id]
        small_member = by_id[small.id]
        assert reenc_member.relation == "same_dimensions"
        assert any("Container/format differs" in s for s in reenc_member.signals)
        assert reenc_member.perceptual_distance is None  # no pHash stored
        assert small_member.relation == "downscaled"
        assert small_member.scale_ratio == pytest.approx(0.5, abs=1e-6)
