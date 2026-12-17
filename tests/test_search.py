"""Tests for image search, filtering, and unified evidence retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.core.search import (
    ImageSearchFilters,
    available_ai_labels,
    available_extensions,
    get_image_evidence,
    search_images,
)
from sentinel.app.database import models, repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db


def _make_image(path: Path, size=(64, 64), color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _store(session, path: Path) -> models.Image:
    info = get_basic_info(path)
    return repo.create_image(
        session,
        {
            "path": str(path),
            "file_name": path.name,
            "directory": str(path.parent),
            "extension": path.suffix.lower(),
            "size_bytes": info["size_bytes"],
            "width": info["width"],
            "height": info["height"],
            "color_mode": info["mode"],
            "format": info["format"],
        },
    )


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "search.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def _seed_three(engine, tmp_path):
    folder = tmp_path / "images"
    a = _make_image(folder / "alpha.png", (40, 40), (10, 10, 10))
    b = _make_image(folder / "beta.jpg", (80, 80), (20, 20, 20))
    c = _make_image(folder / "gamma.png", (160, 160), (30, 30, 30))

    with get_session(engine) as session:
        img_a = _store(session, a)
        img_b = _store(session, b)
        img_c = _store(session, c)
        repo.set_ai_result(session, img_a, "authentic", 0.92, model_version="v1")
        repo.set_ai_result(session, img_b, "uncertain", 0.52, model_version="v1")
        # img_c deliberately has no AI result (unclassified)
        session.commit()
        return img_a.id, img_b.id, img_c.id


def test_search_filters_by_text_and_extension(engine, tmp_path):
    _seed_three(engine, tmp_path)

    with get_session(engine) as session:
        by_name = search_images(session, ImageSearchFilters(query="beta"))
        assert by_name.total == 1
        assert by_name.rows[0].image.file_name == "beta.jpg"

        by_path = search_images(session, ImageSearchFilters(query="images"))
        assert by_path.total == 3

        png_only = search_images(session, ImageSearchFilters(extensions=(".png",)))
        assert png_only.total == 2
        assert {row.image.file_name for row in png_only.rows} == {
            "alpha.png",
            "gamma.png",
        }

        jpg_no_dot = search_images(session, ImageSearchFilters(extensions=("JPG",)))
        assert jpg_no_dot.total == 1


def test_search_filters_by_ai_label_and_confidence(engine, tmp_path):
    _seed_three(engine, tmp_path)

    with get_session(engine) as session:
        genuine = search_images(session, ImageSearchFilters(ai_label="authentic"))
        assert genuine.total == 1
        assert genuine.rows[0].ai_label == "authentic"
        assert genuine.rows[0].ai_confidence == pytest.approx(0.92)

        unclassified = search_images(
            session, ImageSearchFilters(ai_label="unclassified")
        )
        assert unclassified.total == 1
        assert unclassified.rows[0].ai_label is None

        min_conf = search_images(session, ImageSearchFilters(min_confidence=0.7))
        assert min_conf.total == 1
        assert min_conf.rows[0].image.file_name == "alpha.png"

        max_conf = search_images(session, ImageSearchFilters(max_confidence=0.6))
        assert max_conf.total == 1
        assert max_conf.rows[0].image.file_name == "beta.jpg"

        label_and_band = search_images(
            session,
            ImageSearchFilters(ai_label="uncertain", min_confidence=0.8),
        )
        assert label_and_band.total == 0


def test_search_duplicate_filters_and_counts(engine, tmp_path):
    img_a, img_b, img_c = _seed_three(engine, tmp_path)

    with get_session(engine) as session:
        a = session.get(models.Image, img_a)
        b = session.get(models.Image, img_b)
        c = session.get(models.Image, img_c)

        group = repo.create_exact_group(
            session,
            sha256="deadbeef",
            file_count=2,
            total_size_bytes=a.size_bytes + b.size_bytes,
            redundant_size_bytes=b.size_bytes,
        )
        repo.add_exact_member(session, group, a, is_primary=True)
        repo.add_exact_member(session, group, b, is_primary=False)
        repo.add_near_duplicate_edge(
            session, a, c, similarity_score=0.88, hamming_distance=3, method="phash"
        )
        session.commit()

    with get_session(engine) as session:
        dupes = search_images(session, ImageSearchFilters(duplicates_only=True))
        # alpha (exact + near), beta (exact), gamma (near) all have a match.
        assert dupes.total == 3
        assert {row.image.file_name for row in dupes.rows} == {
            "alpha.png",
            "beta.jpg",
            "gamma.png",
        }

        all_rows = search_images(session, limit=10)
        by_name = {row.image.file_name: row for row in all_rows.rows}
        assert by_name["alpha.png"].exact_duplicate_count == 1
        assert by_name["beta.jpg"].exact_duplicate_count == 1
        assert by_name["alpha.png"].near_duplicate_count == 1
        assert by_name["gamma.png"].near_duplicate_count == 1
        assert by_name["gamma.png"].has_duplicates is True
        assert by_name["beta.jpg"].has_duplicates is True


def test_search_sorting_size_filter_and_pagination(engine, tmp_path):
    _seed_three(engine, tmp_path)

    with get_session(engine) as session:
        desc = search_images(session, sort_by="file_name", descending=True)
        assert [r.image.file_name for r in desc.rows] == [
            "gamma.png",
            "beta.jpg",
            "alpha.png",
        ]

        by_size = search_images(session, sort_by="size_bytes", descending=True)
        sizes = [r.image.size_bytes for r in by_size.rows]
        assert sizes == sorted(sizes, reverse=True)

        all_sizes = sizes
        mid = all_sizes[1]
        filtered = search_images(session, ImageSearchFilters(min_size_bytes=mid))
        assert filtered.total == sum(1 for s in all_sizes if s >= mid)

        page_one = search_images(session, limit=2, offset=0)
        assert page_one.total == 3
        assert len(page_one.rows) == 2
        assert page_one.has_more is True

        page_two = search_images(session, limit=2, offset=2)
        assert len(page_two.rows) == 1
        assert page_two.has_more is False

        corrupted = search_images(session, ImageSearchFilters(corrupted_only=True))
        assert corrupted.total == 0


def test_available_extensions_and_labels(engine, tmp_path):
    _seed_three(engine, tmp_path)

    with get_session(engine) as session:
        assert available_extensions(session) == [".jpg", ".png"]
        labels = available_ai_labels(session)
        assert "authentic" in labels
        assert "uncertain" in labels
        assert "unclassified" in labels


def test_evidence_bundle_for_image(engine, tmp_path):
    img_a, img_b, img_c = _seed_three(engine, tmp_path)

    with get_session(engine) as session:
        a = session.get(models.Image, img_a)
        b = session.get(models.Image, img_b)
        c = session.get(models.Image, img_c)

        repo.set_forensic_result(
            session,
            a,
            fft_energy_ratio=0.42,
            dct_energy_ratio=0.31,
            noise_residual_std=2.5,
            compression_estimate="jpeg-q80",
        )
        session.add(
            models.ImageMetadata(
                image_id=a.id,
                camera_make="Canon",
                camera_model="EOS",
                software="Darktable",
                metadata_complete=False,
            )
        )
        group = repo.create_exact_group(
            session,
            sha256="cafebabe",
            file_count=2,
            total_size_bytes=a.size_bytes + b.size_bytes,
            redundant_size_bytes=b.size_bytes,
        )
        repo.add_exact_member(session, group, a, is_primary=True)
        repo.add_exact_member(session, group, b, is_primary=False)
        repo.add_near_duplicate_edge(
            session, a, c, similarity_score=0.9, hamming_distance=2, method="combined"
        )
        repo.add_user_action(
            session,
            action_type="quarantine",
            image=a,
            source_path=a.path,
            destination_path="/tmp/q/alpha.png",
            details="test action",
        )
        session.commit()

    with get_session(engine) as session:
        evidence = get_image_evidence(session, img_a)
        assert evidence is not None
        assert evidence.image.id == img_a
        assert evidence.ai_result is not None
        assert evidence.ai_result.label == "authentic"
        assert evidence.forensic is not None
        assert evidence.forensic.fft_energy_ratio == pytest.approx(0.42)
        assert len(evidence.metadata_rows) == 1
        assert evidence.metadata_rows[0].camera_make == "Canon"
        assert len(evidence.exact_groups) == 1
        assert evidence.exact_duplicate_count == 1
        assert len(evidence.near_edges) == 1
        assert evidence.file_exists is True
        assert len(evidence.user_actions) == 1
        assert evidence.user_actions[0].action_type == "quarantine"

        gamma = get_image_evidence(session, img_c)
        assert gamma is not None
        assert gamma.ai_result is None
        assert gamma.forensic is None
        assert len(gamma.near_edges) == 1

        assert get_image_evidence(session, 999999) is None
