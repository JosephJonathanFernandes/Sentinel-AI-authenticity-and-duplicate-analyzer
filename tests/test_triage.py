"""Tests for resumable batch forensic + payload triage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.database import models, repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db
from sentinel.app.forensics.forensic_engine import ForensicReport
from sentinel.app.forensics.metadata import ImageMetadata
from sentinel.app.forensics.triage import (
    build_triage_values,
    combine_priority,
    forensic_level_from_score,
    run_triage,
    triage_overview,
    triage_result_as_dict,
)


class _StubForensicEngine:
    """Deterministic forensic engine returning a fixed composite score."""

    def __init__(self, composite: float = 0.0):
        self.composite = composite

    def analyze(self, path) -> ForensicReport:
        path = Path(path)
        return ForensicReport(
            path=str(path),
            file_name=path.name,
            directory=str(path.parent),
            extension=path.suffix.lower(),
            size_bytes=path.stat().st_size if path.exists() else 0,
            metadata=ImageMetadata(
                path=str(path),
                file_name=path.name,
                directory=str(path.parent),
                extension=path.suffix.lower(),
                size_bytes=path.stat().st_size if path.exists() else 0,
                format="PNG",
            ),
            composite_score=self.composite,
        )


def _make_image(path: Path, color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 48), color).save(path)
    return path


def _store(session, path: Path) -> models.Image:
    info = get_basic_info(path) if path.exists() else {}
    return repo.create_image(
        session,
        {
            "path": str(path),
            "file_name": path.name,
            "directory": str(path.parent),
            "extension": path.suffix.lower(),
            "size_bytes": info.get("size_bytes", 0),
            "width": info.get("width"),
            "height": info.get("height"),
            "color_mode": info.get("mode"),
            "format": info.get("format"),
            "is_corrupted": not bool(info),
        },
    )


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "triage.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def test_priority_combination_is_max_of_independent_levels():
    assert forensic_level_from_score(None) == "none"
    assert forensic_level_from_score(0.0) == "none"
    assert forensic_level_from_score(0.1) == "low"
    assert forensic_level_from_score(0.25) == "medium"
    assert forensic_level_from_score(0.5) == "high"
    assert forensic_level_from_score(0.99) == "high"

    assert combine_priority("none", "none") == "none"
    assert combine_priority("low", "none") == "low"
    assert combine_priority("none", "medium") == "medium"
    assert combine_priority("high", "none") == "high"
    assert combine_priority("low", "medium") == "medium"
    assert combine_priority("high", "medium") == "high"
    # ``error`` only when no signal could be computed at all: a payload scan
    # error falls back to the independent forensic level when that succeeded.
    assert combine_priority("none", "error", forensic_unavailable=True) == "error"
    assert combine_priority("none", "error", forensic_unavailable=False) == "none"
    assert combine_priority("none", "error") == "none"
    assert combine_priority("medium", "error", forensic_unavailable=False) == "medium"
    assert combine_priority("high", "error", forensic_unavailable=False) == "high"


def test_build_triage_values_payload_findings_never_include_raw_bytes(tmp_path):
    clean = _make_image(tmp_path / "clean.png")
    payload = _make_image(tmp_path / "payload.png", (90, 40, 10))
    hidden = b"PK\x03\x04" + b"hidden-bytes-should-not-be-stored"
    with payload.open("ab") as handle:
        handle.write(hidden)

    clean_values = build_triage_values(
        clean, engine=_StubForensicEngine(0.0)
    )
    assert clean_values["forensic_level"] == "none"
    assert clean_values["payload_level"] == "none"
    assert clean_values["review_priority"] == "none"
    assert clean_values["trailing_bytes"] == 0
    assert clean_values["signature_count"] == 0

    payload_values = build_triage_values(
        payload, engine=_StubForensicEngine(0.0)
    )
    assert payload_values["payload_level"] == "medium"
    assert payload_values["detected_format"] == "png"
    assert payload_values["trailing_bytes"] == len(hidden)
    assert payload_values["signature_count"] == 1
    signatures = json.loads(payload_values["signatures_json"])
    assert signatures[0]["kind"] == "zip_archive"
    assert signatures[0]["offset"] == payload.stat().st_size - len(hidden)
    assert payload_values["review_priority"] == "medium"
    serialized = json.dumps(payload_values, default=str)
    assert "hidden-bytes-should-not-be-stored" not in serialized

    high_values = build_triage_values(payload, engine=_StubForensicEngine(0.65))
    assert high_values["forensic_level"] == "high"
    assert high_values["review_priority"] == "high"
    # Forensic and payload signals stay separate fields, never merged.
    assert high_values["payload_level"] == "medium"


def test_run_triage_is_resumable_and_skips_unchanged_files(engine, tmp_path):
    folder = tmp_path / "images"
    clean = _make_image(folder / "clean.png")
    payload = _make_image(folder / "payload.png", (200, 10, 10))
    with payload.open("ab") as handle:
        handle.write(b"\x00" * 12)

    with get_session(engine) as session:
        repo.create_image(
            session,
            {
                **_image_row(clean),
            },
        )
        repo.create_image(session, {**_image_row(payload)})
        missing = _store(session, folder / "missing.png")
        session.commit()
        missing_id = missing.id

    with get_session(engine) as session:
        first = run_triage(session, engine=_StubForensicEngine(0.0))
        assert first.status == "completed"
        assert first.total_images == 3
        assert first.processed == 3
        assert first.skipped == 0
        assert first.counts["none"] == 1
        assert first.counts["low"] == 1  # trailing zero padding only
        assert first.counts["error"] == 1

        # A second run with no changes skips everything.
        second = run_triage(session, engine=_StubForensicEngine(0.0))
        assert second.status == "completed"
        assert second.processed == 0
        assert second.skipped == 3
        assert second.counts["none"] == 0

        # Modifying one file makes only that file stale.
        with clean.open("ab") as handle:
            handle.write(b"PK\x03\x04" + b"more")
        third = run_triage(session, engine=_StubForensicEngine(0.0))
        assert third.processed == 1
        assert third.skipped == 2

        # force re-analyses every indexed image.
        forced = run_triage(
            session, engine=_StubForensicEngine(0.0), force=True
        )
        assert forced.processed == 3
        assert forced.skipped == 0

        overview = triage_overview(session)
        assert overview["indexed_images"] == 3
        assert overview["triaged_images"] == 3
        assert overview["untriaged_images"] == 0
        assert overview["latest_run"]["run_id"] == forced.run_id
        assert len(overview["recent_runs"]) == 4

        results = repo.list_triage_results(session)
        by_id = {row.image_id: triage_result_as_dict(row) for row in results}
        assert by_id[missing_id]["review_priority"] == "error"
        assert "File not found" in by_id[missing_id]["payload_error"]


def _image_row(path: Path) -> dict:
    info = get_basic_info(path)
    return {
        "path": str(path),
        "file_name": path.name,
        "directory": str(path.parent),
        "extension": path.suffix.lower(),
        "size_bytes": info["size_bytes"],
        "width": info["width"],
        "height": info["height"],
        "color_mode": info["mode"],
        "format": info["format"],
    }


def test_run_triage_limit_and_interrupted_run_resumes(engine, tmp_path):
    folder = tmp_path / "images"
    paths = [
        _make_image(folder / f"img{i}.png", (i * 20, 10, 10)) for i in range(4)
    ]
    with get_session(engine) as session:
        for path in paths:
            repo.create_image(session, _image_row(path))
        session.commit()

    with get_session(engine) as session:
        # limit caps processed rows per run; the next call continues.
        first = run_triage(session, engine=_StubForensicEngine(0.0), limit=2)
        assert first.processed == 2
        assert first.skipped == 0
        assert repo.count_triage_results(session) == 2

        second = run_triage(session, engine=_StubForensicEngine(0.0), limit=2)
        assert second.processed == 2
        assert second.skipped == 2  # the two already-triaged images
        assert repo.count_triage_results(session) == 4

        # Fresh DB state: simulate a crash mid-run via the progress callback.
        for row in repo.list_triage_results(session):
            session.delete(row)
        session.commit()

        seen = {"count": 0}

        def progress(done, total):
            seen["count"] += 1
            if seen["count"] == 1:
                raise RuntimeError("simulated interruption")

        with pytest.raises(RuntimeError):
            run_triage(
                session,
                engine=_StubForensicEngine(0.0),
                progress=progress,
            )

        # First image was committed before the crash; only one result exists.
        assert repo.count_triage_results(session) == 1
        runs = repo.list_triage_runs(session)
        assert runs[0].status == "interrupted"

        resumed = run_triage(session, engine=_StubForensicEngine(0.0))
        assert resumed.status == "completed"
        assert resumed.processed == 3
        assert resumed.skipped == 1
        assert repo.count_triage_results(session) == 4


def test_run_triage_isolates_unexpected_file_errors(engine, tmp_path):
    folder = tmp_path / "images"
    good = _make_image(folder / "good.png")
    bad = _make_image(folder / "bad.png", (1, 2, 3))

    def flaky_scanner(path):
        from sentinel.app.forensics.payload_scan import scan_payload

        if Path(path).name == "bad.png":
            raise RuntimeError("scanner exploded")
        return scan_payload(path)

    with get_session(engine) as session:
        repo.create_image(session, _image_row(good))
        repo.create_image(session, _image_row(bad))
        session.commit()
        summary = run_triage(
            session,
            engine=_StubForensicEngine(0.0),
            payload_scanner=flaky_scanner,
        )
        assert summary.status == "completed"
        assert summary.processed == 2
        assert summary.counts["error"] == 1
        rows = repo.list_triage_results(session)
        by_name = {row.image.file_name: row for row in rows}
        assert by_name["bad.png"].review_priority == "error"
        assert "scanner exploded" in by_name["bad.png"].payload_error
        assert by_name["good.png"].review_priority == "none"
