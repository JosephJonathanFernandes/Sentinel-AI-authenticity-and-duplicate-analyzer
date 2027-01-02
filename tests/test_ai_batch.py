"""Tests for resumable batch AI classification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from sentinel.app.ai_detection.batch import (
    AIBatchModelUnavailable,
    ai_batch_overview,
    ai_batch_result_as_dict,
    ai_result_as_dict,
    build_batch_values,
    parse_ai_features,
    run_ai_batch,
)
from sentinel.app.ai_detection.inference import PredictionResult
from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.database import models, repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db


class _FakeClassifier:
    """Deterministic predictor keyed by file name; never touches pixels."""

    def __init__(self, predictions=None, raise_names=()):
        self.predictions = predictions or {}
        self.raise_names = set(raise_names)
        self.loaded = False
        self.calls: list[str] = []

    def load(self) -> None:
        self.loaded = True

    def predict_path(self, path) -> PredictionResult:
        file_path = Path(path)
        self.calls.append(file_path.name)
        if file_path.name in self.raise_names:
            raise RuntimeError("classifier exploded")
        return self.predictions.get(
            file_path.name,
            PredictionResult(
                path=str(file_path),
                label="authentic",
                confidence=0.90,
                ai_probability=0.10,
                uncertain=False,
            ),
        )


def _prediction(
    path: Path,
    *,
    label: str,
    confidence: float,
    ai_probability: float,
    uncertain: bool = False,
    error: str | None = None,
) -> PredictionResult:
    return PredictionResult(
        path=str(path),
        label=label,
        confidence=confidence,
        ai_probability=ai_probability,
        uncertain=uncertain,
        error=error,
    )


def _make_image(path: Path, color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 48), color).save(path)
    return path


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


def _store(session, path: Path) -> models.Image:
    return repo.create_image(session, _image_row(path))


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "ai_batch.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def test_build_batch_values_enforces_uncertainty_band_and_errors(tmp_path):
    folder = tmp_path / "images"
    ai_path = _make_image(folder / "ai.png")
    low_path = _make_image(folder / "low.png", (1, 2, 3))
    error_path = _make_image(folder / "error.png", (4, 5, 6))
    raise_path = _make_image(folder / "raise.png", (7, 8, 9))
    missing_path = folder / "missing.png"

    classifier = _FakeClassifier(
        predictions={
            "ai.png": _prediction(
                ai_path,
                label="ai_generated",
                confidence=0.95,
                ai_probability=0.95,
            ),
            # Misbehaving predictor: says authentic but confidence is below
            # the uncertainty threshold. The batch must not store "authentic".
            "low.png": _prediction(
                low_path,
                label="authentic",
                confidence=0.40,
                ai_probability=0.40,
                uncertain=False,
            ),
            "error.png": _prediction(
                error_path,
                label="uncertain",
                confidence=0.0,
                ai_probability=0.5,
                uncertain=True,
                error="Unable to load image: broken",
            ),
        },
        raise_names={"raise.png"},
    )

    ai_values = build_batch_values(ai_path, classifier=classifier)
    assert ai_values["label"] == "ai_generated"
    assert ai_values["confidence"] == pytest.approx(0.95)
    assert ai_values["ai_probability"] == pytest.approx(0.95)
    assert ai_values["uncertain"] is False
    assert ai_values["error"] is None

    low_values = build_batch_values(low_path, classifier=classifier)
    assert low_values["label"] == "uncertain"
    assert low_values["uncertain"] is True
    assert low_values["error"] is None

    error_values = build_batch_values(error_path, classifier=classifier)
    assert error_values["label"] == "error"
    assert error_values["error"] == "Unable to load image: broken"
    assert error_values["uncertain"] is True

    raise_values = build_batch_values(raise_path, classifier=classifier)
    assert raise_values["label"] == "error"
    assert "classifier exploded" in raise_values["error"]

    missing_values = build_batch_values(missing_path, classifier=classifier)
    assert missing_values["label"] == "error"
    assert "File not found" in missing_values["error"]
    # Missing files are rejected before the classifier is invoked.
    assert "missing.png" not in classifier.calls


def test_run_ai_batch_persists_results_and_serialises(engine, tmp_path):
    folder = tmp_path / "images"
    ai_path = _make_image(folder / "ai.png")
    real_path = _make_image(folder / "real.png", (200, 10, 10))
    maybe_path = _make_image(folder / "maybe.png", (10, 200, 10))
    broken_path = _make_image(folder / "broken.png", (10, 10, 200))
    boom_path = _make_image(folder / "boom.png", (90, 90, 90))
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"fake-model-v1")

    predictions = {
        "ai.png": _prediction(
            ai_path,
            label="ai_generated",
            confidence=0.95,
            ai_probability=0.95,
        ),
        "real.png": _prediction(
            real_path,
            label="authentic",
            confidence=0.88,
            ai_probability=0.12,
        ),
        "maybe.png": _prediction(
            maybe_path,
            label="uncertain",
            confidence=0.55,
            ai_probability=0.55,
            uncertain=True,
        ),
        "broken.png": _prediction(
            broken_path,
            label="uncertain",
            confidence=0.0,
            ai_probability=0.5,
            uncertain=True,
            error="Unable to load image: broken",
        ),
    }
    classifier = _FakeClassifier(predictions=predictions, raise_names={"boom.png"})

    with get_session(engine) as session:
        ids = {
            path.name: _store(session, path).id
            for path in (ai_path, real_path, maybe_path, broken_path, boom_path)
        }
        session.commit()

        summary = run_ai_batch(
            session,
            model_path=model_file,
            model_version="test_v1",
            classifier=classifier,
        )
        assert summary.status == "completed"
        assert summary.total_images == 5
        assert summary.processed == 5
        assert summary.skipped == 0
        assert summary.model_version == "test_v1"
        assert summary.counts == {
            "ai_generated": 1,
            "authentic": 1,
            "uncertain": 1,
            "error": 2,
        }
        assert classifier.loaded is True

        rows = repo.list_ai_batch_results(session)
        assert [row.label for row in rows] == [
            "ai_generated",
            "uncertain",
            "authentic",
            "error",
            "error",
        ]
        by_name = {
            row.image.file_name: ai_batch_result_as_dict(row) for row in rows
        }
        assert by_name["ai.png"]["ai_probability"] == pytest.approx(0.95)
        assert by_name["ai.png"]["model_version"] == "test_v1"
        assert by_name["ai.png"]["model_size_bytes"] == len(b"fake-model-v1")
        assert by_name["maybe.png"]["label"] == "uncertain"
        assert by_name["maybe.png"]["uncertain"] is True
        assert by_name["broken.png"]["label"] == "error"
        assert "Unable to load image" in by_name["broken.png"]["error"]
        assert "classifier exploded" in by_name["boom.png"]["error"]

        # Successful predictions update the current AI result (upsert); error
        # rows never write an AI label.
        current_ai = repo.get_ai_result(session, ids["ai.png"])
        assert current_ai is not None
        assert current_ai.label == "ai_generated"
        assert current_ai.confidence == pytest.approx(0.95)
        assert current_ai.model_version == "test_v1"
        features = parse_ai_features(current_ai.features_used)
        assert features["ai_probability"] == pytest.approx(0.95)
        assert features["uncertain"] is False
        assert features["source"] == "ai_batch"
        assert "0.950" in (current_ai.explanation or "")

        for failed in ("broken.png", "boom.png"):
            assert repo.get_ai_result(session, ids[failed]) is None

        current_dict = ai_result_as_dict(current_ai)
        assert current_dict["ai_probability"] == pytest.approx(0.95)
        assert current_dict["uncertain"] is False
        assert current_dict["source"] == "ai_batch"
        assert current_dict["label"] == "ai_generated"

        overview = ai_batch_overview(session)
        assert overview["indexed_images"] == 5
        assert overview["classified_images"] == 3
        assert overview["unclassified_images"] == 2
        assert overview["batch_results"] == 5
        assert overview["unbatched_images"] == 0
        assert overview["by_label"] == {
            "ai_generated": 1,
            "authentic": 1,
            "uncertain": 1,
            "error": 2,
        }
        assert overview["current_by_label"] == {
            "ai_generated": 1,
            "authentic": 1,
            "uncertain": 1,
        }
        assert overview["latest_run"]["run_id"] == summary.run_id
        assert overview["latest_run"]["model_version"] == "test_v1"
        assert overview["latest_run"]["counts"]["error"] == 2
        assert len(overview["recent_runs"]) == 1

        # Serialised rows contain metadata only, never image bytes.
        serialized = json.dumps([ai_batch_result_as_dict(row) for row in rows])
        assert "image_bytes" not in serialized


def test_run_ai_batch_resume_force_limit_and_model_fingerprint(engine, tmp_path):
    folder = tmp_path / "images"
    paths = [
        _make_image(folder / f"img{i}.png", (i * 40, 10, 10)) for i in range(3)
    ]
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"model-v1")
    classifier = _FakeClassifier()

    with get_session(engine) as session:
        for path in paths:
            _store(session, path)
        session.commit()

        first = run_ai_batch(session, model_path=model_file, classifier=classifier)
        assert first.status == "completed"
        assert first.processed == 3
        assert first.skipped == 0

        # Nothing changed: everything is skipped.
        second = run_ai_batch(session, model_path=model_file, classifier=classifier)
        assert second.processed == 0
        assert second.skipped == 3

        # A changed model file invalidates every stored batch outcome.
        model_file.write_bytes(b"model-v2-with-a-different-size")
        third = run_ai_batch(session, model_path=model_file, classifier=classifier)
        assert third.processed == 3
        assert third.skipped == 0

        # force + limit reprocesses at most one image.
        forced = run_ai_batch(
            session, model_path=model_file, classifier=classifier, force=True, limit=1
        )
        assert forced.processed == 1
        assert forced.skipped == 0
        assert forced.total_images == 3

        # Modifying one file makes only that file stale.
        with paths[0].open("ab") as handle:
            handle.write(b"changed")
        changed = run_ai_batch(
            session, model_path=model_file, classifier=classifier
        )
        assert changed.processed == 1
        assert changed.skipped == 2

        runs = repo.list_ai_batch_runs(session)
        assert len(runs) == 5
        assert runs[0].status == "completed"

        # The current AI result was updated in place, not duplicated.
        rows = repo.get_ai_results(session, limit=100)
        assert len(rows) == 3
        assert {row.label for row in rows} == {"authentic"}


def test_run_ai_batch_limit_and_interrupted_run_resumes(engine, tmp_path):
    folder = tmp_path / "images"
    paths = [
        _make_image(folder / f"img{i}.png", (i * 30, 20, 20)) for i in range(4)
    ]
    classifier = _FakeClassifier()
    with get_session(engine) as session:
        for path in paths:
            _store(session, path)
        session.commit()

        # limit caps processed rows per run; the next call continues.
        first = run_ai_batch(session, classifier=classifier, limit=2)
        assert first.processed == 2
        assert first.skipped == 0
        assert repo.count_ai_batch_results(session) == 2
        assert repo.count_ai_results(session) == 2

        second = run_ai_batch(session, classifier=classifier, limit=2)
        assert second.processed == 2
        assert second.skipped == 2  # the two already-classified images
        assert repo.count_ai_batch_results(session) == 4

        # Reset batch state, then simulate a crash mid-run via the callback.
        for row in repo.list_ai_batch_results(session):
            session.delete(row)
        session.commit()

        seen = {"count": 0}

        def progress(done, total):
            seen["count"] += 1
            if seen["count"] == 1:
                raise RuntimeError("simulated interruption")

        with pytest.raises(RuntimeError):
            run_ai_batch(session, classifier=classifier, progress=progress)

        # First image was committed before the crash; the run is marked
        # interrupted and the resume continues with the remaining images.
        assert repo.count_ai_batch_results(session) == 1
        runs = repo.list_ai_batch_runs(session)
        assert runs[0].status == "interrupted"
        assert runs[0].error_message == "simulated interruption"

        resumed = run_ai_batch(session, classifier=classifier)
        assert resumed.status == "completed"
        assert resumed.processed == 3
        assert resumed.skipped == 1
        assert repo.count_ai_batch_results(session) == 4


def test_run_ai_batch_retries_previous_errors(engine, tmp_path):
    folder = tmp_path / "images"
    good = _make_image(folder / "good.png")
    bad = _make_image(folder / "bad.png", (1, 2, 3))
    classifier = _FakeClassifier(predictions={"bad.png": None})
    classifier.raise_names = {"bad.png"}

    with get_session(engine) as session:
        _store(session, good)
        _store(session, bad)
        session.commit()

        first = run_ai_batch(session, classifier=classifier)
        assert first.processed == 2
        assert first.counts["error"] == 1
        assert first.counts["authentic"] == 1

        # The error row is stale by design and is retried on the next run;
        # the successful row is skipped.
        second = run_ai_batch(session, classifier=classifier)
        assert second.processed == 1
        assert second.skipped == 1
        assert second.counts["error"] == 1

        # Once the predictor recovers, the retried image becomes classified.
        classifier.raise_names.clear()
        classifier.predictions["bad.png"] = _prediction(
            bad, label="ai_generated", confidence=0.91, ai_probability=0.91
        )
        third = run_ai_batch(session, classifier=classifier)
        assert third.processed == 1
        assert third.counts["ai_generated"] == 1
        assert third.counts["error"] == 0
        error_rows = repo.list_ai_batch_results(session, label="error")
        assert error_rows == []


def test_run_ai_batch_without_model_is_rejected(engine, tmp_path):
    folder = tmp_path / "images"
    path = _make_image(folder / "one.png")
    with get_session(engine) as session:
        _store(session, path)
        session.commit()

        with pytest.raises(AIBatchModelUnavailable):
            run_ai_batch(session, model_path=tmp_path / "missing_model.pt")

        assert repo.list_ai_batch_runs(session) == []
        assert repo.count_ai_batch_results(session) == 0
        assert repo.count_ai_results(session) == 0
