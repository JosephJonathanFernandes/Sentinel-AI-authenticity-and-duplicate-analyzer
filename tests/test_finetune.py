"""Tests for user-driven fine-tuning of the AI detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sentinel.app.ai_detection.finetune import (
    FineTuneConfig,
    collect_labeled_dataset,
    fine_tune,
    promote_model,
)


def _write_class_images(directory: Path, count: int, seed: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(directory / f"{i:03d}.png")


def _make_dataset(root: Path, per_class: int = 10) -> Path:
    _write_class_images(root / "real", per_class, seed=1)
    _write_class_images(root / "fake", per_class, seed=2)
    return root


def test_collect_labeled_dataset_splits(tmp_path):
    root = _make_dataset(tmp_path / "labels", per_class=10)

    dataset = collect_labeled_dataset(root, val_fraction=0.2, seed=42)

    assert dataset.val_source == "split"
    assert dataset.train_count == 16  # 8 per class
    assert dataset.val_count == 4  # 2 per class
    assert dataset.class_counts == {"authentic": 8, "ai_generated": 8}
    assert len(dataset.train_labels) == dataset.train_count
    assert set(dataset.train_labels) == {0, 1}


def test_collect_uses_val_directory(tmp_path):
    root = tmp_path / "labels"
    _write_class_images(root / "real", 8, seed=3)
    _write_class_images(root / "fake", 8, seed=4)
    _write_class_images(root / "val" / "real", 4, seed=5)
    _write_class_images(root / "val" / "fake", 4, seed=6)

    dataset = collect_labeled_dataset(root)

    assert dataset.val_source == "directory"
    assert dataset.train_count == 16
    assert dataset.val_count == 8


def test_collect_supports_train_subfolder_and_aliases(tmp_path):
    root = tmp_path / "labels"
    _write_class_images(root / "train" / "authentic", 6, seed=7)
    _write_class_images(root / "train" / "ai_generated", 6, seed=8)

    dataset = collect_labeled_dataset(root, val_fraction=0.25)

    assert dataset.train_count + dataset.val_count == 12
    assert dataset.class_counts


def test_collect_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_labeled_dataset(tmp_path / "nope")


def test_collect_requires_two_classes(tmp_path):
    root = tmp_path / "labels"
    _write_class_images(root / "real", 10, seed=9)
    with pytest.raises(ValueError):
        collect_labeled_dataset(root)


def test_fine_tune_success(tmp_path):
    root = _make_dataset(tmp_path / "labels", per_class=12)
    output = tmp_path / "models" / "finetuned.pt"

    config = FineTuneConfig(
        data_dir=str(root),
        output_path=str(output),
        base_model_path=str(tmp_path / "does-not-exist.pt"),
        epochs=2,
        lr=1e-3,
        batch_size=8,
        image_size=32,
        min_per_class=5,
        patience=2,
    )

    epochs_seen = []
    result = fine_tune(config, progress_callback=lambda e, t, m: epochs_seen.append(e))

    assert result.success is True, result.error
    assert output.exists()
    assert result.base_model_loaded is False
    assert result.warning is not None
    assert 1 <= len(result.history) <= 2
    assert epochs_seen == [h["epoch"] for h in result.history]
    assert "accuracy" in result.metrics
    assert result.metrics["support"] == result.val_count
    assert result.train_count == 20  # 10 per class after 20% val


def test_fine_tune_rejects_too_few_images(tmp_path):
    root = _make_dataset(tmp_path / "labels", per_class=3)
    config = FineTuneConfig(
        data_dir=str(root),
        output_path=str(tmp_path / "out.pt"),
        epochs=1,
        image_size=32,
        min_per_class=10,
    )

    result = fine_tune(config)

    assert result.success is False
    assert "at least 10 images per class" in (result.error or "")


def test_fine_tune_rejects_invalid_epochs(tmp_path):
    root = _make_dataset(tmp_path / "labels", per_class=8)
    config = FineTuneConfig(
        data_dir=str(root),
        output_path=str(tmp_path / "out.pt"),
        epochs=0,
        image_size=32,
        min_per_class=5,
    )

    result = fine_tune(config)
    assert result.success is False
    assert "Epochs" in (result.error or "")


def test_fine_tune_reports_missing_dataset(tmp_path):
    config = FineTuneConfig(
        data_dir=str(tmp_path / "missing"),
        output_path=str(tmp_path / "out.pt"),
        image_size=32,
    )

    result = fine_tune(config)

    assert result.success is False
    assert "not found" in (result.error or "").lower()


def test_promote_model_backs_up_active(tmp_path):
    source = tmp_path / "finetuned.pt"
    active = tmp_path / "active.pt"
    backups = tmp_path / "backups"
    source.write_bytes(b"new-weights")
    active.write_bytes(b"old-weights")

    result = promote_model(source, active_path=active, backup_dir=backups)

    assert result.success is True
    assert active.read_bytes() == b"new-weights"
    assert result.backup_path is not None
    assert Path(result.backup_path).read_bytes() == b"old-weights"


def test_promote_model_without_existing_active(tmp_path):
    source = tmp_path / "finetuned.pt"
    active = tmp_path / "active.pt"
    source.write_bytes(b"new-weights")

    result = promote_model(source, active_path=active, backup_dir=tmp_path / "backups")

    assert result.success is True
    assert result.backup_path is None
    assert active.read_bytes() == b"new-weights"


def test_promote_model_missing_source(tmp_path):
    result = promote_model(
        tmp_path / "missing.pt",
        active_path=tmp_path / "active.pt",
        backup_dir=tmp_path / "backups",
    )
    assert result.success is False
    assert result.error
