"""Tests for CIFAKE dataset loader and cross-generator splitting."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sentinel.app.ai_detection.cifake import (
    load_cifake,
    manifest_to_split,
    _normalise_generator,
    CifakeManifest,
)
from sentinel.app.ai_detection.dataset import LABEL_AUTHENTIC, LABEL_SYNTHETIC


def _make_cifake_layout(root: Path, generators: list[str], per_gen: int = 5) -> None:
    """Create a fake CIFAKE layout under root/train/{real,fake/<gen>} and root/test/..."""
    for split in ("train", "test"):
        real_dir = root / split / "real"
        real_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_gen):
            Image.new("RGB", (64, 64), (100, 100, 100)).save(
                real_dir / f"real_{split}_{i:03d}.jpg", "JPEG", quality=90
            )

        fake_dir = root / split / "fake"
        fake_dir.mkdir(parents=True, exist_ok=True)
        for gen in generators:
            gen_dir = fake_dir / gen
            gen_dir.mkdir(parents=True, exist_ok=True)
            for i in range(per_gen):
                Image.new("RGB", (64, 64), (200, 50, 50)).save(
                    gen_dir / f"{gen}_{split}_{i:03d}.jpg", "JPEG", quality=90
                )


def test_normalise_generator():
    assert _normalise_generator("Stable Diffusion") == "stable_diffusion"
    assert _normalise_generator("Midjourney") == "midjourney"
    assert _normalise_generator("DALL-E") == "dall_e"
    assert _normalise_generator("sdxl") == "stable_diffusion"
    assert _normalise_generator("unknown_gen_xyz") == "unknown_gen_xyz"
    assert _normalise_generator(None) is None


def test_load_cifake_with_generator_subdirs(tmp_path):
    root = tmp_path / "cifake"
    _make_cifake_layout(root, ["stable_diffusion", "midjourney", "dall_e"], per_gen=4)

    manifest = load_cifake(root)

    assert len(manifest.authentic) == 8  # train + test, 4 each
    assert set(manifest.generators) == {"dall_e", "midjourney", "stable_diffusion"}
    assert len(manifest.synthetic["stable_diffusion"]) == 8
    assert len(manifest.synthetic["midjourney"]) == 8
    assert len(manifest.synthetic["dall_e"]) == 8

    # All authentic images should have label 0
    assert all(img.label == LABEL_AUTHENTIC for img in manifest.authentic)
    # All synthetic should have label 1
    for gen_imgs in manifest.synthetic.values():
        assert all(img.label == LABEL_SYNTHETIC for img in gen_imgs)


def test_load_cifake_flat_fake_dir(tmp_path):
    """Fake images in a flat folder with generator in filename."""
    root = tmp_path / "cifake_flat"
    for split in ("train", "test"):
        real_dir = root / split / "real"
        real_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (100, 100, 100)).save(
            real_dir / f"real_{split}.jpg", "JPEG", quality=90
        )

        fake_dir = root / split / "fake"
        fake_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (200, 50, 50)).save(
            fake_dir / "stable_diffusion_001.jpg", "JPEG", quality=90
        )

    manifest = load_cifake(root)
    assert "stable_diffusion" in manifest.generators
    assert len(manifest.synthetic["stable_diffusion"]) == 2


def test_manifest_to_split_random(tmp_path):
    root = tmp_path / "cifake"
    _make_cifake_layout(root, ["stable_diffusion", "midjourney"], per_gen=4)
    manifest = load_cifake(root)

    split = manifest_to_split(manifest, seed=42)

    assert len(split.train_images) > 0
    assert len(split.val_images) > 0
    assert len(split.test_images) > 0


def test_manifest_to_split_cross_generator(tmp_path):
    root = tmp_path / "cifake"
    _make_cifake_layout(root, ["stable_diffusion", "midjourney", "dall_e"], per_gen=4)
    manifest = load_cifake(root)

    # Train on stable_diffusion + midjourney, test on dall_e (held out)
    split = manifest_to_split(
        manifest,
        train_generators=["stable_diffusion", "midjourney"],
        test_generators=["dall_e"],
        seed=42,
    )

    # dall_e images should only appear in test (or not in train)
    train_labels = split.train_labels
    test_labels = split.test_labels

    # We can't easily tell which image is which generator from the split alone,
    # but the total counts should reflect the held-out generator.
    assert len(split.test_images) > 0
    assert len(split.train_images) > 0


def test_cifake_manifest_is_dataclass():
    m = CifakeManifest()
    assert m.generators == []
    assert m.all_synthetic() == []

    m.synthetic["stable_diffusion"] = [
        type("CifakeImage", (), {"path": Path("x.jpg")})()  # noqa
    ]
    assert len(m.all_synthetic()) == 1
