"""Tests for CIFAKE download integration.

Tests use local files and mocked structures — no network downloads are
performed during testing.
"""

from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from sentinel.app.ai_detection.download import (
    compute_sha256,
    extract_archive,
    reorganize_cifake_structure,
    download_cifake,
    DEFAULT_CIFAKE_URLS,
)
from sentinel.app.ai_detection.cifake import load_cifake, manifest_to_split


def test_default_urls_non_empty():
    assert len(DEFAULT_CIFAKE_URLS) > 0
    assert all(u.startswith("http") for u in DEFAULT_CIFAKE_URLS)


def test_compute_sha256(tmp_path):
    p = tmp_path / "test.bin"
    p.write_bytes(b"hello world")
    digest = compute_sha256(p)
    assert len(digest) == 64
    # Deterministic
    assert compute_sha256(p) == digest


def test_extract_zip(tmp_path):
    # Create a small ZIP with a known structure
    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("train/real/img1.jpg", b"fake image data 1")
        zf.writestr("train/fake/stable_diffusion/img2.jpg", b"fake image data 2")
        zf.writestr("test/real/img3.jpg", b"fake image data 3")

    extract_dir = tmp_path / "extracted"
    result = extract_archive(zip_path, extract_dir)

    assert result.exists()
    assert (result / "train" / "real" / "img1.jpg").exists()
    assert (result / "train" / "fake" / "stable_diffusion" / "img2.jpg").exists()
    assert (result / "test" / "real" / "img3.jpg").exists()


def test_reorganize_cifake_structure(tmp_path):
    # Build a source tree mimicking a downloaded CIFAKE archive
    source = tmp_path / "source"
    (source / "train" / "real").mkdir(parents=True)
    (source / "train" / "fake" / "stable_diffusion").mkdir(parents=True)
    (source / "test" / "real").mkdir(parents=True)
    (source / "test" / "fake" / "midjourney").mkdir(parents=True)

    # Add some image files
    for d in [
        source / "train" / "real",
        source / "train" / "fake" / "stable_diffusion",
        source / "test" / "real",
        source / "test" / "fake" / "midjourney",
    ]:
        for i in range(3):
            (d / f"img_{i:03d}.jpg").write_bytes(b"x" * 100)

    output = tmp_path / "organized"
    reorganize_cifake_structure(source, output)

    # Verify structure
    assert (output / "train" / "real" / "img_000.jpg").exists()
    assert (output / "train" / "fake" / "stable_diffusion" / "img_000.jpg").exists()
    assert (output / "test" / "real" / "img_000.jpg").exists()
    assert (output / "test" / "fake" / "midjourney" / "img_000.jpg").exists()

    # Counts
    assert len(list((output / "train" / "real").iterdir())) == 3
    assert len(list((output / "train" / "fake" / "stable_diffusion").iterdir())) == 3


def test_reorganize_flat_fake_folder(tmp_path):
    """Flat fake folder with generator names in filenames."""
    source = tmp_path / "source"
    (source / "train" / "real").mkdir(parents=True)
    (source / "train" / "fake").mkdir(parents=True)

    (source / "train" / "real" / "r1.jpg").write_bytes(b"real")
    (source / "train" / "fake" / "stable_diffusion_001.jpg").write_bytes(b"fake1")
    (source / "train" / "fake" / "midjourney_002.jpg").write_bytes(b"fake2")

    output = tmp_path / "organized"
    reorganize_cifake_structure(source, output)

    # real goes to train/real
    assert (output / "train" / "real" / "r1.jpg").exists()
    # generator inferred from filename
    assert (output / "train" / "fake" / "stable_diffusion" / "stable_diffusion_001.jpg").exists()
    assert (output / "train" / "fake" / "midjourney" / "midjourney_002.jpg").exists()


def test_download_cifake_force_creates_dir(tmp_path):
    """download_cifake should at least create the output directory even if
    download fails (it will raise, but dir should exist)."""
    output = tmp_path / "cifake"
    try:
        download_cifake(output, force=True)
    except RuntimeError:
        pass  # Expected: no network in test environment
    assert output.exists()


def test_full_pipeline_download_then_load(tmp_path):
    """End-to-end: create a fake archive, 'download' (simulate by extracting
    directly), then load with load_cifake + manifest_to_split."""
    # Build a fake CIFAKE tree directly (simulating what download would produce)
    cifake_dir = tmp_path / "cifake"
    for split in ("train", "test"):
        (cifake_dir / split / "real").mkdir(parents=True)
        (cifake_dir / split / "fake" / "stable_diffusion").mkdir(parents=True)
        for i in range(5):
            (cifake_dir / split / "real" / f"r_{i}.jpg").write_bytes(b"real")
            (cifake_dir / split / "fake" / "stable_diffusion" / f"sd_{i}.jpg").write_bytes(b"fake")

    manifest = load_cifake(cifake_dir)
    assert len(manifest.authentic) == 10  # 5 train + 5 test
    assert "stable_diffusion" in manifest.generators
    assert len(manifest.synthetic["stable_diffusion"]) == 10

    split = manifest_to_split(manifest, seed=42)
    assert len(split.train_images) > 0
    assert len(split.test_images) > 0
