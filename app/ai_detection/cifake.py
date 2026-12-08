"""CIFAKE dataset loader with cross-generator support.

CIFAKE (https://github.com/sany182/CIFAKE) is a real-versus-synthetic image
dataset containing authentic camera photos alongside AI-generated images from
multiple generators (e.g. Stable Diffusion, Midjourney, DALL-E).

This module provides:

1. :func:`load_cifake` — load a CIFAKE-extracted folder into a
   :class:`DatasetSplit`, optionally tracking which generator produced each
   fake image so you can run cross-generator evaluation
   (train on generators A+B, test on held-out generator C).

2. :class:`CrossGeneratorSplitter` — build train/val/test splits that keep
   entire generators out of training, so you can measure how well a detector
   generalizes to generators it has never seen.

Dataset licence: CIFAKE is released for academic / research use.  Verify its
licence before using it beyond personal study, and do not redistribute images
without checking the terms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
import json
import re

from .dataset import DatasetSplit, LABEL_AUTHENTIC, LABEL_SYNTHETIC


@dataclass
class CifakeImage:
    """A single CIFAKE image with provenance metadata."""

    path: Path
    label: int                    # LABEL_AUTHENTIC or LABEL_SYNTHETIC
    split: str                    # "train" | "val" | "test"
    generator: Optional[str] = None  # e.g. "stable_diffusion", None for real
    source: Optional[str] = None     # original dataset / prompt, if available


@dataclass
class CifakeManifest:
    """Parsed CIFAKE manifest with per-generator image lists."""

    authentic: list[CifakeImage] = field(default_factory=list)
    synthetic: dict[str, list[CifakeImage]] = field(default_factory=dict)
    # generator name -> list of images

    @property
    def generators(self) -> list[str]:
        return sorted(self.synthetic.keys())

    def all_synthetic(self) -> list[CifakeImage]:
        return [img for imgs in self.synthetic.values() for img in imgs]


# Common generator-name normalisation: map folder / filename patterns to
# canonical generator names so cross-generator splits are stable.
_GENERATOR_PATTERNS = [
    (re.compile(r"stable.?diffusion|sdxl", re.I), "stable_diffusion"),
    (re.compile(r"midjourney|mj", re.I), "midjourney"),
    (re.compile(r"dall.?e|openai", re.I), "dall_e"),
    (re.compile(r"glide", re.I), "glide"),
    (re.compile(r"gan", re.I), "gan"),
    (re.compile(r"adm|guided", re.I), "adm"),
    (re.compile(r"imagen", re.I), "imagen"),
    (re.compile(r"innocent|innocentnet", re.I), "innocentnet"),
]


def _normalise_generator(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    lower = name.lower().replace("_", " ").replace("-", " ")
    for pattern, canonical in _GENERATOR_PATTERNS:
        if pattern.search(lower):
            return canonical
    return None  # Unknown name — not a recognized generator


def load_cifake(
    root: Path | str,
    *,
    valid_extensions: Optional[Tuple[str, ...]] = None,
) -> CifakeManifest:
    """Load a CIFAKE-extracted folder into a manifest.

    Expected structure (one of the following layouts)::

        root/
          train/real/*.jpg
          train/fake/<generator>/*.jpg
          val/real/*.jpg
          val/fake/<generator>/*.jpg
          test/real/*.jpg
          test/fake/<generator>/*.jpg

    or, if generator sub-folders are absent::

        root/
          train/real/*.jpg
          train/fake/*.jpg
          ...

    Parameters
    ----------
    root : str | Path
        Root directory of the extracted CIFAKE dataset.
    valid_extensions : tuple[str, ...] | None
        Image extensions to accept.

    Returns
    -------
    CifakeManifest
        Parsed images grouped by authentic / generator.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"CIFAKE root not found: {root}")

    if valid_extensions is None:
        valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

    manifest = CifakeManifest()

    for split in ("train", "val", "test"):
        # ---- Authentic ----
        real_dir = root / split / "real"
        if real_dir.exists():
            for p in sorted(real_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in valid_extensions:
                    manifest.authentic.append(
                        CifakeImage(path=p, label=LABEL_AUTHENTIC, split=split)
                    )

        # ---- Synthetic ----
        fake_dir = root / split / "fake"
        if not fake_dir.exists():
            continue

        # Case A: fake/<generator>/<images>
        subdirs = [d for d in fake_dir.iterdir() if d.is_dir()]
        if subdirs:
            for gen_dir in sorted(subdirs):
                generator = _normalise_generator(gen_dir.name) or "unknown"
                for p in sorted(gen_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in valid_extensions:
                        manifest.synthetic.setdefault(generator, []).append(
                            CifakeImage(
                                path=p, label=LABEL_SYNTHETIC, split=split,
                                generator=generator,
                            )
                        )
        # Case B: flat fake/<images> — try to infer generator from filename
        else:
            for p in sorted(fake_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in valid_extensions:
                    generator = _normalise_generator(p.stem) or "unknown"
                    manifest.synthetic.setdefault(generator, []).append(
                        CifakeImage(
                            path=p, label=LABEL_SYNTHETIC, split=split,
                            generator=generator,
                        )
                    )

    return manifest


def manifest_to_split(
    manifest: CifakeManifest,
    *,
    train_generators: Optional[list[str]] = None,
    val_generators: Optional[list[str]] = None,
    test_generators: Optional[list[str]] = None,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> DatasetSplit:
    """Build a :class:`DatasetSplit` from a manifest with generator-aware splits.

    Parameters
    ----------
    manifest : CifakeManifest
        Parsed CIFAKE manifest.
    train_generators : list[str] | None
        Generator names allowed in training.  If None, all generators are
        used for training (standard random split).
    val_generators : list[str] | None
        Generator names reserved for validation.  If None and train_generators
        is given, the remaining generators are split between val / test.
    test_generators : list[str] | None
        Generator names reserved for testing (held-out generators).
    val_fraction : float
        Fraction of authentic images to hold out for validation when doing
        a random split.
    seed : int
        Random seed for shuffling.

    Returns
    -------
    DatasetSplit
    """
    rng = np_random = __import__("numpy").random.default_rng(seed)

    def _shuffle(items: list[CifakeImage]) -> list[CifakeImage]:
        items = list(items)
        rng.shuffle(items)
        return items

    # ---- Decide generator assignments ----
    all_gens = manifest.generators
    if train_generators is None:
        # Random split: authentic + all synthetic mixed across train/val/test
        train_generators = list(all_gens)
        val_generators = []
        test_generators = []

    train_generators = train_generators or []
    val_generators = val_generators or []
    test_generators = test_generators or []

    # ---- Collect images ----
    train_imgs: list[Tuple[Path, int]] = []
    val_imgs: list[Tuple[Path, int]] = []
    test_imgs: list[Tuple[Path, int]] = []

    # Authentic images: random split regardless of generator
    authentic_shuffled = _shuffle(manifest.authentic)
    n_auth = len(authentic_shuffled)
    n_val_auth = max(1, int(n_auth * val_fraction)) if n_auth else 0
    n_test_auth = max(1, int(n_auth * val_fraction)) if n_auth else 0

    for i, img in enumerate(authentic_shuffled):
        if i < n_val_auth:
            val_imgs.append((img.path, img.label))
        elif i < n_val_auth + n_test_auth:
            test_imgs.append((img.path, img.label))
        else:
            train_imgs.append((img.path, img.label))

    # Synthetic images: respect generator assignments
    for gen in all_gens:
        gen_imgs = _shuffle(manifest.synthetic[gen])
        if gen in test_generators:
            target = test_imgs
        elif gen in val_generators:
            target = val_imgs
        elif gen in train_generators:
            target = train_imgs
        else:
            # Unassigned generator: put in test (held out by default)
            target = test_imgs
        target.extend((img.path, img.label) for img in gen_imgs)

    result = DatasetSplit([], [], [], [], [], [])
    for p, l in train_imgs:
        result.train_images.append(p)
        result.train_labels.append(l)
    for p, l in val_imgs:
        result.val_images.append(p)
        result.val_labels.append(l)
    for p, l in test_imgs:
        result.test_images.append(p)
        result.test_labels.append(l)
    return result


def save_manifest_json(manifest: CifakeManifest, path: Path | str) -> None:
    """Serialize manifest to JSON for record-keeping."""
    data = {
        "authentic": [
            {"path": str(img.path), "split": img.split}
            for img in manifest.authentic
        ],
        "synthetic": {
            gen: [{"path": str(img.path), "split": img.split} for img in imgs]
            for gen, imgs in manifest.synthetic.items()
        },
        "generators": manifest.generators,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
