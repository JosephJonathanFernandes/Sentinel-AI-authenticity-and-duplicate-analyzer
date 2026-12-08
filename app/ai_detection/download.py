"""CIFAKE dataset download integration.

Downloads the CIFAKE dataset (real vs AI-generated images) from public
sources, extracts archives, and reorganizes into the train/val/test
structure expected by :func:`load_cifake` and :func:`manifest_to_split`.

CIFAKE (https://github.com/sany182/CIFAKE) is released for academic /
research use.  Before downloading, verify the dataset licence and terms of
use.  This module does not host or distribute dataset files — it only
fetches them from public URLs you provide or that are listed below.

Known CIFAKE download locations (as of the project's knowledge cutoff):

* GitHub release assets — https://github.com/sany182/CIFAKE/releases
* Direct ZIP — https://github.com/sany182/CIFAKE/archive/refs/heads/main.zip
    (repository snapshot, may not include pre-organized train/val/test splits)

If you have a direct download link (e.g. from a Kaggle or university mirror),
pass it with ``--cifake-url``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile


# Candidate default download URLs (tried in order).  The repository snapshot
# ZIP is always available but may contain the raw source rather than a
# pre-organized train/val/test image layout.
DEFAULT_CIFAKE_URLS: list[str] = [
    "https://github.com/sany182/CIFAKE/archive/refs/heads/main.zip",
]


def _progress_hook(
    block_num: int, block_size: int, total_size: int
) -> None:
    """urllib reporthook that prints a simple progress bar."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar_len = 40
        filled = int(bar_len * pct / 100)
        bar = "█" * filled + "─" * (bar_len - filled)
        sys.stdout.write(
            f"\r  |{bar}| {pct:5.1f}% ({downloaded:,} / {total_size:,} bytes)"
        )
        sys.stdout.flush()
        if downloaded >= total_size:
            sys.stdout.write("\n")
            sys.stdout.flush()
    else:
        sys.stdout.write(f"\r  Downloaded {downloaded:,} bytes")
        sys.stdout.flush()


def download_file(
    url: str,
    destination: Path | str,
    *,
    chunk_size: int = 1024 * 1024,
    timeout: int = 60,
) -> Path:
    """Download a file from ``url`` to ``destination`` with progress reporting.

    Parameters
    ----------
    url : str
        Source URL.
    destination : str | Path
        Output file path.
    chunk_size : int
        Download chunk size in bytes.
    timeout : int
        Socket timeout in seconds.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading: {url}")
    print(f"  To: {destination}")

    req = urllib.request.Request(url, headers={"User-Agent": "Sentinel-CIFAKE-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total_size = int(resp.headers.get("Content-Length", 0))
        with open(destination, "wb") as out_file:
            downloaded = 0
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = min(downloaded / total_size * 100, 100)
                    bar_len = 40
                    filled = int(bar_len * pct / 100)
                    bar = "█" * filled + "─" * (bar_len - filled)
                    sys.stdout.write(
                        f"\r  |{bar}| {pct:5.1f}% ({downloaded:,} / {total_size:,} bytes)"
                    )
                    sys.stdout.flush()
                else:
                    sys.stdout.write(f"\r  Downloaded {downloaded:,} bytes")
                    sys.stdout.flush()
            sys.stdout.write("\n")
            sys.stdout.flush()

    print(f"  Download complete: {destination} ({destination.stat().st_size:,} bytes)")
    return destination


def compute_sha256(path: Path | str) -> str:
    """Compute the SHA-256 digest of a file (streaming, memory-bounded)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_archive(
    archive_path: Path | str,
    extract_dir: Path | str,
) -> Path:
    """Extract a ZIP or TAR archive to ``extract_dir``.

    Automatically detects the archive type by extension and content.

    Returns
    -------
    Path
        The extraction directory.
    """
    archive_path = Path(archive_path)
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Extracting: {archive_path.name} -> {extract_dir}")

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    print(f"  Extraction complete: {extract_dir}")
    return extract_dir


def _find_image_dirs(root: Path) -> list[Path]:
    """Recursively find directories that contain image files."""
    image_dirs: list[Path] = []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    for p in root.rglob("*"):
        if p.is_dir():
            has_images = any(
                f.is_file() and f.suffix.lower() in exts for f in p.iterdir()
            )
            if has_images:
                image_dirs.append(p)
    return image_dirs


def _guess_split(dir_name: str) -> Optional[str]:
    """Guess the split name from a directory name."""
    lower = dir_name.lower()
    if "train" in lower:
        return "train"
    if "val" in lower or "validation" in lower:
        return "val"
    if "test" in lower:
        return "test"
    return None


def _guess_class(dir_name: str) -> Optional[str]:
    """Guess the class (real/fake) from a directory name."""
    lower = dir_name.lower()
    if "real" in lower or "authentic" in lower or "camera" in lower:
        return "real"
    if "fake" in lower or "synthetic" in lower or "generated" in lower or "ai" in lower:
        return "fake"
    return None


def _guess_generator(dir_name: str) -> Optional[str]:
    """Guess a generator name from a directory name."""
    from .cifake import _normalise_generator

    return _normalise_generator(dir_name)


def reorganize_cifake_structure(
    source_dir: Path | str,
    output_dir: Path | str,
) -> None:
    """Reorganize a downloaded/extracted CIFAKE tree into the expected
    ``output_dir/split/{real,fake/<generator>}`` layout.

    This handles the common case where a downloaded archive contains images
    in nested folders with names like ``train/real``, ``train/fake/stable_diffusion``,
    etc.  If the archive only contains a flat list of images, they are placed
    under ``train/real`` or ``train/fake`` based on folder-name heuristics.

    Parameters
    ----------
    source_dir : str | Path
        Directory containing the extracted archive contents.
    output_dir : str | Path
        Target directory for the reorganized dataset.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # First pass: look for split/class/generator structure.
    image_dirs = _find_image_dirs(source_dir)

    copied = 0
    for img_dir in image_dirs:
        rel = img_dir.relative_to(source_dir)
        parts = list(rel.parts)

        split = None
        class_ = None
        dir_generator = None

        # Walk path components to identify split / class / generator
        for part in parts:
            s = _guess_split(part)
            if s:
                split = s
            c = _guess_class(part)
            if c:
                class_ = c
            g = _guess_generator(part)
            if g:
                dir_generator = g

        # Defaults
        if split is None:
            split = "train"
        if class_ is None:
            class_ = "real" if not dir_generator else "fake"

        # Per-file processing: also check filenames for generator names
        # (handles flat fake/ folders where generator is encoded in filename)
        for img_file in sorted(img_dir.iterdir()):
            if not img_file.is_file() or img_file.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
            }:
                continue

            # Determine generator for this specific file
            file_generator = dir_generator
            if file_generator is None:
                file_generator = _guess_generator(img_file.stem)

            file_class = class_
            if file_class is None:
                file_class = "real" if not file_generator else "fake"

            dest_dir = output_dir / split / file_class
            if file_generator:
                dest_dir = dest_dir / file_generator
            dest_dir.mkdir(parents=True, exist_ok=True)

            dest_file = dest_dir / img_file.name
            if not dest_file.exists():
                shutil.copy2(img_file, dest_file)
                copied += 1

    print(f"  Reorganized {copied} image(s) into {output_dir}")


def download_cifake(
    output_dir: Path | str,
    url: Optional[str] = None,
    *,
    force: bool = False,
) -> Path:
    """Download and prepare a CIFAKE dataset.

    Parameters
    ----------
    output_dir : str | Path
        Directory where the organized dataset will be written
        (``<output_dir>/train/{real,fake/...}``, etc.).
    url : str | None
        Direct download URL.  If None, the default GitHub snapshot URL is
        tried.
    force : bool
        If True, re-download even if the output directory already exists.

    Returns
    -------
    Path
        Path to the organized dataset directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already populated
    if not force and any(output_dir.rglob("*")):
        print(f"  Dataset directory already populated: {output_dir}")
        print("  Use --force to re-download.")
        return output_dir

    download_url = url or DEFAULT_CIFAKE_URLS[0]

    last_error: Optional[Exception] = None
    archive_path: Optional[Path] = None

    for candidate_url in [download_url] + DEFAULT_CIFAKE_URLS:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                archive_path = download_file(candidate_url, tmp_path / "cifake_download")
                extract_dir = tmp_path / "extracted"
                extract_archive(archive_path, extract_dir)

                # Find the actual content root (some ZIPs wrap everything in a
                # single top-level folder like CIFAKE-main/).
                content_roots = [
                    p for p in extract_dir.iterdir() if p.is_dir()
                ]
                if len(content_roots) == 1 and not any(
                    p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    for p in content_roots[0].iterdir()
                ):
                    content_root = content_roots[0]
                else:
                    content_root = extract_dir

                reorganize_cifake_structure(content_root, output_dir)
            return output_dir
        except Exception as exc:  # pragma: no cover - network errors
            last_error = exc
            print(f"  Failed ({candidate_url}): {exc}")
            continue

    raise RuntimeError(
        f"Failed to download CIFAKE from any known URL. Last error: {last_error}"
    )


__all__ = [
    "download_file",
    "compute_sha256",
    "extract_archive",
    "reorganize_cifake_structure",
    "download_cifake",
    "DEFAULT_CIFAKE_URLS",
]
