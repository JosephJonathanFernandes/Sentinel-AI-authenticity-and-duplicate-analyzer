# Build a single-file Windows executable for Sentinel.
#
# Usage:
#     python build_exe.py
#
# Produces dist/Sentinel.exe — a standalone executable that runs the full
# Sentinel Streamlit dashboard without requiring Python to be installed.

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent

    # Check PyInstaller is installed
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("Installing PyInstaller...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "pyinstaller"], check=True
        )

    # Check requirements are installed
    print("Installing project dependencies...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
        cwd=project_root,
    )

    # Build
    print("Building Sentinel executable...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "sentinel.spec",
            "--clean",
            "--noconfirm",
        ],
        check=True,
        cwd=project_root,
    )

    exe_path = project_root / "dist" / "Sentinel.exe"
    if exe_path.exists():
        print(f"\nBuild complete: {exe_path}")
        print(f"File size: {exe_path.stat().st_size / (1024 * 1024):.1f} MB")
        print("\nRun with:")
        print(f"    {exe_path}")
    else:
        print("\nBuild failed: executable not found at expected path.")
        sys.exit(1)


if __name__ == "__main__":
    main()
