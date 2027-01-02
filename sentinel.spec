# Sentinel PyInstaller spec file.
# Build a single-file Windows executable from the repository root:
#     pyinstaller sentinel.spec --clean --noconfirm
#
# The executable bundles Streamlit, FastAPI, PyTorch, OpenCV, and all
# dependencies so the app can run on a machine without Python installed.

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.building.build_main import Analysis, PYZ, EXE
import os

# Repository root (this spec lives at the repo root).
project_root = os.path.abspath(SPECPATH)  # noqa: F821 - injected by PyInstaller
package_parent = os.path.dirname(project_root)

# Hidden imports needed by the stack but not always detected by PyInstaller.
# ``run.py`` launches the dashboard/API by import string/path, so the app
# entry modules must be listed explicitly.
hiddenimports = [
    "sentinel.app.main",
    "sentinel.app.ui.dashboard",
    "sentinel.app.ui.triage_page",
    "streamlit",
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "pydantic",
    "pydantic_settings",
    "torch",
    "torchvision",
    "cv2",
    "PIL",
    "imagehash",
    "sklearn",
    "scipy",
    "faiss",
    "reportlab",
    "numpy",
    "pandas",
]

a = Analysis(
    [os.path.join(project_root, "run.py")],
    pathex=[project_root, package_parent],
    binaries=[],
    datas=[
        (os.path.join(project_root, "__init__.py"), "sentinel"),
        (os.path.join(project_root, "app"), os.path.join("sentinel", "app")),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Sentinel",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
