# Sentinel PyInstaller spec file.
# Build a single-file Windows executable:
#     pyinstaller sentinel.spec
#
# The executable bundles Streamlit, FastAPI, PyTorch, OpenCV, and all
# dependencies so the app can run on a machine without Python installed.

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.building.build_main import Analysis, PYZ, EXE
import os

# Sentinel project root
project_root = os.path.abspath(".")
sentinel_pkg = os.path.join(project_root, "sentinel")

# Hidden imports needed by the stack but not always detected by PyInstaller
hiddenimports = [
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
    ["sentinel/run.py"],
    pathex=[project_root],
    binaries=[],
    datas=[
        (sentinel_pkg, "sentinel"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pyz, a.exe_dependencies, a.binaries, a.zipfiles, a.datas, [])

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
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
