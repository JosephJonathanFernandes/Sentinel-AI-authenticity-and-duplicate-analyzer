---
name: windows-release
description: Build and sanity-check Sentinel's Windows executable and understand the tag-triggered GitHub release workflow using build_exe.py, sentinel.spec, and .github/workflows/release.yml. Use before changing packaging, cutting a v* release tag, or debugging a Windows build.
---

# Windows release

1. **Confirm the starting point.** Check `git status --short` and `git log -1 --oneline`. Never create or push a tag unless the user explicitly requests it. Run the test suite first (`python -m pytest tests/ -v`); the release workflow itself does not run pytest.
2. **Install build tools.** Install project dependencies (`python -m pip install -r requirements.txt`) and PyInstaller (`python -m pip install pyinstaller`). `build_exe.py` also installs requirements and PyInstaller automatically if missing.
3. **Build locally.** Run `python build_exe.py` for the convenience wrapper, or `pyinstaller sentinel.spec --clean --noconfirm` directly. `build_exe.py` expects the output at `dist/Sentinel.exe` and exits non-zero if it is missing.
4. **Check packaging inputs before trusting a build.** `sentinel.spec` currently references `sentinel/run.py` and a `sentinel/` package directory, while this repo root contains `run.py` and `app/`. Verify those paths exist before running; if they are missing, report the mismatch and fix the spec/layout deliberately rather than claiming the build succeeded.
5. **Know the release workflow.** `.github/workflows/release.yml` triggers on tags matching `v*`, uses Python 3.12, installs `requirements.txt` plus `pyinstaller`, runs `pyinstaller sentinel.spec --clean --noconfirm`, renames `dist/Sentinel.exe` to `Sentinel-<tag>.exe`, and uploads it with `softprops/action-gh-release@v1`. Test CI separately in `.github/workflows/test.yml`.
6. **Verify the artifact.** On Windows check `Get-Item dist\Sentinel.exe` (path and size), launch it if a smoke run is appropriate, and report the exact commands run and artifact path. Do not fabricate a successful build when no artifact exists.
7. **Keep the tree clean.** Do not commit `build/`, `dist/`, or the runtime artifacts listed in `AGENTS.md`; check `git status --short` before finishing.
