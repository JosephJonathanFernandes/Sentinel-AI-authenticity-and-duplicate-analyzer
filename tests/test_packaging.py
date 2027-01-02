"""Packaging configuration checks (Dockerfile, PyInstaller spec, launcher docs)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_py_flags() -> set[str]:
    source = (ROOT / "run.py").read_text(encoding="utf-8")
    return set(re.findall(r'add_argument\(\s*"(--[a-z-]+)"', source))


def test_dockerfile_uses_supported_run_py_flags():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    cmd_lines = [
        line.strip()
        for line in dockerfile.splitlines()
        if line.strip().upper().startswith("CMD ")
    ]
    assert len(cmd_lines) == 1
    cmd = json.loads(cmd_lines[0][4:].strip())
    assert cmd[:2] == ["python", "run.py"]
    assert "--server.address" not in cmd
    assert "--server.port" not in cmd
    assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "0.0.0.0"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8501"

    flags = _run_py_flags()
    for token in cmd[2:]:
        if token.startswith("--"):
            assert token in flags, f"Unsupported run.py flag in Dockerfile: {token}"

    # The app imports itself as ``sentinel.app``; the image must place the
    # repository in a directory named sentinel with its parent on sys.path.
    assert "WORKDIR /workspace/sentinel" in dockerfile
    assert "PYTHONPATH=/workspace" in dockerfile


def test_docker_compose_volumes_match_image_workdir():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "/workspace/sentinel/models" in compose
    assert "/workspace/sentinel/reports" in compose
    assert "/app/models" not in compose


def test_pyinstaller_spec_references_existing_paths_and_standard_pyz():
    spec = (ROOT / "sentinel.spec").read_text(encoding="utf-8")
    assert "SPECPATH" in spec
    assert 'os.path.join(project_root, "run.py")' in spec
    assert 'os.path.join(project_root, "__init__.py")' in spec
    assert 'os.path.join(project_root, "app")' in spec
    assert "PYZ(a.pure)" in spec
    assert "a.zipfiles" not in spec
    assert '"sentinel/run.py"' not in spec
    assert "sentinel_pkg =" not in spec
    assert "sentinel.app.main" in spec
    assert "sentinel.app.ui.dashboard" in spec

    # Every referenced source path exists in the repository.
    assert (ROOT / "run.py").exists()
    assert (ROOT / "__init__.py").exists()
    assert (ROOT / "app" / "main.py").exists()
    assert (ROOT / "app" / "ui" / "dashboard.py").exists()

    compile(spec, str(ROOT / "sentinel.spec"), "exec")


def test_readme_run_py_examples_use_real_flags():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    flags = _run_py_flags()
    examples = [
        line.strip()
        for line in readme.splitlines()
        if line.strip().startswith("python run.py")
    ]
    assert examples
    for example in examples:
        tokens = example.split()
        if "--api" in tokens:
            assert "--port" not in tokens, (
                f"Stale README API example uses --port instead of --api-port: {example}"
            )
        for token in tokens:
            if token.startswith("--"):
                assert token in flags, f"Unknown flag in README example: {token}"


def test_run_py_help_works_without_pythonpath():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "run.py", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--api-port" in result.stdout
    assert "--host" in result.stdout
    assert "--port" in result.stdout


def test_run_py_bootstrap_paths_resolve_current_checkout():
    from sentinel.app.ui import dashboard

    file_path = ROOT / "run.py"
    source = file_path.read_text(encoding="utf-8")
    namespace: dict = {"__file__": str(file_path), "__name__": "run_test"}
    exec(compile(source, str(file_path), "exec"), namespace)
    root, dashboard_path = namespace["_bootstrap_paths"]()
    assert Path(root) == ROOT
    assert Path(dashboard_path).exists()
    assert Path(dashboard_path).name == "dashboard.py"
    # The dashboard module imports cleanly with the resolved path in place.
    assert hasattr(dashboard, "main")
    assert "render_triage_page" in dashboard.PAGES["Forensic Triage"].__name__
    assert len(dashboard.PAGES) == 15


def test_release_workflow_verifies_built_executable():
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "tests/test_packaging.py" in workflow
    assert "dist/Sentinel.exe" in workflow
    assert "--api-port" in workflow
    assert "Verify executable starts" in workflow
