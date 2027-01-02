"""Sentinel entrypoint.

Usage:
    python run.py               # launch the Streamlit dashboard
    python run.py --api         # launch the FastAPI backend (uvicorn)
    python run.py --api --api-port 8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _bootstrap_paths() -> tuple[Path, Path]:
    """Make ``sentinel.app.*`` imports resolvable and locate the dashboard.

    Works for a normal source checkout (the repo directory is named
    ``sentinel``, so its parent provides the ``sentinel`` package) and for a
    PyInstaller frozen build (``datas`` place the package under ``sentinel/``
    inside the extraction directory).  Returns ``(root, dashboard_path)``.
    """
    if getattr(sys, "frozen", False):
        root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        candidates = (root, root.parent)
        dashboard = root / "sentinel" / "app" / "ui" / "dashboard.py"
    else:
        root = Path(__file__).resolve().parent
        candidates = (root.parent, root)
        dashboard = root / "app" / "ui" / "dashboard.py"

    for candidate in reversed(candidates):
        value = str(candidate)
        if value not in sys.path:
            sys.path.insert(0, value)
    return root, dashboard


def main() -> None:
    root, dashboard_path = _bootstrap_paths()
    parser = argparse.ArgumentParser(description="Sentinel — image authenticity & duplicate analyzer")
    parser.add_argument("--api", action="store_true", help="Run the FastAPI backend instead of Streamlit")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Port for Streamlit (default: 8501)")
    parser.add_argument("--api-port", type=int, default=8000, help="Port for FastAPI (default: 8000)")
    args = parser.parse_args()

    if args.api:
        import uvicorn
        print(f"Starting Sentinel API on http://{args.host}:{args.api_port}")
        uvicorn.run("sentinel.app.main:app", host=args.host, port=args.api_port, reload=False)
    else:
        import streamlit.web.cli as stcli
        if not dashboard_path.exists():
            dashboard_path = root / "app" / "ui" / "dashboard.py"
        print(f"Starting Sentinel dashboard on http://{args.host}:{args.port}")
        sys.argv = [
            "streamlit",
            "run",
            str(dashboard_path),
            "--server.address",
            args.host,
            "--server.port",
            str(args.port),
        ]
        sys.exit(stcli.main())


if __name__ == "__main__":
    main()
