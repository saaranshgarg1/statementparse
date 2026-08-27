"""StatementParse entry point.

Starts the FastAPI/uvicorn server on a local port, opens the browser,
and blocks until interrupted. Frozen-exe aware (PyInstaller): points
Docling at bundled model artifacts when present.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _pick_port(requested: int | None) -> int:
    if requested:
        return requested
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _setup_docling_artifacts():
    """If a models/ directory is bundled next to the exe (onedir build),
    point Docling at it so no runtime model download is needed."""
    if not getattr(sys, "frozen", False):
        return
    base = Path(sys.executable).parent
    models = base / "models"
    if models.is_dir():
        os.environ.setdefault("DOCLING_ARTIFACTS_PATH", str(models))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="statementparse",
        description="Bank statement PDF → Excel extractor (local web app)",
    )
    parser.add_argument("--port", type=int, default=None,
                        help="Port to serve on (default: pick a free port)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not auto-open the browser")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind host (default: 127.0.0.1)")
    args = parser.parse_args(argv)

    _setup_docling_artifacts()

    # Import after artifact setup so Docling sees the env var.
    import uvicorn
    from .server import app

    port = _pick_port(args.port)
    url = f"http://{args.host}:{port}"

    config = uvicorn.Config(app, host=args.host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    if not args.no_browser:
        def _open_browser():
            # Wait for the server to be ready before opening the tab.
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.1)
            webbrowser.open(url)

        threading.Thread(target=_open_browser, daemon=True).start()

    print(f"\n  StatementParse running at {url}\n"
          f"  (Press Ctrl+C to stop)\n")

    try:
        server.run()
    except KeyboardInterrupt:
        print("\nShutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
