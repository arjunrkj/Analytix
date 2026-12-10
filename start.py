"""Single-container launcher: starts FastAPI backend on 127.0.0.1:8000, then Streamlit on $PORT."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"


def main() -> None:
    port = os.getenv("PORT", "8501")
    os.environ.setdefault("BACKEND_URL", "http://127.0.0.1:8000")

    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BACKEND_DIR),
    )

    # Wait briefly for FastAPI health check
    for _ in range(30):
        if backend_proc.poll() is not None:
            sys.exit(backend_proc.returncode or 1)
        try:
            r = httpx.get("http://127.0.0.1:8000/api/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.5)

    frontend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(port),
            "--server.address",
            "0.0.0.0",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(FRONTEND_DIR),
    )

    def _shutdown(signum, frame):
        for p in (frontend_proc, backend_proc):
            if p.poll() is None:
                p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    code = frontend_proc.wait()
    if backend_proc.poll() is None:
        backend_proc.terminate()
    sys.exit(code)


if __name__ == "__main__":
    main()
