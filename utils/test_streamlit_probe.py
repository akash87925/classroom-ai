"""Test Streamlit server startup, HTTP health, and clean shutdown."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXE = BASE_DIR / ".venv" / "Scripts" / "python.exe"
STREAMLIT_EXE = BASE_DIR / ".venv" / "Scripts" / "streamlit.exe"
APP_PY = BASE_DIR / "app.py"


def probe_streamlit():
    print("Starting Streamlit test instance on port 8501...")
    cmd = [
        str(STREAMLIT_EXE),
        "run",
        str(APP_PY),
        "--server.port=8501",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(BASE_DIR),
    )

    try:
        # Wait for server to bind port
        time.sleep(5)
        url = "http://localhost:8501"
        print(f"Probing {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Probe/1.0"})
        with urllib.request.urlopen(req, timeout=5) as response:
            status = response.status
            content = response.read(2048).decode("utf-8", errors="ignore")
            print(f"HTTP Response Status Code: {status}")
            print(f"Response snippet: {content[:200]}...")
            assert status == 200, f"Expected 200, got {status}"
            assert "Streamlit" in content or "html" in content.lower(), "Expected HTML response"
            print("STREAMLIT APP HEALTH CHECK: PASSED (HTTP 200 OK)")
    finally:
        print("Terminating test Streamlit process...")
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("Clean shutdown completed.")


if __name__ == "__main__":
    probe_streamlit()
