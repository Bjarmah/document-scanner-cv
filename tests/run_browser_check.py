"""Headless Playwright check for the Streamlit Document Scanner UI."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORT = 8519


def main() -> int:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app.py"),
            "--server.port",
            str(PORT),
            "--server.headless",
            "true",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        url = f"http://localhost:{PORT}"
        console_errors: list[str] = []
        page_errors: list[str] = []

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # Wait for Streamlit server to become ready
            for _ in range(30):
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=3000)
                    break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Streamlit server did not start in time.")

            page.get_by_text("Classical CV Document & Receipt Scanner").wait_for(timeout=15000)
            page.get_by_text("Detected 4-corner document boundary").wait_for(timeout=15000)
            page.get_by_role("button", name="⬇️ Download Scanned PNG").wait_for(timeout=10000)

            # Verify the Live Phone / Webcam Stream mode renders its controls cleanly
            page.get_by_text("Live Phone / Webcam Stream").click()
            page.get_by_text("Stream URL or Webcam Index").wait_for(timeout=10000)
            page.get_by_role("button", name="▶️ Start Live Stream").wait_for(timeout=10000)

            assert not page_errors, f"Page errors: {page_errors}"
            assert not console_errors, f"Console errors: {console_errors}"
            browser.close()
        print("Playwright UI check passed!")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
