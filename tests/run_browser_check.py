"""Headless Playwright E2E check for the Streamlit Document Scanner workbench."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORT = 8519


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the Streamlit Document Scanner UI headlessly.")
    parser.add_argument("--screenshot", help="Optional path to save a verification screenshot.")
    args = parser.parse_args()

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
            page = browser.new_page(viewport={"width": 1360, "height": 960})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            for _ in range(30):
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=3000)
                    break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Streamlit server did not start in time.")

            page.get_by_text("Perspective Document & Receipt Scanner").wait_for(timeout=15000)
            page.get_by_text("Detector Cue").wait_for(timeout=15000)
            page.get_by_role("button", name="Save PNG").wait_for(timeout=10000)
            page.get_by_role("button", name="Queue PDF").wait_for(timeout=10000)
            page.get_by_role("button", name="Export PDF").wait_for(timeout=10000)

            if args.screenshot:
                out_shot = Path(args.screenshot)
                out_shot.parent.mkdir(parents=True, exist_ok=True)
                page.wait_for_timeout(800)
                page.screenshot(path=str(out_shot), full_page=True)

            # Verify diagnostic inspection tabs render cleanly
            page.get_by_role("tab", name="Homography & Geometry").click()
            page.get_by_text("Projective Homography Matrix H").wait_for(timeout=10000)

            page.get_by_role("tab", name="8-Scene Benchmark").click()
            page.get_by_text("Core 7 scenes").wait_for(timeout=15000)

            # Verify manual corner override toggle exposes TL/TR/BR/BL controls
            page.get_by_text("Override detected corners manually").click()
            page.get_by_text("Reset to auto corners").wait_for(timeout=10000)

            # Verify Live Phone / Webcam Stream mode renders its controls
            page.get_by_text("Live Phone / Webcam Stream").click()
            page.get_by_text("Stream URL or Webcam Index").wait_for(timeout=10000)
            page.get_by_role("button", name="Start Live Stream").wait_for(timeout=10000)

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
