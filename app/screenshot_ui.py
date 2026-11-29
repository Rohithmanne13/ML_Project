"""Launch the Streamlit UI headlessly, visit every page, fail on any exception, save screenshots.

Run from the project root:  python app/screenshot_ui.py      -> report/figures/ui_*.png
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
PAGES = [("", "overview"), ("data", "data_explorer"), ("forecast", "forecast_stock"),
         ("benchmark", "benchmark"), ("whatif", "whatif"), ("plan", "plan"), ("analyses", "analyses"),
         ("methods", "methods")]
PORT = 8765


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py"),
                             "--server.headless", "true", "--server.port", str(PORT),
                             "--browser.gatherUsageStats", "false"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    errors = []
    try:
        time.sleep(6)
        with sync_playwright() as p:
            b = p.chromium.launch()
            page = b.new_page(viewport={"width": 1500, "height": 1000})
            for path, name in PAGES:
                page.goto(f"http://localhost:{PORT}/{path}", timeout=120_000)
                page.wait_for_selector("[data-testid='stAppViewContainer']", timeout=120_000)
                # wait until Streamlit has finished running the script
                for _ in range(240):
                    time.sleep(0.5)
                    if page.locator("[data-testid='stStatusWidget']").count() == 0:
                        break
                time.sleep(2.5)
                exc = page.locator("[data-testid='stException']")
                if exc.count():
                    errors.append((name, exc.first.inner_text()[:800]))
                page.screenshot(path=str(OUT / f"ui_{name}.png"), full_page=False)
                print(f"{name:15s} ok" if not exc.count() else f"{name:15s} EXCEPTION", flush=True)
            b.close()
    finally:
        proc.terminate()
    if errors:
        for n, e in errors:
            print(f"--- {n}\n{e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
