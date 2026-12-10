"""Capture screenshots of the running Streamlit app for the presentation.

Usage (with the app running on http://localhost:8501):
    python scripts/capture_app_screenshots.py [base_url]

Uses Playwright with the locally installed Microsoft Edge (channel="msedge"),
so no separate browser download is needed. Images go to presentation/assets/.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parents[1] / "presentation" / "assets"
OUT.mkdir(parents=True, exist_ok=True)


def settle(page, ms=2500):
    page.wait_for_selector("[data-testid=stAppViewContainer]", timeout=60000)
    page.wait_for_timeout(ms)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    ctx = browser.new_context(viewport={"width": 1500, "height": 900}, device_scale_factor=1.5,
                              color_scheme="dark")
    page = ctx.new_page()

    page.goto(f"{BASE}/", wait_until="networkidle"); settle(page)
    page.screenshot(path=OUT / "app_home.png")

    tall = ctx.new_page()          # taller window: input form and result in one image
    tall.set_viewport_size({"width": 1500, "height": 1750})
    tall.goto(f"{BASE}/Student_Prediction", wait_until="networkidle"); settle(tall)
    tall.get_by_text("Use a sample essay").click()
    tall.get_by_role("button", name="Predict score").click()
    tall.get_by_text("Predicted score (continuous)").wait_for(timeout=180000)
    tall.wait_for_timeout(1500)
    tall.screenshot(path=OUT / "app_prediction.png")
    tall.close()

    page.goto(f"{BASE}/Model_Performance", wait_until="networkidle"); settle(page, 3500)
    page.screenshot(path=OUT / "app_performance.png")

    page.goto(f"{BASE}/Data_Exploration", wait_until="networkidle"); settle(page, 3500)
    page.screenshot(path=OUT / "app_exploration.png")
    browser.close()

for f in sorted(OUT.glob("app_*.png")):
    print(f.name, f.stat().st_size // 1024, "KB")
