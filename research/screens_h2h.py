"""Faceoffs tab screenshot (head-to-head at the bottom): python -m research.screens_h2h"""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True); pg = b.new_page(viewport={"width": 1500, "height": 3200})
    pg.goto("http://localhost:8670/physical"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    pg.get_by_role("tab", name="Faceoffs").first.click(); pg.wait_for_timeout(6000)
    pg.screenshot(path=str(OUT / "h2h_fo.png"), full_page=True)
    b.close()
