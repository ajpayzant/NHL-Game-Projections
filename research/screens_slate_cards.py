"""Slate game cards: python -m research.screens_slate_cards [width]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True); pg = b.new_page(viewport={"width": W, "height": 1300})
    pg.goto("http://localhost:8670/"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    pg.screenshot(path=str(OUT / f"slate_cards_{W}.png"))
    b.close()
