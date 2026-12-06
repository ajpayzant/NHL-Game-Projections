"""Screenshots of every page after the redesign: python -m research.screens_redesign [prefix]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"; OUT.mkdir(exist_ok=True)
pre = sys.argv[1] if len(sys.argv) > 1 else "after"
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 1900})
    for n in ["slate", "game", "player", "history", "lines", "trends", "results", "edges", "model"]:
        pg.goto("http://localhost:8670/" + ("" if n == "slate" else n))
        pg.wait_for_selector("[data-testid=stSidebarNav]", timeout=180000)
        pg.wait_for_timeout(10000)
        pg.screenshot(path=str(OUT / f"{pre}_{n}.png"), full_page=False)
        print(n, flush=True)
    b.close()
