"""Screenshots of the Goalie app (port 8675): python -m research.screens_goalie [page ...]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"; OUT.mkdir(exist_ok=True)
pages = sys.argv[1:] or ["tonight", "matchup", "goalie", "teams", "league", "overrides", "model"]
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1600, "height": 2600})
    for name in pages:
        pg.goto("http://localhost:8675/" + ("" if name == "tonight" else name))
        pg.wait_for_selector("h1", timeout=180000)
        pg.wait_for_timeout(15000)
        pg.screenshot(path=str(OUT / f"goalie_{name}.png"), full_page=True)
        print(name, "ok")
    b.close()
