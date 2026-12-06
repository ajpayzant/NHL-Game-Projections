"""Screenshots of the Matchup tabs (port 8675): python -m research.screens_goalie_tabs"""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1600, "height": 2600})
    pg.goto("http://localhost:8675/matchup")
    pg.wait_for_selector("h1", timeout=180000); pg.wait_for_timeout(15000)
    for tab in ["Drivers", "Lineups", "Scenarios", "History"]:
        pg.get_by_role("tab", name=tab).click(); pg.wait_for_timeout(9000)
        pg.screenshot(path=str(OUT / f"goalie_matchup_{tab.lower()}.png"), full_page=True); print(tab, "ok")
    b.close()
