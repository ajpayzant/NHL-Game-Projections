"""Final review screenshots: python -m research.screens_final"""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"
def view(pg, name):
    pg.locator("[data-testid=stButtonGroup] button", has_text=name).first.click(); pg.wait_for_timeout(3500)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True); pg = b.new_page(viewport={"width": 1500, "height": 2400})
    pg.goto("http://localhost:8670/"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    for v in ("Overview", "Scoring", "Shots", "Physical & faceoffs"):
        view(pg, v); pg.screenshot(path=str(OUT / f"f_slate_{v.split()[0].lower()}.png"), clip={"x": 300, "y": 780, "width": 1200, "height": 330})
    pg.goto("http://localhost:8670/physical"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    pg.screenshot(path=str(OUT / "f_fo.png"), full_page=True)
    for tab in ("Hits", "Blocked shots"):
        pg.get_by_role("tab", name=tab).click(); pg.wait_for_timeout(4500)
        pg.screenshot(path=str(OUT / f"f_{tab.split()[0].lower()}.png"), clip={"x": 300, "y": 300, "width": 1200, "height": 700})
    pg.goto("http://localhost:8670/player"); pg.wait_for_selector(".hdr, h1", timeout=240000); pg.wait_for_timeout(9000)
    pg.screenshot(path=str(OUT / "f_player.png"), full_page=True)
    pg.goto("http://localhost:8670/goalie-matchup"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    pg.screenshot(path=str(OUT / "f_gm.png"), clip={"x": 300, "y": 1000, "width": 1200, "height": 600})
    b.close()
