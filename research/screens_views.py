"""Screenshots of the stat views (Slate, Game) and the Hits/blocks/faceoffs tabs: python -m research.screens_views"""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"
def view(pg, name):
    pg.locator("[data-testid=stButtonGroup] button", has_text=name).first.click(); pg.wait_for_timeout(3500)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True); pg = b.new_page(viewport={"width": 1500, "height": 1300})
    pg.goto("http://localhost:8670/"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    for v in ("Scoring", "Shots", "Physical & faceoffs"):
        view(pg, v); pg.screenshot(path=str(OUT / f"v_slate_{v.split()[0].lower()}.png"), clip={"x": 300, "y": 480, "width": 1200, "height": 460})
    pg.goto("http://localhost:8670/game"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    view(pg, "Scoring"); pg.screenshot(path=str(OUT / "v_game.png"), full_page=True)
    pg.goto("http://localhost:8670/physical"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    for tab in ("Faceoffs", "Hits", "Blocked shots"):
        pg.get_by_role("tab", name=tab).click(); pg.wait_for_timeout(4500)
        pg.screenshot(path=str(OUT / f"v_hbf_{tab.split()[0].lower()}.png"))
    b.close()
