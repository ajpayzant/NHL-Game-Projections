"""Goalie chart titles: python -m research.screens_goalie_titles"""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"
def tab(pg, name):
    pg.get_by_role("tab", name=name).first.click(); pg.wait_for_timeout(5000)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True); pg = b.new_page(viewport={"width": 1300, "height": 2200})
    pg.goto("http://localhost:8670/goalie"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    tab(pg, "Form & trends"); pg.screenshot(path=str(OUT / "gt_form.png"), full_page=True)
    pg.goto("http://localhost:8670/goalie-teams"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    pg.screenshot(path=str(OUT / "gt_teams.png"), full_page=True)
    pg.goto("http://localhost:8670/goalie-league"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
    pg.screenshot(path=str(OUT / "gt_league.png"), full_page=True)
    b.close()
