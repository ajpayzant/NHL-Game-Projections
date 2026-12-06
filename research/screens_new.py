"""Screenshots of the Hits/blocks/faceoffs tabs and the Goalies section: python -m research.screens_new [prefix]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"; OUT.mkdir(exist_ok=True)
pre = sys.argv[1] if len(sys.argv) > 1 else "new"
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 2000})
    pg.goto("http://localhost:8670/physical"); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(8000)
    for tab in ["Faceoffs", "Hits", "Blocked shots", "Teams", "Accuracy"]:
        pg.get_by_role("tab", name=tab).click(); pg.wait_for_timeout(4000)
        pg.screenshot(path=str(OUT / f"{pre}_hbf_{tab.split()[0].lower()}.png"))
        print(tab, flush=True)
    for n in ["goalies", "goalie-matchup", "goalie", "goalie-teams", "goalie-league", "goalie-pins", "goalie-model"]:
        pg.goto("http://localhost:8670/" + n); pg.wait_for_selector(".hdr", timeout=240000); pg.wait_for_timeout(9000)
        pg.screenshot(path=str(OUT / f"{pre}_{n}.png"))
        print(n, flush=True)
    b.close()
