"""Every page in light and dark: python -m research.screens_themes [pages...]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots" / "themes"
OUT.mkdir(parents=True, exist_ok=True)
PAGES = sys.argv[1:] or ["", "game", "lines", "player", "physical", "goalies", "goalie-matchup", "goalie", "goalie-teams",
                         "goalie-league", "goalie-pins", "goalie-model", "history", "trends", "model", "edges", "results"]
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    for scheme in ("light", "dark"):
        pg = b.new_page(viewport={"width": 1400, "height": 1600}, color_scheme=scheme)
        for name in PAGES:
            pg.goto(f"http://localhost:8670/{name}"); pg.wait_for_timeout(14000)
            pg.screenshot(path=str(OUT / f"{scheme}_{name or 'slate'}.png"))
        pg.close()
    b.close()
