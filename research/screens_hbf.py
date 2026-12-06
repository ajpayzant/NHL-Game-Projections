"""Screenshots of the review app's tabs (python -m research.screens_hbf)."""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "shots"; OUT.mkdir(exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 2400})
    pg.goto("http://localhost:8690/")
    pg.wait_for_selector("h1", timeout=180000)
    pg.wait_for_timeout(15000)
    for i, name in enumerate(["today", "accuracy", "player", "teams", "how"]):
        pg.get_by_role("tab").nth(i).click()
        pg.wait_for_timeout(6000)
        pg.screenshot(path=str(OUT / f"hbf_{name}.png"), full_page=True)
        print(name, "ok")
    b.close()
