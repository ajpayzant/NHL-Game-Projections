"""Time and memory of every app page in one process, the way the server keeps caches between
visitors, with a simulated refresh (new file times) between rounds:
python -m research.app_profile [rounds] [app file]"""
import os
import sys
import time
from pathlib import Path

import psutil
from streamlit.testing.v1 import AppTest

import config as C

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / (sys.argv[2] if len(sys.argv) > 2 else "app.py"))
FILES = [C.DATA / "live" / "state.pkl", C.DATA / "saves" / "models" / "live.pkl", C.LAKE / "player_games.parquet",
         C.LAKE / "team_games.parquet", C.DATA / "live" / "careers.parquet"]
proc = psutil.Process()
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
mb = lambda: proc.memory_info().rss / 1e6
for r in range(rounds):
    if r:
        for f in FILES:   # what a new refresh looks like to the app
            if f.exists():
                os.utime(f, None)
    t0 = time.time()
    for page in ("slate", "game", "lines", "player", "trends", "edges", "results", "model"):
        os.environ["APP_PAGE"] = page
        at = AppTest.from_file(APP, default_timeout=600)
        t = time.time()
        at.run()
        ex = len(at.exception)
        print(f"  round {r + 1} {page:8s} {time.time() - t:5.1f}s {mb():6.0f} MB{'  EXCEPTION' if ex else ''}", flush=True)
    print(f"round {r + 1}: all pages {time.time() - t0:.1f}s, memory {mb():.0f} MB", flush=True)
