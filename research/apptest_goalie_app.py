"""Smoke test every page of goalie_app.py: python -m research.apptest_goalie_app"""
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "goalie_app.py")
bad = 0
for p in ["tonight", "matchup", "goalie", "teams", "league", "overrides", "model"]:
    os.environ["APP_PAGE"] = p
    at = AppTest.from_file(APP, default_timeout=900)
    at.run()
    ex = [e.value for e in at.exception]
    empty = p != "overrides" and not (len(at.dataframe) or len(at.metric) or len(at.markdown) > 3)
    bad += bool(ex) or empty   # a compile error renders nothing and raises nothing
    print(f"{p:10s} exceptions: {[str(e)[:400] for e in ex[:1]]} | tables: {len(at.dataframe)} | metrics: {len(at.metric)}")
    if p == "tonight" and at.dataframe:
        print(at.dataframe[0].value.head(8).to_string())
print("FAIL" if bad else "OK")
