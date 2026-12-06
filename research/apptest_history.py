"""History page in all three modes: python -m research.apptest_history"""
import os
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
os.environ["APP_PAGE"] = "history"
at = AppTest.from_file(APP, default_timeout=300).run()
assert not at.exception, at.exception
for mode in ("Player", "Team", "Games by date"):
    at.session_state["h_mode"] = mode
    at.run()
    assert not at.exception, (mode, at.exception)
    print(mode, "ok:", len(at.dataframe), "tables,", len(at.metric), "metrics")
at.session_state["h_mode"] = "Player"
at.run()
for stat in ("Hits", "Faceoffs won", "TOI"):
    at.selectbox(key="h_stat").set_value(stat).run()
    assert not at.exception, (stat, at.exception)
print("stats ok")
