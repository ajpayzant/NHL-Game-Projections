"""Keep a Streamlit Cloud container's data in step with the refresh workflow.

The GitHub Action (.github/workflows/refresh.yml) rebuilds the projections three times a day
and uploads the results to the repo's release tagged `data`, which keeps them out of git
history. The deployed app downloads whatever is newer than its own copy; locally (where
live.py writes the files itself) nothing happens.

Release assets read by the app:
    manifest.json          {"built_at": ...}
    state.pkl              -> data/live/state.pkl            (the cached slate, coefficients)
    player_games.parquet   -> data/lake/player_games.parquet (history for the Player page)
    backtest_app.parquet   -> data/backtest/backtest_last.parquet (calibration chart)
    saves.pkl              -> data/saves/models/live.pkl     (the goalie saves slate)
    results_*.parquet      -> data/tracking/                 (Results tab: graded bets, aggregated)
    team_games.parquet     -> data/lake/team_games.parquet   (Trends tab: team form)
    careers.parquet        -> data/live/careers.parquet      (Trends tab: NHL career totals)
    archive.parquet        -> data/backtest/archive.parquet  (History page)
    hbf_review.pkl         -> data/backtest/hbf_review.pkl   (Hits/blocks/faceoffs accuracy tab)
    hbf_lake.tar           -> unpacked into data/lake        (hit / block / faceoff tables, faceoff pairings)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import requests

import config as C

DEFAULT_REPO = "ajpayzant/NHL-Game-Projections"
TAG = "data"
ASSETS = {"state.pkl": C.DATA / "live" / "state.pkl",
          "player_games.parquet": C.LAKE / "player_games.parquet",
          "backtest_app.parquet": C.DATA / "backtest" / "backtest_last.parquet",
          "saves.pkl": C.DATA / "saves" / "models" / "live.pkl",
          "results_live.parquet": C.DATA / "tracking" / "results_live.parquet",
          "results_backtest.parquet": C.DATA / "tracking" / "results_backtest.parquet",
          "goalie_games.parquet": C.DATA / "saves" / "goalie_games_app.parquet",
          "team_games.parquet": C.LAKE / "team_games.parquet",
          "careers.parquet": C.DATA / "live" / "careers.parquet",
          "saves_backtest.parquet": C.DATA / "saves" / "saves_backtest_app.parquet",
          "archive.parquet": C.DATA / "backtest" / "archive.parquet",
          "hbf_review.pkl": C.DATA / "backtest" / "hbf_review.pkl",
          "hbf_lake.tar": C.DATA / "hbf_lake.tar"}
OPTIONAL = {"saves.pkl", "results_live.parquet", "results_backtest.parquet", "goalie_games.parquet",
            "team_games.parquet", "careers.parquet", "saves_backtest.parquet",
            "archive.parquet", "hbf_review.pkl", "hbf_lake.tar"}  # the goalie page is blank without it; the skater pages must not wait on it
LOCAL_MANIFEST = C.DATA / "live" / "manifest.json"


def _secret(name: str) -> str | None:
    v = os.environ.get(name.upper())
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def enabled() -> bool:
    """On Streamlit Cloud (code under /mount/src) or when a data_repo secret is set."""
    return any("/mount/src" in p for p in sys.path + [os.getcwd()]) or bool(_secret("data_repo"))


def _url(name: str) -> str:
    return f"https://github.com/{_secret('data_repo') or DEFAULT_REPO}/releases/download/{TAG}/{name}"


def _download(name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(_url(name), stream=True, timeout=120) as r:
        r.raise_for_status()
        fd, tmp = tempfile.mkstemp(dir=dest.parent)
        with os.fdopen(fd, "wb") as fh:
            shutil.copyfileobj(r.raw, fh, length=1 << 20)
    os.replace(tmp, dest)  # atomic: a reader never sees a half-written file
    if dest.suffix == ".tar":
        import tarfile
        with tarfile.open(dest) as tar:
            tar.extractall(C.ROOT, filter="data")


def sync() -> str | None:
    """Download the release's files if they are newer than ours. Returns the remote built_at."""
    if not enabled():
        return None
    try:
        remote = requests.get(_url("manifest.json"), timeout=20).json()
    except Exception:
        return None  # offline or no release yet: keep whatever we have
    local = json.loads(LOCAL_MANIFEST.read_text()) if LOCAL_MANIFEST.exists() else {}
    missing = [n for n, p in ASSETS.items() if not p.exists() and n not in OPTIONAL]
    if remote.get("built_at") != local.get("built_at") or missing:
        try:
            for name, path in ASSETS.items():
                if name not in OPTIONAL:
                    _download(name, path)
        except Exception:
            return local.get("built_at")  # mid-upload or offline: keep our copy, try again next time
        for name in OPTIONAL:
            try:
                _download(name, ASSETS[name])
            except Exception:
                pass
        LOCAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_MANIFEST.write_text(json.dumps(remote))
    else:
        # an optional file published after this container last synced (or a failed download)
        # would otherwise wait for the next build; fetch whatever is still missing
        for name in OPTIONAL:
            if not ASSETS[name].exists():
                try:
                    _download(name, ASSETS[name])
                except Exception:
                    pass
    return remote.get("built_at")
