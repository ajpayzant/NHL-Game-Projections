"""Pack / unpack the data the refresh workflow carries between runs (see cloud.py).

    python publish.py pack       # -> dist/: bundle.tar + the app's files + manifest.json
    python publish.py unpack dist/bundle.tar
    python publish.py slim-backtest   # data/backtest/backtest_app.parquet for the app's chart
    python publish.py hbf-lake        # dist/hbf_lake.tar only (hit / block / faceoff tables, all seasons)

bundle.tar holds what the next refresh needs (history tables, the current season's raw games,
fitted xG models, Daily Faceoff snapshot log, the slim backtest, the goalie saves tables under
data/saves); the other files are what the deployed app downloads.
"""
from __future__ import annotations

import json
import shutil
import sys
import tarfile

import pandas as pd

import config as C

DIST = C.ROOT / "dist"
BACKTEST_APP = C.DATA / "backtest" / "backtest_app.parquet"
SAVES_LAKE = C.DATA / "saves" / "lake"
SAVES_STATE = C.DATA / "saves" / "models" / "live.pkl"
TRACKING = C.DATA / "tracking"            # projection snapshots + graded results (Results tab)
APP_BACKTEST_COLS = ["game_type", "gp_16", "points", "goals", "assists", "sog", "ppp",
                     "p_pts_1", "p_g_1", "p_a_1", "p_sog_2", "p_sog_3", "p_sog_4", "p_ppp_1"]


def bundle_paths() -> list:
    return [C.LAKE, C.RAW / str(C.CURRENT_SEASON), C.MODELS, C.DFO_DIR, BACKTEST_APP, SAVES_LAKE, TRACKING]


def slim_backtest() -> None:
    src = C.DATA / "backtest" / "backtest_last.parquet"
    b = pd.read_parquet(src)
    b[[c for c in APP_BACKTEST_COLS if c in b]].to_parquet(BACKTEST_APP, index=False)
    print(f"{BACKTEST_APP.name}: {BACKTEST_APP.stat().st_size / 1e6:.1f} MB")


def hbf_files() -> list:
    return sorted(f for pre in ("hbf", "hbf_team", "fo_pairs") for f in C.LAKE.glob(f"{pre}_[0-9][0-9][0-9][0-9].parquet"))


def hbf_lake() -> None:
    """dist/hbf_lake.tar: every season's hit / block / faceoff tables. The refresh restores it
    before live.py (it only rebuilds the current season) and the app unpacks it."""
    files = hbf_files()
    if not files:
        return
    with tarfile.open(DIST / "hbf_lake.tar", "w") as tar:
        for f in files:
            tar.add(f, arcname=str(f.relative_to(C.ROOT)))


def pack() -> None:
    DIST.mkdir(exist_ok=True)
    with tarfile.open(DIST / "bundle.tar", "w") as tar:
        for p in bundle_paths():
            if p.exists():
                tar.add(p, arcname=str(p.relative_to(C.ROOT)))
    shutil.copy(C.DATA / "live" / "state.pkl", DIST / "state.pkl")
    shutil.copy(C.LAKE / "player_games.parquet", DIST / "player_games.parquet")
    shutil.copy(BACKTEST_APP, DIST / "backtest_app.parquet")
    if SAVES_STATE.exists():  # a failed goalie build leaves the last published saves.pkl in place
        shutil.copy(SAVES_STATE, DIST / "saves.pkl")
    gg = C.DATA / "saves" / "lake" / "goalies.parquet"
    if gg.exists():   # goalie game log for the Player page (the app does not get the saves lake)
        cols = ["game_id", "season", "game_type", "date", "team", "opp", "is_home", "goalie", "name", "starter", "toi",
                "shots_against", "saves", "goals_against", "decision", "es_sa", "pk_sa", "pbp_sa", "pbp_ga", "xg_on_faced"]
        pd.read_parquet(gg, columns=cols).to_parquet(DIST / "goalie_games.parquet", index=False)
    if (TRACKING / "results_live.parquet").exists():
        shutil.copy(TRACKING / "results_live.parquet", DIST / "results_live.parquet")
    shutil.copy(C.LAKE / "team_games.parquet", DIST / "team_games.parquet")   # Trends tab: team form
    saves_bt = sorted((C.DATA / "saves" / "backtest").glob("preds_*.parquet"))
    if saves_bt:   # Goalie app: projected vs actual saves (walk-forward backtest)
        cols = ["game_id", "season", "game_type", "date", "team", "opp", "goalie", "name", "saves", "shots_against",
                "goals_against", "goalies_used", "m_mean", "m_p10", "m_p90", "m_shots_faced", "m_pull_rate"]
        pd.concat([pd.read_parquet(f, columns=cols) for f in saves_bt]).to_parquet(DIST / "saves_backtest.parquet", index=False)
    hbf_lake()   # hits / blocks / faceoff event tables + faceoff pairings (Player page, H2H, model history)
    if (C.DATA / "backtest" / "archive.parquet").exists():   # History page
        shutil.copy(C.DATA / "backtest" / "archive.parquet", DIST / "archive.parquet")
    rv = C.DATA / "backtest" / "hbf_review.pkl"
    if rv.exists():   # Hits/blocks/faceoffs accuracy tab (without the per-game sample the app never reads)
        import pickle
        with open(rv, "rb") as fh:
            r = pickle.load(fh)
        r.pop("sample", None)
        with open(DIST / "hbf_review.pkl", "wb") as fh:
            pickle.dump(r, fh)
    careers = C.DATA / "live" / "careers.parquet"
    if careers.exists():   # Trends tab: career milestones
        shutil.copy(careers, DIST / "careers.parquet")
    import pickle
    with open(C.DATA / "live" / "state.pkl", "rb") as fh:
        built = pickle.load(fh)["built_at"]
    (DIST / "manifest.json").write_text(json.dumps({"built_at": built}))
    for f in sorted(DIST.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


def unpack(path: str) -> None:
    with tarfile.open(path) as tar:
        tar.extractall(C.ROOT, filter="data")
    print(f"unpacked {path}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pack"
    {"pack": pack, "slim-backtest": slim_backtest, "hbf-lake": lambda: (DIST.mkdir(exist_ok=True), hbf_lake())}.get(cmd, lambda: unpack(sys.argv[2]))()
