"""Projected vs actual for every skater-game since 2023-24, for the app's History page.

    python archive.py        # -> data/backtest/archive.parquet (~2 min)

Each season is projected walk-forward exactly as backtest.py does (a model fitted on earlier
seasons only, last game's lines, the players who dressed), and the season in progress is
projected by a model fitted on every finished season. So the archive shows what the model would
have said the morning of each game, not a fit to the results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import backtest
import config as C
import model

OUT = C.DATA / "backtest" / "archive.parquet"
SEASONS = (2023, 2024, 2025, C.CURRENT_SEASON)
KEEP = ["game_id", "date", "season", "game_type", "team", "opp", "is_home", "player", "name", "pos", "given_line", "given_pp",
        "toi", "sog", "goals", "assists", "points", "ppp", "hits_all", "blk_ev", "blk_pp", "blk_sh", "fo", "fo_w"]
PRED = ["toi_hat", "toi_pp_hat", "sog_hat", "g_hat", "a_hat", "pts_hat", "ppp_hat", "hits_hat", "blk_hat", "fo_hat", "fow_hat",
        "p_pts_1", "p_pts_2", "p_g_1", "p_g_2", "p_a_1", "p_a_2", "p_sog_2", "p_sog_3", "p_sog_4", "p_sog_5", "p_ppp_1",
        "p_hits_2.5", "p_hits_3.5", "p_blk_1.5", "p_blk_2.5", "p_fow_6.5", "p_fow_9.5", "p_fow_12.5", "fo_pct_hat"]


def build(verbose: bool = True) -> pd.DataFrame:
    f = backtest.feature_table("last")
    parts = []
    for yr in SEASONS:
        train = f[f.season.between(backtest.FIRST_TRAIN, yr - 1)]
        test = f[(f.season == yr) & (f.toi > 0) & ~f.pending]
        if test.empty:
            continue
        co = model.fit(train)
        p = model.predict(test, co)
        p = pd.concat([p, model.probabilities(p, co)], axis=1)
        d = pd.concat([test[[c for c in KEEP if c in test]], p[[c for c in PRED if c in p]]], axis=1)
        parts.append(d)
        if verbose:
            print(f"{yr}: {len(d):,} skater-games", flush=True)
    a = pd.concat(parts, ignore_index=True)
    a["blk"] = a[["blk_ev", "blk_pp", "blk_sh"]].sum(axis=1, min_count=1)
    a = a.drop(columns=["blk_ev", "blk_pp", "blk_sh"]).rename(columns={"hits_all": "hits"})
    for c in a.columns:
        if a[c].dtype == "float64":
            a[c] = a[c].astype("float32")
    for c in ("team", "opp", "name", "pos"):
        a[c] = a[c].astype(str).astype("category")
    a.to_parquet(OUT, index=False)
    if verbose:
        print(f"{OUT.name}: {len(a):,} rows, {OUT.stat().st_size / 1e6:.1f} MB")
    return a


if __name__ == "__main__":
    build()
