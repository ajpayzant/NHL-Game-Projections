"""Baseline (current model) walk-forward predictions for the opponent-matchup study:
python -m research.pbp_opp_base -> research/_cache/pbp/opp_base_{yr}.parquet

For each test season yr: model.fit on FIRST_TRAIN..yr-1 (USE_PHASES, USE_SHOT_TERMS, USE_TAIL_FIX),
predictions for the regular-season rows of yr-2..yr-1 (to fit an extra term on) and of yr (to score).
"""
from pathlib import Path

import pandas as pd

import backtest as B
import model

CACHE = Path(__file__).parent / "_cache"
OUT = CACHE / "pbp"
KEEP = ["game_id", "season", "date", "team", "opp", "is_home", "player", "grp", "given_line", "line",
        "toi", "sog", "goals", "assists", "points", "ppp"]

if __name__ == "__main__":
    model.USE_PHASES = model.USE_SHOT_TERMS = model.USE_TAIL_FIX = True
    f = pd.read_parquet(CACHE / "ft_last.parquet")
    for yr in (2023, 2024, 2025, 2026):
        co = model.fit(f[f.season.between(B.FIRST_TRAIN, yr - 1)])
        d = f[f.season.between(yr - 2, yr) & (f.game_type == 2) & (f.toi > 0) & f.gp_16.gt(0)]
        p = model.predict(d, co)
        out = d[KEEP].assign(**{c: p[c].to_numpy() for c in ("toi_hat", "sog_hat", "g_hat", "a_hat", "pts_hat")},
                             part=(d.season == yr).map({True: "test", False: "train"}).to_numpy())
        out.to_parquet(OUT / f"opp_base_{yr}.parquet", index=False)
        print(yr, len(out), flush=True)
