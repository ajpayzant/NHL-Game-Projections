"""Linemate chemistry / WOWY tables: python -m research.pbp_chem_build -> research/_cache/pbp/chem_*.parquet

From the 5v5 shot attempts (shots_xg: sk_for == sk_against == 5, no empty net) and the pair
seconds (pbp_build pairs tables):
    chem_pairs.parquet   one row per (game, player p, teammate q) who shared 5v5 time:
        secs, on-ice xgf / sf / gf with both on, and p's individual sog / goals / points while
        q was on with him; plus the pregame EW state of all of it (HL in pair-games) as
        e_* (sums over earlier games only) and post_* (including this game)
    chem_ind.parquet     one row per (game, player): 5v5 secs, on-ice xgf / sf / gf, individual
        sog / goals / points at 5v5, with the pregame EW state e_* and post_*
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import ew

CACHE = Path(__file__).parent / "_cache" / "pbp"
HL_PAIR, HL_IND = 80, 80
VALS = ["secs", "xgf", "sf", "gf", "i_sog", "i_g", "i_pts"]


def events() -> pd.DataFrame:
    s = pd.read_parquet(C.LAKE / "shots_xg.parquet", columns=["game_id", "season", "date", "event", "shooter", "a1", "a2",
                                                               "sk_for", "sk_against", "own_net_empty", "target_net_empty",
                                                               "xg", "f1", "f2", "f3", "f4", "f5", "f6"])
    s = s[(s.sk_for == 5) & (s.sk_against == 5) & ~s.own_net_empty.fillna(False).astype(bool)
          & ~s.target_net_empty.fillna(False).astype(bool) & s.f5.notna() & s.f6.isna()].copy()
    s["xg"] = s.xg.fillna(0.0)
    s["sog"] = s.event.isin(["sog", "goal"]).astype(np.int8)
    s["goal"] = (s.event == "goal").astype(np.int8)
    return s.reset_index(drop=True)


def main():
    s = events()
    F = s[["f1", "f2", "f3", "f4", "f5"]].to_numpy("int64")
    gid = s.game_id.to_numpy("int64")
    xg, sog, goal = s.xg.to_numpy(), s.sog.to_numpy(), s.goal.to_numpy()
    shooter = s.shooter.fillna(-1).to_numpy("int64")
    a1, a2 = s.a1.fillna(-1).to_numpy("int64"), s.a2.fillna(-1).to_numpy("int64")
    parts = []
    for i, j in combinations(range(5), 2):          # on-ice for, both directions
        for p, q in ((F[:, i], F[:, j]), (F[:, j], F[:, i])):
            pts = (goal == 1) & ((shooter == p) | (a1 == p) | (a2 == p))
            parts.append(pd.DataFrame({"game_id": gid, "player": p, "other": q, "xgf": xg, "sf": sog, "gf": goal,
                                       "i_sog": ((shooter == p) & (sog == 1)).astype(np.int8),
                                       "i_g": ((shooter == p) & (goal == 1)).astype(np.int8),
                                       "i_pts": pts.astype(np.int8)}))
    ev = pd.concat(parts, ignore_index=True).groupby(["game_id", "player", "other"], sort=False).sum().reset_index()
    print("pair events", len(ev), flush=True)
    pr = pd.concat([pd.read_parquet(CACHE / f"pairs_{y}.parquet") for y in range(2018, C.CURRENT_SEASON + 1)])
    pr = pr[pr.same_team].drop(columns="same_team")
    pr["player"], pr["other"] = pr.player.astype("int64"), pr.other.astype("int64")
    d = pr.merge(ev, on=["game_id", "player", "other"], how="left").fillna(0)
    dates = s.groupby("game_id")[["date", "season"]].first()
    meta = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "date", "season"]).drop_duplicates("game_id").set_index("game_id")
    d = d.join(meta, on="game_id")
    d = d[d.date.notna()].sort_values(["date", "game_id"]).reset_index(drop=True)
    d["key"] = d.player * 10_000_000 + d.other
    e = ew.pregame(d, "key", VALS, HL_PAIR, 0)
    for c in VALS:
        d[f"e_{c}"] = e[c].to_numpy()
        d[f"post_{c}"] = d[f"e_{c}"] + d[c]
    d.to_parquet(CACHE / "chem_pairs.parquet", index=False)
    print("pairs", len(d), flush=True)

    # individual 5v5 per player-game
    parts = []
    for i in range(5):
        p = F[:, i]
        pts = (goal == 1) & ((shooter == p) | (a1 == p) | (a2 == p))
        parts.append(pd.DataFrame({"game_id": gid, "player": p, "xgf": xg, "sf": sog, "gf": goal,
                                   "i_sog": ((shooter == p) & (sog == 1)).astype(np.int8),
                                   "i_g": ((shooter == p) & (goal == 1)).astype(np.int8), "i_pts": pts.astype(np.int8)}))
    iv = pd.concat(parts, ignore_index=True).groupby(["game_id", "player"], sort=False).sum().reset_index()
    pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "player", "date", "season", "toi_5v5"])
    pg = pg[pg.toi_5v5.notna() & (pg.toi_5v5 > 0)].rename(columns={"toi_5v5": "secs"})
    pg["player"] = pg.player.astype("int64")
    I = pg.merge(iv, on=["game_id", "player"], how="left").fillna({c: 0 for c in VALS[1:]})
    I = I.sort_values(["date", "game_id"]).reset_index(drop=True)
    e = ew.pregame(I, "player", VALS, HL_IND, 0)
    for c in VALS:
        I[f"e_{c}"] = e[c].to_numpy()
        I[f"post_{c}"] = I[f"e_{c}"] + I[c]
    I.to_parquet(CACHE / "chem_ind.parquet", index=False)
    print("individual", len(I), flush=True)


if __name__ == "__main__":
    main()
