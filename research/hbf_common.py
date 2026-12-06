"""Shared loader for the hits / blocks / faceoffs research (research/hbf_*.py)."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import parse

H = Path(__file__).parent / "_cache" / "hbf"
YEARS = list(range(2018, 2027))


def skaters() -> pd.DataFrame:
    sg = parse.load("skater_games", YEARS)
    sg = sg[["game_id", "season", "game_type", "date", "team", "opp", "is_home", "player", "name", "pos",
             "toi", "toi_ev", "toi_pp", "toi_sh", "shift_ev", "shift_pp", "shift_sh", "hits", "blocks"]].rename(columns={"hits": "box_hits"}).copy()
    for c in ("date", "team", "opp", "name", "pos"):
        sg[c] = sg[c].astype(str)
    # official TOI when present, else the shift-chart split
    for s in ("ev", "pp", "sh"):
        sg[f"toi_{s}"] = sg[f"toi_{s}"].fillna(sg[f"shift_{s}"])
    sg["toi"] = sg["toi"].fillna(sg[["toi_ev", "toi_pp", "toi_sh"]].sum(1))
    h = pd.concat([pd.read_parquet(H / f"hbf_{y}.parquet") for y in YEARS], ignore_index=True).drop(columns="team")
    sg = sg.merge(h, on=["game_id", "player"], how="left")
    num = [c for c in h.columns if c not in ("game_id", "player")]
    sg[num] = sg[num].fillna(0)
    sg["fo"] = sg.fo_w + sg.fo_l
    for s in ("ev", "pp", "sh"):
        sg[f"fo_{s}"] = sg.get(f"fo_w_{s}", 0) + sg.get(f"fo_l_{s}", 0)
    sg["rink"] = np.where(sg.is_home, sg.team, sg.opp)
    return sg.sort_values(["date", "game_id", "player"]).reset_index(drop=True)


def teams() -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(H / f"team_{y}.parquet") for y in YEARS], ignore_index=True).fillna(0)
    tg = parse.load("team_games", YEARS)[["game_id", "team", "season", "game_type", "date", "pp_secs", "sh_secs", "goals", "goals_against", "sog", "sog_against"]]
    tg["team"] = tg.team.astype(str); tg["date"] = tg.date.astype(str)
    t = t.merge(tg, on=["game_id", "team"], how="inner")
    t["att_ag"] = t[[c for c in t.columns if c.startswith("att_ag_")]].sum(1)
    o = t[["game_id", "team", "att_ag", "hits", "blk", "fo_w"]].rename(columns={"team": "opp", "att_ag": "att_for", "hits": "opp_hits", "blk": "opp_blk", "fo_w": "opp_fo_w"})
    t = t.merge(o, on=["game_id", "opp"])
    return t.sort_values(["date", "game_id", "team"]).reset_index(drop=True)
