"""Do projected ice times add up to a real game? python -m research.toi_sums
1 what teams actually log (skater TOI per team-game, by how the game ended)
2 the walk-forward backtest's team totals vs actual
3 the live slate's team totals, F / D split, EV / PP / PK, and the largest / smallest player"""
import numpy as np
import pandas as pd

import config as C
import live

pd.set_option("display.width", 220)
pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "team", "season", "game_type", "pos", "toi"])
pg = pg[(pg.game_type == 2) & pg.season.between(2023, 2026) & (pg.toi > 0)].copy()
pg["team"] = pg.team.astype(str)
pg["grp"] = np.where(pg.pos.astype(str) == "D", "D", "F")
tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "last_period_type", "pp_secs", "sh_secs"])
tg["team"] = tg.team.astype(str)
tg["ended"] = tg.last_period_type.astype(str)

a = pg.groupby(["game_id", "team"]).agg(total=("toi", "sum"), skaters=("toi", "size")).reset_index()
fd = pg.pivot_table(index=["game_id", "team"], columns="grp", values="toi", aggfunc="sum").reset_index()
a = a.merge(fd, on=["game_id", "team"]).merge(tg, on=["game_id", "team"])
for c in ("total", "F", "D"):
    a[c] /= 60
print("1) ACTUAL skater TOI per team-game (minutes), 2023-26 regular season")
print(a.groupby("ended").agg(games=("total", "size"), total=("total", "mean"), sd=("total", "std"), F=("F", "mean"), D=("D", "mean"),
                             skaters=("skaters", "mean")).round(1).to_string())

b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet", columns=["game_id", "team", "grp", "toi", "toi_hat", "game_type"])
b = b[b.game_type == 2].copy()
b["team"] = b.team.astype(str)
s = b.groupby(["game_id", "team"]).agg(hat=("toi_hat", "sum"), act=("toi", "sum")).reset_index()
s["act"] /= 60
s = s.merge(tg[["game_id", "team", "ended"]], on=["game_id", "team"])
s["err"] = s.hat - s.act
print("\n2) BACKTEST team total, projected vs actual (players who played; 2023-26)")
print(s.groupby("ended").agg(games=("hat", "size"), projected=("hat", "mean"), actual=("act", "mean"), bias=("err", "mean"),
                             mae=("err", lambda e: e.abs().mean()), proj_min=("hat", "min"), proj_max=("hat", "max")).round(1).to_string())
g = b.groupby(["game_id", "team", "grp"]).agg(hat=("toi_hat", "sum"), act=("toi", "sum")).reset_index()
g["act"] /= 60
print(g.groupby("grp")[["hat", "act"]].mean().round(1).to_string())

st = live.load_state()
for day in sorted(st["games"].date.unique())[:2]:
    deps = live.deployments(st, day, log=False)
    p = live.project(st["slate"][st["slate"].date == pd.Timestamp(day)], deps, st)
    rows = []
    for team, x in p.groupby("team"):
        rows.append({"team": team, "skaters": len(x), "F": int((x.grp == "F").sum()), "D": int((x.grp == "D").sum()),
                     "total": x.toi_hat.sum(), "F min": x[x.grp == "F"].toi_hat.sum(), "D min": x[x.grp == "D"].toi_hat.sum(),
                     "EV": x.toi_ev_hat.sum(), "PP": x.toi_pp_hat.sum(), "PK": x.toi_sh_hat.sum(),
                     "PP/5": x.toi_pp_hat.sum() / 5, "PK/4": x.toi_sh_hat.sum() / 4,
                     "max": x.toi_hat.max(), "who": x.loc[x.toi_hat.idxmax(), "name"], "min": x.toi_hat.min()})
    t = pd.DataFrame(rows).set_index("team")
    print(f"\n3) LIVE projections {day}")
    print(t.round(1).to_string())
