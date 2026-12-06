"""How 5v5 ice time overlaps: linemates, line stability, and line-vs-line matching.

    python -m research.pbp_overlap

Inputs: data/lake/player_games.parquet (line / PP / PK unit per skater-game) and
research/_cache/pbp/pairs_*.parquet (5v5 seconds every two skaters shared, teammates and opponents).
Regular season only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as C

PBP = Path(__file__).parent / "_cache" / "pbp"
YEARS = (2023, 2024, 2025, 2026)
pd.set_option("display.width", 220)


def load():
    pg = pd.read_parquet(C.LAKE / "player_games.parquet",
                         columns=["game_id", "season", "game_type", "date", "team", "opp", "is_home", "player", "name",
                                  "pos", "toi_5v5", "toi_pp", "toi_ev", "line", "pp_unit", "pk_unit"])
    pg = pg[(pg.game_type == 2) & pg.season.isin(YEARS) & pg.toi_5v5.notna()].copy()
    pg["grp"] = np.where(pg.pos == "D", "D", "F")
    pg["team"] = pg.team.astype(str)
    pr = pd.concat([pd.read_parquet(PBP / f"pairs_{y}.parquet") for y in YEARS])
    pr = pr[pr.game_id.isin(pg.game_id.unique())]
    k = ["game_id", "player"]
    a = pg[k + ["season", "team", "is_home", "grp", "line", "toi_5v5", "pp_unit", "pk_unit"]]
    pr = pr.merge(a, on=k).merge(a.drop(columns=["season"]).rename(columns=lambda c: c if c == "game_id" else c + "_o")
                                 .rename(columns={"player_o": "other"}), on=["game_id", "other"])
    return pg, pr


def linemate_concentration(pr):
    t = pr[pr.same_team].copy()
    t["share"] = t.secs / t.toi_5v5
    t = t.sort_values("share", ascending=False)
    t["rk"] = t.groupby(["game_id", "player", "grp_o"]).cumcount()
    t = t[t.rk < 2]
    w = t.pivot_table(index=["game_id", "player", "grp", "line"], columns=["grp_o", "rk"], values="share", fill_value=0)
    w.columns = [f"{'top' if r == 0 else '2nd'} {g} mate" for g, r in w.columns]
    return w.groupby(["grp", "line"]).median()[["top F mate", "2nd F mate", "top D mate", "2nd D mate"]]


def stability(pg):
    """Is tonight's trio / pair the same as the team's previous game?"""
    pg = pg.sort_values(["team", "date", "game_id"])
    u = (pg.groupby(["season", "team", "game_id", "date", "grp", "line"]).player
         .apply(lambda s: tuple(sorted(s))).reset_index())
    u = u.sort_values(["team", "grp", "line", "date"])
    u["prev"] = u.groupby(["season", "team", "grp", "line"]).player.shift(1)
    u = u[u.prev.notna()]
    u["same"] = u.player == u.prev
    u["overlap"] = [len(set(a) & set(b)) / len(a) for a, b in zip(u.player, u.prev)]
    by_line = u.groupby(["grp", "line"]).agg(identical=("same", "mean"), players_kept=("overlap", "mean"))
    team = u[u.grp == "F"].groupby(["season", "team"]).same.mean().groupby("season").agg(["min", "median", "max"])
    return by_line, team


def line_matching(pr):
    """Share of each F line's 5v5 time spent against each opposing F line and D pair."""
    o = pr[~pr.same_team & (pr.grp == "F")].copy()
    o["n"] = np.where(o.grp_o == "F", 3, 2)
    o["share"] = o.secs / (o.n * o.toi_5v5)
    s = o.groupby(["game_id", "player", "is_home", "line", "grp_o", "line_o"]).share.sum().reset_index()
    full = s.pivot_table(index=["game_id", "player", "is_home", "line"], columns=["grp_o", "line_o"], values="share",
                         fill_value=0)
    m = full.groupby(["is_home", "line"]).mean()
    m.columns = [f"{g}{int(l)}" for g, l in m.columns]
    return m[[c for c in m.columns if c in ("F1", "F2", "F3", "F4", "D1", "D2", "D3")]], full


def team_matching(full, pg):
    """Which coaches line-match: home F1 share vs the opponent's F1, by team-season (needs last change)."""
    f = full.reset_index()
    f.columns = ["_".join(str(x) for x in c).strip("_") if isinstance(c, tuple) else c for c in f.columns]
    f = f[(f.line == 1)].merge(pg[["game_id", "player", "season", "team"]], on=["game_id", "player"])
    g = f.groupby(["season", "team", "is_home"])[["F_1.0", "D_1.0"]].mean().unstack("is_home")
    g.columns = [f"{a[0]}1 {'home' if h else 'away'}" for a, h in g.columns]
    return g


def predictability(pr, pg):
    """Does last game's overlap predict tonight's? (teammates: previous team game; opponents:
    the previous meeting of the same two teams)."""
    t = pr[pr.same_team & (pr.player < pr.other)].copy()
    t["ov"] = t.secs / np.minimum(t.toi_5v5, t.toi_5v5_o)
    dates = pg.groupby("game_id").date.first()
    t["date"] = t.game_id.map(dates)
    # all teammate pairs that dressed together, zero-filled: build from the team-game roster
    t = t.sort_values("date")
    t["prev_ov"] = t.groupby(["season", "player", "other"]).ov.shift(1)
    t["gap"] = t.groupby(["season", "player", "other"]).date.diff().dt.days
    t = t[t.prev_ov.notna() & (t.gap <= 4)]
    r_mates = t[["ov", "prev_ov"]].corr().iloc[0, 1]
    o = pr[~pr.same_team & (pr.player < pr.other)].copy()
    o["share"] = o.secs / np.minimum(o.toi_5v5, o.toi_5v5_o)
    o["date"] = o.game_id.map(dates)
    o = o.sort_values("date")
    o["prev"] = o.groupby(["season", "player", "other"]).share.shift(1)
    o = o[o.prev.notna()]
    r_opp = o[["share", "prev"]].corr().iloc[0, 1]
    return r_mates, len(t), r_opp, len(o)


def pp_units(pg):
    tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "pp_secs", "game_type"])
    tg["team"] = tg.team.astype(str)
    x = pg[pg.pp_unit > 0].merge(tg[["game_id", "team", "pp_secs"]], on=["game_id", "team"])
    x = x[x.pp_secs >= 60]
    x["pp_share"] = x.toi_pp / x.pp_secs
    return x.groupby(["grp", "pp_unit"]).pp_share.describe()[["count", "25%", "50%", "75%"]]


def main():
    pg, pr = load()
    print(f"{pg.game_id.nunique():,} regular-season games {min(YEARS) - 1}-{max(YEARS) % 100} (2025-26 to date)\n")

    print("1) median share of a player's 5v5 time spent with his most-used linemates, by line (2022-26):")
    print(linemate_concentration(pr[pr.season.isin((2025, 2026))]).round(2).to_string(), "\n")

    by_line, team = stability(pg)
    print("2) is tonight's line the same as the team's previous game?  identical = all players the same;")
    print("   players_kept = share of the line that carried over")
    print(by_line.round(2).to_string())
    print("\n   forward lines, team-season share identical (spread across teams):")
    print(team.round(2).to_string(), "\n")

    m, full = line_matching(pr)
    print("3) line matching: share of each F line's 5v5 time against each opposing F line / D pair")
    print("   (rows: is_home, own line; columns: opposing F1-F4, D1-D3; random deployment would be ~ his TOI share)")
    print(m.round(3).to_string(), "\n")

    tm = team_matching(full, pg)
    tm["F1 home-away"] = tm["F1 home"] - tm["F1 away"]
    cur = tm.loc[2025].sort_values("F1 home", ascending=False)
    print("   2024-25: share of the team's 1st line's time against the opponent's 1st line / 1st D pair")
    print(pd.concat([cur.head(8), cur.tail(5)]).round(3).to_string(), "\n")
    yoy = tm["F1 home"].unstack("season")
    print("   is a coach's home matching habit stable year to year? corr of F1-vs-F1 home share:",
          " ".join(f"{a}->{b}: {yoy[a].corr(yoy[b]):.2f}" for a, b in ((2023, 2024), (2024, 2025))), "\n")

    rm, nm, ro, no = predictability(pr, pg)
    print(f"4) does the last game's overlap predict tonight's?  teammate pairs (consecutive games): r = {rm:.2f} "
          f"(n={nm:,});  opponent pairs (previous meeting): r = {ro:.2f} (n={no:,})\n")

    print("5) share of the team's PP time by unit (games with 1+ min of PP):")
    print(pp_units(pg).round(2).to_string())


if __name__ == "__main__":
    main()
