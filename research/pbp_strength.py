"""Even strength vs power play vs penalty kill: where points come from, which rates are skill,
and where the model's misses come from.

    python -m research.pbp_strength

    1) points by strength (EV / PP / SH, empty net), by player role
    2) reliability: split-half (odd vs even games) and year-over-year correlation of each rate
       for player-seasons with enough ice time -> which numbers are repeatable skill vs noise
    3) the model by strength (backtest_last: pregame deployment = previous game's): calibration
       of PP points by given vs actual PP unit, and how much of the PPP miss is team PP time
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

pd.set_option("display.width", 220)


def load():
    pg = pd.read_parquet(C.LAKE / "player_games.parquet")
    pg = pg[(pg.game_type == 2) & pg.season.between(2019, 2026) & pg.toi_ev.notna()].copy()
    pg["grp"] = np.where(pg.pos == "D", "D", "F")
    for s in ("ev", "pp", "sh"):
        pg[f"p_{s}"] = pg[f"g_{s}"] + pg[f"a_{s}"]
        pg[f"t_{s}"] = pg[f"toi_{s}"] / 60
    pg["eng"] = pg.eng_ev + pg.eng_pp + pg.eng_sh
    return pg


def composition(pg):
    x = pg[pg.season.between(2023, 2025)]
    ps = x.groupby(["season", "player"]).agg(gp=("game_id", "size"), pts=("points", "sum"), grp=("grp", "first"),
                                            pp1=("pp_unit", lambda s: (s == 1).mean()))
    ps = ps[ps.gp >= 40]
    ps["ppg"] = ps.pts / ps.gp
    ps["role"] = np.select([(ps.grp == "F") & (ps.ppg >= 0.9), (ps.grp == "F") & (ps.ppg >= 0.6),
                            (ps.grp == "F") & (ps.ppg >= 0.35), ps.grp == "F", (ps.grp == "D") & (ps.pp1 >= 0.5)],
                           ["F 0.90+ P/GP", "F 0.60-0.89", "F 0.35-0.59", "F <0.35", "D PP1"], "D other")
    x = x.merge(ps.role.reset_index(), on=["season", "player"])
    g = x.groupby("role")[["points", "p_ev", "p_pp", "p_sh", "eng", "g_ev", "g_pp", "goals", "a_ev", "a_pp", "a1_ev", "a1_pp", "assists"]].sum()
    out = pd.DataFrame({"player-seasons": ps.role.value_counts(),
                        "EV share": g.p_ev / g.points, "PP share": g.p_pp / g.points, "SH share": g.p_sh / g.points,
                        "EN goals / goals": g.eng / g.goals,
                        "primary A share (EV)": g.a1_ev / g.a_ev, "primary A share (PP)": g.a1_pp / g.a_pp})
    return out.loc[["F 0.90+ P/GP", "F 0.60-0.89", "F 0.35-0.59", "F <0.35", "D PP1", "D other"]]


RATES = {  # name: (numerator, denominator, scale, min denominator per half)
    "EV pts/60": ("p_ev", "t_ev", 60, 250), "PP pts/60": ("p_pp", "t_pp", 60, 40),
    "EV goals/60": ("g_ev", "t_ev", 60, 250), "PP goals/60": ("g_pp", "t_pp", 60, 40),
    "EV A1/60": ("a1_ev", "t_ev", 60, 250), "EV A2/60": ("a2_ev", "t_ev", 60, 250),
    "EV shots/60": ("sog_ev", "t_ev", 60, 250), "PP shots/60": ("sog_pp", "t_pp", 60, 40),
    "EV ixG/60": ("ixg_ev", "t_ev", 60, 250), "PP ixG/60": ("ixg_pp", "t_pp", 60, 40),
    "EV on-ice GF/60": ("ogf_ev", "t_ev", 60, 250), "PP on-ice GF/60": ("ogf_pp", "t_pp", 60, 40),
    "EV on-ice xGF/60": ("oxgf_ev", "t_ev", 60, 250),
    "EV IPP (pts / on-ice GF)": ("p_ev", "ogf_ev", 1, 15), "PP IPP": ("p_pp", "ogf_pp", 1, 8),
    "EV shooting %": ("g_ev", "sog_ev", 1, 40), "PP shooting %": ("g_pp", "sog_pp", 1, 15),
    "goals - ixG per shot (finishing)": ("gax", "sog_all", 1, 40),
    "PP share of team PP time": ("toi_pp", "pp_secs", 1, 15 * 60),
    "EV TOI/GP": ("t_ev", "one", 1, 20),
}


def reliability(pg):
    tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "pp_secs"])
    pg = pg.merge(tg.assign(team=tg.team.astype(str)), left_on=["game_id", pg.team.astype(str)],
                  right_on=["game_id", "team"], how="left", suffixes=("", "_t"))
    if "a2_ev" not in pg:
        pg["a2_ev"] = pg.a_ev - pg.a1_ev
    pg["sog_all"] = pg.sog_ev + pg.sog_pp + pg.sog_sh
    pg["gax"] = pg.g_ev + pg.g_pp + pg.g_sh - pg.ixg_ev - pg.ixg_pp - pg.ixg_sh
    pg["one"] = 1.0
    pg = pg.sort_values(["player", "date"])
    pg["half"] = pg.groupby(["player", "season"]).cumcount() % 2
    cols = sorted({v for n, d, *_ in RATES.values() for v in (n, d)})
    h = pg.groupby(["player", "season", "grp", "half"])[cols].sum()
    s = pg.groupby(["player", "season", "grp"])[cols].sum()
    rows = []
    for name, (n, d, sc, mn) in RATES.items():
        for grp in ("F", "D"):
            hh = h.xs(grp, level="grp")
            a, b = hh.xs(0, level="half"), hh.xs(1, level="half")
            ok = (a[d] >= mn) & (b[d] >= mn)
            ok = ok[ok].index
            ra = (a.loc[ok, n] / a.loc[ok, d] * sc)
            rb = (b.loc[ok, n] / b.loc[ok, d] * sc)
            split = ra.corr(rb)
            ss = s.xs(grp, level="grp")
            ss = ss[ss[d] >= 2 * mn]
            r = (ss[n] / ss[d] * sc).rename("r").reset_index()
            nxt = r.assign(season=r.season - 1).rename(columns={"r": "r_next"})
            yy = r.merge(nxt, on=["player", "season"])
            rows.append({"rate": name, "grp": grp, "split-half r": split, "n (halves)": len(ok),
                         "year-to-year r": yy.r.corr(yy.r_next), "n (pairs)": len(yy)})
    t = pd.DataFrame(rows).pivot(index="rate", columns="grp")
    t.columns = [f"{a} {g}" for a, g in t.columns]
    return t[["split-half r F", "year-to-year r F", "split-half r D", "year-to-year r D", "n (pairs) F"]].loc[list(RATES)]


def model_by_strength():
    b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
    b = b[b.game_type == 2]
    tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "pp_secs"])
    tg["team"] = tg.team.astype(str)
    b = b.assign(team=b.team.astype(str)).merge(tg, on=["game_id", "team"], how="left")
    b["ev_pts"], b["ev_hat"] = b.points - b.ppp, b.pts_hat - b.ppp_hat
    out = {}
    g = b.groupby(["grp", "given_pp", "pp_unit"])
    out["PPP by PP unit (given = last game, actual = tonight)"] = pd.DataFrame(
        {"n": g.size(), "actual PPP/GP": g.ppp.mean(), "model": g.ppp_hat.mean(), "ratio": g.ppp.sum() / g.ppp_hat.sum()})
    g = b.groupby(["grp", "given_line"])
    out["non-PP points by given line"] = pd.DataFrame(
        {"n": g.size(), "actual": g.ev_pts.mean(), "model": g.ev_hat.mean(), "ratio": g.ev_pts.sum() / g.ev_hat.sum()})
    # how much of a PP1 player's PPP miss is team PP time? scale his projection by actual/expected team PP time
    pp1 = b[(b.given_pp == 1) & (b.team_pp > 0)].copy()
    team = pp1.groupby(["game_id", "team"]).agg(team_pp=("team_pp", "first"), pp_secs=("pp_secs", "first"))
    r = team.team_pp.corr(team.pp_secs)

    def dev(y, mu):
        mu = np.clip(mu, 1e-6, None)
        return 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    known = pp1.ppp_hat * pp1.pp_secs / pp1.team_pp
    msg = (f"team PP minutes: model vs actual r = {r:.2f} (r^2 {r * r:.2f}); actual PP min/game sd = {(team.pp_secs / 60).std():.2f}, "
           f"model sd = {team.team_pp.std() / 60:.2f}\n"
           f"PP1 players' PPP deviance: model {dev(pp1.ppp, pp1.ppp_hat):.4f} -> if the team's PP minutes were known "
           f"{dev(pp1.ppp, known):.4f} ({100 * (1 - dev(pp1.ppp, known) / dev(pp1.ppp, pp1.ppp_hat)):.1f}% better)\n"
           f"all points deviance: model {dev(b.points, b.pts_hat):.4f}; EV+SH part {dev(b.ev_pts, b.ev_hat):.4f}; PP part {dev(b.ppp, b.ppp_hat):.4f}")
    return out, msg


def main():
    pg = load()
    print("1) where points come from, regular season 2022-25 (player-seasons with 40+ GP):")
    print(composition(pg).round(3).to_string(), "\n")
    print("2) how repeatable each rate is (split-half: odd vs even games of the same season; year-to-year:")
    print("   consecutive seasons). ~0.7+ = mostly skill, ~0.3 or less = mostly noise in a season's sample.")
    print(reliability(pg).round(2).to_string(), "\n")
    out, msg = model_by_strength()
    print("3) the model by strength (walk-forward 2022-25, pregame deployment = previous game's):")
    for k, v in out.items():
        print(f"  {k}:\n{v.round(3).to_string()}\n")
    print(msg)


if __name__ == "__main__":
    main()
