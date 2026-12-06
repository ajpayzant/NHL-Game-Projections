"""Upper bound for line matching: what if we KNEW who each player faced tonight?

    python -m research.pbp_matchup_oracle

For every skater-game, the opponents he actually shared 5v5 ice with that night (seconds from
research/_cache/pbp/pairs_*), weighted by those seconds, rated by their PREGAME on-ice rates
(research/_cache/pbp/opp_ratings.parquet: shots / xG / goals allowed and generated per minute vs
the league, EW half-life 40). Compared with the opponent team's average dressed skater (5v5 TOI
weighted), which is roughly what the model's team-level opponent terms already stand for.
    faced_def   log(faced shots or xG allowed / team average): >0 = he drew their weaker defenders
    faced_off   log(faced shots or xG generated / team average): >0 = he faced their dangerous players
This uses tonight's real matchups (known only after the game), so it is an ORACLE: if it adds
little, predicting matchups better cannot add more.

Also tested (pregame, for SOG): opponent's shots allowed to forwards vs to defencemen.
Same harness as research/pbp_means.py (leave-one-season-out, + bootstrap from pbp_round3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import ew
from research.pbp_means import test
from research.pbp_round3 import heldout_rows

PBP = Path(__file__).parent / "_cache" / "pbp"
pd.set_option("display.width", 230)
YEARS = (2023, 2024, 2025)


def oracle() -> pd.DataFrame:
    r = pd.read_parquet(PBP / "opp_ratings.parquet")
    pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "player", "team", "toi_5v5", "season"])
    pg = pg[pg.season.isin(YEARS)]
    pg["team"] = pg.team.astype(str)
    pairs = pd.concat([pd.read_parquet(PBP / f"pairs_{y}.parquet") for y in YEARS])
    o = pairs[~pairs.same_team].merge(r.rename(columns={"player": "other"}), on=["game_id", "other"])
    cols = ["rel_sa", "rel_xga", "rel_ga", "rel_sf", "rel_xgf"]
    w = o.secs.astype(float)
    num = o[cols].mul(w, axis=0)
    num[["game_id", "player"]] = o[["game_id", "player"]]
    num["w"] = w
    f = num.groupby(["game_id", "player"]).sum()
    faced = f[cols].div(f.w, axis=0)
    # opponent team's 5v5-TOI-weighted average rating
    t = pg.merge(r, on=["game_id", "player"])
    tw = t[cols].mul(t.toi_5v5, axis=0)
    tw[["game_id", "team"]] = t[["game_id", "team"]]
    tw["w"] = t.toi_5v5
    ta = tw.groupby(["game_id", "team"]).sum()
    team_avg = ta[cols].div(ta.w, axis=0).add_prefix("t_").reset_index().rename(columns={"team": "opp"})
    out = faced.reset_index().merge(pg[["game_id", "player", "team"]], on=["game_id", "player"])
    opp_of = pg.groupby(["game_id"]).team.unique()
    out["opp"] = [next(x for x in opp_of[g] if x != tm) if len(opp_of[g]) == 2 else None for g, tm in zip(out.game_id, out.team)]
    out = out.merge(team_avg, on=["game_id", "opp"])
    res = out[["game_id", "player"]].copy()
    for c in cols:
        res[f"faced_{c[4:]}"] = np.log(out[c] / out[f"t_{c}"])
    res["w5"] = f.w.reindex(pd.MultiIndex.from_frame(out[["game_id", "player"]])).to_numpy()
    return res


def opp_by_position() -> pd.DataFrame:
    """Each team's EV shots on goal allowed to forwards and to defencemen per game, EW (HL 20),
    relative to its total: log(share to F now / league share to F)."""
    sh = pd.read_parquet(C.LAKE / "shots_xg.parquet", columns=["game_id", "date", "season", "event", "opp", "shooter", "strength"])
    sh = sh[sh.event.isin(["sog", "goal"]) & (sh.strength == "ev")]
    pos = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["player", "pos"]).drop_duplicates("player")
    sh = sh.merge(pos, left_on="shooter", right_on="player", how="left")
    sh["D"] = (sh.pos.astype(str) == "D").astype(float)
    g = sh.groupby(["game_id", "opp"]).agg(date=("date", "first"), season=("season", "first"), n=("D", "size"), d=("D", "sum")).reset_index()
    g["opp"] = g.opp.astype(str)
    g["date"] = pd.to_datetime(g.date.astype(str))
    g = g.sort_values(["date", "game_id"]).reset_index(drop=True)
    e = ew.pregame(g, "opp", ["n", "d"], 20, 10)
    lg = g.d.sum() / g.n.sum()
    sd = (e.d + 100 * lg) / (e.n + 100)
    g["allow_D"] = np.log(sd / lg)
    g["allow_F"] = np.log((1 - sd) / (1 - lg))
    return g[["game_id", "opp", "allow_D", "allow_F"]]


def main():
    b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
    b = b[b.game_type == 2].reset_index(drop=True)
    b["toi_min"] = b.toi / 60
    b["team"], b["opp"] = b.team.astype(str), b.opp.astype(str)
    b = b.merge(oracle(), on=["game_id", "player"], how="left")
    b = b.merge(opp_by_position(), on=["game_id", "opp"], how="left")
    b["opp_pos"] = np.where(b.grp == "D", b.allow_D, b.allow_F)
    feats = ["faced_sa", "faced_xga", "faced_ga", "faced_sf", "faced_xgf"]
    print("How different are the opponents a player actually faces from the opponent team's average?")
    print("(log ratio; 0.05 = 5% stronger/weaker than the team's average skater)")
    q = b[feats].describe(percentiles=[.05, .25, .75, .95]).T[["std", "5%", "25%", "75%", "95%"]]
    print(q.round(3).to_string())
    print("\nby own line (mean faced vs team avg; + on faced_sa = drew opponents who allow MORE shots):")
    print(b.groupby(["grp", "line"])[feats].mean().round(3).to_string(), "\n")

    tests = [("ORACLE matchups", "sog", ["faced_sa", "faced_sf"]), ("ORACLE matchups", "goals", ["faced_xga", "faced_xgf"]),
             ("ORACLE matchups", "assists", ["faced_xga", "faced_xgf"]), ("ORACLE matchups", "points", ["faced_xga", "faced_xgf"]),
             ("ORACLE matchups", "points", ["faced_ga", "faced_xga", "faced_sa", "faced_xgf", "faced_sf"]),
             ("opp SOG allowed by position", "sog", ["opp_pos"])]
    rows = []
    for name, target, f in tests:
        r = test(b, target, f)
        g, d0, d1 = heldout_rows(b, target, f)
        gl = pd.DataFrame({"g": g, "a": d0, "b": d1}).groupby("g").sum()
        idx = np.random.default_rng(0).integers(0, len(gl), (500, len(gl)))
        ch = 100 * (gl.b.to_numpy()[idx].sum(1) - gl.a.to_numpy()[idx].sum(1)) / gl.a.to_numpy()[idx].sum(1)
        rows.append({"term": name, "target": target, **r, "95% CI": f"[{np.percentile(ch, 2.5):+.3f}, {np.percentile(ch, 97.5):+.3f}]"})
    print("Held-out deviance change from adding the term on top of the model (negative = better):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # size of the effect in projection terms, using the pooled coefficients
    import statsmodels.api as sm
    print("\nimplied effect on a projection (pooled fit): 5th / 95th percentile player-games")
    for target, f, mu, y in (("sog", ["faced_sa", "faced_sf"], "sog_hat", "sog"), ("points", ["faced_xga", "faced_xgf"], "pts_hat", "points")):
        d = b.dropna(subset=f)
        X = sm.add_constant(d[f].to_numpy(float))
        co = sm.GLM(d[y], X, family=sm.families.Poisson(), offset=np.log(d[mu].clip(lower=1e-4))).fit().params
        eff = np.exp(X[:, 1:] @ co[1:])
        print(f"  {target}: x{np.percentile(eff, 5):.3f} / x{np.percentile(eff, 95):.3f}   coefs {np.round(co[1:], 3)}")


if __name__ == "__main__":
    main()
