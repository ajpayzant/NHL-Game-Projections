"""Do play-by-play player types change the SHAPE of the probabilities (price confidence)?

    python -m research.pbp_shape

The model gives every player of a stat the same overdispersion (one alpha per stat) plus a
global long-odds remap. Here each prop's probabilities (backtest_last, walk-forward, pregame
lines = last game's) are recalibrated three ways, leave-one-season-out:
    raw      the model's own probability
    global   logit p' = a + b logit p                 (one map for everyone)
    by type  logit p' = a_g + b_g logit p             (one map per player type g)
'by type' beating 'global' on held-out seasons = the type carries information the model's
probabilities miss. Types are pregame, from play-by-play history (EW, half-life 80 games):
    pp_rel     share of his points that came on the power play
    g_frac     share of his points that are goals (finisher vs passer)
    en_share   share of his team's empty-net-for time he plays (needs pbp_state_build)
    tilt       ice time when leading vs trailing (closer vs chaser; needs pbp_state_build)
plus deployment (F/D x given line, given PP unit) for comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import ew

PBP = Path(__file__).parent / "_cache" / "pbp"
pd.set_option("display.width", 220)
PROPS = [("pts", 1), ("pts", 2), ("g", 1), ("g", 2), ("a", 1), ("sog", 2), ("sog", 3), ("sog", 4), ("ppp", 1)]
YCOL = {"pts": "points", "g": "goals", "a": "assists", "sog": "sog", "ppp": "ppp"}


def descriptors() -> pd.DataFrame:
    pg = pd.read_parquet(C.LAKE / "player_games.parquet",
                         columns=["game_id", "season", "date", "player", "points", "goals", "g_pp", "a_pp", "toi"])
    pg = pg.sort_values(["date", "game_id"]).reset_index(drop=True)
    pg["ppp"] = pg.g_pp + pg.a_pp
    cols = ["points", "goals", "ppp"]
    st = sorted(PBP.glob("state_*.parquet"))
    if st:
        s = pd.concat([pd.read_parquet(f) for f in st])
        pg = pg.merge(s[["game_id", "player", "en_for", "team_en_for", "toi_lead", "team_lead", "toi_trail", "team_trail"]],
                      on=["game_id", "player"], how="left").fillna(0)
        cols += ["en_for", "team_en_for", "toi_lead", "team_lead", "toi_trail", "team_trail"]
    e = ew.pregame(pg, "player", cols, 80, 20)
    out = pg[["game_id", "player"]].copy()
    out["pp_rel"] = (e.ppp + 3 * 0.25) / (e.points + 3)
    out["g_frac"] = (e.goals + 5 * 0.4) / (e.points + 5)
    if st:
        out["en_share"] = (e.en_for + 120 * 0.2) / (e.team_en_for + 120)
        lead = (e.toi_lead + 600 * 0.3) / (e.team_lead + 600)
        trail = (e.toi_trail + 600 * 0.3) / (e.team_trail + 600)
        out["tilt"] = np.log(lead / trail)
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def recal(y, p, g, tr, te):
    """Fit logit maps on rows tr, apply on te; g = group labels or None (global)."""
    x = logit(p)
    out = np.empty(te.sum())
    groups = [None] if g is None else pd.unique(g[te])
    for k in groups:
        mtr = tr if k is None else tr & (g == k)
        mte = te if k is None else te & (g == k)
        if mtr.sum() < 500 or y[mtr].sum() < 30:
            mtr = tr
        a, b = sm.GLM(y[mtr], sm.add_constant(x[mtr]), family=sm.families.Binomial()).fit().params
        out[(mte[te])] = 1 / (1 + np.exp(-(a + b * x[mte])))
    return out


def main():
    b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
    b = b[b.game_type == 2].reset_index(drop=True)
    b = b.merge(descriptors(), on=["game_id", "player"], how="left")
    b["deploy"] = b.grp + b.given_line.astype(int).astype(str) + "_pp" + b.given_pp.astype(int).astype(str)
    types = {"deployment (F/D x line x PP unit)": b.deploy}
    for c in ("pp_rel", "g_frac", "en_share", "tilt"):
        if c in b:
            q = b.groupby("grp")[c].transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
            types[c] = (b.grp + "_q" + q.astype(str))
    seasons = sorted(b.season.unique())
    rows = []
    for kind, k in PROPS:
        y = (b[YCOL[kind]] >= k).to_numpy(float)
        p = b[f"p_{kind}_{k}"].to_numpy(float)
        res = {"prop": f"{k}+ {kind}", "raw": 0.0, "global": 0.0, **{t: 0.0 for t in types}}
        per = {t: [] for t in types}
        for s in seasons:
            te = (b.season == s).to_numpy()
            tr = ~te
            base = ll(y[te], p[te])
            res["raw"] += base / len(seasons)
            pg_ = recal(y, p, None, tr, te)
            lg = ll(y[te], pg_)
            res["global"] += lg / len(seasons)
            for t, g in types.items():
                pt = recal(y, p, g.to_numpy(), tr, te)
                v = ll(y[te], pt)
                res[t] += v / len(seasons)
                per[t].append(100 * (lg - v) / lg)
        r = {"prop": res["prop"], "LL raw x1000": 1000 * res["raw"],
             "global vs raw %": 100 * (res["raw"] - res["global"]) / res["raw"]}
        for t in types:
            r[f"{t} vs global %"] = 100 * (res["global"] - res[t]) / res["global"]
            r[f"{t} by season"] = " ".join(f"{x:+.2f}" for x in per[t])
        rows.append(r)
    out = pd.DataFrame(rows).set_index("prop")
    print("Out-of-sample log-loss gain from recalibrating BY PLAYER TYPE vs one global map")
    print("(leave-one-season-out over 2022-23..2024-25; + = better; 'by season' = each held-out season)\n")
    print(out[["LL raw x1000", "global vs raw %"]].round(3).to_string(), "\n")
    for t in types:
        print(f"{t}:")
        print(out[[f"{t} vs global %", f"{t} by season"]].round(3).to_string(), "\n")
    # descriptive: actual / model by type quartile for the main props
    for t in [t for t in types if t != "deployment (F/D x line x PP unit)"]:
        g = b.groupby(types[t])
        tab = pd.DataFrame({"n": g.size()})
        for kind, k in (("pts", 1), ("pts", 2), ("g", 1), ("sog", 3), ("ppp", 1)):
            tab[f"{k}+ {kind} act/model"] = g.apply(lambda d: (d[YCOL[kind]] >= k).mean() / d[f"p_{kind}_{k}"].mean())
        tab["mean pts act/model"] = g.points.sum() / g.pts_hat.sum()
        print(f"actual / model by {t} quartile (q0 = lowest):")
        print(tab.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
