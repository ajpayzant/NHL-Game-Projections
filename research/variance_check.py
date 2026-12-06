"""Is the model better than a simple weighted average, and do its game-to-game swings have the
right size? python -m research.variance_check -> research/variance_check_out.txt

Walk-forward projections: data/backtest/backtest_last.parquet (2023-26, last game's lines; it also
carries the season-to-date and last-10 averages). The weighted average is each player's per-game
stat, exponentially weighted over every earlier game (across seasons), half-life tuned per stat on
2023-24 and scored on all seasons.

Within-player check: for each player, the projection's deviation from his own average projection
that season, and the result's deviation from his own average result. The slope of result-deviation
on projection-deviation says whether the swings are right-sized: 1.0 = right, above 1 = the model
should swing more, below 1 = it swings too much. Also the share of the within-player variation in
results that the swings explain, against the most any projection could (the Poisson noise floor).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as B
import config as C

OUT = Path(__file__).with_name("variance_check_out.txt")
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


STATS = [("toi", "toi_hat", "s2d_toi_min", "l10_toi_min"), ("sog", "sog_hat", "s2d_sog", "l10_sog"),
         ("goals", "g_hat", "s2d_goals", "l10_goals"), ("assists", "a_hat", "s2d_assists", "l10_assists"),
         ("points", "pts_hat", "s2d_points", "l10_points"), ("ppp", "ppp_hat", "s2d_ppp", "l10_ppp")]
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
b = b[b.game_type == 2].copy()
b["toi_min"] = b.toi / 60

# exponentially weighted per-game average from player_games (pregame: earlier games only)
pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "date", "player", "game_type", "toi", "sog", "goals",
                                                               "assists", "points", "g_pp", "a_pp"])
pg = pg[pg.toi > 0].sort_values(["date", "game_id"]).reset_index(drop=True)
pg["ppp"] = pg.g_pp + pg.a_pp
pg["toi_min"] = pg.toi / 60
HLS = (5, 10, 20, 40, 80)
ew = {}
for col in ("toi_min", "sog", "goals", "assists", "points", "ppp"):
    g = pg.groupby("player")[col]
    for hl in HLS:
        ew[(col, hl)] = g.transform(lambda s, hl=hl: s.shift(1).ewm(halflife=hl, min_periods=1).mean())
E = pd.DataFrame({f"ew_{c}_{h}": v for (c, h), v in ew.items()}).assign(game_id=pg.game_id, player=pg.player)
b = b.merge(E, on=["game_id", "player"], how="left")


def ycol(y):
    return "toi_min" if y == "toi" else y


def score(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    m = np.isfinite(mu)
    return B.pois_dev(y[m], np.clip(mu[m], 1e-3, None)), np.abs(y[m] - mu[m]).mean()


say("1. MODEL vs WEIGHTED AVERAGES, walk-forward 2023-26 regular season (players with an EW history)")
rows, best_hl = [], {}
for y, hat, s2d, l10 in STATS:
    yc = ycol(y)
    t = b[b.season == 2023]
    best_hl[y] = min(HLS, key=lambda h: score(t[yc], t[f"ew_{yc}_{h}"])[1 if y == "toi" else 0])
    d = b[b[f"ew_{yc}_{best_hl[y]}"].notna()]
    r = {"stat": y, "EW half-life": best_hl[y]}
    for lab, col in (("model", hat), (f"weighted avg", f"ew_{yc}_{best_hl[y]}"), ("season-to-date", s2d), ("last 10", l10)):
        dev, mae = score(d[yc], d[col])
        r[f"{lab} {'MAE' if y == 'toi' else 'dev'}"] = mae if y == "toi" else dev
    base = r[f"weighted avg {'MAE' if y == 'toi' else 'dev'}"]
    r["model better by"] = f"{100 * (1 - r[f'model {chr(77) + chr(65) + chr(69) if y == chr(116) + chr(111) + chr(105) else chr(100) + chr(101) + chr(118)}'] / base):.1f}%"
    rows.append(r)
say(pd.DataFrame(rows).round(4).to_string(index=False))

# how much of the beatable error does the model capture? deviance of a perfect-mean (Poisson floor)
say("\n   share of the reachable gain: (weighted avg - model) / (weighted avg - noise floor),")
say("   noise floor = the deviance a perfect Poisson mean would still have (simulated from the model's mean)")
rng = np.random.default_rng(1)
for y, hat, *_ in STATS[1:]:
    yc = ycol(y)
    d = b[b[f"ew_{yc}_{best_hl[y]}"].notna()]
    mu = d[hat].to_numpy()
    floor = np.mean([B.pois_dev(rng.poisson(mu), mu) for _ in range(3)])
    dm, de = B.pois_dev(d[yc], d[hat]), B.pois_dev(d[yc], d[f"ew_{yc}_{best_hl[y]}"].clip(1e-3))
    say(f"   {y:8s} weighted avg {de:.4f}  model {dm:.4f}  floor {floor:.4f}  -> model gets {100 * (de - dm) / (de - floor):.0f}% of the reachable gain")

say("\n2. GAME-TO-GAME SWINGS (within each player-season, players with 20+ games)")
rows = []
for y, hat, *_ in STATS:
    yc = ycol(y)
    d = b[["player", "season", yc, hat, f"ew_{yc}_{best_hl[y]}"]].dropna()
    n = d.groupby(["player", "season"])[yc].transform("size")
    d = d[n >= 20]
    grp = d.groupby(["player", "season"])
    dp = d[hat] - grp[hat].transform("mean")             # projection's swing
    da = d[yc] - grp[yc].transform("mean")               # result's swing
    de = d[f"ew_{yc}_{best_hl[y]}"] - grp[f"ew_{yc}_{best_hl[y]}"].transform("mean")
    slope = float(np.sum(dp * da) / np.sum(dp * dp))
    slope_ew = float(np.sum(de * da) / np.sum(de * de))
    rel_sd = (dp.std() / d[hat].mean())
    rel_sd_ew = (de.std() / d[hat].mean())
    # within-player variance of results explained by the swings, vs what is explainable at all
    explained = 1 - np.var(da - dp) / np.var(da)
    noise = d[hat].mean() if y != "toi" else np.nan   # Poisson: var = mean
    explainable = (1 - noise / np.var(da)) if y != "toi" else np.nan
    rows.append({"stat": y, "proj swing sd (% of mean)": 100 * rel_sd, "weighted avg swing sd": 100 * rel_sd_ew,
                 "slope (1 = right size)": slope, "weighted avg slope": slope_ew,
                 "within-player var explained %": 100 * explained,
                 "max explainable % (non-Poisson part)": 100 * explainable if np.isfinite(explainable) else np.nan})
say(pd.DataFrame(rows).round(3).to_string(index=False))
say("   slope = how far results move per unit of projected move inside a player's season. TOI's explainable")
say("   share has no Poisson floor and is not shown.")

say("\n3. DO THE SWINGS PAY? games where a player's projection is well above / below his own season norm")
for y, hat, *_ in STATS[1:]:
    yc = ycol(y)
    d = b[["player", "season", yc, hat]].dropna()
    n = d.groupby(["player", "season"])[yc].transform("size")
    d = d[n >= 20].copy()
    grp = d.groupby(["player", "season"])
    d["rel"] = d[hat] / grp[hat].transform("mean")
    d["bucket"] = pd.cut(d.rel, [0, .85, .95, 1.05, 1.15, 9], labels=["15%+ below", "5-15% below", "within 5%", "5-15% above", "15%+ above"])
    t = d.groupby("bucket", observed=True).apply(lambda x: pd.Series({
        "share": len(x) / len(d), "proj vs norm": x[hat].sum() / (x[hat] / x.rel).sum(),
        "actual vs norm": x[yc].sum() / (x[hat] / x.rel * (grp[yc].transform("mean") / grp[hat].transform("mean")).loc[x.index]).sum()}))
    say(f"   {y}:\n" + t.round(3).to_string())
OUT.write_text("\n".join(log), encoding="utf-8")
