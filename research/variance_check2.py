"""Are the matchup swings the right size? python -m research.variance_check2 (appends to variance_check_out.txt)

For each test season (fit on earlier seasons only), split every projection into its parts:
    matchup   the product of the opponent / home / rink / back-to-back / goalie multipliers
    ice time  the projected TOI against the player's own average projected TOI that season
Then a Poisson regression of the result on log(projection) as an offset plus the centred log of
each part (centred within player-season, so the player's level and the season's learning drop out):
    coefficient 0   the part is sized right
    above 0         results move MORE than projected: the model should swing more on it
    below 0         it swings too much
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import backtest as B
import model

OUT = Path(__file__).with_name("variance_check_out.txt")
CACHE = Path(__file__).parent / "_cache" / "ft_last.parquet"
f = pd.read_parquet(CACHE) if CACHE.exists() else B.feature_table("last")
MATCHUP = {"sog": ["opponent shot suppression", "rink scorer", "home ice", "own back-to-back", "opponent back-to-back"],
           "g": ["opposing goalie", "home ice"],
           "a": ["opponent goal suppression", "opposing goalie", "home ice", "linemates"],
           "ppp": ["opponent penalty kill", "opposing goalie", "home ice"]}
Y = {"sog": ("sog", "sog_hat"), "g": ("goals", "g_hat"), "a": ("assists", "a_hat"), "ppp": ("ppp", "ppp_hat")}
lines = ["\n\n4. MATCHUP AND ICE-TIME SWINGS, sized right? (coefficient 0 = right, + = should swing more, - = less)"]
rows = []
for yr in (2023, 2024, 2025):
    co = model.fit(f[f.season.between(B.FIRST_TRAIN, yr - 1)])
    d = f[(f.season == yr) & (f.toi > 0) & (f.game_type == 2) & f.gp_16.gt(0)].copy()
    p = model.predict(d, co)
    mult = model.multipliers(d, p, co)
    for kind, (yc, hat) in Y.items():
        m = np.log(mult[kind][MATCHUP[kind]].prod(axis=1).clip(1e-3))
        x = pd.DataFrame({"y": d[yc].to_numpy(float), "mu": p[hat].clip(1e-4).to_numpy(), "m": m.to_numpy(),
                          "t": np.log(p.toi_hat.clip(1)).to_numpy(), "key": (d.player.astype(str) + "_" + str(yr)).to_numpy()})
        n = x.groupby("key").y.transform("size")
        x = x[n >= 20]
        for c in ("m", "t"):
            x[c] = x[c] - x.groupby("key")[c].transform("mean")
        X = sm.add_constant(x[["m", "t"]])
        r = sm.GLM(x.y, X, family=sm.families.Poisson(), offset=np.log(x.mu)).fit()
        rows.append({"season": yr, "stat": yc, "matchup swing sd %": 100 * x.m.std(), "matchup coef": r.params.m,
                     "matchup se": r.bse.m, "TOI swing sd %": 100 * x.t.std(), "TOI coef": r.params.t, "TOI se": r.bse.t})
    print(yr, flush=True)
t = pd.DataFrame(rows)
lines.append(t.round(3).to_string(index=False))
pool = t.groupby("stat").apply(lambda g: pd.Series({
    "matchup coef": np.average(g["matchup coef"], weights=1 / g["matchup se"] ** 2), "matchup se": np.sqrt(1 / np.sum(1 / g["matchup se"] ** 2)),
    "TOI coef": np.average(g["TOI coef"], weights=1 / g["TOI se"] ** 2), "TOI se": np.sqrt(1 / np.sum(1 / g["TOI se"] ** 2))}))
lines.append("\n   pooled 2023-26:\n" + pool.round(3).to_string())
lines.append("   reading: a matchup coef of +0.3 would mean results move 1.3x the projected matchup swing.")
print("\n".join(lines))
with open(OUT, "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
