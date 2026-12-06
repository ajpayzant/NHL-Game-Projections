"""Multi-horizon blend: can the model gain by weighting several history windows itself?
python -m research.history_weights_blend  (appends to research/history_weights_out.txt)

For each test season (model fitted on FIRST_TRAIN..yr-1), every player-game gets his pregame rates
per minute (SOG, goals, assists, points) over several windows: EW half-life 10, 40 and 160 games,
this season only, and career. Each is shrunk toward the model's own per-minute rate with K minutes
(so a short window cannot run wild), then enters a residual Poisson GLM on top of the model:
    y ~ offset(log model mean) + sum_h b_h * log(rate_h / model rate)
    [+ the season-to-date term times w = games this season / (games + 20)]
fitted on the model's own predictions for the two training seasons before the test season, then
scored on the test season. Deviance change vs the model alone; b_h show the weights it wants.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import backtest as B
import config as C
import model

OUT = Path(__file__).with_name("history_weights_out.txt")
K = 60.0          # minutes of the model's own rate added to each window
WINDOWS = ("ew10", "ew40", "ew160", "season", "career")
STATS = {"sog": "sog_hat", "goals": "g_hat", "assists": "a_hat", "points": "pts_hat"}

pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "date", "season", "player", "toi", "sog", "goals",
                                                               "assists", "points"])
pg = pg[pg.toi > 0].sort_values(["date", "game_id"]).reset_index(drop=True)
pg["mins"] = pg.toi / 60
g = pg.groupby("player")
w = {}
for y in ["mins"] + list(STATS):
    for hl in (10, 40, 160):   # EW sums of earlier games (mean / alpha), so K minutes is on the same scale
        alpha = 1 - 0.5 ** (1 / hl)
        w[f"{y}_ew{hl}"] = g[y].transform(lambda s, a=alpha: s.shift(1).fillna(0).ewm(alpha=a, adjust=False).mean() / a)
    w[f"{y}_career"] = g[y].transform(lambda s: s.shift(1).fillna(0).cumsum())
    w[f"{y}_season"] = pg.groupby(["player", "season"])[y].transform(lambda s: s.shift(1).fillna(0).cumsum())
W = pd.DataFrame(w).assign(game_id=pg.game_id, player=pg.player)
W["gp_season"] = pg.groupby(["player", "season"]).cumcount()
lines = ["\n\n=== MULTI-HORIZON BLEND (residual GLM on the current model; deviance change on test seasons, %) ==="]

f = B.feature_table("last")
res, coefs = [], []
for yr in (2023, 2024, 2025, 2026):
    co = model.fit(f[f.season.between(B.FIRST_TRAIN, yr - 1)])
    sets = {}
    for part, d in (("train", f[f.season.between(yr - 2, yr - 1) & (f.toi > 0) & (f.game_type == 2) & f.gp_16.gt(0)]),
                    ("test", f[(f.season == yr) & (f.toi > 0) & (f.game_type == 2) & f.gp_16.gt(0)])):
        p = model.predict(d, co)
        x = d[["game_id", "player"] + list(STATS)].reset_index(drop=True).assign(
            **{h: p[h].to_numpy() for h in STATS.values()}, toi_hat=p.toi_hat.to_numpy())
        sets[part] = x.merge(W, on=["game_id", "player"], how="left")
    for stat, hat in STATS.items():
        X = {}
        for part, x in sets.items():
            rate = (x[hat] / x.toi_hat.clip(1)).to_numpy()     # the model's per-minute rate tonight
            cols = {}
            for h in WINDOWS:
                n, m_ = x[f"{stat}_{h}"].fillna(0).to_numpy(), x[f"mins_{h}"].fillna(0).to_numpy()
                cols[h] = np.log(((n + K * rate) / (m_ + K)) / np.clip(rate, 1e-6, None))
            ws = (x.gp_season.fillna(0) / (x.gp_season.fillna(0) + 20)).to_numpy()
            cols["season_x_w"] = cols["season"] * ws
            X[part] = pd.DataFrame(cols)
        tr, te = sets["train"], sets["test"]
        dev0 = B.pois_dev(te[stat], te[hat])
        for lab, cs in [(h, [h]) for h in WINDOWS] + [("season x games-played weight", ["season_x_w"]), ("all windows", list(WINDOWS)),
                                                      ("all + season weight", list(WINDOWS) + ["season_x_w"])]:
            Xtr, Xte = sm.add_constant(X["train"][cs]), sm.add_constant(X["test"][cs], has_constant="add")
            m = sm.GLM(tr[stat].to_numpy(float), Xtr, family=sm.families.Poisson(), offset=np.log(tr[hat].clip(1e-4))).fit()
            mu = te[hat].to_numpy() * np.exp(Xte.to_numpy() @ m.params.to_numpy())
            res.append({"season": yr, "stat": stat, "terms": lab, "dev_change_%": 100 * (B.pois_dev(te[stat], mu) / dev0 - 1)})
            if lab == "all + season weight":
                coefs.append({"season": yr, "stat": stat, **{k: round(v, 3) for k, v in m.params.items()}})
        # constant-only refit as the noise reference
        Xc_tr = np.ones((len(tr), 1)); m = sm.GLM(tr[stat].to_numpy(float), Xc_tr, family=sm.families.Poisson(),
                                                    offset=np.log(tr[hat].clip(1e-4))).fit()
        mu = te[hat].to_numpy() * np.exp(m.params[0])
        res.append({"season": yr, "stat": stat, "terms": "constant only (reference)", "dev_change_%": 100 * (B.pois_dev(te[stat], mu) / dev0 - 1)})
    print(yr, flush=True)
r = pd.DataFrame(res)
t = r.pivot_table(index=["stat", "terms"], columns="season", values="dev_change_%")
t["pooled"] = t.mean(axis=1)
t["seasons better"] = (t[[2023, 2024, 2025, 2026]] < 0).sum(axis=1)
pd.set_option("display.width", 220)
lines.append(t.round(3).to_string())
lines.append("\ncoefficients of the full blend (log-ratio terms; 0 = the window adds nothing beyond the model):")
lines.append(pd.DataFrame(coefs).to_string(index=False))
print("\n".join(lines))
with open(OUT, "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
