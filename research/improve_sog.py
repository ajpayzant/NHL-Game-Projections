"""What could still improve shots on goal?  python -m research.improve_sog

On the walk-forward backtest (2023-26, regular season), each idea is a correction on top of the
current projection, fitted on two seasons and scored on the third (Poisson deviance, lower is
better; corr = correlation with actual SOG):
  1. perfect ice time       the projection rescaled by actual / projected TOI (an upper bound:
                            how much better lineup and TOI information could make shots)
  2. tonight's real lineup  the backtest run with the night's actual line slots
  3. game script            log(own / opponent projected goals): do projected underdogs shoot more?
  4. schedule adjustment    the opponent's shot suppression credited for who it has played
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import research.team_shots_hl as T


def dev(y, mu):
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-6, None)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0) - (y - mu))))


cols = ["game_id", "season", "game_type", "team", "opp", "player", "toi", "toi_hat", "sog", "sog_hat", "g_hat"]
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet", columns=cols)
bt = pd.read_parquet(C.DATA / "backtest" / "backtest_tonight.parquet", columns=["game_id", "player", "sog_hat"])
b = b[(b.game_type == 2) & b.toi.gt(0) & b.toi_hat.gt(0)].merge(bt.rename(columns={"sog_hat": "sog_tonight"}),
                                                                  on=["game_id", "player"], how="left")
b["team"], b["opp"] = b.team.astype(str), b.opp.astype(str)
lam = b.groupby(["game_id", "team"]).g_hat.sum()
b["script"] = np.log(lam.reindex(pd.MultiIndex.from_arrays([b.game_id, b.team])).to_numpy()
                     / lam.reindex(pd.MultiIndex.from_arrays([b.game_id, b.opp])).to_numpy())

# opponent's raw vs schedule-adjusted EV shot suppression, pregame
sup_a, _ = T.adjusted(20, 10)
raw = T.rating("sa_ev", 20, 10).to_numpy()
r = pd.DataFrame({"game_id": T.tg.game_id, "opp": T.tg.team, "adj": np.log(sup_a / raw)})
b = b.merge(r, on=["game_id", "opp"], how="left").fillna({"adj": 0.0})

y = b.sog.to_numpy(float)
print(f"{len(b):,} skater-games")
print(f"{'':34s}{'deviance':>9s}{'corr':>8s}")
print(f"{'current projection':34s}{dev(y, b.sog_hat):9.4f}{np.corrcoef(y, b.sog_hat)[0, 1]:8.4f}")
perfect = b.sog_hat * (b.toi / 60) / b.toi_hat
print(f"{'1. perfect ice time (upper bound)':34s}{dev(y, perfect):9.4f}{np.corrcoef(y, perfect)[0, 1]:8.4f}")
k = b.sog_tonight.notna()
print(f"{'2. tonight real lineup':34s}{dev(y[k], b.sog_tonight[k]):9.4f}{np.corrcoef(y[k], b.sog_tonight[k])[0, 1]:8.4f}"
      f"   (current on same rows {dev(y[k], b.sog_hat[k]):.4f})")

for name, feats in (("3. game script", ["script"]), ("4. schedule adjustment", ["adj"]), ("3 + 4 together", ["script", "adj"])):
    pred = np.empty(len(b))
    coefs = []
    for s in (2023, 2024, 2025):
        tr, te = (b.season != s).to_numpy(), (b.season == s).to_numpy()
        X = sm.add_constant(b[feats])
        m = sm.GLM(y[tr], X[tr], family=sm.families.Poisson(), offset=np.log(b.sog_hat[tr])).fit()
        pred[te] = b.sog_hat[te] * np.exp(X[te].to_numpy() @ m.params.to_numpy())
        coefs.append(m.params.drop("const").round(3).to_dict())
    print(f"{name:34s}{dev(y, pred):9.4f}{np.corrcoef(y, pred)[0, 1]:8.4f}   coefs by held-out season: {coefs}")
