"""Follow-ups to game_accuracy: per-season baselines, compression slopes, early-season accuracy."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import markets
from research.game_accuracy import ll, team_ratings, design

tg = pd.read_parquet(C.LAKE / "team_games.parquet")
tg = team_ratings(tg[tg.season >= 2018])
opp = tg[["game_id", "team", "r_goals_against", "r_xga"]].rename(
    columns={"team": "opp", "r_goals_against": "o_r_goals_against", "r_xga": "o_r_xga"})
tg = tg.merge(opp, on=["game_id", "opp"])
tg["gp"] = tg.sort_values("date").groupby(["team", "season"]).cumcount()
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet", columns=["game_id", "team", "g_hat"])
lam = b.groupby(["game_id", "team"]).g_hat.sum().rename("lam").reset_index()
d = tg.merge(lam, on=["game_id", "team"])
for s in (2023, 2024, 2025):
    tr = tg[(tg.season < s) & (tg.season >= 2019)]
    m = sm.GLM(tr.goals, design(tr, False), family=sm.families.Poisson()).fit()
    k = d.season == s
    d.loc[k, "lam_team"] = m.predict(design(d[k], False))

# compression: slope of actual on projected (1 = right spread, >1 = projections too flat)
x = np.log(d.lam)
m = sm.GLM(d.goals, sm.add_constant(x), family=sm.families.Poisson()).fit()
print(f"team goals ~ log(player sum): slope {m.params.iloc[1]:.3f} (se {m.bse.iloc[1]:.3f})")
h = d[d.is_home].set_index("game_id"); a = d[~d.is_home].set_index("game_id")
g = h[["season", "game_type", "goals", "gp", "lam", "lam_team"]].join(a[["goals", "gp", "lam", "lam_team"]], rsuffix="_a").dropna()
gap = g.lam - g.lam_a
mar = g.goals - g.goals_a
ols = sm.OLS(mar, sm.add_constant(gap)).fit()
print(f"goal margin ~ projected gap: slope {ols.params.iloc[1]:.3f} (se {ols.bse.iloc[1]:.3f}), "
      f"intercept {ols.params.iloc[0]:+.3f}")
lg = sm.Logit((mar > 0).astype(float), sm.add_constant(np.log(g.lam / g.lam_a))).fit(disp=0)
print(f"home win ~ log(lam ratio): slope {lg.params.iloc[1]:.3f} (se {lg.bse.iloc[1]:.3f}), intercept {lg.params.iloc[0]:+.3f}")

P = markets.game_probs(g.lam.to_numpy(), g.lam_a.to_numpy())
T = markets.game_probs(g.lam_team.to_numpy(), g.lam_team_a.to_numpy(), stretch=1.0)
hw = (mar > 0).to_numpy()
print("\nby season: app vs team-only ratings vs home-always")
for s in (2023, 2024, 2025):
    k = (g.season == s).to_numpy()
    hr = hw[k].mean()
    print(f"  {s}: home won {hr:.3f} | app acc {np.mean((P['home_win'][k] >= .5) == hw[k]):.3f} ll {ll(P['home_win'][k], hw[k]):.4f}"
          f" | team acc {np.mean((T['home_win'][k] >= .5) == hw[k]):.3f} ll {ll(T['home_win'][k], hw[k]):.4f}"
          f" | SD gap {np.std(gap[k]):.3f}")
print("\nby games into the season (the fewer of the two teams):")
gp = np.minimum(g.gp, g.gp_a).to_numpy()
for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 90)):
    k = (gp >= lo) & (gp < hi)
    print(f"  games {lo:2d}-{hi:2d}: n {k.sum():4d} | app acc {np.mean((P['home_win'][k] >= .5) == hw[k]):.3f} ll {ll(P['home_win'][k], hw[k]):.4f}"
          f" | team acc {np.mean((T['home_win'][k] >= .5) == hw[k]):.3f} ll {ll(T['home_win'][k], hw[k]):.4f}"
          f" | total MAE {np.mean(np.abs(P['exp_total'][k] - (g.goals + g.goals_a).to_numpy()[k])):.3f}")
tot = (g.goals + g.goals_a).to_numpy()
print(f"\ntotal ~ projected total slope: {sm.OLS(tot, sm.add_constant(P['exp_total'])).fit().params[1]:.3f}")
for s in (2023, 2024, 2025):
    k = (g.season == s).to_numpy()
    print(f"  {s}: projected total {P['exp_total'][k].mean():.2f} actual {tot[k].mean():.2f}")
