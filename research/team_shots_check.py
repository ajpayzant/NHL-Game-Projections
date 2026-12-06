"""Sanity checks on the schedule-adjusted shot ratings: scale, correlation, per-season."""
import numpy as np
import pandas as pd
from research.team_shots_hl import tg, y, test, early, rating, adjusted, dev

sup_a, og = adjusted(20, 10)
supp, gen = rating("sa_ev", 20, 10), rating("sf_ev", 20, 10)
gen_opp = tg[["game_id", "opp"]].merge(pd.DataFrame({"game_id": tg.game_id, "opp": tg.team, "g": gen}),
                                       on=["game_id", "opp"], how="left").g.to_numpy()
base = (tg.env * tg.ev_secs).to_numpy()
mus = {"team only (as now)": base * supp.to_numpy(), "raw team x opp": base * supp.to_numpy() * gen_opp,
       "adjusted team x opp": base * sup_a * og}
for name, mu in mus.items():
    # also rescale each to the training-free mean, to show the gain is not a level effect
    r = y[test].mean() / mu[test].mean()
    print(f"{name:22s} mean ratio {r:.3f} | corr {np.corrcoef(mu[test], y[test])[0, 1]:.4f} | "
          f"MAE {np.mean(np.abs(mu[test] - y[test])):.3f} | dev rescaled {dev(y[test], mu[test] * r):.4f}")
    print("    by season: " + "  ".join(
        f"{s}: {np.corrcoef(mu[k], y[k])[0, 1]:.3f}" for s in (2022, 2023, 2024, 2025)
        for k in [((tg.season == s).to_numpy())]))
