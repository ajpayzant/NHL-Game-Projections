"""Out-of-sample test of two fixes: shrink projected totals toward the league mean, and the
margin stretch. Fit on 2023-24, test on 2024-25 + 2025-26 (and the reverse folds)."""
import numpy as np
import pandas as pd

import config as C
import markets
from research.game_accuracy import ll

tg = pd.read_parquet(C.LAKE / "team_games.parquet")
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet", columns=["game_id", "team", "g_hat"])
lam = b.groupby(["game_id", "team"]).g_hat.sum().rename("lam").reset_index()
d = tg.merge(lam, on=["game_id", "team"])
h = d[d.is_home].set_index("game_id"); a = d[~d.is_home].set_index("game_id")
g = h[["season", "goals", "lam"]].join(a[["goals", "lam"]], rsuffix="_a").dropna()


def adjust(g, shrink, ref):
    """Scale the total toward the reference (training) mean total, keep the home share."""
    tot = g.lam + g.lam_a
    new = ref + shrink * (tot - ref)
    f = new / tot
    return (g.lam * f).to_numpy(), (g.lam_a * f).to_numpy()


def metrics(g, lh, la, stretch):
    P = markets.game_probs(lh, la, stretch=stretch)
    hw = (g.goals > g.goals_a).to_numpy()
    tot = (g.goals + g.goals_a).to_numpy()
    mar = (g.goals - g.goals_a).to_numpy()
    fav = lh >= la
    cov = np.where(fav, mar >= 2, mar <= -2)
    pc = np.where(fav, P["home_m15"], P["away_m15"])
    return {"win ll": ll(P["home_win"], hw), "o5.5 ll": ll(P["over"][5.5], tot > 5.5),
            "o6.5 ll": ll(P["over"][6.5], tot > 6.5), "total MAE": np.mean(np.abs(P["exp_total"] - tot)),
            "-1.5 ll": ll(pc, cov)}


rows = []
for test in (2023, 2024, 2025):
    tr, te = g[g.season != test], g[g.season == test]
    ref = (tr.goals + tr.goals_a).mean()
    # pick the shrink and stretch on the training seasons only
    best = None
    for sh in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        for stv in (1.0, 1.2, 1.4, 1.6):
            lh, la = adjust(tr, sh, ref)
            m = metrics(tr, lh, la, stv)
            sc = m["win ll"] + m["o5.5 ll"] + m["o6.5 ll"] + m["-1.5 ll"]
            if best is None or sc < best[0]:
                best = (sc, sh, stv)
    _, sh, stv = best
    cur = metrics(te, te.lam.to_numpy(), te.lam_a.to_numpy(), 1.4)
    lh, la = adjust(te, sh, ref)
    new = metrics(te, lh, la, stv)
    rows.append({"test season": test, "chosen shrink": sh, "chosen stretch": stv,
                 **{f"now {k}": v for k, v in cur.items()}, **{f"fixed {k}": v for k, v in new.items()}})
R = pd.DataFrame(rows).set_index("test season")
pd.set_option("display.width", 250)
print(R.T.round(4).to_string())
