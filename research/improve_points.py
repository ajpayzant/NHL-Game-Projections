"""Why do points / assists / goals props show no edge, and what would fix it?
python -m research.improve_points   (needs data/odds_hist/bets.parquet from research.market_edges)

On the 2025-26 prop sample at the close, four versions of the model's probability:
    current          the backtest as is (last game's lineups)
    tonight lineup   the backtest run with the night's actual lines and PP units
    market anchor    each player's mean scaled by (books' implied team goals / our team goals),
                     the implied team goals solved from the books' moneyline + total
    both             tonight lineup + market anchor
Scored by log loss on the over side, and by betting every side with edge >= 5% / 8% at the
best price. Then the current model's misses by player tier and PP role.
"""
import numpy as np
import pandas as pd
from scipy import optimize

import config as C
import markets
import model
from research.market_hist import OUT
from research.oddsutil import dec, ll

A = pd.read_parquet(OUT / "bets.parquet")
co = model.load()
alpha = co["alpha"]
STAT = {"PTS": ("pts_hat", "pts", "points"), "A": ("a_hat", "a", "assists"), "G": ("g_hat", "g", "goals")}

b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
bt = pd.read_parquet(C.DATA / "backtest" / "backtest_tonight.parquet",
                     columns=["game_id", "player", "pts_hat", "a_hat", "g_hat"]).rename(
    columns={"pts_hat": "pts_t", "a_hat": "a_t", "g_hat": "g_t"})
b = b.merge(bt, on=["game_id", "player"], how="left")
b["team"] = b.team.astype(str)
lam = b.groupby(["game_id", "team"]).g_hat.sum()

# ---- the books' implied team goals for each game, from the closing moneyline and total
gl = A[(A.snap == "close") & A.kind.isin(["Moneyline", "Total"])]
tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "is_home"])
home = tg[tg.is_home].set_index("game_id").team.astype(str)
away = tg[~tg.is_home].set_index("game_id").team.astype(str)
mk_team = {}
for gid, g in gl.groupby("game_id"):
    ml = g[(g.kind == "Moneyline")]
    tot = g[(g.kind == "Total") & (g.name == "Over")]
    if ml.empty or tot.empty or gid not in home.index:
        continue
    # the moneyline row for the home side: its p_mkt; the main total: the most common point
    hn = ml.sort_values("p_mkt")
    lh0, la0 = lam.get((gid, home[gid]), 3.0), lam.get((gid, away[gid]), 3.0)
    side_home = ml[ml.side.isin(["Favourite", "Underdog"])]
    # which moneyline row is the home team? the model's own home-win probability decides the match
    F0 = markets.game_probs(np.array([lh0]), np.array([la0]))["home_win"][0]
    ph_rows = side_home.p_model.to_numpy()
    i_home = int(np.argmin(np.abs(ph_rows - F0)))
    p_home = side_home.p_mkt.to_numpy()[i_home]
    t = tot.groupby("point").size().idxmax()
    p_over = tot[tot.point == t].p_mkt.mean()

    def resid(x):
        lh, la = np.exp(x)
        F = markets.final_scores(np.array([lh]), np.array([la]))[0]
        mm = np.arange(F.shape[0])
        return [F[mm[:, None] - mm[None, :] > 0].sum() - p_home, F[mm[:, None] + mm[None, :] > t].sum() - p_over]

    sol = optimize.least_squares(resid, np.log([lh0, la0]), bounds=(np.log(0.5), np.log(8)))
    mk_team[(gid, home[gid])], mk_team[(gid, away[gid])] = np.exp(sol.x)
print(f"books' implied team goals solved for {len(mk_team) // 2} games")

P = A[(A.snap == "close") & A.kind.isin(list(STAT))].copy()
P = P.merge(b[["game_id", "player", "team", "pts_hat", "a_hat", "g_hat", "pts_t", "a_t", "g_t", "given_pp",
               "given_line", "grp", "toi_hat"]].rename(columns={"player": "pid"}), on=["game_id", "pid"], how="left")
P = P.dropna(subset=["pts_hat"])
P["anchor"] = [mk_team.get((g, t), np.nan) / lam.get((g, t), np.nan) for g, t in zip(P.game_id, P.team)]
P = P.dropna(subset=["anchor"])
print(f"{len(P):,} prop sides at the close ({P.kind.value_counts().to_dict()}); median anchor {P.anchor.median():.3f}, "
      f"IQR {P.anchor.quantile(.25):.3f}-{P.anchor.quantile(.75):.3f}")


def prob(r_mean: np.ndarray, kind: np.ndarray, point: np.ndarray, over: np.ndarray) -> np.ndarray:
    out = np.empty(len(r_mean))
    for k in STAT:
        m = kind == k
        po = model.prob_at_least(r_mean[m], alpha[STAT[k][1]], (np.floor(point[m]) + 1).astype(int))
        out[m] = np.where(over[m], po, 1 - po)
    return out


over = (P.name == "Over").to_numpy()
kind, point = P.kind.to_numpy(), P.point.to_numpy(float)
mean_now = np.select([kind == k for k in STAT], [P[STAT[k][0]] for k in STAT])
mean_ton = np.select([kind == k for k in STAT], [P[STAT[k][0][0] + "_t" if k != "PTS" else "pts_t"] for k in STAT])
mean_ton = np.where(np.isfinite(mean_ton), mean_ton, mean_now)
V = {"current": mean_now, "tonight lineup": mean_ton, "market anchor": mean_now * P.anchor.to_numpy(),
     "half anchor": mean_now * np.sqrt(P.anchor.to_numpy()), "both": mean_ton * P.anchor.to_numpy()}
y = P.won.to_numpy()
dec_ = P.best.map(dec).to_numpy()
pd.set_option("display.width", 250)
rows = []
for name, mu in V.items():
    p = prob(mu, kind, point, over)
    for k in list(STAT) + ["ALL"]:
        m = (kind == k) if k != "ALL" else np.ones(len(P), bool)
        e = p - P.p_mkt.to_numpy()
        r = {"version": name, "stat": k, "log loss (over side)": ll(p[m & over], y[m & over]),
             "books": ll(P.p_mkt.to_numpy()[m & over], y[m & over])}
        for th in (0.05, 0.08):
            sel = m & (e >= th)
            pnl = np.where(y[sel] == 1, dec_[sel] - 1, -1)
            r[f"bets e>={th:.0%}"] = int(sel.sum())
            r[f"ROI e>={th:.0%}"] = pnl.mean() if sel.sum() else np.nan
        rows.append(r)
print(pd.DataFrame(rows).round(4).to_string(index=False))

# ---- where the current model misses: bias = actual - predicted, on the over side
P["p_now"] = prob(mean_now, kind, point, over)
o = P[over].copy()
o["tier"] = pd.qcut(o.pts_hat, [0, .5, .8, .95, 1], labels=["depth (bottom 50%)", "middle", "top 20%", "stars (top 5%)"])
o["pp"] = np.where(o.given_pp == 1, "PP1", np.where(o.given_pp == 2, "PP2", "no PP"))
for col in ("tier", "pp"):
    t = o.groupby([col, "kind"], observed=True).apply(lambda g: pd.Series({
        "n": len(g), "hit": g.won.mean(), "model": g.p_now.mean(), "books": g.p_mkt.mean(),
        "model - books": (g.p_now - g.p_mkt).mean()}), include_groups=False)
    print(f"\nover side by {col}: actual hit rate vs predicted")
    print(t.round(3).to_string())
