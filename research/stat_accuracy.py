"""How well does each projected stat predict, on one common scale?  python -m research.stat_accuracy

Walk-forward backtests 2023-24 .. 2025-26, regular season (skaters: backtest_last, i.e. last
game's lineups as the app would have had; goalies: the saves backtest on the actual starter).

    corr        correlation of projection and result
    MAE         average miss, vs the season-to-date and last-10 averages
    R2          share of the game-to-game variance the projection explains
    ceiling     the most any pregame projection could explain: even knowing a player's true
                rate, a count stat keeps Poisson luck of variance ~ its mean, so R2 <= 1 - mean/var
    of ceiling  R2 / ceiling: how much of the predictable part the model captures
    prop skill  log-loss improvement over a flat guess on the main betting line (1 - LL/LL_flat)
    AUC         how often the model ranks a hit above a miss on that line (0.5 = coin flip)
"""
import numpy as np
import pandas as pd
from scipy import stats

import config as C

GOALIE_BT = C.ROOT.parent / "NHL_Goalie_Saves" / "data" / "backtest"


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(p, y):
    r = stats.rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def row(name, y, yhat, base=None, line=None, count=True):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    r2 = 1 - np.mean((y - yhat) ** 2) / np.var(y)
    ceil = 1 - y.mean() / np.var(y) if count else np.nan
    out = {"stat": name, "n": len(y), "avg": y.mean(), "corr": np.corrcoef(y, yhat)[0, 1],
           "MAE": np.mean(np.abs(y - yhat)), "R2": r2, "ceiling": ceil, "of ceiling": r2 / ceil if count else np.nan}
    for lab, b in (base or {}).items():
        b = np.asarray(b, float)[ok]
        k = np.isfinite(b)
        out[f"MAE {lab}"] = np.mean(np.abs(y[k] - b[k]))
        out[f"MAE model ({lab} rows)"] = np.mean(np.abs(y[k] - yhat[k]))
    if line is not None:
        p, hit, lab = line
        p, hit = np.asarray(p, float)[ok], np.asarray(hit, float)[ok]
        out["prop"] = lab
        out["prop skill"] = 1 - ll(p, hit) / ll(np.full(len(hit), hit.mean()), hit)
        out["AUC"] = auc(p, hit)
    return out


b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
b = b[(b.game_type == 2) & b.toi.gt(0)]
rows = [
    row("TOI (min)", b.toi / 60, b.toi_hat, {"season avg": b.s2d_toi_min, "last 10": b.l10_toi_min}, count=False),
    row("Shots on goal", b.sog, b.sog_hat, {"season avg": b.s2d_sog, "last 10": b.l10_sog},
        (b.p_sog_3, b.sog >= 3, "o2.5")),
    row("Points", b.points, b.pts_hat, {"season avg": b.s2d_points, "last 10": b.l10_points},
        (b.p_pts_1, b.points >= 1, "o0.5")),
    row("Assists", b.assists, b.a_hat, {"season avg": b.s2d_assists, "last 10": b.l10_assists},
        (b.p_a_1, b.assists >= 1, "o0.5")),
    row("Goals", b.goals, b.g_hat, {"season avg": b.s2d_goals, "last 10": b.l10_goals},
        (b.p_g_1, b.goals >= 1, "o0.5")),
    row("PP points", b.ppp, b.ppp_hat, {"season avg": b.s2d_ppp, "last 10": b.l10_ppp},
        (b.p_ppp_1, b.ppp >= 1, "o0.5")),
]
g = pd.concat([pd.read_parquet(GOALIE_BT / f"preds_{y}.parquet") for y in (2023, 2024, 2025)])
g = g[(g.game_type == 2) & g.saves.notna()]
rows.append(row("Goalie saves", g.saves, g.m_mean, {"season avg": g.b_season, "last 10": g.b_last10},
                (g["m_p_over_24.5"], g.saves > 24.5, "o24.5")))
R = pd.DataFrame(rows).set_index("stat")
pd.set_option("display.width", 250)
cols = ["n", "avg", "corr", "R2", "ceiling", "of ceiling", "MAE", "MAE season avg", "MAE last 10", "prop", "prop skill", "AUC"]
print(R[[c for c in cols if c in R]].round(3).to_string())
print("\nMAE on the rows where each baseline exists (early-season rows have no season average):")
print(R[[c for c in R.columns if c.startswith("MAE model") or c in ("MAE season avg", "MAE last 10")]].round(3).to_string())
