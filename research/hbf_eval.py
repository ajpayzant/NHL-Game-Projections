"""Walk-forward projections for hits, blocked shots, faceoffs taken and faceoff wins (research only).

    python -m research.hbf_eval        (needs research.hbf_build + research.hbf_features first)

Design mirrors the shots model: the tool's own pregame TOI by strength (backtest_last: last game's
lines) x the player's per-second rate (EW history shrunk to a position prior), then a Poisson GLM
of context terms with log(base) as offset. Coefficients are fitted leave-one-season-out over
2023-24 .. 2025-26. Baselines: season-to-date per game, last 10, EW per game.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from research.hbf_common import H

ST = ("ev", "pp", "sh")
TEST = (2023, 2024, 2025)


def dev(y, mu):
    mu = np.clip(mu, 1e-6, None)
    return 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))


def load() -> pd.DataFrame:
    ft = pd.read_parquet(H / "ft.parquet")
    bt = pd.read_parquet("data/backtest/backtest_last.parquet",
                         columns=["game_id", "player", "toi_hat", "toi_ev_hat", "toi_pp_hat", "toi_sh_hat", "line", "pp_unit", "grp"])
    bt9 = pd.read_parquet("data/backtest/backtest_tonight.parquet", columns=["game_id", "player", "toi_ev_hat", "toi_pp_hat", "toi_sh_hat"])
    bt9.columns = ["game_id", "player", "tn_ev", "tn_pp", "tn_sh"]
    d = ft.merge(bt, on=["game_id", "player"]).merge(bt9, on=["game_id", "player"], how="left")
    d["P"] = np.where(d.pos == "D", "D", np.where(d.pos == "C", "C", "W"))
    # baselines (per game) from the player's earlier games: season-to-date and last 10
    d = d.sort_values(["date", "game_id"])
    full = ft.sort_values(["date", "game_id"])[["game_id", "player", "season", "hits", "blk", "fo", "fo_w"]].copy()
    g = full.groupby(["player", "season"])
    for c in ("hits", "blk", "fo", "fo_w"):
        cs = g[c].cumsum() - full[c]
        n = g.cumcount()
        full[f"s2d_{c}"] = cs / n.replace(0, np.nan)
        full[f"l10_{c}"] = full.groupby("player")[c].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    d = d.merge(full.drop(columns=["season", "hits", "blk", "fo", "fo_w"]), on=["game_id", "player"], how="left")
    return d.reset_index(drop=True)


def priors(d: pd.DataFrame, hl: int) -> dict:
    """Position x strength per-second rates from the training rows' own EW sums (league level)."""
    out = {}
    for P in ("C", "W", "D"):
        m = d.P == P
        for s in ST:
            for ev in ("hits", "blk", "fo"):
                out[(P, ev, s)] = d.loc[m, f"{ev}_{s}"].sum() / max(d.loc[m, f"toi_{s}"].sum(), 1)
    return out


def base_rate(d, ev, hl, K, pri, toi_cols=("toi_ev_hat", "toi_pp_hat", "toi_sh_hat"), tonight=False):
    mu = np.zeros(len(d))
    for s, tc in zip(ST, toi_cols):
        pr = d.P.map(lambda P: pri[(P, ev, s)]).to_numpy()
        k = K[s] if isinstance(K, dict) else K
        rate = (d[f"p{hl}_{ev}_{s}"] + k * pr) / (d[f"p{hl}_toi_{s}"] + k)
        mu += d[tc].fillna(0).to_numpy() * 60 * rate.to_numpy()
    return mu


def blk_base(d, hl, K_ca, K_share, pri_share, pri_ca, toi_cols=("toi_ev_hat", "toi_pp_hat", "toi_sh_hat")):
    """minutes x on-ice attempts against per second x his share blocked, EV and SH; PP via plain rate."""
    mu = np.zeros(len(d))
    for s, tc in (("ev", toi_cols[0]), ("sh", toi_cols[2])):
        P = d.P.to_numpy()
        pca = np.array([pri_ca[(p, s)] for p in P])
        psh = np.array([pri_share[(p, s)] for p in P])
        ca = (d[f"p{hl}_ca_on_{s}"] + K_ca * pca) / (d[f"p{hl}_toi_{s}_ca"] + K_ca)
        share = (d[f"p{hl}_blk_{s}_ca"] + K_share * psh) / (d[f"p{hl}_ca_on_{s}"] + K_share)
        mu += d[tc].fillna(0).to_numpy() * 60 * ca.to_numpy() * share.to_numpy()
    return mu


def glm_loso(d, y, base, X, test=TEST):
    """Poisson GLM with log(base) offset, fitted leave-one-season-out; returns predictions + coefs."""
    pred = np.full(len(d), np.nan)
    coefs = {}
    X = X.assign(const=1.0)
    ok = np.isfinite(base) & (base > 0) & X.notna().all(axis=1).to_numpy()
    for s in test:
        tr = ok & (d.season != s).to_numpy() & (d.game_type == 2).to_numpy()
        te = ok & (d.season == s).to_numpy()
        m = sm.GLM(y[tr], X[tr], family=sm.families.Poisson(), offset=np.log(base[tr])).fit()
        pred[te] = base[te] * np.exp(X[te].to_numpy() @ m.params.to_numpy())
        coefs[s] = m.params.round(3).to_dict()
    pred[~ok] = base[~ok]
    return pred, coefs


def nb_alpha(y, mu):
    """Method-of-moments NB2 alpha: var = mu + a mu^2."""
    return max(0.0, float(np.sum((y - mu) ** 2 - y) / np.sum(mu ** 2)))


def p_over(mu, a, line):
    k = int(np.floor(line)) + 1
    if a <= 1e-6:
        return stats.poisson.sf(k - 1, mu)
    n = 1 / a
    return stats.nbinom.sf(k - 1, n, n / (n + mu))


def report(name, d, y, preds: dict, lines, mask=None, out=None):
    m = np.ones(len(d), bool) if mask is None else mask
    m &= (d.game_type == 2).to_numpy()
    rows = []
    for k, p in preds.items():
        mm = m & np.isfinite(p)
        rows.append({"model": k, "n": mm.sum(), "mean_pred": p[mm].mean(), "mean_act": y[mm].mean(),
                     "dev": dev(y[mm], p[mm]), "mae": np.abs(y[mm] - p[mm]).mean(),
                     "r": np.corrcoef(y[mm], p[mm])[0, 1]})
    # use the same rows for every model: rows where all preds exist
    allm = m.copy()
    for p in preds.values():
        allm &= np.isfinite(p)
    rows2 = []
    for k, p in preds.items():
        rows2.append({"model": k, "dev_common": dev(y[allm], p[allm]), "r_common": np.corrcoef(y[allm], p[allm])[0, 1],
                      "mae_common": np.abs(y[allm] - p[allm]).mean()})
    tab = pd.DataFrame(rows).merge(pd.DataFrame(rows2), on="model")
    print(f"\n=== {name} (regular season 2023-26, common n={allm.sum():,})", file=out)
    print(tab.round(4).to_string(index=False), file=out)
    return allm


def calib(name, y, mu, a, lines, groups=None, out=None):
    print(f"  {name}: NB alpha {a:.3f}; over-line calibration (pred vs actual) / log loss vs flat rate", file=out)
    for L in lines:
        p = np.clip(p_over(mu, a, L), 1e-4, 1 - 1e-4)
        act = (y > L).astype(float)
        base = act.mean()
        ll = -np.mean(act * np.log(p) + (1 - act) * np.log(1 - p))
        ll0 = -np.mean(act * np.log(base) + (1 - act) * np.log(1 - base))
        # top / bottom deciles
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        lo, hi = q == q.min(), q == q.max()
        print(f"    o{L}: pred {p.mean():.3f} act {act.mean():.3f} | ll {ll:.4f} vs {ll0:.4f} (skill {1 - ll / ll0:+.1%})"
              f" | bottom decile {p[lo].mean():.3f}/{act[lo].mean():.3f} top decile {p[hi].mean():.3f}/{act[hi].mean():.3f}", file=out)
