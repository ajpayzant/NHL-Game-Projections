"""Grade the hits / blocks / faceoff projections in the tool's walk-forward backtest.

    python -m research.hbf_check [backtest file]  -> research/hbf_check_out.txt + data/backtest/hbf_review.pkl

Baselines are what a person could compute pregame: season-to-date per game (blended with last
season early on, as backtest.baselines does) and the last-10 average. Everything is regular
season unless marked.
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

import config as C
import hbf

SRC = sys.argv[1] if len(sys.argv) > 1 else str(C.DATA / "backtest" / "backtest_last.parquet")
out = open("research/hbf_check_out.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=out, flush=True)
    print(*a, flush=True)


def dev(y, mu):
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-6, None)
    return float(2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)))


def ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


b = pd.read_parquet(SRC)
b = b[b.hits_all.notna()].copy()
b["blk"] = b.blk_ev + b.blk_pp + b.blk_sh
b["hits"] = b.hits_all
ACT = {"hits": "hits", "blk": "blk", "fo": "fo", "fow": "fo_w"}
b = b.sort_values(["date", "game_id"])
for k, c in ACT.items():
    g = b.groupby(["player", "season"])[c]
    s2d = g.transform(lambda s: s.shift(1).expanding().mean())
    ls = b.groupby(["player", "season"])[c].mean().rename("ls").reset_index()
    ls["season"] += 1
    lsv = b[["player", "season"]].merge(ls, on=["player", "season"], how="left").ls.to_numpy()
    n = g.cumcount()
    s2d = np.where(np.isnan(lsv), s2d, (s2d.fillna(0) * n + lsv * 10) / (n + 10))
    pos = b.groupby(["season", "P3"])[c].transform("mean")
    b[f"s2d_{k}"] = pd.Series(s2d, index=b.index).fillna(pos)
    b[f"l10_{k}"] = b.groupby("player")[c].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(b[f"s2d_{k}"])
b = b.sort_index()
review = {"src": SRC, "summary": [], "calib": [], "deciles": [], "roles": [], "seasons": [], "team": [], "players": None, "lines": {}}

for gt, lab in ((2, "regular season"), (3, "playoffs")):
    d = b[(b.game_type == gt) & (b.gp_16 > 0)]
    say(f"\n=== {lab}: {len(d):,} skater-games ===")
    for k, c in ACT.items():
        m = (d.P3 == "C") if k in ("fo", "fow") else pd.Series(True, index=d.index)
        dd = d[m]
        y = dd[c].to_numpy(float)
        rows = []
        for nm, p in (("model", dd[f"{k}_hat"]), ("season-to-date", dd[f"s2d_{k}"]), ("last 10", dd[f"l10_{k}"])):
            rows.append({"stat": hbf.LABELS[k] + (" (centres)" if k in ("fo", "fow") else ""), "games": lab, "method": nm,
                         "n": len(dd), "mean pred": p.mean(), "mean actual": y.mean(), "deviance": dev(y, p),
                         "MAE": float(np.abs(y - p).mean()), "r": float(np.corrcoef(y, p)[0, 1])})
        t = pd.DataFrame(rows)
        say(t.round(4).to_string(index=False))
        review["summary"] += rows

d = b[(b.game_type == 2) & (b.gp_16 > 0)]
say("\nOVER-LINE CALIBRATION (regular season): predicted vs actual, log loss vs a flat rate")
for k, c in ACT.items():
    dd = d[d.P3 == "C"] if k in ("fo", "fow") else d
    for L in hbf.LINES[k]:
        p = dd[f"p_{k}_{L}"].to_numpy()
        y = (dd[c] > L).to_numpy(float)
        flat = ll(y, np.full(len(y), y.mean()))
        mm = ll(y, p)
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        dec = pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q").mean()
        review["calib"].append({"stat": k, "line": L, "pred": p.mean(), "actual": y.mean(), "logloss": mm, "flat": flat,
                                "skill": 1 - mm / flat, "dec_pred": dec.p.tolist(), "dec_act": dec.y.tolist()})
        say(f"  {hbf.LABELS[k]:15s} o{L:<4} pred {p.mean():.3f} act {y.mean():.3f}  skill {1 - mm / flat:+.1%}  "
            f"top decile {dec.p.iloc[-1]:.3f}/{dec.y.iloc[-1]:.3f}  bottom {dec.p.iloc[0]:.3f}/{dec.y.iloc[0]:.3f}")

say("\nPRED / ACTUAL BY ROLE (regular season)")
d = d.assign(role=np.where(d.P3 == "D", "D" + d.given_line.fillna(3).astype(int).clip(1, 4).astype(str),
                           d.P3 + d.given_line.fillna(4).astype(int).clip(1, 4).astype(str)))
for k, c in ACT.items():
    g = d.groupby("role").agg(p=(f"{k}_hat", "sum"), y=(c, "sum"), n=(c, "size"))
    g = g[g.y > 300]
    say(f"  {hbf.LABELS[k]:15s} " + "  ".join(f"{r}:{v:.3f}" for r, v in (g.p / g.y).items()))
    review["roles"] += [{"stat": k, "role": r, "ratio": float(v), "n": int(g.loc[r, "n"])} for r, v in (g.p / g.y).items()]
say("\nPRED / ACTUAL BY SEASON")
for k, c in ACT.items():
    g = d.groupby("season").agg(p=(f"{k}_hat", "sum"), y=(c, "sum"))
    say(f"  {hbf.LABELS[k]:15s} " + "  ".join(f"{s}:{v:.3f}" for s, v in (g.p / g.y).items()))
    review["seasons"] += [{"stat": k, "season": int(s), "ratio": float(v)} for s, v in (g.p / g.y).items()]
say("\nPRED / ACTUAL BY PREDICTION DECILE")
for k, c in ACT.items():
    dd = d[d.P3 == "C"] if k in ("fo", "fow") else d
    q = pd.qcut(dd[f"{k}_hat"], 10, labels=False, duplicates="drop")
    g = dd.groupby(q).agg(p=(f"{k}_hat", "sum"), y=(c, "sum"), pm=(f"{k}_hat", "mean"), ym=(c, "mean"))
    say(f"  {hbf.LABELS[k]:15s} " + " ".join(f"{v:.2f}" for v in g.p / g.y))
    review["deciles"] += [{"stat": k, "decile": int(i), "pred": float(r.pm), "actual": float(r.ym)} for i, r in g.iterrows()]
say("\nHISTORY LENGTH (prior games, gp_16 proxy) pred/actual")
d["hist"] = pd.cut(d.gp_16, [0, 3, 8, 12, 99], labels=["<3", "3-8", "8-12", "12+"])
for k, c in ACT.items():
    g = d.groupby("hist", observed=True).agg(p=(f"{k}_hat", "sum"), y=(c, "sum"))
    say(f"  {hbf.LABELS[k]:15s} " + "  ".join(f"{s}:{v:.3f}" for s, v in (g.p / g.y).items()))

# individual players: season totals predicted vs actual, and how much is luck
say("\nINDIVIDUAL PLAYERS: player-season totals (>= 40 GP)")
ps = d.groupby(["player", "name", "season", "P3"]).agg(gp=("hits", "size"), **{f"p_{k}": (f"{k}_hat", "sum") for k in ACT},
                                                       **{f"y_{k}": (c, "sum") for k, c in ACT.items()}).reset_index()
ps = ps[ps.gp >= 40]
for k in ACT:
    sub = ps[ps.P3 == "C"] if k in ("fo", "fow") else ps
    r = np.log((sub[f"y_{k}"] + 1) / (sub[f"p_{k}"] + 1))
    luck = np.sqrt((1 / (sub[f"p_{k}"] + 1)).mean())   # Poisson-only sd of log(act/pred)
    say(f"  {hbf.LABELS[k]:15s} r(pred, act) {np.corrcoef(sub[f'p_{k}'], sub[f'y_{k}'])[0, 1]:.3f}  "
        f"sd log(act/pred) {r.std():.3f} (pure luck would be ~{luck:.3f}); within 10%: {(np.abs(r) < 0.1).mean():.0%}")
review["players"] = ps

# team totals
say("\nTEAM TOTALS (sum of projected skaters)")
tm = d.groupby(["game_id", "team"]).agg(**{f"p_{k}": (f"{k}_hat", "sum") for k in ACT}, **{f"y_{k}": (c, "sum") for k, c in ACT.items()},
                                        **{f"s_{k}": (f"s2d_{k}", "sum") for k in ACT}).reset_index()
for k in ("hits", "blk", "fow"):
    say(f"  team {hbf.LABELS[k]:15s} model MAE {np.abs(tm[f'y_{k}'] - tm[f'p_{k}']).mean():.2f} r {np.corrcoef(tm[f'y_{k}'], tm[f'p_{k}'])[0, 1]:.3f}"
        f" | season-to-date sum MAE {np.abs(tm[f'y_{k}'] - tm[f's_{k}']).mean():.2f} r {np.corrcoef(tm[f'y_{k}'], tm[f's_{k}'])[0, 1]:.3f}"
        f" | constant MAE {np.abs(tm[f'y_{k}'] - tm[f'y_{k}'].mean()).mean():.2f}")
    review["team"].append({"stat": k, "model_mae": float(np.abs(tm[f'y_{k}'] - tm[f'p_{k}']).mean()),
                           "model_r": float(np.corrcoef(tm[f'y_{k}'], tm[f'p_{k}'])[0, 1]),
                           "s2d_mae": float(np.abs(tm[f'y_{k}'] - tm[f's_{k}']).mean()),
                           "s2d_r": float(np.corrcoef(tm[f'y_{k}'], tm[f's_{k}'])[0, 1]),
                           "const_mae": float(np.abs(tm[f'y_{k}'] - tm[f'y_{k}'].mean()).mean())})
tm["pct_p"] = tm.p_fow / tm.p_fo
tm["pct_y"] = tm.y_fow / tm.y_fo
say(f"  team FO%: r {np.corrcoef(tm.pct_p, tm.pct_y)[0, 1]:.3f}; projected >52%: won more draws {(tm.pct_y[tm.pct_p > .52] > .5).mean():.1%} (n {(tm.pct_p > .52).sum()})")
review["team_games"] = tm
review["sample"] = b[b.game_type == 2][["game_id", "date", "season", "team", "opp", "player", "name", "P3", "given_line", "given_pp",
                                         "toi", "toi_hat", "hits", "hits_hat", "blk", "blk_hat", "fo", "fo_hat", "fo_w", "fow_hat",
                                         "fo_pct_hat", "s2d_hits", "s2d_blk", "s2d_fo", "s2d_fow", "l10_hits", "l10_blk", "l10_fo", "l10_fow"]
                                        + [c for c in b.columns if c.startswith(("p_hits_", "p_blk_", "p_fo_", "p_fow_"))]]
with open(C.DATA / "backtest" / "hbf_review.pkl", "wb") as fh:
    pickle.dump(review, fh)
out.close()
