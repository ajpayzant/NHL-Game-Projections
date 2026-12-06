"""Compare xg_blend_run variants with xg_base (same code, switches off).

    python -m research.xg_blend_eval xg_gf50 xg_gf100 ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

HW = Path(__file__).parent / "_cache" / "hw"
pd.set_option("display.width", 220)
STATS = [("goals", "g_hat"), ("assists", "a_hat"), ("points", "pts_hat"), ("ppp", "ppp_hat"), ("sog", "sog_hat")]


def unit(y, m):
    m = np.clip(m, 1e-6, None)
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m))


def main(names):
    base = pd.read_parquet(HW / "xg_base.parquet")
    key = ["game_id", "player"]
    rng = np.random.default_rng(0)
    for n in names:
        v = pd.read_parquet(HW / f"{n}.parquet")
        d = base.merge(v[key + [h for _, h in STATS]], on=key, suffixes=("", "_v"))
        rows = []
        for y, h in STATS:
            d0, d1 = unit(d[y].to_numpy(float), d[h].to_numpy()), unit(d[y].to_numpy(float), d[f"{h}_v"].to_numpy())
            r = {"stat": y}
            for s, g in d.groupby("season"):
                i = g.index.to_numpy()
                r[str(s)] = 100 * (d1[i].sum() - d0[i].sum()) / d0[i].sum()
            r["pooled"] = 100 * (d1.sum() - d0.sum()) / d0.sum()
            gl = pd.DataFrame({"g": d.game_id, "a": d0, "b": d1}).groupby("g").sum()
            idx = rng.integers(0, len(gl), (500, len(gl)))
            ch = 100 * (gl.b.to_numpy()[idx].sum(1) - gl.a.to_numpy()[idx].sum(1)) / gl.a.to_numpy()[idx].sum(1)
            r["95% CI"] = f"[{np.percentile(ch, 2.5):+.3f}, {np.percentile(ch, 97.5):+.3f}]"
            r["level act/proj"] = d[y].sum() / d[f"{h}_v"].sum()
            rows.append(r)
        print(f"== {n} vs xg_base: held-out deviance change % (negative = better)")
        print(pd.DataFrame(rows).set_index("stat").round(3).to_string())
        # fairness: points by projected tier
        q = pd.qcut(d.pts_hat.rank(method="first"), [0, .4, .7, .9, .97, 1], labels=["bottom 40%", "40-70", "70-90", "90-97", "top 3%"])
        t = d.groupby(q, observed=True).apply(lambda g: pd.Series({
            "act/proj base": g.points.sum() / g.pts_hat.sum(), "act/proj new": g.points.sum() / g.pts_hat_v.sum(),
            "dev change %": 100 * (unit(g.points.to_numpy(float), g.pts_hat_v.to_numpy()).sum()
                                   / unit(g.points.to_numpy(float), g.pts_hat.to_numpy()).sum() - 1)}))
        print("points by projected tier:\n" + t.round(3).to_string())
        # 1+ assist / 1+ point probability (Poisson, same mapping both) log loss change
        for y, h in (("assists", "a_hat"), ("points", "pts_hat")):
            yy = (d[y] > 0).to_numpy(float)
            ll = lambda m: -np.mean(yy * np.log(1 - np.exp(-np.clip(m, 1e-6, None))) + (1 - yy) * (-np.clip(m, 1e-6, None)))
            print(f"1+ {y} log loss change: {100 * (ll(d[h + '_v'].to_numpy()) / ll(d[h].to_numpy()) - 1):+.3f}%")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
