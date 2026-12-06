"""Are live goalie projections low? Published snapshots (nhlgp_bundle tracking) vs actual.
    python -m research.saves_bias_live
"""
import glob, json
import numpy as np, pandas as pd
fs = sorted(glob.glob("C:/Users/a.payzant/nhlgp_bundle/data/tracking/snap_*_goalies.parquet"))
gl = pd.concat([pd.read_parquet(f).assign(day=f.split("snap_")[1][:10]) for f in fs])
G = pd.read_parquet("data/saves/lake/goalies.parquet")
st = G[G.starter == 1][["game_id", "goalie", "team", "shots_against", "saves", "goals_against", "toi", "game_type", "date"]]
m = gl.merge(st, left_on=["game_id", "goalie_id", "team"], right_on=["game_id", "goalie", "team"])
m["err"] = m.saves - m["mean"]
m["pulled"] = m.toi < m.toi.groupby(m.game_id).transform("max") - 60
m["po"] = m.p_over.map(json.loads)
print(f"starts graded {len(m)} ({m.day.min()}..{m.day.max()})")
print(f"mean proj saves {m['mean'].mean():.2f}  actual {m.saves.mean():.2f}  bias {m.err.mean():+.2f}  MAE {m.err.abs().mean():.2f}")
print(f"share actual > proj {(m.err > 0).mean():.1%}")
print("by month\n", m.assign(mo=m.day.str[:7]).groupby("mo").agg(n=("err", "size"), proj=("mean", "mean"), act=("saves", "mean"), bias=("err", "mean")).round(2))
# calibration of over probabilities
rows = []
for r in m.itertuples():
    for k, p in r.po.items():
        rows.append((float(k.replace("_", ".")), p, r.saves > float(k.replace("_", "."))))
P = pd.DataFrame(rows, columns=["line", "p", "hit"])
P["bin"] = pd.cut(P.p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
print("over calibration\n", P.groupby("bin", observed=True).agg(n=("hit", "size"), p=("p", "mean"), hit=("hit", "mean")).round(3))
m.to_parquet("research/_cache/saves_live_graded.parquet", index=False)
