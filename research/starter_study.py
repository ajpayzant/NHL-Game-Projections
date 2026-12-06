"""Where does the starter model go wrong? Walk-forward 2023-26 (2026 = this season to date).

    python -m research.starter_study

For each season s the model is fitted on seasons < s (as live does). Reports accuracy, log
loss, calibration, coverage (the starter was a candidate at all), and the misses broken down
by situation: back-to-backs, rest days, new #1s, injuries (starter not dressed last game).
"""
import numpy as np
import pandas as pd

from saves import pipeline, starters as ST

pd.set_option("display.width", 220)
d = pipeline.load()
cand = ST.candidate_rows(ST.schedule_from(d["matrix"]), d["goalies"])
cand = cand[cand.started.notna()]
G = d["goalies"]
starter = G[G.starter == 1][["game_id", "team", "goalie"]].rename(columns={"goalie": "act"})

rows = []
for s in (2023, 2024, 2025, 2026):
    m = ST.StarterModel().fit(cand[cand.season < s])
    te = cand[cand.season == s].copy()
    te["p"] = m.predict(te).values
    rows.append(te)
P = pd.concat(rows)
P["gtype"] = np.where(P.game_type == 3, "po", "reg")

# per team-game summary
g = P.groupby(["game_id", "team"])
pick = P.loc[g.p.idxmax()].set_index(["game_id", "team"])
tg = pick[["season", "gtype", "date", "name", "p", "started", "is_top", "prev", "prev_x_b2b"]].rename(
    columns={"name": "pick", "p": "p_pick", "started": "hit"})
tg["covered"] = g.started.sum()
tg["n_cand"] = g.size()
tg["p_act"] = P[P.started == 1].set_index(["game_id", "team"]).p
tg["b2b"] = g.prev_x_b2b.max().gt(0) | g.prev2_x_b2b.max().gt(0)
top = P[P.is_top == 1].set_index(["game_id", "team"])
tg["top_prev_b2b"] = top.prev_x_b2b.reindex(tg.index).fillna(0) > 0     # #1 played last night
tg["top_dressed_prev"] = top.dressed_prev.reindex(tg.index).fillna(0)
tg["top_gap"] = top.top_x_gap.reindex(tg.index)
tg = tg.reset_index()

print("== overall (regular season / playoffs)")
summ = tg.groupby(["season", "gtype"]).agg(n=("hit", "size"), acc=("hit", "mean"), covered=("covered", "mean"),
                                         logloss=("p_act", lambda x: -np.log(x.fillna(1e-3).clip(1e-3)).mean()),
                                         mean_p_pick=("p_pick", "mean"))
print(summ.round(3))

r = tg[tg.gtype == "reg"]
print("\n== calibration of the pick's probability (regular season, all seasons)")
r = r.assign(bin=pd.cut(r.p_pick, [0, .5, .6, .7, .8, .9, .95, 1.0]))
print(r.groupby("bin", observed=True).agg(n=("hit", "size"), p=("p_pick", "mean"), acc=("hit", "mean")).round(3))

print("\n== by situation (regular season)")
sit = {
    "#1 played last night (b2b 2nd half)": r.top_prev_b2b,
    "b2b, #1 did not play night 1": r.b2b & ~r.top_prev_b2b,
    "no back-to-back": ~r.b2b,
    "#1 did not dress last game": r.top_dressed_prev == 0,
    "close tandem (gap < .2)": r.top_gap < .2,
    "clear #1 (gap >= .5)": r.top_gap >= .5,
    "starter not a candidate": r.covered == 0,
}
out = []
for k, msk in sit.items():
    x = r[msk]
    out.append({"situation": k, "n": len(x), "share": len(x) / len(r), "acc": x.hit.mean(),
                "misses": int((1 - x.hit).sum()), "miss_share": (1 - x.hit).sum() / (1 - r.hit).sum()})
print(pd.DataFrame(out).round(3).to_string(index=False))

print("\n== starter not a candidate: who (regular season)")
nc = r[r.covered == 0].merge(starter, on=["game_id", "team"])
nm = dict(zip(G.goalie, G.name))
nc["act_name"] = nc.act.map(nm)
prior = G.sort_values("date").groupby("goalie").date.min()
nc["first_nhl_game"] = (nc.act.map(prior).astype(str) == nc.date.astype(str))
print(nc.groupby("season").agg(n=("hit", "size"), debut=("first_nhl_game", "sum")))

print("\n== accuracy by team, 2026 (regular season)")
t26 = r[r.season == 2026].groupby("team").agg(n=("hit", "size"), acc=("hit", "mean")).sort_values("acc")
print(t26.head(10).round(3).T)

m = ST.StarterModel().fit(cand[cand.season < 2026])
print("\n== coefficients (fitted on < 2026)")
print(pd.DataFrame({"coef": m.coef, "se": m.se, "z": m.coef / m.se}).round(3))
P.to_parquet("research/_cache/starter_wf.parquet", index=False)
tg.to_parquet("research/_cache/starter_wf_tg.parquet", index=False)
