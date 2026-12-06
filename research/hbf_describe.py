import numpy as np, pandas as pd
from research.hbf_common import skaters, teams
sg = skaters(); t = teams()
reg = sg[sg.game_type == 2]
print("league per skater-game by season (regular season)")
print(reg.groupby("season")[["hits", "blk", "blocks", "fo", "fo_w", "toi"]].mean().round(3))
print("\nbox vs pbp: hits diff", (reg.hits_x if 'hits_x' in reg else 0) if False else "")
tt = t[t.game_type == 2]
print("\nper team-game:", tt.groupby("season")[["hits", "blk", "fo", "fo_w", "att_ag"]].mean().round(2))
# position splits
reg = reg.assign(P=np.where(reg.pos == "D", "D", np.where(reg.pos == "C", "C", "W")))
print("\nby position (2023-26 reg):")
r2 = reg[reg.season >= 2023]
print(r2.groupby("P")[["hits", "blk", "fo", "fo_w", "toi"]].mean().round(3))
print("share of team FO taken by C:", (r2.groupby("P").fo.sum() / r2.fo.sum()).round(3).to_dict())
# overdispersion: var/mean within player-season after conditioning on player mean
for c in ("hits", "blk", "fo_w", "fo"):
    g = r2[r2.groupby(["player", "season"]).game_id.transform("size") >= 40]
    m = g.groupby(["player", "season"])[c].transform("mean")
    v = ((g[c] - m) ** 2).sum() / (len(g) - g.groupby(["player","season"]).ngroups)
    print(f"{c}: mean {g[c].mean():.3f} within player-season var/mean {v / g[c].mean():.2f}")
# split-half reliability of per-60 rates (odd/even games within a season, min 30 GP each half)
print("\nsplit-half reliability (odd vs even games, player-season, >=40 GP, per-60 rate)")
for c, den in (("hits", "toi"), ("blk", "toi"), ("fo", "toi"), ("hits_ev", "toi_ev"), ("blk_ev", "toi_ev"), ("blk_sh", "toi_sh")):
    g = r2.copy(); g["half"] = g.groupby(["player", "season"]).cumcount() % 2
    a = g.groupby(["player", "season", "half"])[[c, den]].sum().unstack()
    n = g.groupby(["player", "season"]).size()
    a = a[(n >= 40).reindex(a.index).values & (a[den].min(1) > 0)]
    x, y = a[c][0] / a[den][0], a[c][1] / a[den][1]
    print(f"  {c}/{den}: r={np.corrcoef(x, y)[0,1]:.3f}  n={len(a)}")
# faceoff win% reliability for players with >=200 draws per half
g = r2[r2.fo > 0].copy(); g["half"] = g.groupby(["player", "season"]).cumcount() % 2
a = g.groupby(["player", "season", "half"])[["fo_w", "fo"]].sum().unstack()
a = a[a["fo"].min(1) >= 150]
x, y = a.fo_w[0] / a.fo[0], a.fo_w[1] / a.fo[1]
print(f"  FO% split-half r={np.corrcoef(x,y)[0,1]:.3f} n={len(a)} sd of FO% {x.std():.3f} (binomial noise sd at {a.fo[0].mean():.0f} draws {np.sqrt(.25/a.fo[0].mean()):.3f})")
# rink effect: home team's hits/blocks at home vs on road, by season
for c in ("hits", "blk", "opp_hits", "fo"):
    tt2 = t[t.game_type == 2].copy()
    tt2["tot"] = tt2[c] + (tt2["opp_hits"] if c == "hits" else tt2["opp_blk"] if c == "blk" else 0) if c in ("hits","blk") else tt2[c]
    hm = tt2[tt2.is_home].groupby(["season", "team"]).tot.mean()
    rd = tt2[~tt2.is_home].groupby(["season", "team"]).tot.mean()
    ratio = (hm / rd).rename("r").reset_index()
    if c in ("hits", "blk"):
        pv = ratio.pivot(index="team", columns="season", values="r")
        print(f"\nrink factor (game total {c} home games / road games), corr between consecutive seasons:",
              [round(pv[s].corr(pv[s + 1]), 2) for s in range(2018, 2025)])
        print("  most extreme 2024-25:", pv[2025].sort_values().round(2).iloc[[0,1,2,-3,-2,-1]].to_dict())
