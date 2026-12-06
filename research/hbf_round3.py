"""Round 3: faceoffs. python -m research.hbf_round3 -> research/hbf_round3_out.txt

  draws taken: per-second rate (round 1) vs share of team draws (GLM) vs a blend; team-normalised
  FO%: own EW FO% vs log5 against the opposing TEAM vs log5 against the opposing dressed centres
       (weighted by their projected draws), plus home ice and strength (PP/SH draws)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import ew
from research import hbf_eval as E
from research.hbf_common import H

out = open("research/hbf_round3_out.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=out, flush=True)
    print(*a, flush=True)


HLS = (5, 20, 80, 160)
ft = pd.read_parquet(H / "ft.parquet")
ft["P"] = np.where(ft.pos == "D", "D", np.where(ft.pos == "C", "C", "W"))
ft = ft.sort_values(["date", "game_id", "player"]).reset_index(drop=True)
ft["tfo"] = ft.team_fo.fillna(0)
for hl in HLS:
    e_ = ew.pregame(ft, "player", ["fo", "tfo"], hl, 20)
    ft[f"s{hl}"] = (e_["fo"] / e_["tfo"].replace(0, np.nan)).to_numpy()
    ft[f"n{hl}"] = e_["tfo"].to_numpy()
d = ft.merge(pd.read_parquet("data/backtest/backtest_last.parquet",
                             columns=["game_id", "player", "toi_hat", "toi_ev_hat", "toi_pp_hat", "toi_sh_hat", "line"]), on=["game_id", "player"])
d = d[d.season.isin(E.TEST)].reset_index(drop=True)
reg = (d.game_type == 2).to_numpy()
cm = (d.P == "C").to_numpy()
yf, yw = d.fo.to_numpy(float), d.fo_w.to_numpy(float)
pri = E.priors(d, 80)

# expected game draws (fill teams with no history with the league mean)
lgm = (d.lg_fo).fillna(d.team_fo.mean())
gf = (((d.t_fo / d.t_gp1.replace(0, np.nan)).fillna(lgm) + (d.o_fo / d.o_gp1.replace(0, np.nan)).fillna(lgm)) / 2).to_numpy()

# --- draws taken
b1 = E.base_rate(d, "fo", 5, 3 * 60, pri)
p1, _ = E.glm_loso(d, yf, b1, pd.DataFrame({"home": d.is_home.astype(float)}))
pos_share = {P: d.loc[reg & (d.P == P).to_numpy(), "fo"].sum() / d.loc[reg & (d.P == P).to_numpy(), "tfo"].sum() for P in ("C", "W", "D")}
X = pd.DataFrame(index=d.index)
for hl in HLS:
    K = 20.0  # team draws of prior
    pr = d.P.map(pos_share)
    X[f"ls{hl}"] = np.log(((d[f"s{hl}"].fillna(0) * d[f"n{hl}"]) + K * pr) / (d[f"n{hl}"] + K) + 1e-3)
usual_toi = ((d.p5_toi_ev + d.p5_toi_pp + d.p5_toi_sh) / (d.n5 / d.tfo.mean()).replace(0, np.nan))  # sec per game, approx
X["ltoi"] = np.log((d.toi_hat * 60 + 120) / (usual_toi.fillna(d.toi_hat * 60) + 120)).clip(-1.5, 1.5)
X["isC"] = cm.astype(float)
p2, co2 = E.glm_loso(d, yf, gf, X)


def tnorm(p):
    tot = pd.Series(p).groupby([d.game_id, d.team]).transform("sum").to_numpy()
    return p / tot * gf


p2n = tnorm(p2)
p1n = tnorm(p1)
pbl = np.exp(0.5 * np.log(np.clip(p1, 1e-4, None)) + 0.5 * np.log(np.clip(p2, 1e-4, None)))
pbln = tnorm(pbl)
say("DRAWS TAKEN  (deviance; all skaters / centres; calibration in centres' bottom-top deciles)")
for nm, p in (("rate (round 1)", p1), ("rate team-normalised", p1n), ("share GLM", p2), ("share GLM team-normalised", p2n),
              ("blend", pbl), ("blend team-normalised", pbln)):
    q = pd.qcut(p[reg & cm], 10, labels=False, duplicates="drop")
    r = pd.DataFrame({"q": q, "y": yf[reg & cm], "p": p[reg & cm]}).groupby("q").sum()
    say(f"  {nm:28s} {E.dev(yf[reg], p[reg]):.5f} / {E.dev(yf[reg & cm], p[reg & cm]):.5f}  MAE C {np.abs(yf - p)[reg & cm].mean():.3f}"
        f"  deciles " + " ".join(f"{v:.2f}" for v in (r.p / r.y)))
say("  share GLM coefs (held-out 2025):", co2[2025])
best_draws = min(((E.dev(yf[reg & cm], p[reg & cm]), nm, p) for nm, p in (("rate", p1), ("rate_n", p1n), ("share", p2), ("share_n", p2n), ("blend", pbl), ("blend_n", pbln))), key=lambda x: x[0])
say("  best for centres:", best_draws[1])
pf = best_draws[2]

# --- FO% models
pos_p = {"C": 0.507, "W": 0.458, "D": 0.5}
pr = d.P.map(pos_p).to_numpy()
own = ((d.p160_fo_w + 25 * pr) / (d.p160_fo + 25)).to_numpy()
# opposing dressed takers: weighted mean of their own FO% by their projected draws
tmp = pd.DataFrame({"g": d.game_id, "t": d.team, "w": pf, "p": own})
tmp["wp"] = tmp.w * tmp.p
agg = tmp.groupby(["g", "t"])[["w", "wp"]].sum()
agg["opp_p"] = agg.wp / agg.w
opp_lookup = agg.opp_p.reset_index().rename(columns={"t": "opp", "opp_p": "oc"})
d2 = d[["game_id", "opp"]].merge(opp_lookup, left_on=["game_id", "opp"], right_on=["g", "opp"], how="left")
opp_c = d2.oc.fillna(0.5).to_numpy()
opp_team = ((d.o_fo_w + 50) / (d.o_fo + 100)).to_numpy()


def log5(p, q):
    return p * (1 - q) / (p * (1 - q) + q * (1 - p))


def ll(p, m):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.sum(yw[m] * np.log(p[m]) + (yf[m] - yw[m]) * np.log(1 - p[m])) / yf[m].sum()


m = reg & (yf > 0)
mc = m & cm
say("\nFO% per-draw log loss (all takers / centres)")
cands = {"coin flip": np.full(len(d), 0.5), "own EW": own, "log5 vs opp team": log5(own, opp_team), "log5 vs opp dressed takers": log5(own, opp_c)}
for nm, p in cands.items():
    say(f"  {nm:28s} {ll(p, m):.5f} / {ll(p, mc):.5f}")
# GLM on logit: own, opp centres, home, PP/SH share of his draws
lo = lambda p: np.log(p / (1 - p))
Xw = np.c_[np.ones(len(d)), lo(own), lo(opp_c), d.is_home.astype(float)]
pw = np.full(len(d), np.nan)
for s in E.TEST:
    tr = m & (d.season != s).to_numpy()
    te = (d.season == s).to_numpy()
    g = sm.GLM(np.c_[yw[tr], yf[tr] - yw[tr]], Xw[tr], family=sm.families.Binomial()).fit()
    pw[te] = 1 / (1 + np.exp(-(Xw[te] @ g.params)))
    say(f"  GLM held-out {s}: const {g.params[0]:+.3f} own {g.params[1]:.3f} opp {g.params[2]:.3f} home {g.params[3]:+.3f}")
say(f"  {'GLM own+opp takers+home':28s} {ll(pw, m):.5f} / {ll(pw, mc):.5f}")
# what does that mean in wins?
say("\nFACEOFF WINS (centres) deviance / MAE")
for nm, p in (("draws x own EW%", pf * own), ("draws x GLM%", pf * pw), ("ORACLE draws x GLM%", yf * pw)):
    say(f"  {nm:24s} {E.dev(yw[reg & cm], p[reg & cm]):.5f}  MAE {np.abs(yw - p)[reg & cm].mean():.3f}  r {np.corrcoef(yw[reg & cm], p[reg & cm])[0, 1]:.3f}")
s2d = d.groupby(["player", "season"]).fo_w.transform(lambda s: s.shift(1).expanding().mean()).to_numpy()
mm = reg & cm & np.isfinite(s2d)
say(f"  season-to-date (same rows) {E.dev(yw[mm], s2d[mm]):.5f} vs model {E.dev(yw[mm], (pf * pw)[mm]):.5f}")
pwin = pf * pw
a = E.nb_alpha(yw[reg & cm], pwin[reg & cm])
E.calib("fo wins (C)", yw[reg & cm], pwin[reg & cm], a, (4.5, 6.5, 8.5, 10.5), out=out)
af = E.nb_alpha(yf[reg & cm], pf[reg & cm])
E.calib("fo taken (C)", yf[reg & cm], pf[reg & cm], af, (9.5, 12.5, 15.5, 18.5), out=out)
# FO% spread: how much does the matchup move a centre's expected FO%?
dd = pw[mc] - own[mc]
say(f"\n  matchup+home shift in FO% vs own: sd {dd.std() * 100:.2f} pts, 5-95% {np.percentile(dd, 5) * 100:+.1f}..{np.percentile(dd, 95) * 100:+.1f}")
# team FO% / team wins
tm = pd.DataFrame({"g": d.game_id, "t": d.team, "pw": pwin, "pf": pf, "fow": d.team_fo_w, "fo": d.team_fo})[reg].groupby(["g", "t"]).agg(
    pw=("pw", "sum"), pf=("pf", "sum"), fow=("fow", "first"), fo=("fo", "first"))
say(f"  team FO% r {np.corrcoef(tm.fow / tm.fo, tm.pw / tm.pf)[0, 1]:.3f};  team wins r {np.corrcoef(tm.fow, tm.pw)[0, 1]:.3f} MAE {np.abs(tm.fow - tm.pw).mean():.3f}")
hi = (tm.pw / tm.pf) > 0.5
say(f"  team predicted >50%: actual win-more-draws {((tm.fow / tm.fo)[hi] > 0.5).mean():.3f} (pred FO% {(tm.pw / tm.pf)[hi].mean():.3f}); <50%: {((tm.fow / tm.fo)[~hi] > 0.5).mean():.3f}")
pd.DataFrame({"game_id": d.game_id, "player": d.player, "pf3": pf, "pw3": pwin, "pct3": pw}).to_parquet(H / "preds3.parquet", index=False)
out.close()
