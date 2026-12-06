"""python -m research.hbf_run  -> research/hbf_run_out.txt (hits / blocks / faceoffs walk-forward study)."""
from __future__ import annotations

import sys
import itertools
import numpy as np
import pandas as pd

from research import hbf_eval as E

out = open("research/hbf_run_out.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=out, flush=True)
    print(*a, flush=True)


d = E.load()
d = d[d.season.isin(E.TEST)].reset_index(drop=True)
reg = (d.game_type == 2).to_numpy()
say(f"rows {len(d):,} (skater-games 2023-26 incl. playoffs)")
pri = E.priors(d, 80)


def lg(x, ref):
    return np.log(np.clip(x / ref, 0.3, 3.0))


def scaled_dev(y, mu, m):
    s = y[m].sum() / mu[m].sum()
    return E.dev(y[m], mu[m] * s), s


# ------------------------------------------------------------------ tune half-life / prior weight
def tune(ev, Ks):
    y = d[ev if ev != "fo" else "fo"].to_numpy(float)
    best = None
    rows = []
    for hl, K in itertools.product((5, 10, 20, 40, 80, 160), Ks):
        mu = E.base_rate(d, ev, hl, K, pri)
        dv, s = scaled_dev(y, mu, reg)
        rows.append((hl, K, round(dv, 5), round(s, 3)))
        if best is None or dv < best[2]:
            best = (hl, K, dv)
    say(f"\n[{ev}] tune (hl, K minutes*60 as seconds, dev, scale):")
    say("  " + "  ".join(f"{r[0]}/{r[1] // 60}m:{r[2]}" for r in sorted(rows, key=lambda r: r[2])[:6]))
    return best


Ks = [60 * m for m in (3, 8, 15, 30, 60, 120, 240)]
bh = tune("hits", Ks)
bb = tune("blk", Ks)
bf = tune("fo", Ks)

y_h, y_b, y_f, y_w = (d[c].to_numpy(float) for c in ("hits", "blk", "fo", "fo_w"))

# ------------------------------------------------------------------ HITS
say("\n" + "=" * 100 + "\nHITS")
base_h = E.base_rate(d, "hits", bh[0], bh[1], pri)
Xh = pd.DataFrame({
    "rink": d.rink_hits.fillna(0),
    "opp_hits_tkn": lg(d.o_hits_tkn / d.o_gp1, d.lg_hits),           # opponent gets hit a lot
    "own_poss": lg((d.t_att_ag / d.t_att_for), 1.0),                  # own team without the puck more
    "opp_poss": lg((d.o_att_for / d.o_gp1), d.lg_att_for),
    "home": d.is_home.astype(float),
})
pred_h, co_h = E.glm_loso(d, y_h, base_h, Xh)
say("coefs by held-out season:", co_h)
# tonight / oracle TOI
base_h_tn = E.base_rate(d, "hits", bh[0], bh[1], pri, toi_cols=("tn_ev", "tn_pp", "tn_sh"))
d["act_ev"], d["act_pp"], d["act_sh"] = d.toi_ev / 60, d.toi_pp / 60, d.toi_sh / 60
base_h_or = E.base_rate(d, "hits", bh[0], bh[1], pri, toi_cols=("act_ev", "act_pp", "act_sh"))
pred_h_or = base_h_or * pred_h / base_h
ew_pg = (d.p40_hits_ev + d.p40_hits_pp + d.p40_hits_sh)
E.report("HITS", d, y_h, {"model": pred_h, "base(no context)": base_h, "tonight lines": base_h_tn * pred_h / base_h,
                          "ORACLE actual TOI": pred_h_or, "season-to-date": d.s2d_hits.to_numpy(), "last 10": d.l10_hits.to_numpy()},
         lines=None, out=out)
E.report("HITS", d, y_h, {"model": pred_h, "season-to-date": d.s2d_hits.to_numpy(), "last 10": d.l10_hits.to_numpy()}, lines=None)
a_h = E.nb_alpha(y_h[reg], pred_h[reg])
E.calib("hits", y_h[reg], pred_h[reg], a_h, (0.5, 1.5, 2.5, 3.5), out=out)

# ------------------------------------------------------------------ BLOCKS
say("\n" + "=" * 100 + "\nBLOCKED SHOTS")
base_b = E.base_rate(d, "blk", bb[0], bb[1], pri)
# decomposed: on-ice attempts against x share blocked
pri_ca, pri_sh = {}, {}
for P in ("C", "W", "D"):
    m = d.P == P
    for s in ("ev", "sh"):
        pri_ca[(P, s)] = d.loc[m, f"ca_on_{s}"].sum() / d.loc[m & d[f"ca_on_{s}"].notna(), f"toi_{s}"].sum()
        pri_sh[(P, s)] = d.loc[m, f"blk_{s}"].sum() / d.loc[m, f"ca_on_{s}"].sum()
best_dec = None
for hl, kca, ksh in itertools.product((40, 80, 160), (60 * 60, 60 * 240), (50, 150, 400)):
    mu = E.blk_base(d, hl, kca, ksh, pri_sh, pri_ca)
    mu += d.toi_pp_hat.fillna(0).to_numpy() * 60 * pri[("D" if False else "C", "blk", "pp")]  # tiny PP blocks
    dv, s = scaled_dev(y_b, mu, reg)
    if best_dec is None or dv < best_dec[0]:
        best_dec = (dv, hl, kca, ksh, mu)
say(f"decomposed base best: hl {best_dec[1]} K_ca {best_dec[2] // 60}m K_share {best_dec[3]} attempts, dev {best_dec[0]:.5f}"
    f" vs plain rate {scaled_dev(y_b, base_b, reg)[0]:.5f}")
base_b2 = best_dec[4]
opp_att = lg(d.o_att_for / d.o_gp1, d.lg_att_for)
opp_blkd = lg((d.o_att_for_blk / d.o_att_for), d.lg_att_for_blk / d.lg_att_for)
own_ag = lg(d.t_att_ag / d.t_gp1, d.lg_att_for)
Xb = pd.DataFrame({"rink": d.rink_blk.fillna(0), "opp_att": opp_att, "opp_blocked_share": opp_blkd,
                   "own_att_ag": own_ag, "home": d.is_home.astype(float)})
pred_b, co_b = E.glm_loso(d, y_b, base_b, Xb)
pred_b2, co_b2 = E.glm_loso(d, y_b, base_b2, Xb)
say("coefs (plain rate base):", co_b)
say("coefs (decomposed base):", co_b2)
base_b_or = E.base_rate(d, "blk", bb[0], bb[1], pri, toi_cols=("act_ev", "act_pp", "act_sh"))
E.report("BLOCKS", d, y_b, {"model(rate)": pred_b, "model(decomposed)": pred_b2, "base(no context)": base_b,
                            "ORACLE actual TOI": base_b_or * pred_b / base_b,
                            "season-to-date": d.s2d_blk.to_numpy(), "last 10": d.l10_blk.to_numpy()}, lines=None, out=out)
a_b = E.nb_alpha(y_b[reg], pred_b[reg])
E.calib("blocks", y_b[reg], pred_b[reg], a_b, (0.5, 1.5, 2.5, 3.5), out=out)

# ------------------------------------------------------------------ FACEOFFS TAKEN
say("\n" + "=" * 100 + "\nFACEOFFS TAKEN")
base_f = E.base_rate(d, "fo", bf[0], bf[1], pri)
# share-of-team version: player share of team draws while... (EW fo / EW team fo is not available per player; use per-second rate)
gfo = lg((d.t_fo / d.t_gp1 + d.o_fo / d.o_gp1) / 2, d.lg_fo)       # game faceoff environment
Xf = pd.DataFrame({"game_fo": gfo, "home": d.is_home.astype(float),
                   "pp_env": lg((d.t_pp_secs / d.t_gp1 + d.o_sh_secs / d.o_gp1) / 2 + 1, 240.0)})
pred_f, co_f = E.glm_loso(d, y_f, base_f, Xf)
say("coefs:", co_f)
base_f_or = E.base_rate(d, "fo", bf[0], bf[1], pri, toi_cols=("act_ev", "act_pp", "act_sh"))
cm = (d.P == "C").to_numpy()
E.report("FACEOFFS TAKEN (all skaters)", d, y_f, {"model": pred_f, "base": base_f, "ORACLE actual TOI": base_f_or * pred_f / base_f,
                                                   "season-to-date": d.s2d_fo.to_numpy(), "last 10": d.l10_fo.to_numpy()}, lines=None, out=out)
E.report("FACEOFFS TAKEN (centres only)", d, y_f, {"model": pred_f, "ORACLE actual TOI": base_f_or * pred_f / base_f,
                                                    "season-to-date": d.s2d_fo.to_numpy(), "last 10": d.l10_fo.to_numpy()}, lines=None, mask=cm.copy(), out=out)
regc = reg & cm
a_f = E.nb_alpha(y_f[regc], pred_f[regc])
E.calib("faceoffs taken (C)", y_f[regc], pred_f[regc], a_f, (9.5, 12.5, 15.5, 18.5), out=out)

# ------------------------------------------------------------------ FACEOFF WINS
say("\n" + "=" * 100 + "\nFACEOFF WINS / FO%")
pos_p = {P: d.loc[reg & (d.P == P).to_numpy(), "fo_w"].sum() / d.loc[reg & (d.P == P).to_numpy(), "fo"].sum() for P in ("C", "W")}
pos_p["D"] = 0.5
say("prior FO% by position:", {k: round(v, 3) for k, v in pos_p.items()})
y_fo = d.fo.to_numpy(float)
fom = reg & (y_fo > 0)


def opp_team_p():
    return ((d.o_fo_w + 50 * 0.5) / (d.o_fo + 100)).to_numpy()


best_p = None
for hl, K in itertools.product((40, 80, 160), (25, 50, 100, 200, 400)):
    pr = d.P.map(pos_p).to_numpy()
    p = ((d[f"p{hl}_fo_w"] + K * pr) / (d[f"p{hl}_fo"] + K)).to_numpy()
    po = opp_team_p()
    pl5 = p * (1 - po) / (p * (1 - po) + po * (1 - p))
    for nm, pp in (("own", p), ("log5 vs opp team", pl5)):
        ll = -np.sum(d.fo_w[fom] * np.log(pp[fom]) + (d.fo[fom] - d.fo_w[fom]) * np.log(1 - pp[fom])) / y_fo[fom].sum()
        if best_p is None or ll < best_p[0]:
            best_p = (ll, hl, K, nm, pp)
p50 = -np.log(0.5)
pr = d.P.map(pos_p).to_numpy()
llpos = -np.sum(d.fo_w[fom] * np.log(pr[fom]) + (d.fo[fom] - d.fo_w[fom]) * np.log(1 - pr[fom])) / y_fo[fom].sum()
s2dp = (d.s2d_fo_w / d.s2d_fo).clip(0.05, 0.95).fillna(pd.Series(pr)).to_numpy()
lls2d = -np.sum(d.fo_w[fom] * np.log(s2dp[fom]) + (d.fo[fom] - d.fo_w[fom]) * np.log(1 - s2dp[fom])) / y_fo[fom].sum()
say(f"per-draw log loss: coin flip {p50:.5f}, position prior {llpos:.5f}, season-to-date FO% {lls2d:.5f}, "
    f"best EW (hl {best_p[1]}, K {best_p[2]} draws, {best_p[3]}) {best_p[0]:.5f}")
# home ice on draws (home centre puts stick down last)
hm = fom & d.is_home.to_numpy()
say(f"home skaters' FO% {d.fo_w[hm].sum() / d.fo[hm].sum():.4f}; predicted {np.sum(best_p[4][hm] * y_fo[hm]) / y_fo[hm].sum():.4f}")
p_win = best_p[4]
# add a home logit bump fitted on train seasons
logit = np.log(p_win / (1 - p_win))
import statsmodels.api as sm
pred_w = np.full(len(d), np.nan)
for s in E.TEST:
    tr = fom & (d.season != s).to_numpy()
    X = np.c_[np.ones(tr.sum()), d.is_home[tr].astype(float)]
    yy = np.c_[d.fo_w[tr], d.fo[tr] - d.fo_w[tr]]
    m = sm.GLM(yy, X, family=sm.families.Binomial(), offset=logit[tr]).fit()
    te = (d.season == s).to_numpy()
    pw = 1 / (1 + np.exp(-(logit[te] + m.params[0] + m.params[1] * d.is_home[te].astype(float))))
    pred_w[te] = pred_f[te] * pw
    say(f"  held-out {s}: home logit {m.params[1]:+.3f} (≈{(1 / (1 + np.exp(-m.params[1])) - .5) * 100:+.1f} pts FO%), const {m.params[0]:+.3f}")
E.report("FACEOFF WINS (centres)", d, y_w, {"model": pred_w, "model with ORACLE draws taken": y_f * pred_w / np.where(pred_f > 0, pred_f, np.nan),
                                            "season-to-date": d.s2d_fo_w.to_numpy(), "last 10": d.l10_fo_w.to_numpy()},
         lines=None, mask=cm.copy(), out=out)
a_w = E.nb_alpha(y_w[regc], pred_w[regc])
E.calib("faceoff wins (C)", y_w[regc], pred_w[regc], a_w, (4.5, 6.5, 8.5, 10.5), out=out)

# ------------------------------------------------------------------ TEAM totals (sum of skaters)
say("\n" + "=" * 100 + "\nTEAM TOTALS (sum of projected skaters vs team EW baseline)")
d["ph"], d["pb"], d["pf"], d["pw"] = pred_h, pred_b, pred_f, pred_w
tm = d[reg].groupby(["game_id", "team", "season"]).agg(ph=("ph", "sum"), pb=("pb", "sum"), pw=("pw", "sum"), pf=("pf", "sum"),
                                                       hits=("team_hits", "first"), blk=("team_blk", "first"),
                                                       fow=("team_fo_w", "first"), fo=("team_fo", "first"),
                                                       t_hits=("t_hits", "first"), t_blk=("t_blk", "first"), t_gp=("t_gp1", "first"),
                                                       t_fo_w=("t_fo_w", "first")).reset_index()
tm = tm[tm.t_gp > 0]
for c, p, b in (("hits", "ph", "t_hits"), ("blk", "pb", "t_blk"), ("fow", "pw", "t_fo_w")):
    yb = tm[b] / tm.t_gp
    say(f"  team {c}: model MAE {np.abs(tm[c] - tm[p]).mean():.3f} r {np.corrcoef(tm[c], tm[p])[0, 1]:.3f} mean {tm[p].mean():.2f}/{tm[c].mean():.2f}"
        f" | team EW(20) MAE {np.abs(tm[c] - yb).mean():.3f} r {np.corrcoef(tm[c], yb)[0, 1]:.3f} | constant MAE {np.abs(tm[c] - tm[c].mean()).mean():.3f}")
g = tm.groupby("game_id").agg(ph=("ph", "sum"), hits=("hits", "sum"), pb=("pb", "sum"), blk=("blk", "sum"))
say(f"  game total hits: r {np.corrcoef(g.hits, g.ph)[0, 1]:.3f} MAE {np.abs(g.hits - g.ph).mean():.2f} vs const {np.abs(g.hits - g.hits.mean()).mean():.2f}")
say(f"  game total blocks: r {np.corrcoef(g.blk, g.pb)[0, 1]:.3f} MAE {np.abs(g.blk - g.pb).mean():.2f} vs const {np.abs(g.blk - g.blk.mean()).mean():.2f}")
tm["team_fo_pct"] = tm.fow / tm.fo
tm["pred_pct"] = tm.pw / tm.pf
say(f"  team FO% r {np.corrcoef(tm.team_fo_pct, tm.pred_pct)[0, 1]:.3f}; P(team wins more draws) AUC-ish check below")

# ------------------------------------------------------------------ tiers / fairness
say("\n" + "=" * 100 + "\nCALIBRATION BY PREDICTION DECILE (pred/actual ratio)")
for nm, y, p, m in (("hits", y_h, pred_h, reg), ("blocks", y_b, pred_b, reg), ("fo taken C", y_f, pred_f, regc), ("fo wins C", y_w, pred_w, regc)):
    q = pd.qcut(p[m], 10, labels=False, duplicates="drop")
    r = pd.DataFrame({"q": q, "y": y[m], "p": p[m]}).groupby("q").sum()
    say(f"  {nm}: " + " ".join(f"{v:.2f}" for v in (r.p / r.y)))
for nm, y, p in (("hits", y_h, pred_h), ("blocks", y_b, pred_b)):
    r = pd.DataFrame({"P": d.P[reg], "s": d.season[reg], "y": y[reg], "p": p[reg]}).groupby(["P", "s"]).sum()
    say(f"  {nm} by position x season pred/act: " + ", ".join(f"{k[0]}{k[1]}:{v:.3f}" for k, v in (r.p / r.y).items()))

d[["game_id", "player", "season", "game_type", "P", "team", "ph", "pb", "pf", "pw", "hits", "blk", "fo", "fo_w"]].to_parquet("research/_cache/hbf/preds.parquet", index=False)
out.close()
