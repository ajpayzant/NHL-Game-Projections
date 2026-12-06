"""Round 2 of the hits / blocks / faceoffs study: python -m research.hbf_round2 -> research/hbf_round2_out.txt

Fixes tried on top of research.hbf_run:
  1. league drift: rates relative to the league rate at the time (like the tool's shots), then x the
     current league rate (EW over earlier game-days)
  2. multi-horizon base: log-linear GLM on log rates at several half-lives instead of one HL + prior
  3. faceoffs taken: player's share of his team's draws, rescaled so the team's dressed skaters add up
     to the game's expected draws
  4. rink scorer factor: memory sweep
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import ew
from research import hbf_eval as E
from research.hbf_common import H

out = open("research/hbf_round2_out.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=out, flush=True)
    print(*a, flush=True)


ST = ("ev", "pp", "sh")
EVS = ("hits", "blk", "fo")
HLS = (5, 20, 80, 160)

ft = pd.read_parquet(H / "ft.parquet")
ft["P"] = np.where(ft.pos == "D", "D", np.where(ft.pos == "C", "C", "W"))
ft = ft.sort_values(["date", "game_id", "player"]).reset_index(drop=True)

# ---- 1. league rate per (P, event, strength) by date, EW over earlier game-days (HL 30 days)
daily = ft[ft.game_type == 2].groupby(["date", "P"])[[f"{e}_{s}" for e in EVS for s in ST] + [f"toi_{s}" for s in ST]].sum()
daily = daily.unstack("P").fillna(0)
daily.columns = [f"{a}|{b}" for a, b in daily.columns]
daily = daily.reset_index()
daily["season"] = 0
daily["k"] = 0
cols = [c for c in daily.columns if "|" in c]
ed = ew.pregame(daily, "k", cols, 30)
L = {}
for P in ("C", "W", "D"):
    for e in EVS:
        for s in ST:
            L[(P, e, s)] = pd.Series((ed[f"{e}_{s}|{P}"] / ed[f"toi_{s}|{P}"].replace(0, np.nan)).to_numpy(), index=daily.date)
# map to rows (playoff days carry the last regular-season value)
dates = pd.Series(sorted(ft.date.unique()))
for (P, e, s), ser in L.items():
    L[(P, e, s)] = ser.reindex(dates).ffill().bfill()
lr = {}
for e in EVS:
    for s in ST:
        v = np.zeros(len(ft))
        for P in ("C", "W", "D"):
            m = (ft.P == P).to_numpy()
            v[m] = L[(P, e, s)].reindex(ft.date[m]).to_numpy()
        lr[(e, s)] = v
        ft[f"lr_{e}_{s}"] = v
        ft[f"x_{e}_{s}"] = ft[f"toi_{s}"].to_numpy() * v      # expected events at the league rate
say("league per-60 EV hits by season (D):", (ft[ft.P == "D"].groupby("season").lr_hits_ev.mean() * 3600).round(3).to_dict())

xcols = [f"x_{e}_{s}" for e in EVS for s in ST]
for hl in HLS:
    e_ = ew.pregame(ft, "player", xcols, hl, 20)
    ft[[f"p{hl}_{c}" for c in xcols]] = e_.to_numpy()

# ---- 3. faceoff share of team draws (player draws / team draws in games he played), EW
ft["tfo"] = ft.team_fo
for hl in HLS:
    e_ = ew.pregame(ft, "player", ["fo", "tfo"], hl, 20)
    ft[f"p{hl}_fo_share"] = (e_["fo"] / e_["tfo"].replace(0, np.nan)).to_numpy()

d = ft.merge(pd.read_parquet("data/backtest/backtest_last.parquet",
                             columns=["game_id", "player", "toi_hat", "toi_ev_hat", "toi_pp_hat", "toi_sh_hat"]), on=["game_id", "player"])
d = d[d.season.isin(E.TEST)].reset_index(drop=True)
reg = (d.game_type == 2).to_numpy()
say(f"rows {len(d):,}")


def lg(x, ref):
    return np.log(np.clip(x / ref, 0.3, 3.0))


def rel_base(ev, hl, K):
    """sum over strengths of projected minutes x relative rate x current league rate"""
    mu = np.zeros(len(d))
    for s, tc in zip(ST, ("toi_ev_hat", "toi_pp_hat", "toi_sh_hat")):
        rel = (d[f"p{hl}_{ev}_{s}"] + K) / (d[f"p{hl}_x_{ev}_{s}"] + K)
        mu += d[tc].fillna(0).to_numpy() * 60 * d[f"lr_{ev}_{s}"].to_numpy() * rel.to_numpy()
    return mu


def by_season(y, p, m):
    r = pd.DataFrame({"s": d.season[m], "y": y[m], "p": p[m]}).groupby("s").sum()
    return " ".join(f"{s}:{v:.3f}" for s, v in (r.p / r.y).items())


pri = E.priors(d, 80)
y = {"hits": d.hits.to_numpy(float), "blk": d.blk.to_numpy(float), "fo": d.fo.to_numpy(float), "fo_w": d.fo_w.to_numpy(float)}

# context X (same as round 1)
XC = {
    "hits": pd.DataFrame({"rink": d.rink_hits.fillna(0), "opp_hits_tkn": lg(d.o_hits_tkn / d.o_gp1, d.lg_hits),
                          "own_poss": lg(d.t_att_ag / d.t_att_for, 1.0), "home": d.is_home.astype(float)}),
    "blk": pd.DataFrame({"rink": d.rink_blk.fillna(0), "opp_att": lg(d.o_att_for / d.o_gp1, d.lg_att_for),
                         "opp_blocked_share": lg(d.o_att_for_blk / d.o_att_for, d.lg_att_for_blk / d.lg_att_for),
                         "own_att_ag": lg(d.t_att_ag / d.t_gp1, d.lg_att_for), "home": d.is_home.astype(float)}),
}

res = {}
for ev, (hl0, K0) in (("hits", (20, 8 * 60)), ("blk", (80, 120 * 60))):
    say("\n" + "=" * 90 + f"\n{ev.upper()}")
    b_abs = E.base_rate(d, ev, hl0, K0, pri)
    p_abs, _ = E.glm_loso(d, y[ev], b_abs, XC[ev])
    say(f"  round 1 (absolute rate)    dev {E.dev(y[ev][reg], p_abs[reg]):.5f}  pred/act by season {by_season(y[ev], p_abs, reg)}")
    best = None
    for hl in HLS:
        for K in (0.5, 1, 2, 4, 8, 16):
            b = rel_base(ev, hl, K)
            dv = E.dev(y[ev][reg], b[reg])
            if best is None or dv < best[0]:
                best = (dv, hl, K, b)
    b_rel = best[3]
    p_rel, co = E.glm_loso(d, y[ev], b_rel, XC[ev])
    say(f"  league-relative (hl {best[1]}, K {best[2]} events) dev {E.dev(y[ev][reg], p_rel[reg]):.5f}  pred/act by season {by_season(y[ev], p_rel, reg)}")
    say(f"    coefs {co}")
    # multi-horizon: log relative rates at each HL as GLM features, offset = minutes x league rate
    off = np.zeros(len(d))
    for s, tc in zip(ST, ("toi_ev_hat", "toi_pp_hat", "toi_sh_hat")):
        off += d[tc].fillna(0).to_numpy() * 60 * d[f"lr_{ev}_{s}"].to_numpy()
    Xm = pd.DataFrame({f"lrel{hl}": np.log((sum(d[f"p{hl}_{ev}_{s}"] for s in ST) + 1) / (sum(d[f"p{hl}_x_{ev}_{s}"] for s in ST) + 1)) for hl in HLS})
    p_mh, co_mh = E.glm_loso(d, y[ev], off, pd.concat([Xm, XC[ev]], axis=1))
    say(f"  multi-horizon              dev {E.dev(y[ev][reg], p_mh[reg]):.5f}  pred/act by season {by_season(y[ev], p_mh, reg)}")
    say(f"    coefs {co_mh[2025]}")
    res[ev] = (p_abs, p_rel, p_mh)
    for nm, p in (("round1", p_abs), ("relative", p_rel), ("multi", p_mh)):
        q = pd.qcut(p[reg], 10, labels=False, duplicates="drop")
        r = pd.DataFrame({"q": q, "y": y[ev][reg], "p": p[reg]}).groupby("q").sum()
        say(f"    {nm} decile pred/act: " + " ".join(f"{v:.2f}" for v in (r.p / r.y)))

# ---- rink memory sweep (hits): rebuild rink factor at several HLs / K from team table
say("\n" + "=" * 90 + "\nRINK FACTOR MEMORY (hits / blocks)")
t = pd.read_parquet(H / "team_ft.parquet")
from research.hbf_common import teams
tt = teams()
tt["game_hits"] = tt.hits + tt.opp_hits
tt["game_blk"] = tt.blk + tt.opp_blk


def rink_factor(hl, K, col):
    home = tt[tt.is_home].copy(); road = tt[~tt.is_home].copy()
    home["one"] = 1.0; road["one"] = 1.0
    eh = ew.pregame(home, "team", [col, "one"], hl, hl / 4)
    er = ew.pregame(road, "team", [col, "one"], hl, hl / 4)
    home[["h", "hn"]] = eh.to_numpy(); road[["r", "rn"]] = er.to_numpy()
    road["r"] += road[col]; road["rn"] += 1
    home["dt"] = pd.to_datetime(home.date); road["dt"] = pd.to_datetime(road.date)
    m = pd.merge_asof(home.sort_values("dt"), road[["team", "dt", "r", "rn"]].sort_values("dt"), on="dt", by="team", allow_exact_matches=False)
    rm = m.r / m.rn
    m["f"] = np.log(((m.h + K * rm) / (m.hn + K)) / rm)
    return m.set_index("game_id").f


for ev, col, idx in (("hits", "game_hits", 0), ("blk", "game_blk", 0)):
    p_base = res[ev][1]
    rows = []
    for hl in (20, 41, 82, 164):
        for K in (5, 15, 40):
            f = rink_factor(hl, K, col).reindex(d.game_id).fillna(0).to_numpy()
            X = XC[ev].copy(); X["rink"] = f
            # refit with the relative base, rink only changes
            b = p_base / np.exp(0)  # p_base already includes old rink; use the no-context relative base instead
            rows.append((hl, K, f))
    # evaluate on the relative base without context
    best = None
    for hl, K, f in rows:
        X = XC[ev].copy(); X["rink"] = f
        mu = res[ev][1]
        b_rel = mu  # placeholder
    # simpler: GLM with rink only on top of round-1 relative predictions minus their rink effect is messy; refit fully
    for hl, K, f in rows:
        X = XC[ev].copy(); X["rink"] = f
        best_hl = None
        p, co = E.glm_loso(d, y[ev], rel_base(ev, 20 if ev == "hits" else 80, 2), X)
        say(f"  {ev} rink hl {hl} home games, K {K}: dev {E.dev(y[ev][reg], p[reg]):.5f} rink coef {[co[s]['rink'] for s in E.TEST]}")
    p0, _ = E.glm_loso(d, y[ev], rel_base(ev, 20 if ev == "hits" else 80, 2), XC[ev].drop(columns="rink"))
    say(f"  {ev} NO rink: dev {E.dev(y[ev][reg], p0[reg]):.5f}")

# ---- FACEOFFS TAKEN: team-share approach
say("\n" + "=" * 90 + "\nFACEOFFS TAKEN")
yf = y["fo"]
cm = (d.P == "C").to_numpy()
b1 = E.base_rate(d, "fo", 5, 3 * 60, pri)
p1, _ = E.glm_loso(d, yf, b1, pd.DataFrame({"home": d.is_home.astype(float)}))
say(f"  round 1: dev all {E.dev(yf[reg], p1[reg]):.5f}  C {E.dev(yf[reg & cm], p1[reg & cm]):.5f}")
# expected game draws: avg of both teams' EW draws per game
game_fo = ((d.t_fo / d.t_gp1) + (d.o_fo / d.o_gp1)) / 2
for hlset in ((5,), (5, 20), (5, 20, 80), (5, 20, 160)):
    # share = GLM-free blend: geometric mean weighted toward short
    sh = np.zeros(len(d)); wsum = 0
    for i, hl in enumerate(hlset):
        w = [1.0, 0.5, 0.25][i]
        sh += w * d[f"p{hl}_fo_share"].fillna(0).to_numpy(); wsum += w
    sh /= wsum
    # scale by projected TOI relative to his usual TOI (a centre with fewer minutes takes fewer draws)
    usual = (d.p5_toi_ev + d.p5_toi_pp + d.p5_toi_sh) / (ew_n := 1)
    raw = sh * game_fo.to_numpy()
    # rescale within team-game so dressed skaters sum to the game draws
    tmp = pd.DataFrame({"g": d.game_id, "t": d.team, "raw": raw})
    tot = tmp.groupby(["g", "t"]).raw.transform("sum").to_numpy()
    p_sh = np.where(tot > 0, raw / tot * game_fo.to_numpy(), raw)
    say(f"  share blend {hlset}: dev all {E.dev(yf[reg], p_sh[reg]):.5f}  C {E.dev(yf[reg & cm], p_sh[reg & cm]):.5f}")
# share x TOI: GLM with log share (several HL) + log projected TOI ratio, offset = game draws
Xs = pd.DataFrame({f"ls{hl}": np.log(d[f"p{hl}_fo_share"].fillna(0) + 0.002) for hl in HLS})
Xs["ltoi"] = np.log((d.toi_hat * 60 + 60) / ((d.p5_toi_ev + d.p5_toi_pp + d.p5_toi_sh) / np.maximum(1e-9, (1 - 0.5 ** (1 / 5)) ** -1 * (1 - 0.5 ** (np.minimum(d.gp_prev, 200) / 5))) + 60)).clip(-2, 2).fillna(0)
p_glm, co_f = E.glm_loso(d, yf, game_fo.to_numpy(), Xs)
tmp = pd.DataFrame({"g": d.game_id, "t": d.team, "raw": p_glm})
tot = tmp.groupby(["g", "t"]).raw.transform("sum").to_numpy()
p_glm_n = p_glm / tot * game_fo.to_numpy()
say(f"  share GLM: dev all {E.dev(yf[reg], p_glm[reg]):.5f}  C {E.dev(yf[reg & cm], p_glm[reg & cm]):.5f}; team-normalised all {E.dev(yf[reg], p_glm_n[reg]):.5f} C {E.dev(yf[reg & cm], p_glm_n[reg & cm]):.5f}")
say(f"    coefs {co_f[2025]}")
for nm, p in (("round1", p1), ("share GLM normalised", p_glm_n)):
    q = pd.qcut(p[reg & cm], 10, labels=False, duplicates="drop")
    r = pd.DataFrame({"q": q, "y": yf[reg & cm], "p": p[reg & cm]}).groupby("q").sum()
    a = E.nb_alpha(yf[reg & cm], p[reg & cm])
    say(f"    {nm} C decile pred/act: " + " ".join(f"{v:.2f}" for v in (r.p / r.y)) + f"  alpha {a:.3f}")
    E.calib(nm, yf[reg & cm], p[reg & cm], a, (9.5, 12.5, 15.5, 18.5), out=out)
pd.DataFrame({"game_id": d.game_id, "player": d.player, "pf2": p_glm_n, "ph2": res["hits"][1], "pb2": res["blk"][1]}).to_parquet(H / "preds2.parquet", index=False)
out.close()
