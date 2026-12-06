"""Round 4: extra context for hits / blocks on top of the league-relative base. -> research/hbf_round4_out.txt"""
import numpy as np, pandas as pd
from research import hbf_eval as E
from research.hbf_common import H
import research.hbf_round2 as R2  # rebuilds the round-2 frame (d, rel_base, XC)
d, y, XC, reg, rel_base, lg = R2.d, R2.y, R2.XC, R2.reg, R2.rel_base, R2.lg
out = open("research/hbf_round4_out.txt", "w", encoding="utf-8")
def say(*a): print(*a, file=out, flush=True); print(*a, flush=True)
bt = pd.read_parquet("data/backtest/backtest_last.parquet", columns=["game_id", "player", "line", "pp_unit", "g_hat", "a_hat"])
tm = pd.read_parquet("data/backtest/backtest_last.parquet", columns=["game_id", "team", "g_hat"]).groupby(["game_id", "team"]).g_hat.sum().rename("tg").reset_index()
d = d.merge(bt, on=["game_id", "player"], how="left")
d = d.merge(tm, on=["game_id", "team"], how="left").merge(tm.rename(columns={"team": "opp", "tg": "og"}), on=["game_id", "opp"], how="left")
reg = (d.game_type == 2).to_numpy()
d["fav"] = np.log((d.tg + .5) / (d.og + .5)).fillna(0)     # projected goal ratio: pregame strength
d["b2b"] = 0.0
dt = pd.to_datetime(d.date)
last = d.sort_values("date").groupby("player").date.shift(1)
d["b2b"] = ((dt - pd.to_datetime(last.reindex(d.index))).dt.days == 1).astype(float)
for ev, hl, K in (("hits", 20, 1), ("blk", 80, 8)):
    b = rel_base(ev, hl, K)
    X0 = XC[ev].drop(columns="rink")
    p0, _ = E.glm_loso(d, y[ev], b, X0)
    say(f"\n{ev.upper()} base (relative + context, no rink) dev {E.dev(y[ev][reg], p0[reg]):.5f}")
    extra = {"fav (pregame strength)": pd.DataFrame({"fav": d.fav}),
             "b2b": pd.DataFrame({"b2b": d.b2b}),
             "line slot dummies": pd.get_dummies(d.line.fillna(0).astype(int).astype(str), prefix="ln", drop_first=True).astype(float),
             "pp unit": pd.get_dummies(d.pp_unit.fillna(0).astype(int).astype(str), prefix="pp", drop_first=True).astype(float),
             "position": pd.get_dummies(d.P, prefix="P", drop_first=True).astype(float)}
    for nm, X in extra.items():
        p, co = E.glm_loso(d, y[ev], b, pd.concat([X0, X], axis=1))
        ks = list(X.columns)
        say(f"  + {nm:24s} dev {E.dev(y[ev][reg], p[reg]):.5f} ({(E.dev(y[ev][reg], p[reg]) / E.dev(y[ev][reg], p0[reg]) - 1) * 100:+.3f}%)  coefs " + str({s: [co[s][k] for k in ks] for s in E.TEST}))
    # players with big TOI change vs usual: calibration
    usual = (d.p20_toi_ev + d.p20_toi_pp + d.p20_toi_sh)
    r = pd.DataFrame({"P": d.P, "line": d.line, "y": y[ev], "p": p0})[reg].groupby(["P", "line"]).sum()
    say("  pred/act by position x line: " + ", ".join(f"{k[0]}{int(k[1])}:{v:.3f}" for k, v in (r.p / r.y).items() if r.loc[k, 'y'] > 500))
    a = E.nb_alpha(y[ev][reg], p0[reg])
    E.calib(ev, y[ev][reg], p0[reg], a, (0.5, 1.5, 2.5, 3.5, 4.5), out=out)
    # early season (first 10 team games)
    early = reg & (d.groupby(["team", "season"]).date.rank(method="dense") <= 10).to_numpy()
    say(f"  early season (team games 1-10) pred/act {p0[early].sum() / y[ev][early].sum():.3f}, dev {E.dev(y[ev][early], p0[early]):.4f}; rookies (<20 prior GP) pred/act {p0[reg & (d.gp_prev < 20).to_numpy()].sum() / y[ev][reg & (d.gp_prev < 20).to_numpy()].sum():.3f}")
    # per-player bias persistence: is residual per player-season predictable from prior season? (would mean under-reacting)
    rr = pd.DataFrame({"pl": d.player, "s": d.season, "y": y[ev], "p": p0})[reg].groupby(["pl", "s"]).sum()
    rr = rr[rr.p > 20]; rr["r"] = np.log(rr.y / rr.p)
    w = rr.r.unstack()
    say(f"  player-season log(act/pred) sd {rr.r.std():.3f}; corr with next season " + str([round(w[s].corr(w[s + 1]), 3) for s in (2023, 2024)]))
out.close()
