"""Round 6: playoffs + team-total blend. -> research/hbf_round6_out.txt"""
import numpy as np, pandas as pd
from research import hbf_eval as E
import research.hbf_round2 as R2
d, y, XC, rel_base = R2.d, R2.y, R2.XC, R2.rel_base
out = open("research/hbf_round6_out.txt", "w", encoding="utf-8")
def say(*a): print(*a, file=out, flush=True); print(*a, flush=True)
po = (d.game_type == 3).to_numpy(); reg = ~po
P = {}
for ev, hl, K in (("hits", 20, 1), ("blk", 80, 8)):
    b = rel_base(ev, hl, K)
    X0 = XC[ev].drop(columns="rink")
    p, _ = E.glm_loso(d, y[ev], b, X0)
    P[ev] = p
    r = pd.DataFrame({"s": d.season[po], "y": y[ev][po], "p": p[po]}).groupby("s").sum()
    say(f"{ev}: playoffs pred/act by season " + " ".join(f"{s}:{v:.3f}" for s, v in (r.p / r.y).items()) + f"  (regular {p[reg].sum() / y[ev][reg].sum():.3f})")
    # playoff term fitted on all games
    Xp = X0.assign(playoffs=po.astype(float))
    pp = np.full(len(d), np.nan)
    import statsmodels.api as sm
    for s in E.TEST:
        ok = np.isfinite(b) & (b > 0) & Xp.notna().all(axis=1).to_numpy()
        tr = ok & (d.season != s).to_numpy(); te = ok & (d.season == s).to_numpy()
        Xc = Xp.assign(const=1.0)
        m = sm.GLM(y[ev][tr], Xc[tr], family=sm.families.Poisson(), offset=np.log(b[tr])).fit()
        pp[te] = b[te] * np.exp(Xc[te].to_numpy() @ m.params.to_numpy())
        say(f"   held-out {s}: playoff coef {m.params['playoffs']:+.3f}")
    mm = po & np.isfinite(pp)
    say(f"   playoff dev {E.dev(y[ev][mm], p[mm]):.4f} -> {E.dev(y[ev][mm], pp[mm]):.4f}; pred/act {pp[mm].sum() / y[ev][mm].sum():.3f}")
# team totals: player sum vs blend with team EW
d["ph"], d["pb"] = P["hits"], P["blk"]
tm = d[reg].groupby(["game_id", "team", "season"]).agg(ph=("ph", "sum"), pb=("pb", "sum"), hits=("team_hits", "first"), blk=("team_blk", "first"),
     th=("t_hits", "first"), tb=("t_blk", "first"), n=("t_gp1", "first"), ohk=("o_hits_tkn", "first"), on=("o_gp1", "first")).reset_index()
tm = tm[tm.n > 3]
for c, p, t in (("hits", "ph", "th"), ("blk", "pb", "tb")):
    tew = tm[t] / tm.n
    for w in (0, 0.2, 0.4):
        bl = (1 - w) * tm[p] + w * tew * tm[p].mean() / tew.mean()
        say(f"  team {c} blend w_team={w}: r {np.corrcoef(tm[c], bl)[0, 1]:.3f} MAE {np.abs(tm[c] - bl).mean():.3f} dev {E.dev(tm[c].to_numpy(float), bl.to_numpy()):.4f}")
    # team-level dispersion (for team over/under probabilities)
    a = E.nb_alpha(tm[c].to_numpy(float), tm[p].to_numpy())
    say(f"  team {c} NB alpha {a:.3f} (var/mean at mean {1 + a * tm[p].mean():.2f}); sum-of-players Poisson would understate spread")
out.close()
