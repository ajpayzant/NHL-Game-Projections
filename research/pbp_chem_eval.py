"""Does linemate chemistry / WOWY add to the current model? python -m research.pbp_chem_eval
(after research.pbp_build and research.pbp_chem_build) -> research/pbp_chem_out.txt

For each test season (2023-26, regular season) the current model (USE_PHASES, USE_SHOT_TERMS,
USE_TAIL_FIX) is fitted on 2021..season-1. Each candidate is a residual Poisson GLM on top of the
model's projection (offset log mu): fitted on the two training seasons before the test season
(the model's own in-sample projections there), applied to the test season. Baseline = the same
residual GLM with a constant only. Pregame features only (EW sums over earlier games).

Candidates (each averaged over tonight's mates: F -> two forward mates, D -> his partner):
    chem_xgf / chem_sf / chem_gf   pair on-ice 5v5 rate together vs what the two players'
                                   individual on-ice rates predict (product / league), shrunk
    wowy_sog / wowy_pts            his individual 5v5 rate while with that mate vs his overall
    out_sog / out_pts              his rate without his usual top mate (last game's), when that
                                   mate is not on his line tonight (only moves with actual lines)
Mates: 'last' = last game's lines (the backtest's pregame lineup), 'actual' = tonight's lines
(an upper bound: live lineups sit between the two).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import backtest as B
import model

OUT = Path(__file__).with_name("pbp_chem_out.txt")
CACHE = Path(__file__).parent / "_cache"
K_CHEM = {"xgf": 6000.0, "sf": 6000.0, "gf": 20000.0}     # seconds of prior at the expected rate
K_WOWY = {"i_sog": 6000.0, "i_pts": 15000.0}
K_IND = 3600.0
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


f = pd.read_parquet(CACHE / "ft_last.parquet")
f = f[f.season.between(2021, 2026)].copy()
f["date"] = pd.to_datetime(f.date)
f["row"] = np.arange(len(f))
pairs = pd.read_parquet(CACHE / "pbp" / "chem_pairs.parquet")
ind = pd.read_parquet(CACHE / "pbp" / "chem_ind.parquet")
pairs["date"], ind["date"] = pd.to_datetime(pairs.date), pd.to_datetime(ind.date)
VALS = ["secs", "xgf", "sf", "gf", "i_sog", "i_g", "i_pts"]

# league 5v5 on-ice rates per second (by season: a level only; every feature is a ratio)
lg = ind.groupby("season")[["secs", "xgf", "sf", "gf"]].sum()
LG = {c: (lg[c] / lg.secs).to_dict() for c in ("xgf", "sf", "gf")}

# individual pregame state at each player-game (exact game row)
I = ind[["game_id", "player"] + [f"e_{c}" for c in VALS]]
f = f.merge(I, on=["game_id", "player"], how="left")
f["player"] = f.player.astype("int64")


def pair_state(targets: pd.DataFrame) -> pd.DataFrame:
    """Pregame pair sums for (row, date, player, other): the pair's state after its last game
    together before this date."""
    t = targets.dropna(subset=["other"]).copy()
    t["other"] = t.other.astype("int64")
    t["key"] = t.player * 10_000_000 + t.other
    p = pairs[["key", "date"] + [f"post_{c}" for c in VALS]].sort_values("date")
    t = pd.merge_asof(t.sort_values("date"), p, on="date", by="key", allow_exact_matches=False)
    return t


def ind_state(targets: pd.DataFrame, who: str) -> pd.DataFrame:
    p = ind[["player", "date"] + [f"post_{c}" for c in VALS]].rename(columns={"player": who}).sort_values("date")
    t = targets.copy()
    t[who] = t[who].astype("int64")
    return pd.merge_asof(t.sort_values("date"), p, on="date", by=who, allow_exact_matches=False)


def features(mate_cols: dict, scale: float = 1.0) -> pd.DataFrame:
    """Per-row averaged log features for the mates in mate_cols {'F': [...], 'D': [...]}."""
    tg = []
    for grp, cols in mate_cols.items():
        sub = f[f.grp == grp]
        for c in cols:
            tg.append(sub[["row", "date", "season", "player"]].assign(other=sub[c].to_numpy()))
    t = pd.concat(tg, ignore_index=True)
    t = t[t.other.notna() & (t.other > 0)]
    t = pair_state(t)
    q = ind_state(t[["row", "date", "other"]].assign(i=np.arange(len(t))), "other").sort_values("i")
    t = t.reset_index(drop=True)
    q = q.set_index("i").reindex(np.arange(len(t)))
    me = f.set_index("row").loc[t.row]
    out = pd.DataFrame({"row": t.row.to_numpy()})
    lgv = {c: t.season.map(LG[c]).to_numpy() for c in ("xgf", "sf", "gf")}
    ps = np.nan_to_num(t.post_secs.to_numpy())
    for c in ("xgf", "sf", "gf"):
        L = lgv[c]
        rp = (np.nan_to_num(me[f"e_{c}"].to_numpy()) + K_IND * L) / (np.nan_to_num(me.e_secs.to_numpy()) + K_IND)
        rq = (np.nan_to_num(q[f"post_{c}"].to_numpy()) + K_IND * L) / (np.nan_to_num(q.post_secs.to_numpy()) + K_IND)
        E = rp * rq / L
        k = K_CHEM[c] * scale
        out[f"chem_{c}"] = np.log((np.nan_to_num(t[f"post_{c}"].to_numpy()) + k * E) / ((ps + k) * E))
    for c, nm in (("i_sog", "wowy_sog"), ("i_pts", "wowy_pts")):
        W = (np.nan_to_num(me[f"e_{c}"].to_numpy()) + 1e-3) / (np.nan_to_num(me.e_secs.to_numpy()) + 1.0)
        k = K_WOWY[c] * scale
        out[nm] = np.log((np.nan_to_num(t[f"post_{c}"].to_numpy()) + k * W) / ((ps + k) * W))
    out["shared"] = ps
    return out.groupby("row").mean()


def out_features(mates: dict) -> pd.DataFrame:
    """His rate without his usual top mate (last game's lm_f1 / lm_d1) when that mate is not
    among tonight's mates."""
    g = f.sort_values(["player", "date"])
    g["usual"] = np.where(g.grp == "D", g.groupby("player").lm_d1.shift(1), g.groupby("player").lm_f1.shift(1))
    u = g.usual.astype(float)
    mates_now = [g[c].astype(float).fillna(-1) for c in mates["F"]]
    d_now = g[mates["D"][0]].astype(float).fillna(-1)
    gone_f = u.notna() & (u != mates_now[0]) & (u != mates_now[1])
    gone_d = u.notna() & (u != d_now)
    g["gone"] = np.where(g.grp == "D", gone_d, gone_f)
    t = g[g.gone][["row", "date", "season", "player"]].assign(other=g.loc[g.gone, "usual"].to_numpy())
    t = pair_state(t).reset_index(drop=True)
    me = f.set_index("row").loc[t.row]
    out = pd.DataFrame({"row": t.row.to_numpy()})
    ps = np.nan_to_num(t.post_secs.to_numpy())
    for c, nm in (("i_sog", "out_sog"), ("i_pts", "out_pts")):
        n_all, s_all = np.nan_to_num(me[f"e_{c}"].to_numpy()), np.nan_to_num(me.e_secs.to_numpy())
        W = (n_all + 1e-3) / (s_all + 1.0)
        n_wo = np.clip(n_all - np.nan_to_num(t[f"post_{c}"].to_numpy()), 0, None)
        s_wo = np.clip(s_all - ps, 0, None)
        k = K_WOWY[c]
        out[nm] = np.log((n_wo + k * W) / ((s_wo + k) * W))
    say(f"  WOWY-out triggers on {g.gone.mean():.1%} of rows")
    return out.set_index("row")


MATES = {"last": {"F": ["given_m1", "given_m2"], "D": ["given_d1"]},
         "actual": {"F": ["lm_f1", "lm_f2"], "D": ["lm_d1"]}}
FEATS = {}
for name, mc in MATES.items():
    fe = features(mc)
    fe = fe.join(out_features(mc), how="outer")
    FEATS[name] = fe.reindex(np.arange(len(f))).fillna(0.0)
    say(f"[{name} mates] feature sd: " + " ".join(f"{c} {FEATS[name][c].std():.3f}" for c in FEATS[name].columns if c != "shared"))
for s_ in (0.5, 2.0):
    FEATS[f"last_k{s_}"] = features(MATES["last"], scale=s_).reindex(np.arange(len(f))).fillna(0.0)

TARGETS = {"sog": ("sog", ["sog_hat"]), "goals": ("goals", ["g_hat"]), "assists": ("assists", ["a_hat"]),
           "points": ("points", ["g_hat", "a_hat"])}
CANDS = {"sog": [["chem_sf"], ["chem_xgf"], ["wowy_sog"], ["out_sog"], ["chem_sf", "wowy_sog", "out_sog"]],
         "goals": [["chem_xgf"], ["chem_gf"], ["wowy_pts"], ["chem_xgf", "chem_gf", "wowy_pts"]],
         "assists": [["chem_xgf"], ["chem_gf"], ["wowy_pts"], ["out_pts"], ["chem_xgf", "chem_gf", "wowy_pts", "out_pts"]],
         "points": [["chem_xgf"], ["chem_gf"], ["wowy_pts"], ["out_pts"], ["chem_xgf", "chem_gf", "wowy_pts", "out_pts"]]}

preds = {}
for yr in (2023, 2024, 2025, 2026):
    co = model.fit(f[f.season.between(B.FIRST_TRAIN, yr - 1)])
    rows = f[f.season.between(yr - 2, yr) & (f.toi > 0) & (f.game_type == 2) & f.gp_16.gt(0)]
    p = model.predict(rows, co)
    preds[yr] = rows[["row", "season", "grp", "sog", "goals", "assists", "points"]].assign(
        sog_hat=p.sog_hat.to_numpy(), g_hat=p.g_hat.to_numpy(), a_hat=p.a_hat.to_numpy())
    print("fitted", yr, flush=True)


def resid_glm(tr, te, y, mu_tr, mu_te, cols):
    X_tr = sm.add_constant(tr[cols]) if cols else np.ones((len(tr), 1))
    X_te = sm.add_constant(te[cols], has_constant="add") if cols else np.ones((len(te), 1))
    m = sm.GLM(tr[y], X_tr, family=sm.families.Poisson(), offset=np.log(mu_tr)).fit()
    mu = mu_te * np.exp(np.asarray(X_te) @ np.asarray(m.params))
    return B.pois_dev(te[y], mu), m.params, m.bse


rows = []
for lines in ("last", "actual", "last_k0.5", "last_k2.0"):
    F_ = FEATS[lines]
    for stat, (y, hats) in TARGETS.items():
        for cols in CANDS[stat]:
            if lines.startswith("last_k") and any(c.startswith("out") for c in cols):
                continue
            for yr in (2023, 2024, 2025, 2026):
                d = preds[yr].join(F_, on="row")
                tr, te = d[d.season < yr], d[d.season == yr]
                mu_tr, mu_te = tr[hats].sum(axis=1).clip(1e-4), te[hats].sum(axis=1).clip(1e-4)
                base, _, _ = resid_glm(tr, te, y, mu_tr, mu_te, [])
                cand, par, se = resid_glm(tr, te, y, mu_tr, mu_te, cols)
                rows.append({"lines": lines, "stat": stat, "features": "+".join(cols), "season": yr, "n": len(te),
                             "base dev": base, "dev": cand, "change %": 100 * (cand / base - 1),
                             "coefs": " ".join(f"{c} {par[c]:+.3f}({se[c]:.3f})" for c in cols)})
    print("done", lines, flush=True)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
say("\nPER SEASON (change % in test deviance vs the current model; negative = better)")
say(R.round(4).to_string(index=False))
P = R.groupby(["lines", "stat", "features"]).apply(lambda g: pd.Series({
    "pooled change %": 100 * (np.average(g.dev, weights=g.n) / np.average(g["base dev"], weights=g.n) - 1),
    "seasons better": int((g["change %"] < 0).sum()), "worst season %": g["change %"].max()})).reset_index()
say("\nPOOLED 2023-27")
say(P.round(4).to_string(index=False))
OUT.write_text("\n".join(log), encoding="utf-8")
