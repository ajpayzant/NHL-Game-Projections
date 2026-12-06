"""Round 3: the play-by-play ideas not tested yet, plus a stress test of the one survivor.

    python -m research.pbp_round3

Same harness as research/pbp_means.py: each term goes on top of the model's walk-forward mean
(backtest_last) as a Poisson GLM with log(mean) as offset, leave-one-season-out over
2022-23..2024-25; the intercept is recalibrated on its own first so a term gets no credit for a
level fix. A term counts only if it helps in EVERY held-out season.

    state_player  score-adjusted player rates: how much his shot / goal history was inflated
                  by the score states he played in (teams shoot more when trailing)
    state_team    the same for his team's shot generation and the opponent's suppression
    blocks        opponent's share of attempts against that are blocked, x his own blocked share
    opp_ca        opponent's attempts allowed relative to shots allowed (how many it forces wide / blocked)
    opp_xga       opponent's expected goals allowed vs actual goals allowed (suppression on xG)
    on_xgf        his on-ice expected goals for vs actual on-ice goals for (assists / points)
    pen_*         lineup penalty rates: own drawing only, opponent taking only, both
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import ew
from research.pbp_means import dev, player_feats, test

PBP = Path(__file__).parent / "_cache" / "pbp"
pd.set_option("display.width", 230)
LEAGUE_SEASONS = range(2018, 2023)   # league score-state multipliers come from before the tests


def state_tables():
    st = pd.concat([pd.read_parquet(f) for f in sorted(PBP.glob("state_*.parquet"))])
    tg = pd.read_parquet(C.LAKE / "team_games.parquet")
    tg = tg[tg.game_type.isin([2, 3])].copy()
    tg["team"], tg["opp"] = tg.team.astype(str), tg.opp.astype(str)
    team_state = (st.groupby(["game_id", "home"])[["team_lead", "team_tied", "team_trail"]].first().reset_index()
                  .rename(columns={"home": "is_home"}))
    tg = tg.merge(team_state, on=["game_id", "is_home"], how="left")
    sh = pd.read_parquet(C.LAKE / "shots_xg.parquet", columns=["game_id", "season", "event", "team", "opp", "shooter", "score_diff"])
    sh["team"], sh["opp"] = sh.team.astype(str), sh.opp.astype(str)
    sh["state"] = np.sign(sh.score_diff).map({1: "lead", 0: "tied", -1: "trail"})
    sh["on_net"] = sh.event.isin(["sog", "goal"])
    sh["is_goal"] = sh.event == "goal"
    # league multipliers by score state: team SOG / goals per second in that state, vs overall
    lg = sh[sh.season.isin(LEAGUE_SEASONS)]
    secs = tg[tg.season.isin(LEAGUE_SEASONS)][["team_lead", "team_tied", "team_trail"]].sum()
    secs.index = ["lead", "tied", "trail"]
    m = {}
    for k, col in (("sog", "on_net"), ("g", "is_goal")):
        per = lg.groupby("state")[col].sum() / secs
        m[k] = per / (lg[col].sum() / secs.sum())
    return st, tg, sh, m


def heldout_rows(d, target, feats, rows=None):
    """Per-row held-out deviance (or abs miss for TOI) without / with the term, leave-one-season-out."""
    from research.pbp_means import TARGETS
    ycol, mucol = TARGETS[target]
    d = d if rows is None else d[rows]
    d = d.dropna(subset=feats + [mucol])
    y, mu = d[ycol].to_numpy(float), d[mucol].clip(lower=1e-4).to_numpy(float)
    X = sm.add_constant(d[feats].to_numpy(float))
    d0, d1 = np.empty(len(d)), np.empty(len(d))

    def unit(y, m):
        m = np.clip(m, 1e-6, None)
        return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m))
    for s in sorted(d.season.unique()):
        te = (d.season == s).to_numpy()
        if target == "toi":
            bb = np.linalg.lstsq(X[~te], y[~te] - mu[~te], rcond=None)[0]
            d0[te], d1[te] = np.abs(y[te] - mu[te]), np.abs(y[te] - mu[te] - X[te] @ bb)
            continue
        b0 = sm.GLM(y[~te], X[~te, :1], family=sm.families.Poisson(), offset=np.log(mu[~te])).fit().params
        bb = sm.GLM(y[~te], X[~te], family=sm.families.Poisson(), offset=np.log(mu[~te])).fit().params
        d0[te] = unit(y[te], mu[te] * np.exp(X[te, :1] @ b0))
        d1[te] = unit(y[te], mu[te] * np.exp(X[te] @ bb))
    return d.game_id.to_numpy(), d0, d1


def main():
    st, tg, sh, mult = state_tables()
    print("league multipliers by score state (rate in state / overall, 2017-22):")
    print(pd.DataFrame(mult).round(3).to_string(), "\n")

    b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
    b = b[b.game_type == 2].reset_index(drop=True)
    b["toi_min"] = b.toi / 60
    b["team"], b["opp"] = b.team.astype(str), b.opp.astype(str)
    b = b.merge(player_feats(), on=["game_id", "player"], how="left")

    # ---- player-level history features
    pg = pd.read_parquet(C.LAKE / "player_games.parquet",
                         columns=["game_id", "season", "date", "player", "ogf_ev", "oxgf_ev"])
    pg = pg.merge(st[["game_id", "player", "toi_lead", "toi_tied", "toi_trail"]], on=["game_id", "player"], how="left").fillna(0)
    att = sh.groupby(["game_id", "shooter"]).agg(att=("event", "size"), blk=("event", lambda e: (e == "block").sum()))
    att.index = att.index.set_names(["game_id", "player"])
    pg = pg.merge(att.reset_index(), on=["game_id", "player"], how="left").fillna({"att": 0, "blk": 0})
    pg["tot"] = pg.toi_lead + pg.toi_tied + pg.toi_trail
    for k in ("sog", "g"):
        pg[f"x_{k}"] = sum(pg[f"toi_{s}"] * mult[k][s] for s in ("lead", "tied", "trail"))
    pg = pg.sort_values(["date", "game_id"]).reset_index(drop=True)
    e = ew.pregame(pg, "player", ["tot", "x_sog", "x_g", "att", "blk", "ogf_ev", "oxgf_ev"], 80, 20)
    lg_blk = pg.blk.sum() / pg.att.sum()
    f = pg[["game_id", "player"]].copy()
    f["st_sog"] = np.log((e.x_sog + 600) / (e.tot + 600))          # history inflated (>0) by trailing
    f["st_g"] = np.log((e.x_g + 600) / (e.tot + 600))
    f["own_blk"] = (e.blk + 50 * lg_blk) / (e.att + 50) - lg_blk
    f["on_xgf"] = np.log((e.oxgf_ev + 20) / (e.ogf_ev + 20))
    b = b.merge(f, on=["game_id", "player"], how="left")

    # ---- team-level features
    tg = tg.sort_values(["date", "game_id"]).reset_index(drop=True)
    tg[["team_lead", "team_tied", "team_trail"]] = tg[["team_lead", "team_tied", "team_trail"]].fillna(0)
    tg["tot"] = tg.team_lead + tg.team_tied + tg.team_trail
    tg["x_for"] = sum(tg[f"team_{s}"] * mult["sog"][s] for s in ("lead", "tied", "trail"))
    # shots AGAINST a team when it leads = shots by a trailing opponent
    mirror = {"lead": "trail", "tied": "tied", "trail": "lead"}
    tg["x_against"] = sum(tg[f"team_{s}"] * mult["sog"][mirror[s]] for s in ("lead", "tied", "trail"))
    blk_against = sh.groupby(["game_id", "opp"]).agg(att_a=("event", "size"), blk_a=("event", lambda e: (e == "block").sum()))
    blk_against.index = blk_against.index.set_names(["game_id", "team"])
    tg = tg.merge(blk_against.reset_index(), on=["game_id", "team"], how="left").fillna({"att_a": 0, "blk_a": 0})
    tg["ca"], tg["sa"] = tg.ca_ev + tg.ca_pp + tg.ca_sh, tg.sa_ev + tg.sa_pp + tg.sa_sh
    tg["xga"] = tg.xga_ev + tg.xga_pp + tg.xga_sh
    tg["one"] = 1.0
    e5 = ew.pregame(tg, "team", ["tot", "x_for"], 5, 10)
    e20 = ew.pregame(tg, "team", ["tot", "x_against", "att_a", "blk_a", "ca", "sa"], 20, 10)
    e40 = ew.pregame(tg, "team", ["one", "xga", "goals_against"], 40, 10)
    lg_b = tg.blk_a.sum() / tg.att_a.sum()
    lg_ratio = tg.ca.sum() / tg.sa.sum()
    lg_ga = tg.goals_against.mean()
    T = tg[["game_id", "team"]].copy()
    T["st_gen"] = np.log((e5.x_for + 3600) / (e5.tot + 3600))
    T["st_supp"] = np.log((e20.x_against + 3600) / (e20.tot + 3600))
    T["blk_rel"] = np.log(((e20.blk_a + 200 * lg_b) / (e20.att_a + 200)) / lg_b)
    T["ca_sa"] = np.log(((e20.ca + 300 * lg_ratio) / (e20.sa + 300)) / lg_ratio)
    T["xga_vs_ga"] = np.log((e40.xga + 3 * lg_ga) / (e40.goals_against + 3 * lg_ga))
    b = b.merge(T[["game_id", "team", "st_gen"]], on=["game_id", "team"], how="left")
    b = b.merge(T.rename(columns={"team": "opp"})[["game_id", "opp", "st_supp", "blk_rel", "ca_sa", "xga_vs_ga"]],
                on=["game_id", "opp"], how="left")
    b["blk_x_own"] = b.blk_rel * b.own_blk

    # ---- lineup penalty decomposition (same construction as pbp_means)
    b["w"] = b.toi_hat
    b["xd"], b["xt"] = b.pen_drawn_pm * b.w, b.pen_taken_pm * b.w
    agg = b.groupby(["game_id", "team"]).agg(draw=("xd", "sum"), take=("xt", "sum"), date=("date", "first"),
                                             season=("season", "first")).reset_index()
    agg = agg.merge(tg[["game_id", "team", "opp"]], on=["game_id", "team"])
    agg = agg.merge(agg[["game_id", "team", "take", "draw"]].rename(columns={"team": "opp", "take": "opp_take", "draw": "opp_draw"}),
                    on=["game_id", "opp"])
    agg = agg.sort_values(["date", "game_id"]).reset_index(drop=True)
    agg["one"] = 1.0
    for name, col in (("own", "draw"), ("opp", "opp_take")):
        # usual = the same team's EW of the same quantity (own lineup) / the opponent's usual
        key = "team" if name == "own" else "opp"
        ee = ew.pregame(agg, key, [col, "one"], 20, 10)
        agg[f"pen_{name}"] = np.log(agg[col] / (ee[col] / ee.one)).replace([np.inf, -np.inf], np.nan).fillna(0)
    agg["exp_pens"] = agg.draw + agg.opp_take
    ee = ew.pregame(agg, "team", ["exp_pens", "one"], 20, 10)
    agg["pen_lineup"] = np.log(agg.exp_pens / (ee.exp_pens / ee.one)).replace([np.inf, -np.inf], np.nan).fillna(0)
    b = b.merge(agg[["game_id", "team", "pen_own", "pen_opp", "pen_lineup"]], on=["game_id", "team"], how="left")

    pp = b.given_pp > 0
    tests = [
        ("state_player", "sog", ["st_sog"], None), ("state_player", "goals", ["st_g"], None),
        ("state_player", "points", ["st_g"], None),
        ("state_team", "sog", ["st_gen", "st_supp"], None),
        ("blocks", "sog", ["blk_rel", "blk_x_own"], None), ("blocks", "sog", ["own_blk"], None),
        ("opp_ca", "sog", ["ca_sa"], None),
        ("opp_xga", "goals", ["xga_vs_ga"], None), ("opp_xga", "assists", ["xga_vs_ga"], None),
        ("opp_xga", "points", ["xga_vs_ga"], None),
        ("on_xgf", "assists", ["on_xgf"], None), ("on_xgf", "points", ["on_xgf"], None),
        ("pen_own", "ppp", ["pen_own"], pp), ("pen_opp", "ppp", ["pen_opp"], pp),
        ("pen_both", "ppp", ["pen_own", "pen_opp"], pp), ("pen_lineup", "ppp", ["pen_lineup"], pp),
        ("pen_lineup", "points", ["pen_lineup"], pp), ("pen_lineup", "toi", ["pen_lineup"], pp),
    ]
    rows = []
    for name, target, feats, m in tests:
        r = test(b, target, feats, m)
        per = [float(x) for x in r["by season"].split()]
        rows.append({"idea": name, "target": target, "rows": "PP units" if m is not None else "all",
                     **r, "every season?": "YES" if all(x < 0 for x in per) else "no"})
    print("Held-out change from adding each term (deviance %, TOI = MAE %). Negative = better.")
    print("Accepted Nov 2026 changes for scale: -0.03% to -0.20%.\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False), "\n")

    print("game-clustered bootstrap (1,000 draws) of the pooled held-out change, for the every-season terms:")
    surv = [t for t, r in zip(tests, rows) if r["every season?"] == "YES"]
    surv += [("survivors: sog", "sog", ["blk_rel", "blk_x_own", "ca_sa", "st_sog"], None),
             ("survivors: assists", "assists", ["xga_vs_ga", "on_xgf"], None),
             ("survivors: points", "points", ["xga_vs_ga", "on_xgf"], None)]
    rng = np.random.default_rng(0)
    for name, target, feats, m in surv:
        g, d0, d1 = heldout_rows(b, target, feats, m)
        gl = pd.DataFrame({"g": g, "d0": d0, "d1": d1}).groupby("g").sum()
        a0, a1 = gl.d0.to_numpy(), gl.d1.to_numpy()
        idx = rng.integers(0, len(gl), (1000, len(gl)))
        ch = 100 * (a1[idx].sum(1) - a0[idx].sum(1)) / a0[idx].sum(1)
        print(f"  {name:20s} {target:8s} {100 * (a1.sum() - a0.sum()) / a0.sum():+.3f}%  95% CI [{np.percentile(ch, 2.5):+.3f}, "
              f"{np.percentile(ch, 97.5):+.3f}]  P(no gain) {np.mean(ch >= 0):.3f}")
    print()

    # PPP probability check for the survivor: 1+ PPP log loss on PP-unit players, held out
    d = b[pp].dropna(subset=["pen_lineup"]).copy()
    y = (d.ppp > 0).to_numpy(float)
    out = []
    for s in sorted(d.season.unique()):
        te = (d.season == s).to_numpy()
        X = sm.add_constant(d[["pen_lineup"]].to_numpy(float))
        mu = d.ppp_hat.clip(lower=1e-4).to_numpy()
        b0 = sm.GLM(d.ppp[~te], X[~te, :1], family=sm.families.Poisson(), offset=np.log(mu[~te])).fit().params
        b1 = sm.GLM(d.ppp[~te], X[~te], family=sm.families.Poisson(), offset=np.log(mu[~te])).fit().params
        # scale the model's own P(1+ PPP) through the mean change (Poisson-equivalent mapping)
        p = d.p_ppp_1.to_numpy()
        lam = -np.log(1 - np.clip(p, 1e-6, 1 - 1e-6))
        p0 = 1 - np.exp(-lam * np.exp(X[:, :1] @ b0))
        p1 = 1 - np.exp(-lam * np.exp(X @ b1))
        l0 = -np.mean(y[te] * np.log(p0[te]) + (1 - y[te]) * np.log(1 - p0[te]))
        l1 = -np.mean(y[te] * np.log(p1[te]) + (1 - y[te]) * np.log(1 - p1[te]))
        out.append(f"{s}: {100 * (l1 - l0) / l0:+.3f}%")
    print("pen_lineup on 1+ PPP log loss (PP-unit players, held out):", "  ".join(out))
    q = pd.qcut(d.pen_lineup, 5, labels=False)
    print("\nPP-unit players by pen_lineup quintile (actual PPP / model):")
    print(d.groupby(q).agg(n=("ppp", "size"), lineup=("pen_lineup", "mean"), ppp=("ppp", "sum"), hat=("ppp_hat", "sum"))
          .assign(ratio=lambda x: x.ppp / x.hat).round(3).to_string())


if __name__ == "__main__":
    main()
