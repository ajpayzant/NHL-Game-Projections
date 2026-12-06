"""Play-by-play terms the model does not have, tested on top of its projections.

    python -m research.pbp_means

Each candidate is a pregame term added to the model's walk-forward mean (backtest_last; lines
= last game's) as a Poisson GLM with log(model mean) as the offset, i.e. exactly how the model's
own context multipliers work. Leave-one-season-out over 2022-23..2024-25; the score is the
held-out deviance change (negative = better), pooled and per season.

    script     game script: tonight's mismatch (own vs opponent projected goals) and its
               interaction with how the player is used when leading vs trailing (tilt)
    en         empty-net role: his share of the team's empty-net-for time x mismatch
    a2         how much of his assist history is secondary assists (repeat half as well)
    pen        the dressed lineups' penalty drawing (own) and taking (opponent) rates vs usual
    refs       the referee pair's pregame penalty-calling rate (needs pbp_refs_fetch)
Team PP minutes are tested at the team level too (actual PP seconds vs the model's).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import ew

PBP = Path(__file__).parent / "_cache" / "pbp"
pd.set_option("display.width", 220)
TARGETS = {"toi": ("toi_min", "toi_hat"), "sog": ("sog", "sog_hat"), "goals": ("goals", "g_hat"),
           "assists": ("assists", "a_hat"), "points": ("points", "pts_hat"), "ppp": ("ppp", "ppp_hat")}


def player_feats() -> pd.DataFrame:
    pg = pd.read_parquet(C.LAKE / "player_games.parquet",
                         columns=["game_id", "season", "date", "player", "pos", "assists", "a1_ev", "a1_pp", "a1_sh",
                                  "pen_drawn", "pen_taken", "toi"])
    pg = pg.sort_values(["date", "game_id"]).reset_index(drop=True)
    s = pd.concat([pd.read_parquet(f) for f in sorted(PBP.glob("state_*.parquet"))])
    pg = pg.merge(s.drop(columns="home"), on=["game_id", "player"], how="left").fillna(0)
    pg["a1"] = pg.a1_ev + pg.a1_pp + pg.a1_sh
    pg["t"] = pg.toi / 60
    e = ew.pregame(pg, "player", ["assists", "a1", "pen_drawn", "pen_taken", "t", "en_for", "team_en_for",
                                  "toi_lead", "team_lead", "toi_trail", "team_trail"], 80, 20)
    D = pg.pos.eq("D")
    lg_a2 = 1 - pg.a1.sum() / pg.assists.sum()
    out = pg[["game_id", "player"]].copy()
    out["a2frac"] = ((e.assists - e.a1) + 10 * lg_a2) / (e.assists + 10) - lg_a2
    for k in ("pen_drawn", "pen_taken"):
        lg = pg[k].sum() / pg.t.sum()
        out[f"{k}_pm"] = (e[k] + 60 * lg) / (e.t + 60)   # 60 minutes of league-average prior
    out["en_share"] = (e.en_for + 120 * 0.2) / (e.team_en_for + 120)
    lead = (e.toi_lead + 600 * 0.3) / (e.team_lead + 600)
    trail = (e.toi_trail + 600 * 0.3) / (e.team_trail + 600)
    out["tilt"] = np.log(lead / trail)
    return out


def ref_rates(tg: pd.DataFrame) -> pd.Series | None:
    f = PBP / "refs.parquet"
    if not f.exists():
        return None
    r = pd.read_parquet(f).dropna()
    g = tg.groupby("game_id").agg(date=("date", "first"), season=("season", "first"), pens=("pen_taken", "sum"))
    r = r.merge(g, left_on="game_id", right_index=True)
    long = pd.concat([r[["game_id", "date", "season", "pens", c]].rename(columns={c: "ref"}) for c in ("ref1", "ref2")])
    long = long.sort_values(["date", "game_id"]).reset_index(drop=True)
    long["one"] = 1.0
    e = ew.pregame(long, "ref", ["pens", "one"], 80, 10)
    lg = g.pens.mean()
    long["rate"] = (e.pens + 20 * lg) / (e.one + 20) / lg   # 20 games of league prior
    return np.log(long.groupby("game_id").rate.mean())


def dev(y, mu):
    mu = np.clip(mu, 1e-6, None)
    return 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))


def test(d: pd.DataFrame, target: str, feats: list[str], rows=None) -> dict:
    ycol, mucol = TARGETS[target]
    d = d if rows is None else d[rows]
    d = d.dropna(subset=feats + [mucol])
    y, mu = d[ycol].to_numpy(float), d[mucol].clip(lower=1e-4).to_numpy(float)
    X = sm.add_constant(d[feats].to_numpy(float))
    per, tot0, tot1 = [], 0.0, 0.0
    for s in sorted(d.season.unique()):
        te = (d.season == s).to_numpy()
        if target == "toi":   # minutes: additive OLS on the residual, scored by MAE
            b = np.linalg.lstsq(X[~te], y[~te] - mu[~te], rcond=None)[0]
            d0, d1 = np.mean(np.abs(y[te] - mu[te])), np.mean(np.abs(y[te] - mu[te] - X[te] @ b))
        else:
            # calibrate the intercept alone on the training seasons first, so the term gets no
            # credit for fixing an overall level miss
            b0 = sm.GLM(y[~te], X[~te, :1], family=sm.families.Poisson(), offset=np.log(mu[~te])).fit().params
            b = sm.GLM(y[~te], X[~te], family=sm.families.Poisson(), offset=np.log(mu[~te])).fit().params
            d0 = dev(y[te], mu[te] * np.exp(X[te, :1] @ b0))
            d1 = dev(y[te], mu[te] * np.exp(X[te] @ b))
        per.append(100 * (d1 - d0) / d0)
        tot0 += d0 * te.sum()
        tot1 += d1 * te.sum()
    full = (sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(mu)).fit().params if target != "toi"
            else np.linalg.lstsq(X, y - mu, rcond=None)[0])
    return {"change %": 100 * (tot1 - tot0) / tot0, "by season": " ".join(f"{x:+.3f}" for x in per),
            "coefs": " ".join(f"{f}={c:+.3f}" for f, c in zip(feats, full[1:])), "n": len(d)}


def main():
    b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
    b = b[b.game_type == 2].reset_index(drop=True)
    b["toi_min"] = b.toi / 60
    b["team"], b["opp"] = b.team.astype(str), b.opp.astype(str)
    b = b.merge(player_feats(), on=["game_id", "player"], how="left")
    # tonight's mismatch: own minus opponent projected goals (sum of player goal means), logged
    b["w"] = b.toi_hat
    for k in ("pen_drawn_pm", "pen_taken_pm"):
        b[f"x_{k}"] = b[k] * b.w
    agg = b.groupby(["game_id", "team"]).agg(mu=("g_hat", "sum"), draw=("x_pen_drawn_pm", "sum"),
                                             take=("x_pen_taken_pm", "sum"), team_pp=("team_pp", "first"),
                                             season=("season", "first")).reset_index()
    opp = agg.rename(columns={"team": "opp", "mu": "opp_mu", "draw": "opp_draw", "take": "opp_take"})[
        ["game_id", "opp", "opp_mu", "opp_draw", "opp_take"]]
    tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "opp", "date", "season", "pp_secs", "pen_taken"])
    tg["team"], tg["opp"] = tg.team.astype(str), tg.opp.astype(str)
    agg = agg.merge(tg[["game_id", "team", "opp", "pp_secs"]], on=["game_id", "team"]).merge(opp, on=["game_id", "opp"])
    # lineup penalty expectation tonight vs the team's own usual (EW of the same quantity)
    agg["exp_pens"] = agg.draw + agg.opp_take
    agg = agg.merge(tg[["game_id", "team", "date"]], on=["game_id", "team"]).sort_values(["date", "game_id"]).reset_index(drop=True)
    agg["one"] = 1.0
    e = ew.pregame(agg, "team", ["exp_pens", "one"], 20, 10)
    agg["pen_lineup"] = np.log(agg.exp_pens / (e.exp_pens / e.one)).replace([np.inf, -np.inf], np.nan)
    agg["pen_lineup"] = agg.pen_lineup.fillna(0)
    agg["mismatch"] = np.log(agg.mu / agg.opp_mu)
    refs = ref_rates(tg)
    agg["ref"] = agg.game_id.map(refs) if refs is not None else np.nan
    b = b.merge(agg[["game_id", "team", "mismatch", "pen_lineup", "ref", "pp_secs"]], on=["game_id", "team"], how="left")
    b["tilt_x_mis"] = b.tilt * b.mismatch
    b["en_x_mis"] = b.en_share * b.mismatch

    tests = [
        ("script", "toi", ["mismatch", "tilt_x_mis"], None), ("script", "points", ["mismatch", "tilt_x_mis"], None),
        ("script", "goals", ["mismatch", "tilt_x_mis"], None), ("script", "sog", ["mismatch", "tilt_x_mis"], None),
        ("en", "goals", ["en_share", "en_x_mis"], None), ("en", "points", ["en_share", "en_x_mis"], None),
        ("a2", "assists", ["a2frac"], None), ("a2", "points", ["a2frac"], None),
        ("pen", "ppp", ["pen_lineup"], b.given_pp > 0), ("pen", "toi", ["pen_lineup"], b.given_pp > 0),
        ("pen", "points", ["pen_lineup"], None),
    ]
    if b.ref.notna().any():
        tests += [("refs", "ppp", ["ref"], b.given_pp > 0), ("refs", "points", ["ref"], None),
                  ("refs", "toi", ["ref"], b.given_pp > 0)]
    rows = []
    for name, target, feats, m in tests:
        r = test(b, target, feats, m)
        rows.append({"idea": name, "target": target, "rows": "PP units only" if m is not None else "all", **r})
    print("Held-out change from adding each term to the model (deviance; TOI = mean abs miss). Negative = better.")
    print("For scale: the Nov 2026 accepted changes were -0.03% to -0.20%.\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # team-level PP minutes: actual PP seconds vs the model's team_pp, plus each term
    t = agg.dropna(subset=["team_pp", "pp_secs"]).copy()
    t["season"] = t.season.astype(int)
    print("\nteam PP seconds (Poisson on seconds/10, offset model team_pp):")
    t["y"], t["mu"] = (t.pp_secs / 10).round(), t.team_pp / 10
    for feats in (["pen_lineup"], ["ref"], ["pen_lineup", "ref"]):
        if t[feats].isna().all().any():
            continue
        tt = t.dropna(subset=feats)
        X = sm.add_constant(tt[feats].to_numpy(float))
        per = []
        for s in sorted(tt.season.unique()):
            te = (tt.season == s).to_numpy()
            b0 = sm.GLM(tt.y[~te], X[~te, :1], family=sm.families.Poisson(), offset=np.log(tt.mu[~te])).fit().params
            bb = sm.GLM(tt.y[~te], X[~te], family=sm.families.Poisson(), offset=np.log(tt.mu[~te])).fit().params
            d0 = dev(tt.y[te].to_numpy(), tt.mu[te].to_numpy() * np.exp(X[te, :1] @ b0))
            d1 = dev(tt.y[te].to_numpy(), tt.mu[te].to_numpy() * np.exp(X[te] @ bb))
            per.append(100 * (d1 - d0) / d0)
        full = sm.GLM(tt.y, X, family=sm.families.Poisson(), offset=np.log(tt.mu)).fit().params
        r_before = np.corrcoef(tt.mu, tt.y)[0, 1]
        r_after = np.corrcoef(tt.mu * np.exp(X @ full), tt.y)[0, 1]
        print(f"  {'+'.join(feats):16s} by season {' '.join(f'{x:+.2f}%' for x in per)}  coefs {np.round(full[1:], 3)}  "
              f"r with actual {r_before:.3f} -> {r_after:.3f}  (n {len(tt):,})")
    if refs is not None:
        sd = refs.std()
        print(f"\nreferee pair rate: sd of log rate {sd:.3f} (x{np.exp(sd):.3f} per sd)")


if __name__ == "__main__":
    main()
