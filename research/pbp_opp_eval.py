"""Do opponent-matchup features add to the current model? python -m research.pbp_opp_eval -> research/pbp_opp_out.txt

Walk-forward: research/pbp_opp_base.py's predictions (model fitted on FIRST_TRAIN..yr-1). Each candidate
is an extra term on top of the baseline projection: a Poisson GLM y ~ const + b * feature with offset
log(baseline mu), fitted on yr-2..yr-1's rows and scored on yr. Reported: the change in Poisson deviance
on yr against the baseline (negative = better), per season and pooled, and the pooled coefficient.

Candidates (all pregame; centred and NaN -> 0)
  qoc_*_hist / qot_*_hist   quality of competition / teammates he has faced (research/pbp_opp_feat.py)
  match_sa / xga / ga       player-specific opponent suppression tonight: the opposing slots' skater
                            ratings weighted by the league's line matching for his slot (home/away, prior
                            seasons only), against the opponent's TOI-weighted team average (log ratio)
  opp_players_sa / xga      the opponent's skaters' TOI-weighted on-ice ratings (log), vs the model's
                            team-level opponent terms
  vs_team_pts / sog         his own history against tonight's opponent, shrunk 10 games (log ratio)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import backtest as B
import config as C

P = Path(__file__).parent / "_cache" / "pbp"
OUT = Path(__file__).with_name("pbp_opp_out.txt")
TARGETS = {"sog": "sog_hat", "goals": "g_hat", "assists": "a_hat", "points": "pts_hat"}
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


rat = pd.read_parquet(P / "opp_ratings.parquet")
qoc = pd.read_parquet(P / "opp_qoc.parquet")
match = pd.read_parquet(P / "opp_match.parquet")
pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "date", "player", "opp", "points", "sog", "toi"])
pg = pg[pg.toi > 0].copy()
pg["date"] = pd.to_datetime(pg.date)
pg = pg.sort_values(["date", "game_id"]).reset_index(drop=True)
pg["opp"] = pg.opp.astype(str)
pg["one"] = 1.0
# his history against this opponent vs overall (career to date, earlier games only)
for c in ("points", "sog", "one"):
    pg[f"all_{c}"] = pg.groupby("player")[c].cumsum() - pg[c]
    pg[f"vs_{c}"] = pg.groupby(["player", "opp"])[c].cumsum() - pg[c]
for c in ("points", "sog"):
    rate = pg[f"all_{c}"] / pg.all_one.replace(0, np.nan)
    vs = (pg[f"vs_{c}"] + 10 * rate) / (pg.vs_one + 10)
    pg[f"vs_team_{'pts' if c == 'points' else c}"] = np.log((vs / rate).clip(0.5, 2))
vs_cols = ["vs_team_pts", "vs_team_sog"]


def features(b: pd.DataFrame, yr: int) -> pd.DataFrame:
    b = b.merge(qoc, on=["game_id", "player"], how="left").merge(rat, on=["game_id", "player"], how="left")
    b = b.merge(pg[["game_id", "player"] + vs_cols], on=["game_id", "player"], how="left")
    b["slot"] = b.grp.astype(str) + b.given_line.fillna(4).astype(int).astype(str)
    m = match[match.season.between(yr - 5, yr - 1)].groupby(["slot", "is_home", "oslot"]).share.mean().rename("w").reset_index()
    # opponents tonight: the other team's rows in the same game, their slot and ratings
    o = b[["game_id", "team", "slot", "toi_hat", "rel_sa", "rel_xga", "rel_ga"]].rename(columns={"team": "opp", "slot": "oslot"})
    slot_mean = o.groupby(["game_id", "opp", "oslot"])[["rel_sa", "rel_xga", "rel_ga"]].mean().reset_index()
    wsum = lambda x, c: (x[c] * x.toi_hat).sum() / x.toi_hat.sum()
    team_avg = o.groupby(["game_id", "opp"]).apply(lambda x: pd.Series({c: wsum(x, c) for c in ("rel_sa", "rel_xga", "rel_ga")})).reset_index()
    key = b[["game_id", "team", "opp", "player", "slot", "is_home"]].drop_duplicates(["game_id", "player"])
    e = key.merge(m, on=["slot", "is_home"]).merge(slot_mean, on=["game_id", "opp", "oslot"])
    spec = e.groupby(["game_id", "player"]).apply(lambda x: pd.Series({c: (x[c] * x.w).sum() / x.w.sum() for c in ("rel_sa", "rel_xga", "rel_ga")}))
    spec = spec.reset_index().merge(key[["game_id", "player", "opp"]], on=["game_id", "player"]).merge(
        team_avg, on=["game_id", "opp"], suffixes=("", "_team"))
    for c, nm in (("rel_sa", "sa"), ("rel_xga", "xga"), ("rel_ga", "ga")):
        spec[f"match_{nm}"] = np.log(spec[c] / spec[f"{c}_team"])
        spec[f"opp_players_{nm}"] = np.log(spec[f"{c}_team"])
    b = b.merge(spec[["game_id", "player"] + [c for c in spec if c.startswith(("match_", "opp_players_"))]],
                on=["game_id", "player"], how="left")
    return b


CANDS = ["qoc_xgf_pct_hist", "qoc_rel_xgf_hist", "qoc_rel_xga_hist", "qot_xgf_pct_hist", "qot_rel_xgf_hist",
         "match_sa", "match_xga", "match_ga", "opp_players_sa", "opp_players_xga", "opp_players_ga", "vs_team_pts", "vs_team_sog"]
res = []
for yr in (2023, 2024, 2025, 2026):
    b = features(pd.read_parquet(P / f"opp_base_{yr}.parquet"), yr)
    tr, te = b[b.part == "train"], b[b.part == "test"]
    if yr == 2023:
        say("feature sd (test rows): " + ", ".join(f"{c} {te[c].std():.3f}" for c in CANDS))
    for y, hat in TARGETS.items():
        base = B.pois_dev(te[y], te[hat])
        for c in CANDS:
            mu_c = tr[c].mean()
            xtr, xte = (tr[c] - mu_c).fillna(0), (te[c] - mu_c).fillna(0)
            g = sm.GLM(tr[y], sm.add_constant(xtr), family=sm.families.Poisson(), offset=np.log(tr[hat].clip(1e-4))).fit()
            mu = te[hat] * np.exp(g.params["const"] + g.params[c] * xte)
            res.append({"season": yr, "target": y, "feature": c, "coef": g.params[c], "se": g.bse[c],
                        "dev change %": 100 * (B.pois_dev(te[y], mu) / base - 1)})
    print(yr, flush=True)
r = pd.DataFrame(res)
pd.set_option("display.width", 250)
w = r.pivot_table(index=["target", "feature"], columns="season", values="dev change %")
w["pooled"] = w.mean(axis=1)
w["coef"] = r.groupby(["target", "feature"]).coef.mean()
w["coef se"] = r.groupby(["target", "feature"]).se.mean()
say("\nChange in test-season Poisson deviance from adding each term (%, negative = better), and its fitted coefficient")
say(w.round(3).to_string())
say("\nnoise context: a term with no signal costs ~+0.001-0.003% (one fitted coefficient); the shot-attempts term that was"
    " adopted gained -0.19% on SOG.")
OUT.write_text("\n".join(log), encoding="utf-8")
