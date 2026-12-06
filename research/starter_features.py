"""Candidate new starter-model features, walk-forward 2023-26 vs the current model.

    python -m research.starter_features

Look-ahead schedule terms (known in the morning: the schedule is published):
    top_x_b2b_next    the #1 x tonight is the FIRST night of a back-to-back
    top_x_next_opp    the #1 x (tomorrow's opponent strength - tonight's), only on b2b first nights
    top_x_rest        the #1 x log days since the team's last game
    top_x_home_next   the #1 x b2b first night x tonight home / tomorrow away
Goalie availability:
    dressed_prev2     dressed for either of the last two games
    season_share      his share of the team's starts this season (resets every summer)
"""
import numpy as np
import pandas as pd

from saves import pipeline, starters as ST

pd.set_option("display.width", 220)
d = pipeline.load()
sch = ST.schedule_from(d["matrix"]).sort_values(["team", "date"])
sch["date"] = pd.to_datetime(sch.date)
sch["next_date"] = sch.groupby("team").date.shift(-1)
sch["prev_date"] = sch.groupby("team").date.shift(1)
sch["next_opp_strength"] = sch.groupby("team").opp_strength.shift(-1)
sch["next_home"] = sch.groupby("team").is_home.shift(-1)
sch["b2b_next"] = ((sch.next_date - sch.date).dt.days == 1).astype(int)
sch["rest"] = np.log1p((sch.date - sch.prev_date).dt.days.clip(upper=10).fillna(5))

cand = ST.candidate_rows(ST.schedule_from(d["matrix"]), d["goalies"])
cand = cand[cand.started.notna()].copy()
cand["date"] = pd.to_datetime(cand.date)
cand = cand.merge(sch[["game_id", "team", "b2b_next", "next_opp_strength", "next_home", "rest"]],
                  on=["game_id", "team"], how="left")
top = cand.is_top
cand["top_x_b2b_next"] = top * cand.b2b_next
cand["top_x_next_opp"] = top * cand.b2b_next * (cand.next_opp_strength.fillna(0) - 0)
cand["top_x_rest"] = top * (cand.rest - np.log1p(2))
cand["top_x_home_next"] = top * cand.b2b_next * ((cand.next_home == False) & (cand.is_home_flag if "is_home_flag" in cand else 0) * 0)

# opp strength tonight (the schedule's), for the relative term
cand = cand.merge(sch[["game_id", "team", "opp_strength"]], on=["game_id", "team"], how="left")
cand["top_x_next_opp"] = top * cand.b2b_next * (cand.next_opp_strength.fillna(cand.opp_strength) - cand.opp_strength)
cand = cand.merge(sch[["game_id", "team", "is_home"]], on=["game_id", "team"], how="left")
cand["top_x_home_next"] = top * cand.b2b_next * (2 * cand.is_home.astype(int) - 1)

# season share of starts (his own, this team, this season), known before the game
cand = cand.sort_values(["date", "game_id"])
cand["_k"] = cand.season.astype(str) + cand.team.astype(str)
team_n = cand.drop_duplicates(["game_id", "team"]).groupby("_k").cumcount()
cand["team_gp"] = cand[["game_id", "team"]].merge(
    cand.drop_duplicates(["game_id", "team"])[["game_id", "team"]].assign(n=team_n.values), on=["game_id", "team"]).n.values
cand["g_starts"] = cand.groupby(["_k", "goalie"]).started.cumsum() - cand.started
cand["season_share"] = np.where(cand.team_gp > 0, cand.g_starts / cand.team_gp.clip(lower=1), 0.0)
cand["season_share_x_early"] = cand.season_share * np.minimum(cand.team_gp / 20, 1)

EXTRA = {
    "base": [],
    "+b2b_next": ["top_x_b2b_next"],
    "+b2b_next+next_opp": ["top_x_b2b_next", "top_x_next_opp"],
    "+b2b_next+next_opp+home_next": ["top_x_b2b_next", "top_x_next_opp", "top_x_home_next"],
    "+rest": ["top_x_rest"],
    "+season_share": ["season_share_x_early"],
    "all": ["top_x_b2b_next", "top_x_next_opp", "top_x_home_next", "top_x_rest", "season_share_x_early"],
}
base_feats = list(ST.FEATURES)
res = []
for label, extra in EXTRA.items():
    ST.FEATURES[:] = base_feats + extra
    for s in (2023, 2024, 2025, 2026):
        m = ST.StarterModel().fit(cand[cand.season < s])
        te = cand[(cand.season == s) & (cand.game_type == 2)].copy()
        te["p"] = m.predict(te).values
        g = te.groupby(["game_id", "team"])
        pick = te.loc[g.p.idxmax()]
        p_act = te[te.started == 1].p
        n = g.ngroups
        res.append({"model": label, "season": s, "acc": pick.started.sum() / n,
                    "logloss": (-np.log(p_act.clip(1e-3)).sum() + (n - len(p_act)) * -np.log(1e-3)) / n})
    if extra:
        print(label, m.coef[extra].round(3).to_dict(), (m.coef[extra] / m.se[extra]).round(1).to_dict())
ST.FEATURES[:] = base_feats
R = pd.DataFrame(res)
piv = R.pivot(index="model", columns="season", values=["acc", "logloss"])
piv[("logloss", "mean")] = R.groupby("model").logloss.mean()
piv[("acc", "mean")] = R.groupby("model").acc.mean()
print(piv.round(4).sort_values(("logloss", "mean")).to_string())
