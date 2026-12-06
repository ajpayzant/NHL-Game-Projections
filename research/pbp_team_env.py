"""Player props vs his team's goal total (the link to team-total / game-total props).

    python -m research.pbp_team_env
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

import config as C

pd.set_option("display.width", 220)
b = pd.read_parquet(C.DATA / "backtest" / "backtest_tonight.parquet")
b = b[b.game_type == 2].copy()
tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "goals", "goals_against"])
tg = tg.rename(columns={"goals": "team_goals", "goals_against": "opp_goals"}).assign(team=lambda d: d.team.astype(str))
b = b.assign(team=b.team.astype(str)).merge(tg, on=["game_id", "team"], how="left")
b["tg"] = pd.cut(b.team_goals, [-1, 0, 1, 2, 3, 4, 5, 20], labels=["0", "1", "2", "3", "4", "5", "6+"])
groups = (("all skaters", b.index == b.index), ("top-6 F (lines 1-2)", (b.grp == "F") & (b.line <= 2)), ("D", b.grp == "D"))
print("player props by HIS TEAM's goals that night: actual rate vs the model's pregame probability")
for lab, m in groups:
    x = b[m]
    g = x.groupby("tg", observed=True)
    print(f"\n{lab}:")
    print(pd.DataFrame({"share of games": g.size() / len(x),
                        "1+ pt": g.apply(lambda d: (d.points > 0).mean()), "pt model": g.p_pts_1.mean(),
                        "1+ G": g.apply(lambda d: (d.goals > 0).mean()), "G model": g.p_g_1.mean(),
                        "3+ SOG": g.apply(lambda d: (d.sog >= 3).mean()), "SOG model": g.p_sog_3.mean()}).round(3).to_string())

# joint: player 1+ pt AND team 4+ goals, vs independence. Team P(4+) from Poisson on the summed
# player goal means, rescaled so its average matches the actual 4+ rate (so the lift is about
# correlation, not team-total calibration).
team = b.drop_duplicates(["game_id", "team"])[["game_id", "team", "team_goals", "opp_goals"]].copy()
team["mu"] = b.groupby(["game_id", "team"]).g_hat.sum().reindex(pd.MultiIndex.from_frame(team[["game_id", "team"]])).to_numpy()
for k in (3, 4):
    p = 1 - poisson.cdf(k - 1, team.mu)
    team[f"p{k}"] = p * (team.team_goals >= k).mean() / p.mean()
print(f"\nteam 4+ goals: actual {(team.team_goals >= 4).mean():.3f}; Poisson on summed player goal means "
      f"{(1 - poisson.cdf(3, team.mu)).mean():.3f} (rescaled for the lifts below)")
b = b.merge(team[["game_id", "team", "p3", "p4"]], on=["game_id", "team"])
rows = []
for lab, m in groups + (("PP1 F", (b.grp == "F") & (b.pp_unit == 1)),):
    x = b[m]
    for prop, y, p in (("1+ pt", x.points > 0, x.p_pts_1), ("1+ G", x.goals > 0, x.p_g_1), ("3+ SOG", x.sog >= 3, x.p_sog_3)):
        for k in (3, 4):
            rows.append({"group": lab, "prop": prop, "with team": f"{k}+ goals",
                         "lift": (y & (x.team_goals >= k)).mean() / (p * x[f"p{k}"]).mean(),
                         "lift vs team UNDER": (y & (x.team_goals < k)).mean() / (p * (1 - x[f"p{k}"])).mean(),
                         "lift with OPP k+ goals": (y & (x.opp_goals >= k)).mean() / (p * (x.opp_goals >= k).mean()).mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
