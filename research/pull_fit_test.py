"""Pull model: fit window vs realised pull rate and shots lost per start (walk-forward).
    python -m research.pull_fit_test
"""
import numpy as np, pandas as pd
from saves import pipeline, features as F
from saves.goalie_model import PullModel
from saves import simulate as S

d = pipeline.load()
P = d["pulls"].assign(season=d["pulls"].game_id // 1_000_000)
G = F._plain(d["goalies"]); G = G[G.game_type == 2]
used = G[G.toi > 0].groupby(["game_id", "team"]).goalie.nunique().rename("n")
st = G[G.starter].join(used, on=["game_id", "team"]).join(G.groupby(["game_id", "team"]).shots_against.sum().rename("tsa"), on=["game_id", "team"])
st["lost"] = st.tsa - st.shots_against
rows = []
for s in (2024, 2025, 2026):
    B = pd.read_parquet(f"data/saves/backtest/preds_{s}.parquet"); B = B[B.game_type == 2].reset_index(drop=True)
    B = B.sample(min(len(B), 900), random_state=1)
    for label, lo in (("all", 0), ("last 3", s - 3), ("last 2", s - 2)):
        Pw = P[(P.season < s) & (P.season >= lo)]
        pm = PullModel().fit(Pw)
        pull, lost = [], []
        for r in B.itertuples():
            ps = float(np.clip(r.m_p_goal, 0.01, 0.3)); pb = ps
            sims = S.simulate(r.m_mu_used, r.alpha, ps, pb, pm, n=1500, seed=int(r.game_id % 100000), script_slope=r.script_slope)
            pull.append(sims["pulled"].mean()); lost.append((sims["team_sa"] - sims["shots_faced"]).mean())
        a = st[st.season == s]
        rows.append({"season": s, "fit": label, "exit": pm.exit_rate, "sim pull": np.mean(pull), "act pull": (a.n > 1).mean(),
                     "sim lost": np.mean(lost), "act lost": a.lost.mean()})
print(pd.DataFrame(rows).round(4).to_string(index=False))
