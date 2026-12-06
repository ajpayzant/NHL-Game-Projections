"""Walk-forward pull calibration: fit hazard on seasons < s (window W), then scale hazard + exit
rate by c so the simulated shots-lost-per-start on season s-1 equals what really happened.
    python -m research.pull_cal_wf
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


class Scaled:
    def __init__(self, pm, c):
        self.pm, self.c = pm, c
        self.exit_rate, self.intermission_share = pm.exit_rate * c, pm.intermission_share
    def hazard(self, k, period):
        return np.clip(self.pm.hazard(k, period) * self.c, 0, 0.95)


def sim_lost(B, mdl):
    pull, lost = [], []
    for r in B.itertuples():
        ps = float(np.clip(r.m_p_goal, 0.01, 0.3))
        s_ = S.simulate(r.m_mu_used, r.alpha, ps, ps, mdl, n=1200, seed=int(r.game_id % 100000), script_slope=r.script_slope)
        pull.append(s_["pulled"].mean()); lost.append((s_["team_sa"] - s_["shots_faced"]).mean())
    return np.mean(pull), np.mean(lost)


def rows_of(s, n=700):
    B = pd.read_parquet(f"data/saves/backtest/preds_{s}.parquet"); B = B[B.game_type == 2]
    return B.sample(min(len(B), n), random_state=1)

out = []
for s in (2024, 2025, 2026):
    for W in (99, 3):
        pm = PullModel().fit(P[(P.season < s) & (P.season >= s - W)])
        prev = rows_of(s - 1)
        _, l0 = sim_lost(prev, pm)
        c = st[st.season == s - 1].lost.mean() / l0
        c = float(np.clip(c, 0.5, 1.2))
        mdl = Scaled(pm, c)
        cur = rows_of(s)
        p1, l1 = sim_lost(cur, mdl)
        a = st[st.season == s]
        out.append({"season": s, "window": W, "c": c, "sim pull": p1, "act pull": (a.n > 1).mean(), "sim lost": l1, "act lost": a.lost.mean()})
        print(out[-1], flush=True)
print(pd.DataFrame(out).round(4).to_string(index=False))
