"""Pull hazard recency calibration, walk-forward: cal = actual / expected pulls on the most
recent goal events (EW by season), applied to hazard and exit rate.
    python -m research.pull_cal_test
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
        self.exit_rate = pm.exit_rate * c
        self.intermission_share = pm.intermission_share
    def hazard(self, k, period):
        return np.clip(self.pm.hazard(k, period) * self.c, 0, 0.95)


def cal(pm, ev, n_events=12000):
    e = ev.sort_values("game_id").tail(n_events)
    exp = pm.hazard(e.k.values, np.clip(e.period.values, 1, 3)).sum()
    return e.pull.sum() / exp


rows = []
for s in (2024, 2025, 2026):
    B = pd.read_parquet(f"data/saves/backtest/preds_{s}.parquet"); B = B[B.game_type == 2].reset_index(drop=True)
    B = B.sample(min(len(B), 900), random_state=1)
    Pw = P[P.season < s]
    pm = PullModel().fit(Pw)
    for n_ev in (None, 20000, 12000, 6000):
        c = 1.0 if n_ev is None else cal(pm, Pw, n_ev)
        mdl = Scaled(pm, c)
        pull, lost = [], []
        for r in B.itertuples():
            ps = float(np.clip(r.m_p_goal, 0.01, 0.3))
            sims = S.simulate(r.m_mu_used, r.alpha, ps, ps, mdl, n=1500, seed=int(r.game_id % 100000), script_slope=r.script_slope)
            pull.append(sims["pulled"].mean()); lost.append((sims["team_sa"] - sims["shots_faced"]).mean())
        a = st[st.season == s]
        rows.append({"season": s, "recent events": n_ev or "none", "cal": round(c, 3), "sim pull": np.mean(pull),
                     "act pull": (a.n > 1).mean(), "sim lost": np.mean(lost), "act lost": a.lost.mean()})
        print(rows[-1], flush=True)
print(pd.DataFrame(rows).round(4).to_string(index=False))
