"""Decompose saves bias (walk-forward backtest): team shots, starter shots, save %, pull, spread.
    python -m research.saves_bias_parts
"""
import numpy as np, pandas as pd
rows = []
for y in (2023, 2024, 2025, 2026):
    b = pd.read_parquet(f"data/saves/backtest/preds_{y}.parquet")
    b = b[b.game_type == 2]
    full = b.toi >= b.game_secs - 60
    rows.append({"season": y, "n": len(b),
                 "team SA act": b.sa_faced.mean(), "team SA proj": b.m_mu_team_sa.mean(),
                 "starter SA act": b.shots_against.mean(), "starter SA proj": b.m_shots_faced.mean(),
                 "SV% act": b.saves.sum() / b.shots_against.sum(), "SV% proj": (b.m_mean.sum() / b.m_shots_faced.sum()),
                 "saves act": b.saves.mean(), "saves proj": b.m_mean.mean(),
                 "pull act": (~full).mean(), "pull proj": b.m_pull_rate.mean(),
                 "in 10-90": ((b.saves >= b.m_p10) & (b.saves <= b.m_p90)).mean(),
                 "below p10": (b.saves < b.m_p10).mean(), "above p90": (b.saves > b.m_p90).mean(),
                 "sd act resid": (b.saves - b.m_mean).std(), "sd proj": b.m_sd.mean()})
R = pd.DataFrame(rows).set_index("season").T
print(R.round(3).to_string())
