"""Situational ice time: do game script, rest, home last change or a return from absence explain
the TOI misses?  python -m research.improve_toi

Target: actual - projected TOI (minutes) on the walk-forward backtest (2023-26, regular season,
last game's lineups). Each feature enters separately for each line slot (F1..F4, D1..D3), fitted
on two seasons and scored on the third. Then the better TOI is pushed through to shots on goal
(the projection rescaled by new / old TOI) to see what it is worth there.
"""
import numpy as np
import pandas as pd

import config as C


def dev(y, mu):
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-6, None)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0) - (y - mu))))


cols = ["game_id", "date", "season", "game_type", "team", "opp", "player", "grp", "given_line", "toi", "toi_hat",
        "sog", "sog_hat", "g_hat"]
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet", columns=cols)
b = b[(b.game_type == 2) & b.toi.gt(0) & b.toi_hat.gt(0)].copy()
b["team"], b["opp"] = b.team.astype(str), b.opp.astype(str)
b["date"] = pd.to_datetime(b.date)
tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "date", "is_home"])
tg["team"], tg["date"] = tg.team.astype(str), pd.to_datetime(tg.date)
tg = tg.sort_values("date")
tg["b2b"] = (tg.groupby("team").date.diff().dt.days == 1).astype(float)
b = b.merge(tg[["game_id", "team", "is_home", "b2b"]], on=["game_id", "team"], how="left")
b = b.merge(tg[["game_id", "team", "b2b"]].rename(columns={"team": "opp", "b2b": "opp_b2b"}), on=["game_id", "opp"], how="left")
lam = b.groupby(["game_id", "team"]).g_hat.sum()
b["script"] = np.log(lam.reindex(pd.MultiIndex.from_arrays([b.game_id, b.team])).to_numpy()
                     / lam.reindex(pd.MultiIndex.from_arrays([b.game_id, b.opp])).to_numpy())
pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["player", "date", "game_id"]).sort_values("date")
pg["date"] = pd.to_datetime(pg.date)
pg["gap"] = pg.groupby("player").date.diff().dt.days
pg["n_since"] = pg.groupby(["player", (pg.gap > 20).groupby(pg.player).cumsum()]).cumcount()
b = b.merge(pg[["game_id", "player", "gap", "n_since"]], on=["game_id", "player"], how="left")
b["returning"] = ((b.n_since < 3) & (b.groupby("player").season.transform("size") > 0)).astype(float)
b["slot"] = b.grp + b.given_line.fillna(4).astype(int).astype(str)
b["resid"] = b.toi / 60 - b.toi_hat

FEATS = {"blowout risk |script|": lambda d: d.script.abs(), "favourite (script)": lambda d: d.script,
         "back-to-back": lambda d: d.b2b, "opponent back-to-back": lambda d: d.opp_b2b,
         "home (last change)": lambda d: d.is_home.astype(float), "returning from 20+ days out": lambda d: d.returning}


def fit_predict(feats: list[str]) -> np.ndarray:
    """Per-slot OLS of the TOI miss on the features, held out by season."""
    pred = np.zeros(len(b))
    for s in (2023, 2024, 2025):
        tr, te = (b.season != s).to_numpy(), (b.season == s).to_numpy()
        for slot, idx in b.groupby("slot").groups.items():
            i = np.zeros(len(b), bool)
            i[b.index.get_indexer(idx)] = True
            X = np.column_stack([np.ones(len(b))] + [FEATS[f](b).to_numpy(float) for f in feats])
            X = np.nan_to_num(X)
            a, c = tr & i, te & i
            if a.sum() < 500:
                continue
            beta = np.linalg.lstsq(X[a], b.resid.to_numpy()[a], rcond=None)[0]
            pred[c] = X[c] @ beta
    return pred


mae0 = np.mean(np.abs(b.resid))
y = b.sog.to_numpy(float)
print(f"{len(b):,} skater-games; TOI MAE now {mae0:.4f} min, SOG deviance {dev(y, b.sog_hat):.4f}")
print(f"\n{'feature':32s}{'TOI MAE':>9s}{'change':>9s}   slot coefficients (min per unit, held-out fit on 2023-24+2024-25)")
for f in FEATS:
    p = fit_predict([f])
    mae = np.mean(np.abs(b.resid - p))
    tr = (b.season != 2025).to_numpy()
    co = {}
    for slot in ("F1", "F4", "D1", "D3"):
        i = tr & (b.slot == slot).to_numpy()
        x = np.nan_to_num(FEATS[f](b).to_numpy(float))[i]
        co[slot] = round(float(np.polyfit(x, b.resid.to_numpy()[i], 1)[0]) if x.std() > 0 else 0.0, 2)
    print(f"{f:32s}{mae:9.4f}{mae - mae0:+9.4f}   {co}")
p = fit_predict(list(FEATS))
new_toi = b.toi_hat + p
print(f"{'all together':32s}{np.mean(np.abs(b.resid - p)):9.4f}{np.mean(np.abs(b.resid - p)) - mae0:+9.4f}")
print(f"\nshots with the adjusted TOI: deviance {dev(y, b.sog_hat * new_toi / b.toi_hat):.4f} (now {dev(y, b.sog_hat):.4f})")
