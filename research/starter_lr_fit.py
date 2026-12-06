"""Fit the DFO likelihood ratios (saves.live.DFO_LR) from this season's starter snapshots.

    python -m research.starter_lr_fit [bundle_dir]

p_model = the starter model fitted on 2021-25 (walk-forward over 2026-27, no DFO); for each DFO
report fetched before puck drop (start times from the tracking snapshots, Oct 18 on) the named
goalie's posterior is p*LR / (p*LR + 1 - p). LR per status by maximum likelihood, one report per
team-game: the last one before puck drop, and separately the morning report (first of the day).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from saves import config as SC

bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "nhlgp_bundle"
SC.LAKE = bundle / "data" / "saves" / "lake"
from saves import features as F, pipeline, starters as ST  # noqa: E402
from saves.live import DFO_LR  # noqa: E402
import unicodedata  # noqa: E402


def _key(n: str) -> str:
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower().strip()
    parts = n.replace(".", "").split()
    return f"{parts[0][0]} {' '.join(parts[1:])}" if len(parts) > 1 else n

T = bundle / "data" / "tracking"
games = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(T / "snap_*_games.parquet")))]).drop_duplicates("game_id", keep="last")
games["start"] = pd.to_datetime(games.start_utc, utc=True)
tm = dict(zip(games.home_name, games.home)) | dict(zip(games.away_name, games.away))
tg = pd.concat([games[["game_id", "date", "start", t]].rename(columns={t: "team"}) for t in ("away", "home")])
tg["date"] = tg.date.astype(str).str[:10]

d = pipeline.load()
cand = ST.candidate_rows(ST.schedule_from(d["matrix"]), d["goalies"])
sm = ST.StarterModel().fit(cand[cand.season < 2026])
te = cand[(cand.season == 2026) & (cand.game_type == 2) & cand.started.notna()].copy()
te["p"] = sm.predict(te).values
te["k"] = te.name.map(_key)

S = pd.read_parquet(bundle / "data" / "dfo" / "starters_snapshots.parquet")
S["team"] = S.team_name.map(tm)
S["fetched_at"] = pd.to_datetime(S.fetched_at, utc=True)
S = S.assign(date=S.date.astype(str).str[:10]).merge(tg, on=["date", "team"])
S = S[S.fetched_at <= S.start]
S["k"] = S.dfo_goalie.map(_key)

for label, keep in (("last report before puck drop", "last"), ("first report of the day", "first")):
    r = S.sort_values("fetched_at").drop_duplicates(["game_id", "team"], keep=keep)
    m = r.merge(te[["game_id", "team", "k", "p", "started"]], on=["game_id", "team", "k"])
    miss = len(r) - len(m)
    print(f"\n{label}: {len(m)} team-games ({miss} named goalie not a model candidate)")
    for st, x in m.groupby("status"):
        def nll(loglr):
            q = x.p * np.exp(loglr) / (x.p * np.exp(loglr) + 1 - x.p)
            q = q.clip(1e-6, 1 - 1e-6)
            return -(x.started * np.log(q) + (1 - x.started) * np.log(1 - q)).sum()
        res = minimize_scalar(nll, bounds=(-3, 12), method="bounded")
        cur = DFO_LR[st]
        print(f"   {st:12s} n {len(x):4d}  named started {x.started.mean():.1%}  mean p_model {x.p.mean():.2f}  "
              f"fitted LR {np.exp(res.x):8.1f}  (current {cur:g})  "
              f"logloss at fitted {res.fun / len(x):.3f} vs current {nll(np.log(cur)) / len(x):.3f}")
        if st == "Unconfirmed":
            for lr in (2, 4, 6, 10, 20):
                q = x.p * lr / (x.p * lr + 1 - x.p)
                print(f"      LR {lr:3d}: named goalie becomes the pick in {(q > 0.5).mean():.0%}, pick correct "
                      f"{np.where(q > 0.5, x.started, 1 - x.started).mean():.1%}")

# reports whose named goalie is not a candidate (the recently-dressed pool): who, and did he start?
r = S.sort_values("fetched_at").drop_duplicates(["game_id", "team"], keep="last")
ck = te[["game_id", "team", "k"]].assign(cand=1)
u = r.merge(ck, on=["game_id", "team", "k"], how="left")
u = u[u.cand.isna()]
act = d["goalies"][d["goalies"].starter == 1][["game_id", "team", "name"]].rename(columns={"name": "act"})
u = u.merge(act, on=["game_id", "team"], how="left")
u["named_started"] = u.k == u.act.map(lambda n: _key(n) if isinstance(n, str) else "")
u["played"] = u.game_id.isin(te.game_id)
print(f"\nnamed goalie not a candidate (last report): {len(u)}; game already graded {u.played.sum()}; "
      f"named started {u.named_started.sum()}")
print(u[["date", "team", "dfo_goalie", "status", "act", "named_started", "played"]].sort_values("date").to_string(index=False))
