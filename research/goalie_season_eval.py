"""2026-27 to date: how the published goalie projections did, and how well the starter was called.

    python -m research.goalie_season_eval [bundle_dir]      (bundle = the release's bundle.tar, extracted)

1. Starter calls: the published pick (the first goalie per team in each day's tracking snapshot, i.e.
   the highest p_start at the last refresh before puck drop) vs who started; split by the DFO status
   in force at that refresh. Also DFO alone at the last capture before puck drop, and the starter
   model alone (fitted on 2021-25, walk-forward over this season, no DFO).
2. Saves: the published mean for the goalie who started, and the published starter-pick's mean
   (what a user saw as "the" projection) when the pick was wrong.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from saves import config as SC

bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "nhlgp_bundle"
SC.LAKE = bundle / "data" / "saves" / "lake"
from saves import features as F, pipeline, starters as ST  # noqa: E402  (after the lake path is set)

T = bundle / "data" / "tracking"
days = sorted(Path(f).name[5:15] for f in glob.glob(str(T / "snap_*_goalies.parquet")))
gl = pd.concat([pd.read_parquet(T / f"snap_{d}_goalies.parquet").assign(day=d, rank=lambda x: x.groupby(
    ["game_id", "team"]).cumcount()) for d in days], ignore_index=True)
games = pd.concat([pd.read_parquet(T / f"snap_{d}_games.parquet") for d in days], ignore_index=True)
games = games.drop_duplicates("game_id", keep="last")
meta = {d: json.loads((T / f"snap_{d}_meta.json").read_text()) for d in days if (T / f"snap_{d}_meta.json").exists()}

G = F._plain(pd.read_parquet(SC.LAKE / "goalie_games_2026.parquet"))
G = G[G.game_type == 2]
act = G[G.starter][["game_id", "team", "goalie", "name", "saves", "shots_against", "toi", "date"]]
act = act.rename(columns={"goalie": "act_id", "name": "act_name"})
pulled = G[G.toi > 0].groupby(["game_id", "team"]).goalie.nunique().gt(1).rename("pulled")
act = act.join(pulled, on=["game_id", "team"])
last_day = str(act.date.max())[:10]
print(f"actual starts through {last_day}: {len(act)} team-games ({act.game_id.nunique()} games)")
print(f"published snapshots: {days[0]} .. {days[-1]} ({len(days)} days)\n")

# ---------------------------------------------------------------- DFO status at each refresh
S = pd.read_parquet(bundle / "data" / "dfo" / "starters_snapshots.parquet")
Cp = pd.read_parquet(bundle / "data" / "dfo" / "capture_starters.parquet")
tm = dict(zip(games.home_name, games.home)) | dict(zip(games.away_name, games.away))
for df in (S, Cp):
    df["team"] = df.team_name.map(tm)
    df["fetched_at"] = pd.to_datetime(df.fetched_at, utc=True)

games["start"] = pd.to_datetime(games.start_utc, utc=True)
tg = pd.concat([games[["game_id", "date", "start", "away"]].rename(columns={"away": "team"}),
                games[["game_id", "date", "start", "home"]].rename(columns={"home": "team"})])
tg["date"] = tg.date.astype(str).str[:10]


def last_before(snaps: pd.DataFrame, cutoff_col: str) -> pd.DataFrame:
    """The latest DFO row per team-date fetched before the cutoff."""
    s = snaps.assign(date=snaps.date.astype(str).str[:10]).merge(tg, on=["date", "team"])
    s = s[s.fetched_at <= s[cutoff_col]] if cutoff_col in s else s
    return s.sort_values("fetched_at").drop_duplicates(["game_id", "team"], keep="last")


# snapshot time per day: meta snapshot_at is the LAST refresh of that day; started games keep their
# earlier rows, so the status in force = the last DFO fetch before the game started (same refresh runs)
dfo_pre = last_before(S, "start")
import unicodedata  # noqa: E402


def _key(n: str) -> str:
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower().strip()
    parts = n.replace(".", "").split()
    return f"{parts[0][0]} {' '.join(parts[1:])}" if len(parts) > 1 else n


# DFO full name -> goalie id: the snapshot rows carry full names; else initial + surname on that team
full = {_key(n): int(i) for n, i in zip(gl.goalie, gl.goalie_id)}
short = {(t, _key(n)): int(i) for t, n, i in zip(G.team, G.name, G.goalie)}


def to_id(df: pd.DataFrame) -> pd.Series:
    return pd.Series([full.get(_key(n), short.get((t, _key(n)))) for n, t in zip(df.dfo_goalie, df.team)],
                     index=df.index, dtype="float")


# ---------------------------------------------------------------- 1. published pick
pick = gl[gl["rank"] == 0][["game_id", "team", "goalie_id", "goalie", "mean", "p_over", "day"]]
pub = pick.merge(act, on=["game_id", "team"])
pub["ok"] = pub.goalie_id == pub.act_id
pub = pub.merge(dfo_pre[["game_id", "team", "dfo_goalie", "status", "fetched_at", "start"]], on=["game_id", "team"], how="left")
pub["status"] = pub.status.fillna("no report")
print("1. PUBLISHED STARTER PICK (the app's #1 goalie at the last refresh before puck drop)")
print(f"   overall: {pub.ok.mean():.1%} correct ({pub.ok.sum()}/{len(pub)} team-games)")
for st, d in pub.groupby("status"):
    print(f"   DFO {st:12s} n {len(d):4d}  correct {d.ok.mean():.1%}")
lead = (pub.start - pub.fetched_at).dt.total_seconds() / 3600
print(f"   hours between the DFO fetch used and puck drop: median {lead.median():.1f}, "
      f"share fetched < 2h before {(lead < 2).mean():.0%}")

# DFO named goalie agreed with the pick?
pub["dfo_id"] = to_id(pub)
agree = pub.dropna(subset=["dfo_id"])
print(f"   pick == DFO goalie in {(agree.goalie_id == agree.dfo_id).mean():.1%} of reported team-games")

# second goalie shown: how often the actual starter was at least in the published pair
pair = gl[gl["rank"] <= 1].groupby(["game_id", "team"]).goalie_id.apply(set).rename("pair")
pp = act.join(pair, on=["game_id", "team"]).dropna(subset=["pair"])
print(f"   actual starter among the two goalies shown: {np.mean([a in s for a, s in zip(pp.act_id, pp.pair)]):.1%}")

# ---------------------------------------------------------------- 1b. DFO alone, by status and timing
print("\n1b. DAILY FACEOFF ALONE")
for label, snaps, cut in (("at our last refresh before puck drop", S, "start"),
                          ("at the last 15-min capture before puck drop", Cp, "start")):
    d = last_before(snaps, cut)
    d = d.assign(dfo_id=to_id(d)).merge(act, on=["game_id", "team"])
    if d.empty:
        continue
    d["ok"] = d.dfo_id == d.act_id
    print(f"   {label}: n {len(d)}, correct {d.ok.mean():.1%}   (dates {d.date_x.min()} .. {str(d.date_x.max())[:10]})")
    for st, x in d.groupby("status"):
        print(f"      {st:12s} n {len(x):4d}  correct {x.ok.mean():.1%}")
# same capture window, published vs capture
cap = last_before(Cp, "start")
cap = cap.assign(dfo_id=to_id(cap))
both = pub.merge(cap[["game_id", "team", "dfo_id", "status"]].rename(columns={"dfo_id": "cap_id", "status": "cap_status"}),
                 on=["game_id", "team"])
if len(both):
    print(f"   on the {len(both)} team-games the capture covers: published pick {both.ok.mean():.1%}, "
          f"puck-drop DFO {(both.cap_id == both.act_id).mean():.1%}")

# ---------------------------------------------------------------- 1c. the starter model alone
d = pipeline.load()
cand = ST.candidate_rows(ST.schedule_from(d["matrix"]), d["goalies"])
sm = ST.StarterModel().fit(cand[cand.season < 2026])
te = cand[(cand.season == 2026) & (cand.game_type == 2)]
p = sm.predict(te)
r = ST.evaluate(te, p, "model")
nv = ST.evaluate(te, ST._naive(te), "naive")
print("\n1c. STARTER MODEL ALONE (no DFO), walk-forward this season")
print(f"   model: acc {r['accuracy']:.1%}  logloss {r['logloss']:.3f}  (n {r['games']})")
print(f"   naive '#1 starts unless 2nd of a b2b': acc {nv['accuracy']:.1%}")
prev_runs = []
for s in (2023, 2024, 2025):
    m = ST.StarterModel().fit(cand[cand.season < s])
    t = cand[(cand.season == s) & (cand.game_type == 2)]
    early = t[pd.to_datetime(t.date) <= pd.Timestamp(f"{s}-11-06")]
    prev_runs.append((s, ST.evaluate(t, m.predict(t), "")["accuracy"], ST.evaluate(early, m.predict(early), "")["accuracy"]))
for s, a, e in prev_runs:
    print(f"   {s}-{s - 1999}: full season {a:.1%}, through Nov 6 {e:.1%}")
te = te.assign(p=p.values)
calib = te[te.started.notna()]
calib = calib.assign(b=pd.cut(calib.p, [0, .2, .4, .6, .8, .9, 1.0]))
print("   calibration (p_model -> actual start rate): " + "  ".join(
    f"{k.left:.1f}-{k.right:.1f}: {v.started.mean():.2f} (n {len(v)})" for k, v in calib.groupby("b", observed=True)))

# ---------------------------------------------------------------- 2. saves
print("\n2. SAVES (published means)")
allg = gl.merge(act, left_on=["game_id", "team", "goalie_id"], right_on=["game_id", "team", "act_id"])
e = allg["mean"] - allg.saves
print(f"   actual starter's published projection: n {len(allg)}, mean {allg['mean'].mean():.2f} vs actual "
      f"{allg.saves.mean():.2f} (bias {e.mean():+.2f} +/- {e.std() / np.sqrt(len(e)):.2f}), MAE {e.abs().mean():.2f}, "
      f"corr {np.corrcoef(allg['mean'], allg.saves)[0, 1]:.3f}")
const = np.abs(allg.saves - allg.saves.mean()).mean()
print(f"   MAE of a constant (this season's mean): {const:.2f}")
np_ = allg[~allg.pulled.astype(bool)]
e2 = np_["mean"] - np_.saves
print(f"   excluding pulled starters (n {len(np_)}): bias {e2.mean():+.2f}, MAE {e2.abs().mean():.2f}; "
      f"pulled n {allg.pulled.sum()}, bias {(allg['mean'] - allg.saves)[allg.pulled.astype(bool)].mean():+.2f}")
# O/U calibration at common lines
po = allg.p_over.map(json.loads)
for line in (21.5, 23.5, 25.5, 27.5):
    pr = po.map(lambda x: x.get(str(line), np.nan))
    print(f"   o{line}: predicted {pr.mean():.3f}  actual {(allg.saves > line).mean():.3f}")
ll = []
for line in (20.5, 21.5, 22.5, 23.5, 24.5, 25.5, 26.5, 27.5):
    pr = po.map(lambda x: x.get(str(line), np.nan)).clip(1e-4, 1 - 1e-4)
    y = (allg.saves > line).astype(float)
    base = y.mean()
    ll.append((-(y * np.log(pr) + (1 - y) * np.log(1 - pr)).mean(), -(y * np.log(base) + (1 - y) * np.log(1 - base))))
print(f"   O/U log loss over lines 20.5-27.5: model {np.mean([a for a, _ in ll]):.4f} vs base rate {np.mean([b for _, b in ll]):.4f}")
# team shots against
print(f"   team shots-against (starter's rows): actual {allg.shots_against.mean():.2f} SA by starter")
by_week = allg.assign(wk=pd.to_datetime(allg.day).dt.to_period("W-SAT")).groupby("wk").apply(
    lambda x: pd.Series({"n": len(x), "bias": (x["mean"] - x.saves).mean(), "mae": (x["mean"] - x.saves).abs().mean()}))
print("   by week:\n" + by_week.round(2).to_string())
wrong = pub[~pub.ok]
print(f"\n   when the pick was wrong (n {len(wrong)}): pick's mean {wrong['mean'].mean():.2f}, "
      f"actual starter saves {wrong.saves.mean():.2f}")
ex = wrong
print("\n   wrong calls (most recent 25):")
print(ex.sort_values("day")[["day", "team", "goalie", "act_name", "status", "dfo_goalie"]].tail(25).to_string(index=False))
by_team = pub.groupby("team").ok.agg(["size", "mean"]).sort_values("mean")
print("\n   accuracy by team (worst 10):\n" + by_team.head(10).round(3).to_string())
