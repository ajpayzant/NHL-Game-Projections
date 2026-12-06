"""Our shots-on-goal probabilities vs the books' on the same props (2025-26 sample, snapshots
near the close).  python -m research.market_sog

Every (player, line) a book posted both sides of, matched to the backtest's projection for that
player-game. Log loss of ours vs the market's no-vig consensus, an unfitted blend, and the
result of betting the model's edges at the best available price (the Edges tab's use case).
"""
import json

import numpy as np
import pandas as pd

import config as C
import edges
from live import _surname, key
from research.market_hist import OUT
from research.oddsutil import NAME, alt, dec, ll, logit

inv = {v: k for k, v in NAME.items()} | alt
rows = []
for f in OUT.glob("sog_*.json"):
    d = json.loads(f.read_text())
    ev = d.get("data") or {}
    if not ev.get("bookmakers"):
        continue
    start = pd.Timestamp(ev["commence_time"])
    if not (0 <= (start - pd.Timestamp(d["timestamp"])).total_seconds() / 3600 <= 12):
        continue
    day = start.tz_convert("America/New_York").strftime("%Y-%m-%d")
    for bk in ev["bookmakers"]:
        for mk in bk["markets"]:
            sides = {}
            for o in mk["outcomes"]:
                sides.setdefault((o["description"], o["point"]), {})[o["name"]] = o["price"]
            for (pl, pt), s in sides.items():
                if {"Over", "Under"} <= set(s) and not float(pt).is_integer():
                    a, b = 1 / dec(s["Over"]), 1 / dec(s["Under"])
                    rows.append({"day": day, "home": inv.get(key(ev["home_team"])), "away": inv.get(key(ev["away_team"])),
                                 "book": bk["key"], "player": pl, "point": pt, "over_price": s["Over"],
                                 "under_price": s["Under"], "novig": a / (a + b)})
m = pd.DataFrame(rows)
print(f"{len(m):,} two-sided SOG prices, {m.groupby(['day', 'home']).ngroups} games, books {m.book.value_counts().to_dict()}")

b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet",
                    columns=["game_id", "date", "team", "opp", "name", "sog", "sog_hat"] + [f"p_sog_{k}" for k in range(1, 7)])
tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "opp", "is_home"])
home = tg[tg.is_home].assign(home=lambda x: x.team.astype(str), away=lambda x: x.opp.astype(str))[["game_id", "home", "away"]]
b = b.merge(home, on="game_id")
b["day"] = pd.to_datetime(b.date).dt.strftime("%Y-%m-%d")
b["k"], b["sur"] = b["name"].astype(str).map(key), b["name"].astype(str).map(_surname)
look = {(r.day, r.home, r.k): r for r in b.itertuples(index=False)}
once = b.groupby(["day", "home", "sur"]).sur.transform("size") == 1
by_sur = {(r.day, r.home, r.sur): r for r, u in zip(b.itertuples(index=False), once) if u}
got = []
for r in m.itertuples(index=False):
    x = look.get((r.day, r.home, key(r.player)))
    if x is None:
        x = by_sur.get((r.day, r.home, _surname(r.player)))
        x = x if x is not None and edges._same_first(x.name, r.player) else None
    k = int(np.floor(r.point)) + 1
    got.append((x.sog, getattr(x, f"p_sog_{k}"), x.sog_hat) if x is not None and k <= 6 else (np.nan, np.nan, np.nan))
m[["sog", "p_ours", "sog_hat"]] = got
m = m.dropna(subset=["sog"])
m["over"] = (m.sog > m.point).astype(float)
print(f"matched {len(m):,} prices to projections ({m.player.nunique()} players)")

# one row per (game, player, line): the consensus of the books
c = m.groupby(["day", "home", "player", "point"]).agg(mk=("novig", "mean"), ours=("p_ours", "first"),
                                                     over=("over", "first"), books=("book", "nunique")).reset_index()
y = c.over.to_numpy()
print(f"\n{len(c):,} player-lines; over hit {y.mean():.3f}")
print(f"log loss (lower is better): flat {ll(np.full(len(y), y.mean()), y):.4f} | ours {ll(c.ours, y):.4f} | "
      f"market {ll(c.mk, y):.4f}")
for w in (0.25, 0.5, 0.75):
    bl = 1 / (1 + np.exp(-(w * logit(c.ours) + (1 - w) * logit(c.mk))))
    print(f"  blend {w:.0%} ours / {1 - w:.0%} market: {ll(bl, y):.4f}")
print(f"  by line: " + " | ".join(f"{pt}: ours {ll(g.ours, g.over):.4f} mkt {ll(g.mk, g.over):.4f} (n {len(g)})"
                                  for pt, g in c.groupby("point") if len(g) > 200))
print(f"agreement: corr ours vs market {np.corrcoef(c.ours, c.mk)[0, 1]:.3f}; mean ours {c.ours.mean():.3f} market {c.mk.mean():.3f}")

# betting the model's edges at the best price posted for that side
best_o = m.groupby(["day", "home", "player", "point"]).over_price.max()
best_u = m.groupby(["day", "home", "player", "point"]).under_price.max()
c = c.set_index(["day", "home", "player", "point"]).assign(bo=best_o, bu=best_u).reset_index()
c["dec_o"], c["dec_u"] = c.bo.map(dec), c.bu.map(dec)
print("\nbetting every edge above a threshold, $100 a bet at the best price (2025-26 sample):")
for th in (0.02, 0.05, 0.08, 0.12):
    side_o = c.ours - c.mk >= th
    side_u = c.mk - c.ours >= th
    pnl = np.concatenate([np.where(c.over[side_o] == 1, 100 * (c.dec_o[side_o] - 1), -100),
                          np.where(c.over[side_u] == 0, 100 * (c.dec_u[side_u] - 1), -100)])
    n = len(pnl)
    se = pnl.std() / np.sqrt(n) / 100 if n else np.nan
    print(f"  edge >= {th:.0%}: {n:5d} bets (overs {side_o.sum()}, unders {side_u.sum()}), "
          f"ROI {pnl.mean() / 100 if n else np.nan:+.1%} (+/- {se:.1%})")
