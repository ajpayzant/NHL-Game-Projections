"""Where does the model have an edge on the books, and where is it most reliable?
python -m research.market_edges

Every bet the books posted both sides of, at two snapshots on game day: "open" (10 AM ET) and
"close" (6:45 PM ET; games already started are dropped). Game lines: every game day of 2024-25
and 2025-26. Props: 60 game days of 2025-26. For each side of each bet:
    p_model   the walk-forward backtest's probability (last game's lineups, as the app would
              have had them; saves as if the goalie starts, as books grade them)
    p_mkt     the consensus no-vig probability of DraftKings, FanDuel, BetMGM, Caesars, Fanatics
    price     the best of those books' prices for that side
    edge      p_model - p_mkt
Reports: log loss (ours vs market), ROI by edge bucket for each market and side, and whether
the market moves toward the model between the open and the close (closing line value).
"""
import json
from collections import defaultdict

import numpy as np
import pandas as pd

import config as C
import edges
import markets
from live import _surname, key
from research.market_hist import OUT
from research.oddsutil import NAME, alt, dec, ll

INV = {v: k for k, v in NAME.items()} | alt
SAVES_BT = C.ROOT.parent / "NHL_Goalie_Saves" / "data" / "backtest"
PROP = {"player_shots_on_goal": ("SOG", "sog", "p_sog_{k}", 6), "player_points": ("PTS", "points", "p_pts_{k}", 3),
        "player_goals": ("G", "goals", "p_g_{k}", 2), "player_assists": ("A", "assists", "p_a_{k}", 2),
        "player_power_play_points": ("PPP", "ppp", "p_ppp_{k}", 2)}
BUCKETS = [(-1, 0), (0, .02), (.02, .05), (.05, .08), (.08, .12), (.12, 1)]


def consensus(events_by_snap: dict) -> pd.DataFrame:
    """events_by_snap: {snap: [event dicts]} -> one row per (event, market, outcome, player, point, snap)
    with the consensus no-vig probability and the best price."""
    rows = []
    for snap, events in events_by_snap.items():
        for ev in events:
            for bk in ev.get("bookmakers", []):
                for mk in bk["markets"]:
                    grp = defaultdict(dict)
                    for o in mk["outcomes"]:
                        pt = o.get("point")
                        pair = abs(pt) if mk["key"] == "spreads" else pt
                        grp[(o.get("description"), pair)][(o["name"], pt)] = o["price"]
                    for (pl, _), sides in grp.items():
                        if len(sides) != 2:
                            continue
                        imp = {s: 1 / dec(p) for s, p in sides.items()}
                        tot = sum(imp.values())
                        for (name, pt), p in sides.items():
                            rows.append({"snap": snap, "event": ev["id"], "commence": ev["commence_time"],
                                         "home": ev["home_team"], "away": ev["away_team"], "market": mk["key"],
                                         "name": name, "player": pl, "point": pt, "price": p,
                                         "novig": imp[(name, pt)] / tot, "book": bk["key"]})
    d = pd.DataFrame(rows)
    g = d.groupby(["snap", "event", "market", "name", "player", "point"], dropna=False)
    return g.agg(commence=("commence", "first"), home=("home", "first"), away=("away", "first"),
                 p_mkt=("novig", "mean"), best=("price", "max"), books=("book", "nunique")).reset_index()


def load_snap(pattern: str, max_hours: float | None = None) -> list:
    """Events from cached snapshot files. Game-line files (one per day): games starting after
    that day's 6:45 PM ET close, so the open and the close cover the same games. Prop files (one
    per game): only if the game starts within max_hours of the snapshot."""
    out = []
    for f in sorted(OUT.glob(pattern)):
        d = json.loads(f.read_text())
        data = d.get("data") or []
        data = data if isinstance(data, list) else [data]
        ts = pd.Timestamp(d["timestamp"]) if d.get("timestamp") else None
        for ev in data:
            if not ev or not ev.get("commence_time"):
                continue
            start = pd.Timestamp(ev["commence_time"])
            if max_hours is None:
                if ev["commence_time"] <= f.stem.split("_", 1)[1] + "T22:45:00Z":
                    continue
            elif ts is None or not (0 <= (start - ts).total_seconds() / 3600 <= max_hours):
                continue
            out.append(ev)
    return out


# ---------------------------------------------------------------- game lines
lines = consensus({"open": load_snap("open_*.json"),
                   "close": load_snap("lines_*.json") + load_snap("spreads_*.json")})
lines["day"] = pd.to_datetime(lines.commence).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
lines["home_ab"], lines["away_ab"] = lines.home.map(lambda n: INV.get(key(n))), lines.away.map(lambda n: INV.get(key(n)))

tg = pd.read_parquet(C.LAKE / "team_games.parquet")
h = tg[tg.is_home & tg.season.isin([2024, 2025]) & (tg.game_type == 2)].copy()
h["team"], h["opp"] = h.team.astype(str), h.opp.astype(str)
h["day"] = pd.to_datetime(h.date).dt.strftime("%Y-%m-%d")
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet")
lam = b.groupby(["game_id", "team"]).g_hat.sum()
h["lh"] = lam.reindex(pd.MultiIndex.from_arrays([h.game_id, h.team])).to_numpy()
h["la"] = lam.reindex(pd.MultiIndex.from_arrays([h.game_id, h.opp])).to_numpy()
h = h.dropna(subset=["lh", "la"])
L = lines.merge(h[["day", "team", "opp", "season", "lh", "la", "goals", "goals_against"]],
                left_on=["day", "home_ab", "away_ab"], right_on=["day", "team", "opp"])
F = markets.final_scores(L.lh.to_numpy(), L.la.to_numpy())
m = np.arange(F.shape[1])
margin, total = m[:, None] - m[None, :], m[:, None] + m[None, :]
pm, res = [], []
for i, r in enumerate(L.itertuples(index=False)):
    home_side = key(r.name) == key(r.home)
    mg = margin if home_side else -margin
    fm = r.goals - r.goals_against if home_side else r.goals_against - r.goals
    if r.market == "h2h":
        pm.append(F[i][mg > 0].sum()); res.append(float(fm > 0))
    elif r.market == "spreads":
        if float(r.point).is_integer():
            pm.append(np.nan); res.append(np.nan); continue
        pm.append(F[i][mg + r.point > 0].sum()); res.append(float(fm + r.point > 0))
    else:
        over = r.name == "Over"
        t = r.goals + r.goals_against
        if float(r.point).is_integer():
            pm.append(np.nan); res.append(np.nan); continue
        pm.append(F[i][(total > r.point) if over else (total < r.point)].sum()); res.append(float((t > r.point) if over else (t < r.point)))
L["p_model"], L["won"] = pm, res
L["kind"] = L.market.map({"h2h": "Moneyline", "spreads": "Puck line", "totals": "Total"})
L["side"] = np.where(L.market == "totals", L.name,
                     np.where(L.p_mkt >= 0.5, "Favourite", "Underdog"))
L.loc[L.market == "spreads", "side"] = np.where(L.point[L.market == "spreads"] < 0, "Favourite -", "Underdog +")

# ---------------------------------------------------------------- props
props = consensus({"open": load_snap("popen_*.json", 16),
                   "close": load_snap("sog_*.json", 12) + load_snap("pclose_*.json", 12)})
props = props[props.player.notna() & ~props.point.map(lambda x: float(x).is_integer())]
props["day"] = pd.to_datetime(props.commence).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
props["home_ab"] = props.home.map(lambda n: INV.get(key(n)))
sk = b.merge(h[["game_id", "day", "team"]].rename(columns={"team": "home_ab"}), on="game_id")
sk["k"], sk["sur"] = sk["name"].astype(str).map(key), sk["name"].astype(str).map(_surname)
look = {(r.day, r.home_ab, r.k): r for r in sk.itertuples(index=False)}
once = sk.groupby(["day", "home_ab", "sur"]).sur.transform("size") == 1
by_sur = {(r.day, r.home_ab, r.sur): r for r, u in zip(sk.itertuples(index=False), once) if u}
gs = pd.concat([pd.read_parquet(SAVES_BT / f"preds_{y}.parquet") for y in (2024, 2025)])
gs = gs[gs.game_type == 2].merge(h[["game_id", "day", "team"]].rename(columns={"team": "home_ab"}), on="game_id")
gkey = {(r.day, r.home_ab, str(r.name).split(". ")[-1].lower(), str(r.name)[:1].lower()): i
        for i, r in zip(gs.index, gs.itertuples(index=False))}
gs = gs.reset_index(drop=True) if gs.index.has_duplicates else gs
gkey = {(r.day, r.home_ab, str(r.name).split(". ")[-1].lower(), str(r.name)[:1].lower()): i
        for i, r in zip(gs.index, gs.itertuples(index=False))}
pm, res, kind, gid, pid = [], [], [], [], []
for r in props.itertuples(index=False):
    over = r.name == "Over"
    if r.market == "player_total_saves":
        parts = str(r.player).split()
        i = gkey.get((r.day, r.home_ab, " ".join(parts[1:]).lower(), parts[0][:1].lower())) if len(parts) > 1 else None
        col = f"m_p_over_{r.point}"
        if i is None or col not in gs.columns:
            pm.append(np.nan); res.append(np.nan); kind.append("Saves"); gid.append(np.nan); pid.append(np.nan); continue
        p, sv = gs.at[i, col], gs.at[i, "saves"]
        pm.append(p if over else 1 - p); res.append(float((sv > r.point) if over else (sv < r.point))); kind.append("Saves")
        gid.append(gs.at[i, "game_id"]); pid.append(gs.at[i, "goalie"])
        continue
    lab, stat, pcol, kmax = PROP[r.market]
    x = look.get((r.day, r.home_ab, key(r.player)))
    if x is None:
        x = by_sur.get((r.day, r.home_ab, _surname(r.player)))
        x = x if x is not None and edges._same_first(x.name, r.player) else None
    k = int(np.floor(r.point)) + 1
    if x is None or k > kmax:
        pm.append(np.nan); res.append(np.nan); kind.append(lab); gid.append(np.nan); pid.append(np.nan); continue
    p = getattr(x, pcol.format(k=k))
    v = getattr(x, stat)
    pm.append(p if over else 1 - p); res.append(float((v > r.point) if over else (v < r.point))); kind.append(lab)
    gid.append(x.game_id); pid.append(x.player)
props["p_model"], props["won"], props["kind"], props["game_id"], props["pid"] = pm, res, kind, gid, pid
props["side"] = props.name

# ---------------------------------------------------------------- analysis
cols = ["snap", "event", "kind", "side", "name", "player", "point", "p_model", "p_mkt", "best", "won"]
L = L.merge(h[["day", "team", "opp", "game_id"]], on=["day", "team", "opp"], how="left")
A = pd.concat([L[cols + ["game_id"]], props[cols + ["game_id", "pid"]]], ignore_index=True).dropna(subset=["p_model", "won"])
A.to_parquet(OUT / "bets.parquet", index=False)   # one row per bet side and snapshot, for follow-up studies
A["edge"] = A.p_model - A.p_mkt
A["dec"] = A.best.map(dec)
A["pnl"] = np.where(A.won == 1, A.dec - 1, -1.0)
ORDER = ["Moneyline", "Puck line", "Total", "SOG", "PTS", "G", "A", "PPP", "Saves"]
pd.set_option("display.width", 250)

print("RELIABILITY: log loss on each market (each side of a bet counted once: the over / home / favourite side)")
one = A[A.side.isin(["Over", "Favourite", "Favourite -"])]
rel = []
for k in ORDER:
    for snap in ("open", "close"):
        x = one[(one.kind == k) & (one.snap == snap)]
        if len(x) < 100:
            continue
        y = x.won.to_numpy()
        bl = 1 / (1 + np.exp(-(0.5 * np.log(x.p_model / (1 - x.p_model)) + 0.5 * np.log(x.p_mkt / (1 - x.p_mkt)))))
        rel.append({"market": k, "snap": snap, "bets": len(x), "flat": ll(np.full(len(y), y.mean()), y),
                    "ours": ll(x.p_model, y), "books": ll(x.p_mkt, y), "50/50": ll(bl, y),
                    "corr ours~mkt": np.corrcoef(x.p_model, x.p_mkt)[0, 1]})
R = pd.DataFrame(rel)
R["ours - books"] = R.ours - R.books
print(R.round(4).to_string(index=False))


def roi_table(x: pd.DataFrame) -> pd.DataFrame:
    out = []
    for lo, hi in BUCKETS:
        k = (x.edge >= lo) & (x.edge < hi)
        if k.sum() == 0:
            continue
        p = x.pnl[k]
        out.append({"edge": f"{lo:+.0%}..{hi:+.0%}" if lo > -1 else "< 0", "bets": int(k.sum()),
                    "win %": x.won[k].mean(), "ROI": p.mean(), "+/-": p.std() / np.sqrt(k.sum())})
    return pd.DataFrame(out)


print("\nROI BY EDGE at the close (best price of the five books), every market and side")
for snap in ("close", "open"):
    rows = []
    for k in ORDER:
        for side in sorted(A[A.kind == k].side.unique()):
            x = A[(A.kind == k) & (A.side == side) & (A.snap == snap)]
            for t in (0.0, 0.05, 0.08):
                y = x[x.edge >= t]
                if len(y) >= 20:
                    rows.append({"market": k, "side": side, "min edge": f"{t:.0%}", "bets": len(y), "win %": y.won.mean(),
                                 "avg price": y.best.median(), "ROI": y.pnl.mean(), "+/-": y.pnl.std() / np.sqrt(len(y))})
    print(f"\n[{snap}]")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\nROI BY EDGE BUCKET, all markets pooled, at the close")
print(roi_table(A[A.snap == "close"]).round(3).to_string(index=False))

print("\nCLOSING LINE VALUE: bets with edge >= 5% at the open. Does the market move toward the model by the close?")
o = A[A.snap == "open"].set_index(["event", "kind", "name", "player", "point"])
c = A[A.snap == "close"].set_index(["event", "kind", "name", "player", "point"])
j = o.join(c[["p_mkt", "best", "pnl"]], rsuffix="_close", how="inner")
rows = []
for k in ORDER + ["ALL"]:
    x = j if k == "ALL" else j[j.index.get_level_values("kind") == k]
    x = x[x.edge >= 0.05]
    if len(x) < 20:
        continue
    mv = x.p_mkt_close - x.p_mkt
    rows.append({"market": k, "bets": len(x), "market moved toward us": (mv > 0.0025).mean(),
                 "moved away": (mv < -0.0025).mean(), "avg move (pts)": 100 * mv.mean(),
                 "edge left at close (pts)": 100 * (x.p_model - x.p_mkt_close).mean(),
                 "ROI at open price": x.pnl.mean(), "ROI at close price": x.pnl_close.mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
