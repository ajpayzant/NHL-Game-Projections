"""Our game lines vs the sportsbooks' (historical snapshots near the close), 2024-25 and 2025-26.
python -m research.market_lines

For each game: the books' no-vig home-win probability and P(over) at their main total
(consensus = average of DK, FD, BetMGM, Caesars, Fanatics), and ours from the backtest's
summed player projections. Scored by log loss; then a blend (logistic on the two log-odds,
fitted on one season, scored on the other) shows how much the market would add to the model.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import markets
from live import key
from research.market_hist import OUT


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def dec(a):
    a = float(a)
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


rows = []
for f in sorted(OUT.glob("lines_*.json")):
    snap = json.loads(f.read_text())
    for ev in snap.get("data", []):
        if ev["commence_time"] < snap["timestamp"]:
            continue  # already started at the snapshot
        ph, over = [], {}
        for bk in ev["bookmakers"]:
            for mk in bk["markets"]:
                o = {x["name"]: x for x in mk["outcomes"]}
                if mk["key"] == "h2h" and len(o) == 2:
                    a, b = 1 / dec(o[ev["home_team"]]["price"]), 1 / dec(o[ev["away_team"]]["price"])
                    ph.append(a / (a + b))
                if mk["key"] == "totals" and {"Over", "Under"} <= set(o):
                    pt = o["Over"]["point"]
                    a, b = 1 / dec(o["Over"]["price"]), 1 / dec(o["Under"]["price"])
                    over.setdefault(pt, []).append(a / (a + b))
        if not ph or not over:
            continue
        line = max(over, key=lambda t: len(over[t]))   # the line most books post
        rows.append({"day": f.stem[6:], "home": key(ev["home_team"]), "away": key(ev["away_team"]),
                     "mk_home": np.mean(ph), "mk_line": line, "mk_over": np.mean(over[line])})
m = pd.DataFrame(rows)

tg = pd.read_parquet(C.LAKE / "team_games.parquet")
sched = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id", "team", "is_home"])
games = live_names = None
# our games: home/away abbreviations, final score, names via the schedule tables in the lake
h = tg[tg.is_home & tg.season.isin([2024, 2025]) & (tg.game_type == 2)][["game_id", "season", "date", "team", "opp", "goals", "goals_against"]]
b = pd.read_parquet(C.DATA / "backtest" / "backtest_last.parquet", columns=["game_id", "team", "g_hat"])
lam = b.groupby(["game_id", "team"]).g_hat.sum()
h["lh"] = lam.reindex(pd.MultiIndex.from_arrays([h.game_id, h.team.astype(str)])).to_numpy()
h["la"] = lam.reindex(pd.MultiIndex.from_arrays([h.game_id, h.opp.astype(str)])).to_numpy()
h = h.dropna(subset=["lh", "la"])
# team names: the NHL API's full names from any cached boxscore are not in the lake, so map by
# abbreviation -> the market's names seen on the same day (both teams must match)
abbr_names = {}
for r in m.itertuples():
    abbr_names.setdefault(r.day, []).append((r.home, r.away))
NAME = {"ANA": "anaheimducks", "BOS": "bostonbruins", "BUF": "buffalosabres", "CAR": "carolinahurricanes",
        "CBJ": "columbusbluejackets", "CGY": "calgaryflames", "CHI": "chicagoblackhawks", "COL": "coloradoavalanche",
        "DAL": "dallasstars", "DET": "detroitredwings", "EDM": "edmontonoilers", "FLA": "floridapanthers",
        "LAK": "losangeleskings", "MIN": "minnesotawild", "MTL": "montrealcanadiens", "NJD": "newjerseydevils",
        "NSH": "nashvillepredators", "NYI": "newyorkislanders", "NYR": "newyorkrangers", "OTT": "ottawasenators",
        "PHI": "philadelphiaflyers", "PIT": "pittsburghpenguins", "SEA": "seattlekraken", "SJS": "sanjosesharks",
        "STL": "stlouisblues", "TBL": "tampabaylightning", "TOR": "torontomapleleafs", "UTA": "utahmammoth",
        "VAN": "vancouvercanucks", "VGK": "vegasgoldenknights", "WPG": "winnipegjets", "WSH": "washingtoncapitals"}
alt = {"utahhockeyclub": "UTA", "utahmammoth": "UTA"}
inv = {v: k for k, v in NAME.items()} | alt
m["home_ab"], m["away_ab"] = m.home.map(inv), m.away.map(inv)
h["day"] = pd.to_datetime(h.date).dt.strftime("%Y-%m-%d")
h["team"], h["opp"] = h.team.astype(str), h.opp.astype(str)
d = h.merge(m, left_on=["day", "team", "opp"], right_on=["day", "home_ab", "away_ab"])
print(f"{len(d):,} games matched to market lines (of {len(h):,} backtest games in 2024-26)")

P = markets.game_probs(d.lh.to_numpy(), d.la.to_numpy())
F = markets.final_scores(d.lh.to_numpy(), d.la.to_numpy())
mm = np.arange(F.shape[1])
tot_grid = mm[:, None] + mm[None, :]
d["our_home"] = P["home_win"]
d["our_over"] = [F[i][tot_grid > t].sum() for i, t in enumerate(d.mk_line)]
d["our_total"] = (F * tot_grid).sum((1, 2))
y_home = (d.goals > d.goals_against).to_numpy(float)
tot = (d.goals + d.goals_against).to_numpy()
y_over = (tot > d.mk_line).to_numpy(float)
push = tot == d.mk_line
print(f"market main total: mean {d.mk_line.mean():.2f}, lines {d.mk_line.value_counts().head(4).to_dict()}")

print(f"\n{'':28s}{'moneyline':>10s}{'total o/u':>11s}   (log loss, lower is better; flat guess: "
      f"{ll(np.full(len(d), y_home.mean()), y_home):.4f} / {ll(np.full((~push).sum(), y_over[~push].mean()), y_over[~push]):.4f})")
for lab, ph, po in (("our model", d.our_home, d.our_over), ("market (no-vig consensus)", d.mk_home, d.mk_over)):
    print(f"{lab:28s}{ll(ph, y_home):10.4f}{ll(po[~push], y_over[~push]):11.4f}")
for lab, col_o, col_m, y, k in (("moneyline", "our_home", "mk_home", y_home, np.ones(len(d), bool)),
                                ("total o/u", "our_over", "mk_over", y_over, ~push.to_numpy())):
    out, w = [], []
    for s in (2024, 2025):
        tr, te = ((d.season != s).to_numpy() & k), ((d.season == s).to_numpy() & k)
        X = sm.add_constant(np.column_stack([logit(d[col_o]), logit(d[col_m])]))
        fit = sm.Logit(y[tr], X[tr]).fit(disp=0)
        out.append((ll(1 / (1 + np.exp(-X[te] @ fit.params)), y[te]), ll(d[col_m].to_numpy()[te], y[te]),
                    ll(d[col_o].to_numpy()[te], y[te])))
        w.append(fit.params[1:].round(2).tolist())
    print(f"blend {lab:12s} held-out: blend {np.mean([o[0] for o in out]):.4f} | market {np.mean([o[1] for o in out]):.4f} | "
          f"ours {np.mean([o[2] for o in out]):.4f}   weights (ours, market) {w}")
print(f"\ncorrelation with actual total: ours {np.corrcoef(d.our_total, tot)[0, 1]:.3f} | market line {np.corrcoef(d.mk_line + (d.mk_over - 0.5), tot)[0, 1]:.3f}")
print(f"winner picked: ours {np.mean((d.our_home >= .5) == y_home):.3f} | market {np.mean((d.mk_home >= .5) == y_home):.3f}")
print(f"agreement: corr of home-win probs {np.corrcoef(d.our_home, d.mk_home)[0, 1]:.3f}, of P(over) {np.corrcoef(d.our_over, d.mk_over)[0, 1]:.3f}")

print("\nunfitted averages of the two log-odds (no fitting, so no overfitting):")
for w in (0.25, 0.5, 0.75):
    bh = 1 / (1 + np.exp(-(w * logit(d.our_home) + (1 - w) * logit(d.mk_home))))
    bo = 1 / (1 + np.exp(-(w * logit(d.our_over) + (1 - w) * logit(d.mk_over))))
    print(f"  {w:.0%} ours / {1 - w:.0%} market: moneyline {ll(bh, y_home):.4f}  total {ll(bo[~push], y_over[~push]):.4f}  "
          f"| by season ML " + " ".join(f"{ll(bh[(d.season == s).to_numpy()], y_home[(d.season == s).to_numpy()]):.4f}" for s in (2024, 2025)))
for s in (2024, 2025):
    k = (d.season == s).to_numpy()
    print(f"  {s}: ours ML {ll(d.our_home[k], y_home[k]):.4f} market {ll(d.mk_home[k], y_home[k]):.4f} | "
          f"ours total {ll(d.our_over[k & ~push], y_over[k & ~push]):.4f} market {ll(d.mk_over[k & ~push], y_over[k & ~push]):.4f}")
