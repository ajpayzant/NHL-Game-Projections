"""One-off: price a goalie to record a point (o0.5 points) in a game. Not part of the app.

    python -m research.goalie_points [goalie_id] [team expected goals]

A goalie's points are assists (goalie goals are a handful per decade), and he can only assist
on his own team's goals while he is in net. So:
    lambda = (his team's expected goals tonight) x P(he stays in) x (his assists per team goal)
and P(point) = 1 - exp(-lambda). His assist share is shrunk toward the league's goalie share
with a gamma prior fitted across every goalie (2021-22 on), since even a starter has only a
handful of assists a season."""
import sys

import numpy as np
import pandas as pd
from scipy import optimize, special

import config as C

GOALIE = int(sys.argv[1]) if len(sys.argv) > 1 else 8478048     # Igor Shesterkin
TEAM_XG = float(sys.argv[2]) if len(sys.argv) > 2 else None

g = pd.read_parquet(C.DATA / "saves" / "lake" / "goalies.parquet",
                    columns=["game_id", "season", "game_type", "date", "team", "goalie", "name", "starter", "toi", "game_secs"])
g = g[g.toi > 0]
shots = pd.concat([pd.read_parquet(C.LAKE / f"shots_{s}.parquet",
                                   columns=["game_id", "event", "team", "shooter", "a1", "a2", "own_net_empty", "target_net_empty"])
                   for s in range(2021, 2027)], ignore_index=True)
goals = shots[shots.event == "goal"].copy()
goals["team"] = goals.team.astype(str)

# his team's goals while he was in the game (approximated by his share of the game's time)
tg = goals.groupby(["game_id", "team"]).size().rename("team_goals")
g = g.merge(tg, left_on=["game_id", "team"], right_index=True, how="left").fillna({"team_goals": 0})
g["exposure"] = g.team_goals * (g.toi / g.game_secs.where(g.game_secs > 0, 3600)).clip(0, 1)
ids = set(g.goalie)
ast = pd.concat([goals.a1, goals.a2]).dropna().astype(int)
ast = ast[ast.isin(ids)]
gm = goals.assign(a1=goals.a1.astype("Int64"), a2=goals.a2.astype("Int64"))
gm["shooter"] = gm.shooter.astype("Int64")
long = pd.concat([gm[["game_id", c, "target_net_empty"]].rename(columns={c: "goalie"}).assign(kind=c)
                  for c in ("a1", "a2", "shooter")]).dropna(subset=["goalie"])
long = long[long.goalie.isin(ids)]
print(f"goalie points by kind: {long.kind.map({'a1': 'primary assist', 'a2': 'secondary assist', 'shooter': 'goal'}).value_counts().to_dict()}; "
      f"{long.target_net_empty.mean():.0%} of them on goals into an empty net")
pts = long[["game_id", "goalie"]]
pts = pts[pts.goalie.isin(ids)].groupby(["game_id", "goalie"]).size().rename("assists")  # assists + goals = points
pts.index = pts.index.set_levels(pts.index.levels[1].astype(int), level=1)
g = g.merge(pts, left_on=["game_id", "goalie"], right_index=True, how="left").fillna({"assists": 0})
gg = pd.concat([gm[["game_id", "shooter"]].rename(columns={"shooter": "goalie"})]).dropna()
gg = gg[gg.goalie.astype(int).isin(ids)]
print(f"{len(g):,} goalie appearances 2021-22 on; goalie assists {int(g.assists.sum())}, goalie goals {len(gg)}")

lg_ppg = (g[g.starter].assists > 0).mean()
lg_share = g.assists.sum() / g.exposure.sum()
print(f"league: starters record a point in {lg_ppg:.1%} of starts; goalies assist on {lg_share:.2%} of "
      f"their team's goals while in net")

# gamma prior on each goalie's assist share (Poisson counts, exposure = team goals while in)
per = g.groupby("goalie").agg(a=("assists", "sum"), e=("exposure", "sum"), n=("game_id", "size"), name=("name", "last"))
per = per[per.e > 0]


def nll(x):
    k, th = np.exp(x)   # shape, scale of the share
    a, e = per.a.to_numpy(), per.e.to_numpy()
    # negative binomial marginal of a Poisson(share * e) with share ~ Gamma(k, th)
    return -np.sum(special.gammaln(a + k) - special.gammaln(k) - special.gammaln(a + 1)
                   + k * np.log(1 / (1 + th * e)) + a * np.log(th * e / (1 + th * e)))


k, th = np.exp(optimize.minimize(nll, [np.log(2), np.log(lg_share / 2)], method="Nelder-Mead").x)
per["share"] = (k + per.a) / (1 / th + per.e)
print(f"prior: mean share {k * th:.2%}, worth {k:.1f} assists of evidence "
      f"(so {k / (k * th):.0f} team goals of his own)")
me = per.loc[GOALIE]
print(f"\n{me['name']}: {me.n:.0f} games, {me.a:.0f} assists on {me.e:.0f} team goals while in net "
      f"(raw share {me.a / me.e:.2%}) -> shrunk share {me.share:.2%}")
top = per[per.n >= 100].sort_values("share", ascending=False).head(8)
print("most assist-prone goalies (100+ games):\n" + top.assign(raw=top.a / top.e)[["name", "n", "a", "raw", "share"]]
      .round(4).to_string())
mine = g[g.goalie == GOALIE].sort_values("date")
print("\nhis last 10 games: " + " ".join(str(int(x)) for x in mine.assists.tail(10)))

# does a point last game predict a point this game? (streaks)
s = g[g.starter].sort_values(["goalie", "date"])
s["prev"] = s.groupby("goalie").assists.shift(1) > 0
s["prev2"] = s.prev & (s.groupby("goalie").assists.shift(2) > 0)
print(f"streaks, all starters: P(point) {(s.assists > 0).mean():.3f}; after a point last game "
      f"{(s[s.prev].assists > 0).mean():.3f} (n {s.prev.sum()}); after points in both of the last two "
      f"{(s[s.prev2].assists > 0).mean():.3f} (n {s.prev2.sum()})")

if TEAM_XG is not None:
    stay = 0.95
    lam = TEAM_XG * stay * me.share
    p = 1 - np.exp(-lam)
    odds = lambda q: f"{-100 * q / (1 - q):+.0f}" if q >= .5 else f"{100 * (1 - q) / q:+.0f}"
    print(f"\ntonight: team expected goals {TEAM_XG:.2f} x stays in {stay:.0%} x share {me.share:.2%} "
          f"= {lam:.3f} expected assists")
    print(f"P(o0.5 points) = {p:.1%}  -> fair {odds(p)}   (under {odds(1 - p)})")
    lp = 1 - np.exp(-TEAM_XG * stay * k * th)
    print(f"a league-average goalie in the same spot: {lp:.1%} -> fair {odds(lp)}")
