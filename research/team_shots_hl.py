"""Does the team shot-suppression rating react at the right speed, and would a strength-of-
schedule adjustment help?  python -m research.team_shots_hl

Target: a team's EV shots allowed per EV minute in its next game. Prediction: league rate x
the team's pregame suppression rating (x the opponent's shot-generation rating, for the
matchup version). Scored by Poisson deviance on 2022-25, overall and in each team's first
15 games of a season (where the half-life and summer gap matter most)."""
import numpy as np
import pandas as pd

import config as C
import ew

tg = pd.read_parquet(C.LAKE / "team_games.parquet")
pg = pd.read_parquet(C.LAKE / "player_games.parquet", columns=["game_id", "team", "toi_ev"])
evs = pg.groupby(["game_id", "team"]).toi_ev.sum().div(5).rename("ev_secs")
tg = tg.merge(evs, left_on=["game_id", "team"], right_index=True)
tg = tg[(tg.game_type == 2) & tg.ev_secs.gt(0)].sort_values(["date", "game_id"]).reset_index(drop=True)
tg["team"], tg["opp"] = tg.team.astype(str), tg.opp.astype(str)
tg["gp"] = tg.groupby(["team", "season"]).cumcount()
# league EV shot rate per second by season-to-date (shift by the day so nothing leaks)
day = tg.groupby("date")[["sa_ev", "ev_secs"]].sum().cumsum().shift(1)
tg["env"] = tg.date.map(day.sa_ev / day.ev_secs)
tg = tg.dropna(subset=["env"])
opp_of = tg[["game_id", "team"]].rename(columns={"team": "opp"})


def rating(num: str, hl: float, gap: float, k: float = 9000) -> pd.Series:
    tmp = pd.DataFrame({"team": tg.team, "season": tg.season, "n": tg[num], "x": tg.ev_secs * tg.env})
    e = ew.pregame(tmp, "team", ["n", "x"], hl, gap)
    return (e.n + k * tg.env) / (e.x + k * tg.env)


def dev(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0) - (y - mu))))


test = tg.season.between(2022, 2025).to_numpy()
early = test & (tg.gp < 15).to_numpy()
y = tg.sa_ev.to_numpy()
rows = []
for hl in (10, 15, 20, 30, 40):
    for gap in (0, 10, 30):
        supp = rating("sa_ev", hl, gap)
        gen = rating("sf_ev", hl, gap)   # the same team's shot generation
        gen_opp = tg[["game_id", "opp"]].merge(
            pd.DataFrame({"game_id": tg.game_id, "opp": tg.team, "g": gen}), on=["game_id", "opp"], how="left").g.to_numpy()
        mu0 = tg.env * tg.ev_secs                          # league average
        mu1 = mu0 * supp                                    # team rating only (as the model does)
        mu2 = mu1 * np.nan_to_num(gen_opp, nan=1.0)         # x opponent's shot generation
        rows.append({"half-life": hl, "summer gap": gap,
                     "league avg": dev(y[test], mu0[test]), "team only": dev(y[test], mu1[test]),
                     "team x opp offence": dev(y[test], mu2[test]),
                     "early: team only": dev(y[early], mu1[early]),
                     "early: x opp offence": dev(y[early], mu2[early])})
R = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(R.round(4).to_string(index=False))
print(f"\n{test.sum():,} team-games tested, {early.sum():,} in the first 15 games of a season. "
      f"Current model: half-life 20, summer gap 10, team only.")


# ---- strength-of-schedule adjusted ratings: credit each past game against the shots the
# opponent usually generates (and allows), iterated a few times so both sides settle
def adjusted(hl=20, gap=10, k=9000, iters=4):
    base = tg.env * tg.ev_secs
    sup, gen = rating("sa_ev", hl, gap, k).to_numpy(), rating("sf_ev", hl, gap, k).to_numpy()
    key = pd.DataFrame({"game_id": tg.game_id, "team": tg.team})
    for _ in range(iters):
        # the opponent's pregame ratings in each game
        o = key.merge(pd.DataFrame({"game_id": tg.game_id, "opp": tg.team, "og": gen, "os": sup})
                      .rename(columns={"opp": "team"}).assign(team=lambda d: d.team), on=["game_id"], how="left")
        o = o[o.team_x != o.team_y].drop_duplicates(["game_id", "team_x"]).set_index(["game_id", "team_x"])
        idx = pd.MultiIndex.from_arrays([tg.game_id, tg.team])
        og, os_ = o.og.reindex(idx).fillna(1).to_numpy(), o.os.reindex(idx).fillna(1).to_numpy()
        a = pd.DataFrame({"team": tg.team, "season": tg.season, "n": tg.sa_ev, "x": base * og})
        b = pd.DataFrame({"team": tg.team, "season": tg.season, "n": tg.sf_ev, "x": base * os_})
        ea, eb = ew.pregame(a, "team", ["n", "x"], hl, gap), ew.pregame(b, "team", ["n", "x"], hl, gap)
        sup = ((ea.n + k * tg.env) / (ea.x + k * tg.env)).to_numpy()
        gen = ((eb.n + k * tg.env) / (eb.x + k * tg.env)).to_numpy()
    return sup, og


print("\nschedule-adjusted ratings (team defence x opponent offence, both adjusted):")
for hl, gap in ((20, 10), (30, 10), (40, 10)):
    sup_a, og = adjusted(hl, gap)
    supp, gen = rating("sa_ev", hl, gap), rating("sf_ev", hl, gap)
    gen_opp = tg[["game_id", "opp"]].merge(pd.DataFrame({"game_id": tg.game_id, "opp": tg.team, "g": gen}),
                                           on=["game_id", "opp"], how="left").g.to_numpy()
    mu_raw = tg.env * tg.ev_secs * supp * np.nan_to_num(gen_opp, nan=1.0)
    mu_adj = tg.env * tg.ev_secs * sup_a * og
    print(f"  half-life {hl}: raw {dev(y[test], mu_raw[test]):.4f}  adjusted {dev(y[test], mu_adj[test]):.4f} | "
          f"early raw {dev(y[early], mu_raw[early]):.4f}  adjusted {dev(y[early], mu_adj[early]):.4f}")
