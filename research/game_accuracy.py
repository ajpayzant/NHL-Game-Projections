"""How good are the game-level projections (winner, total, margin), and do team-level ratings
know something the summed player projections don't?  python -m research.game_accuracy

Walk-forward 2023-24 .. 2025-26 (the player backtest). Baselines use only earlier games:
  home       always the league home-win rate of earlier seasons
  team       Poisson GLM on EW team goals / xG for and against (fitted on earlier seasons)
The incremental test refits the team GLM with log(player-sum lambda) added: a slope on the
team terms well away from 0 means the player projections miss team strength."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as C
import markets

HL = 25.0           # team-game half-life for the EW team ratings
CARRY = 0.6         # share of a team's rating carried into the next season


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def team_ratings(tg: pd.DataFrame) -> pd.DataFrame:
    """Pregame EW goals/xG for and against per team-game, regressed toward the league at each
    new season."""
    tg = tg.sort_values(["date", "game_id"]).copy()
    tg["xgf"] = tg[["xgf_ev", "xgf_pp", "xgf_sh"]].sum(axis=1)
    tg["xga"] = tg[["xga_ev", "xga_pp", "xga_sh"]].sum(axis=1)
    cols = ["goals", "goals_against", "xgf", "xga"]
    lg = tg[cols].mean()
    w = 1 - 0.5 ** (1 / HL)
    state, season_of, out = {}, {}, []
    for r in tg[["team", "season"] + cols].itertuples(index=False):
        s = state.get(r.team)
        if s is None:
            s = lg.to_numpy().copy()
        elif season_of[r.team] != r.season:
            s = CARRY * s + (1 - CARRY) * lg.to_numpy()
        out.append(s.copy())
        x = np.array([r.goals, r.goals_against, r.xgf, r.xga], float)
        s = s + w * (np.nan_to_num(x, nan=0) - s) if np.isfinite(x).all() else s
        state[r.team], season_of[r.team] = s, r.season
    R = pd.DataFrame(out, columns=[f"r_{c}" for c in cols], index=tg.index)
    return pd.concat([tg, R], axis=1)


def design(d: pd.DataFrame, with_player: bool) -> pd.DataFrame:
    X = pd.DataFrame({"const": 1.0, "home": d.is_home.astype(float),
                      "own_g": np.log(d.r_goals), "own_xg": np.log(d.r_xgf),
                      "opp_ga": np.log(d.o_r_goals_against), "opp_xga": np.log(d.o_r_xga)}, index=d.index)
    if with_player:
        X["player"] = np.log(d.lam)
    return X


def main():
    tg = pd.read_parquet(C.LAKE / "team_games.parquet")
    tg = team_ratings(tg[tg.season >= 2018])
    opp = tg[["game_id", "team", "r_goals_against", "r_xga"]].rename(
        columns={"team": "opp", "r_goals_against": "o_r_goals_against", "r_xga": "o_r_xga"})
    tg = tg.merge(opp, on=["game_id", "opp"])
    out = {}
    for tag in ("last", "tonight"):
        b = pd.read_parquet(C.DATA / "backtest" / f"backtest_{tag}.parquet", columns=["game_id", "team", "g_hat"])
        lam = b.groupby(["game_id", "team"]).g_hat.sum().rename("lam").reset_index()
        d = tg.merge(lam, on=["game_id", "team"], how="left")
        out[tag] = d
    d = out["last"].assign(lam_tonight=out["tonight"].lam.to_numpy())
    test = d[d.season.between(2023, 2025) & d.lam.notna()].copy()
    print(f"team-games {len(test):,} ({test.game_id.nunique():,} games), regular season "
          f"{(test.game_type == 2).mean():.0%}")
    print(f"mean projected goals {test.lam.mean():.3f} vs actual final {test.goals.mean():.3f}")

    # team-only GLM, walk-forward by season; and with the player sum added
    for s in (2023, 2024, 2025):
        tr = d[(d.season < s) & (d.season >= 2019) & d.goals.notna()]
        te = test.index[test.season == s]
        m = sm.GLM(tr.goals, design(tr, False), family=sm.families.Poisson()).fit()
        test.loc[te, "lam_team"] = m.predict(design(test.loc[te], False))
        tr2 = d[(d.season < s) & (d.season >= 2019) & d.goals.notna() & d.lam.notna()]
        if len(tr2) > 2000:
            m2 = sm.GLM(tr2.goals, design(tr2, True), family=sm.families.Poisson()).fit()
            test.loc[te, "lam_both"] = m2.predict(design(test.loc[te], True))
            print(f"  {s}: GLM with player sum, trained on {sorted(tr2.season.unique())}: "
                  + ", ".join(f"{k} {v:+.2f}" for k, v in m2.params.items()))
    # the 2023 fold has no earlier player backtest; fit the combined model on the other two seasons
    for s in (2023, 2024, 2025):
        tr = test[(test.season != s)]
        te = test.index[test.season == s]
        m3 = sm.GLM(tr.goals, design(tr, True), family=sm.families.Poisson()).fit()
        test.loc[te, "lam_both_cv"] = m3.predict(design(test.loc[te], True))
        if s == 2025:
            print("  cross-season fit (2023+2024) with player sum: "
                  + ", ".join(f"{k} {v:+.3f} (se {m3.bse[k]:.3f})" for k, v in m3.params.items()))

    # one row per game
    h = test[test.is_home].set_index("game_id")
    a = test[~test.is_home].set_index("game_id")
    g = h[["season", "game_type", "goals", "last_period_type"]].rename(columns={"goals": "gh"})
    g["ga"] = a.goals
    for c in ("lam", "lam_tonight", "lam_team", "lam_both_cv"):
        g[c + "_h"], g[c + "_a"] = h[c], a[c]
    g = g.dropna()
    hw = (g.gh > g.ga).to_numpy()
    tot = (g.gh + g.ga).to_numpy()
    margin = (g.gh - g.ga).to_numpy()
    reg = g.game_type.to_numpy() == 2
    print(f"\n{len(g):,} games ({reg.sum():,} regular season). Home teams won {hw.mean():.3f}; "
          f"mean total {tot.mean():.2f}")

    rows = []
    prior_home = 0.535  # placeholder overwritten below with the earlier seasons' rate
    hist = tg[tg.is_home & tg.season.between(2019, 2022)]
    prior_home = float((hist.goals > hist.goals_against).mean())

    def score(name, lh, la, kw=None):
        P = markets.game_probs(lh, la, **(kw or {}))
        ph = P["home_win"]
        fav_h = lh >= la
        cover = np.where(fav_h, margin >= 2, margin <= -2)
        pc = np.where(fav_h, P["home_m15"], P["away_m15"])
        exp_m = (lh - la)
        rows.append({"model": name,
                     "winner acc": np.mean((ph >= .5) == hw), "winner logloss": ll(ph, hw),
                     "winner brier": np.mean((ph - hw) ** 2),
                     "total MAE": np.mean(np.abs(P["exp_total"] - tot)),
                     "total corr": np.corrcoef(P["exp_total"], tot)[0, 1],
                     "o5.5 logloss": ll(P["over"][5.5], tot > 5.5), "o6.5 logloss": ll(P["over"][6.5], tot > 6.5),
                     "margin corr": np.corrcoef(exp_m, margin)[0, 1],
                     "fav -1.5 logloss": ll(pc, cover), "fav -1.5 rate": cover.mean(), "fav -1.5 pred": pc.mean()})
        return P

    rows.append({"model": "coin flip", "winner acc": 0.5, "winner logloss": np.log(2), "winner brier": 0.25})
    rows.append({"model": "home always", "winner acc": hw.mean(), "winner logloss": ll(np.full(len(hw), prior_home), hw),
                 "winner brier": np.mean((prior_home - hw) ** 2),
                 "total MAE": np.mean(np.abs(tot - tot.mean())), "total corr": 0.0})
    P_player = score("player sum (app: last-game lineups)", g.lam_h.to_numpy(), g.lam_a.to_numpy())
    score("player sum, tonight's actual lineups", g.lam_tonight_h.to_numpy(), g.lam_tonight_a.to_numpy())
    score("team-only ratings (GF/GA/xG)", g.lam_team_h.to_numpy(), g.lam_team_a.to_numpy(), {"stretch": 1.0})
    score("team-only ratings, stretch 1.4", g.lam_team_h.to_numpy(), g.lam_team_a.to_numpy())
    score("player sum + team ratings (GLM)", g.lam_both_cv_h.to_numpy(), g.lam_both_cv_a.to_numpy(), {"stretch": 1.0})
    score("player sum + team ratings, stretch 1.4", g.lam_both_cv_h.to_numpy(), g.lam_both_cv_a.to_numpy())
    for s in (1.0, 1.2, 1.6, 1.8):
        score(f"player sum, stretch {s}", g.lam_h.to_numpy(), g.lam_a.to_numpy(), {"stretch": s})
    R = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 250)
    print(R.round(4).to_string())

    # calibration of the app's moneyline, and by season
    ph = P_player["home_win"]
    bins = pd.cut(ph, [0, .3, .4, .45, .5, .55, .6, .65, .7, 1])
    cal = pd.DataFrame({"p": ph, "y": hw}).groupby(bins, observed=True).agg(n=("y", "size"), pred=("p", "mean"), won=("y", "mean"))
    print("\napp home-win probability, calibration:\n" + cal.round(3).to_string())
    fav = np.maximum(ph, 1 - ph)
    fb = pd.cut(fav, [.5, .55, .6, .65, .7, 1])
    fc = pd.DataFrame({"p": fav, "y": np.where(ph >= .5, hw, ~hw)}).groupby(fb, observed=True).agg(
        n=("y", "size"), pred=("p", "mean"), won=("y", "mean"))
    print("\nfavourite strength vs how often the favourite won:\n" + fc.round(3).to_string())
    print("\nby season (app):")
    for s in (2023, 2024, 2025):
        k = (g.season == s).to_numpy()
        print(f"  {s}: games {k.sum()}, winner acc {np.mean((ph[k] >= .5) == hw[k]):.3f}, logloss {ll(ph[k], hw[k]):.4f}, "
              f"total MAE {np.mean(np.abs(P_player['exp_total'][k] - tot[k])):.3f}")
    print(f"\nspread of projections: SD of home-away expected-goal gap: player {np.std(g.lam_h - g.lam_a):.3f}, "
          f"team-only {np.std(g.lam_team_h - g.lam_team_a):.3f}, combined {np.std(g.lam_both_cv_h - g.lam_both_cv_a):.3f}; "
          f"SD of projected total: player {np.std(g.lam_h + g.lam_a):.3f}, team-only {np.std(g.lam_team_h + g.lam_team_a):.3f}")


if __name__ == "__main__":
    main()
