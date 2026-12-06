"""Goalie projections for the Goalie tool (goalie_app.py): who starts, what he faces, his saves.

Everything here reads the same two cached states the skater tool does (data/live/state.pkl
and data/saves/models/live.pkl, both written by live.py), so the two apps always agree on
rosters, starters and the saves model. Nothing is refitted at view time.

    starters(...)          starter probabilities per team-game (model -> Daily Faceoff -> override)
    context(...)           what drives a goalie's saves tonight: shots, attempts, xG, both sides
    skater_shots(...)      the opposing skaters' projected shots on goal from a deployment, so a
                           lineup change (scratch, call-up, new lines) moves shots faced
    project(...)           a saves distribution with optional adjustments (shots, shot quality,
                           talent, pull risk), the same simulator the backtest grades
    goalie_log / vs_opponent / opponent_effect / splits   history views
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

import config as C
import live
from saves import live as saves_live
from saves import simulate as S
from saves.model import LINES

DEFAULT_TALENT = -0.004   # a goalie with no record: below the league, as the talent prior has it


# ---------------------------------------------------------------- starters

def starters(S_: dict, day: str, deps: dict[str, dict]) -> pd.DataFrame:
    """Every candidate goalie for every team playing on `day`, with p (start chance after Daily
    Faceoff / override), p_model, status. Unlisted goalies (off the NHL's list: IR or AHL) only
    get a chance when Daily Faceoff or an override names them."""
    c = S_["cand"]
    c = c[c.date.astype(str).str[:10] == day]
    if c.empty:
        return c.assign(p=[], status=[])
    return saves_live.starter_probs(c, deps)


# ---------------------------------------------------------------- game context

CTX_COLS = {
    # what the team's goalie faces: own defence (d_) vs the opponent's offence (o_), long half-life
    "Shots on goal allowed / 60": ("d_sa_faced_l", "o_sf_faced_l"),
    "Shot attempts allowed / 60": ("d_ca_l", "o_cf_l"),
    "Unblocked attempts allowed / 60": ("d_fa_l", "o_ff_l"),
    "xG allowed / 60": ("d_xga_l", "o_xgf_l"),
    "PP shots allowed / 60": ("d_sa_pp_l", "o_sf_pp_l"),
    "Penalties taken / drawn": ("d_pen_taken_l", "o_pen_drawn_l"),
    "xG per shot on goal": ("d_xg_per_sa_l", "o_xg_per_sf_l"),
}


def context(S_: dict, game_id: int, team: str) -> dict:
    """The drivers of a team's goalie projection in one game. `team` is the goalie's team."""
    sl = S_["slate"]
    r = sl[(sl.game_id == game_id) & (sl.team == team)]
    if r.empty:
        return {}
    r = r.iloc[0]
    tg_cols = [c for c in sl.columns if c.startswith(("d_", "o_"))]
    lg = sl[tg_cols].mean()          # tonight's slate average, for a reference column
    rows = []
    for label, (dcol, ocol) in CTX_COLS.items():
        rows.append({"Driver": label, f"{team} allows (recent)": r[dcol],
                     f"{r.opp} generates (recent)": r[ocol],
                     "Slate avg allows": lg.get(dcol, np.nan), "Slate avg generates": lg.get(ocol, np.nan)})
    short = {"Shots on goal, last ~8 games": (r.d_sa_faced_s, r.o_sf_faced_s),
             "Shot attempts, last ~8 games": (r.d_ca_s, r.o_cf_s),
             "xG, last ~8 games": (r.d_xga_s, r.o_xgf_s)}
    form = pd.DataFrame([{"Driver": k, f"{team} allows": a, f"{r.opp} generates": b} for k, (a, b) in short.items()])
    return {
        "row": r, "opp": r.opp, "is_home": bool(r.is_home),
        "mu": float(r.mu), "mu_saves_model": float(r.get("mu_saves_model", r.mu)),
        "mu_skaters": float(r.get("mu_skaters", np.nan)) if pd.notna(r.get("mu_skaters", np.nan)) else np.nan,
        "matchup_xg": float(r.matchup_xg), "exp_ga_per_shot": float(r.matchup_xg),
        "table": pd.DataFrame(rows), "form": form,
        "rest": {"own_b2b": int(r.ctx_own_b2b), "opp_b2b": int(r.ctx_opp_b2b),
                 "own_rest": float(r.ctx_own_rest), "opp_rest": float(r.ctx_opp_rest),
                 "own_3in4": int(r.ctx_own_3in4), "venue": float(r.ctx_venue)},
        "process": process_base(r),
        "lineup_dev": {"opp_lineup_sog_dev": float(r.get("o_lu_sog_dev", 0.0)),
                       "own_d_toi_dev": float(r.get("d_lu_d_toi_dev", 0.0))},
    }


# ---------------------------------------------------------------- lineups -> shots faced

def skater_shots(state: dict, day: str, deps: dict[str, dict]) -> pd.DataFrame:
    """Projected SOG of every skater playing on `day` under `deps` (the Lines & goalies
    deployment: Daily Faceoff lines, overrides, scratches). One row per skater."""
    slate = state["slate"][state["slate"].date == pd.Timestamp(day)]
    p = live.project(slate, deps, state)
    if p.empty:
        return p
    return p[["game_id", "team", "opp", "player", "name", "pos", "line", "toi_hat", "sog_hat"]
             if "line" in p else ["game_id", "team", "opp", "player", "name", "pos", "toi_hat", "sog_hat"]]


def shots_faced(S_: dict, game_id: int, team: str, opp_sog_total: float | None) -> dict:
    """Expected shots on goal at `team`'s net and its parts. opp_sog_total = the opposing
    skaters' projected SOG under tonight's lineup (None: the build's value)."""
    sl = S_["slate"]
    r = sl[(sl.game_id == game_id) & (sl.team == team)].iloc[0]
    ratio = S_.get("skater_ratio") or np.nan
    built_sk = r.get("mu_skaters", np.nan)
    now = opp_sog_total * ratio if opp_sog_total and np.isfinite(ratio) else built_sk
    return {"team_model": float(r.get("mu_saves_model", r.mu)), "mu_built": float(r.mu),
            "skaters_built": float(built_sk) if pd.notna(built_sk) else np.nan,
            "skaters_now": float(now) if pd.notna(now) else np.nan,
            "mu": saves_live.shots_faced(S_, r, opp_sog_total)}


# ---------------------------------------------------------------- projection

@dataclass
class Adjust:
    """User adjustments to one goalie's projection. Defaults change nothing."""
    shots_mult: float = 1.0          # x expected shots faced
    shots_set: float | None = None   # or set expected shots faced directly
    xg_mult: float = 1.0             # x expected goals per shot (shot quality)
    sv_pct_set: float | None = None  # or set his expected save % directly
    talent_add: float = 0.0          # + goals saved above expected per shot (e.g. 0.005 = +5 sv% pts)
    pull: bool = True                # model the chance he is pulled
    dispersion_mult: float = 1.0     # x shots-faced dispersion (wider / narrower range)
    # the shot process: shots on goal = attempts x (1 - blocked share) x (1 - missed share).
    # Each scales the model's shots by its ratio to tonight's baseline (process_base); a set
    # shots_set overrides all three.
    attempts_mult: float = 1.0       # x opponent shot attempts
    block_rate: float | None = None  # share of opponent attempts his team blocks (baseline: process_base)
    miss_rate: float | None = None   # share of unblocked attempts that miss the net

    def is_default(self) -> bool:
        return self == Adjust()

    def key(self) -> str:
        return repr(sorted(asdict(self).items()))


class _NoPull:
    exit_rate = 0.0
    intermission_share = 0.0

    @staticmethod
    def hazard(k, period):
        return np.zeros(np.shape(k))


def talent_of(S_: dict, goalie: int | None) -> float:
    if goalie is None:
        return DEFAULT_TALENT
    return float(S_["talent"].g_talent.get(int(goalie), DEFAULT_TALENT))


def process_base(row: pd.Series) -> dict:
    """Tonight's shot-process baseline for the team's net: opponent attempts (blend of what the
    team allows and the opponent generates), the share his team blocks, the share that miss.
    These are the same EW team states the shots model reads."""
    att = float((row.d_ca_l + row.o_cf_l) / 2)
    block = float(np.clip((row.d_block_rate_l + row.o_own_block_rate_l) / 2, 0.05, 0.45))
    miss = float(np.clip((row.d_opp_miss_rate_l + row.o_own_miss_rate_l) / 2, 0.10, 0.50))
    return {"attempts": att, "block_rate": block, "miss_rate": miss,
            "implied_sog": att * (1 - block) * (1 - miss)}


def process_ratio(base: dict, adj: Adjust) -> float:
    """Multiplier on expected shots from the shot-process adjustments."""
    b = adj.block_rate if adj.block_rate is not None else base["block_rate"]
    m = adj.miss_rate if adj.miss_rate is not None else base["miss_rate"]
    return adj.attempts_mult * (1 - b) / (1 - base["block_rate"]) * (1 - m) / (1 - base["miss_rate"])


def project(S_: dict, mu: float, matchup_xg: float, goalie: int, backup: int | None,
            adj: Adjust | None = None, seed: int = 0, n: int = 10000, base: dict | None = None) -> dict:
    """Saves distribution for `goalie` if he starts, with `backup` relieving him when pulled.
    base = process_base(row) when the adjustment touches attempts / blocks / misses."""
    adj = adj or Adjust()
    model = S_["model"]
    proc = process_ratio(base, adj) if base is not None else adj.attempts_mult
    mu_eff = adj.shots_set if adj.shots_set else mu * adj.shots_mult * proc
    xg = matchup_xg * adj.xg_mult
    t_st = talent_of(S_, goalie) + adj.talent_add
    t_bk = talent_of(S_, backup)
    ps = model.p_goal(xg, t_st)
    if adj.sv_pct_set:
        ps = float(np.clip(1 - adj.sv_pct_set, 0.01, 0.3))
    pb = model.p_goal(xg, t_bk)
    pull = model.pull if adj.pull else _NoPull()
    sims = S.simulate(mu_eff, model.shots.alpha * adj.dispersion_mult, ps, pb, pull, n=n, seed=seed,
                      script_slope=model.script_slope)
    out = S.summarize(sims, LINES)
    out.update({"mu_team_sa": mu_eff, "p_goal": ps, "exp_sv_pct": 1 - ps, "pmf": S.pmf(sims),
                "pmf_sa": S.pmf(sims, "shots_faced"), "pmf_ga": S.pmf(sims, "goals_against", 15),
                "talent": t_st, "matchup_xg": xg,
                "finish_saves": float(sims["saves"][~sims["pulled"]].mean()) if (~sims["pulled"]).any() else np.nan})
    return out


def prob_over(pmf: np.ndarray, line: float) -> float:
    x = np.arange(len(pmf))
    return float(pmf[x > line].sum())


# ---------------------------------------------------------------- history

def goalie_log(gg: pd.DataFrame, goalie: int, before: str | None = None) -> pd.DataFrame:
    g = gg[gg.goalie == goalie]
    if before:
        g = g[g.date < pd.Timestamp(before)]
    return g.sort_values("date")


def _sv(w: pd.DataFrame) -> float:
    return w.saves.sum() / w.shots_against.sum() if len(w) and w.shots_against.sum() else np.nan


def summary(w: pd.DataFrame) -> dict:
    return {"GP": len(w), "SV/gm": w.saves.mean() if len(w) else np.nan,
            "SA/gm": w.shots_against.mean() if len(w) else np.nan,
            "GA/gm": w.goals_against.mean() if len(w) else np.nan, "SV%": _sv(w),
            "W": int((w.decision == "W").sum()) if "decision" in w and len(w) else 0}


def vs_opponent(gg: pd.DataFrame, goalie: int, opp: str, before: str | None = None) -> pd.DataFrame:
    """His starts against `opp`, newest first."""
    g = goalie_log(gg, goalie, before)
    return g[(g.opp == opp) & g.starter].iloc[::-1]


def opponent_effect(gg: pd.DataFrame, tg: pd.DataFrame, since_season: int, opp: str | None = None) -> pd.DataFrame:
    """How each team affects the goalies it faces, regular season since `since_season`:
    shots on goal, saves, goals and save % that starters had against them, against those same
    starters' own averages that season (so the opponent's effect, not the goalies')."""
    s = gg[(gg.season >= since_season) & (gg.game_type == 2) & gg.starter & (gg.shots_against > 0)].copy()
    base = s.groupby(["goalie", "season"]).agg(b_sa=("shots_against", "mean"), b_sv=("saves", "mean"),
                                               b_ga=("goals_against", "mean"),
                                               b_svp=("saves", "sum"), _sa=("shots_against", "sum"))
    base["b_svp"] = base.b_svp / base._sa
    s = s.join(base, on=["goalie", "season"])
    agg = s.groupby("opp").agg(GP=("game_id", "size"), SA=("shots_against", "mean"), SV=("saves", "mean"),
                               GA=("goals_against", "mean"), b_sa=("b_sa", "mean"), b_sv=("b_sv", "mean"),
                               b_ga=("b_ga", "mean"), sv=("saves", "sum"), sa=("shots_against", "sum"),
                               b_svp=("b_svp", "mean"))
    agg["SV%"] = agg.sv / agg.sa
    out = pd.DataFrame({
        "GP": agg.GP, "Shots vs": agg.SA, "Shots +/-": agg.SA - agg.b_sa,
        "Saves vs": agg.SV, "Saves +/-": agg.SV - agg.b_sv,
        "GA vs": agg.GA, "GA +/-": agg.GA - agg.b_ga, "SV% vs": agg["SV%"], "SV% +/-": agg["SV%"] - agg.b_svp})
    out.index.name = "Opponent"
    out = out.sort_values("Saves +/-", ascending=False)
    return out.loc[[opp]] if opp is not None and opp in out.index else out


def splits(log: pd.DataFrame, team_games: pd.DataFrame | None = None) -> pd.DataFrame:
    """His starts split by venue, rest, result of the team's previous game, shot volume."""
    s = log[log.starter].copy()
    if s.empty:
        return pd.DataFrame()
    s["rest"] = s.date.diff().dt.days
    parts = {
        "All starts": s,
        "Home": s[s.is_home], "Road": s[~s.is_home],
        "0 days rest (b2b)": s[s.rest == 1], "1 day rest": s[s.rest == 2], "2+ days rest": s[s.rest >= 3],
        "Faced 30+ shots": s[s.shots_against >= 30], "Faced < 25 shots": s[s.shots_against < 25],
        "Last 10": s.tail(10), "Last 25": s.tail(25),
    }
    return pd.DataFrame({k: summary(v) for k, v in parts.items()}).T


def team_goalie_usage(gg: pd.DataFrame, team: str, season: int) -> pd.DataFrame:
    """Starts, relief appearances and form for every goalie the team used this season."""
    g = gg[(gg.team == team) & (gg.season == season)]
    if g.empty:
        return pd.DataFrame()
    rows = []
    n_team = g[g.starter].game_id.nunique()
    for gid, d in g.groupby("goalie"):
        st_ = d[d.starter]
        rows.append({"goalie": gid, "Goalie": d.name.iloc[-1], "Starts": len(st_), "Share": len(st_) / max(n_team, 1),
                     "Relief": int((~d.starter & (d.toi > 0)).sum()), "Last start": st_.date.max() if len(st_) else pd.NaT,
                     "SV%": _sv(st_), "SV/gm": st_.saves.mean() if len(st_) else np.nan,
                     "Last 5 starts SV%": _sv(st_.tail(5))})
    return pd.DataFrame(rows).sort_values("Starts", ascending=False)


def recent_team_starts(gg: pd.DataFrame, team: str, n: int = 10, before: str | None = None) -> pd.DataFrame:
    """The team's last n starters (pattern: rotation, back-to-backs)."""
    g = gg[(gg.team == team) & gg.starter]
    if before:
        g = g[g.date < pd.Timestamp(before)]
    return g.sort_values("date").tail(n)[["date", "opp", "is_home", "name", "shots_against", "saves", "goals_against", "decision"]]


# ---------------------------------------------------------------- trends, team history, league

def rolling(log: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Rolling save %, saves, shots against and GSAx over his starts (window starts)."""
    s = log[log.starter].copy()
    if s.empty:
        return s
    r = s.rolling(window, min_periods=max(3, window // 3))
    s["roll_sv_pct"] = r.saves.sum() / r.shots_against.sum()
    s["roll_saves"] = r.saves.mean()
    s["roll_sa"] = r.shots_against.mean()
    if "gsax" in s:
        s["roll_gsax"] = r.gsax.sum()
    s["n"] = np.arange(1, len(s) + 1)
    return s


def team_profile(tg: pd.DataFrame, team: str, season: int) -> pd.DataFrame:
    """A team's games this season with shots / attempts / xG for and against (all strengths)."""
    t = tg[(tg.team == team) & (tg.season == season)].sort_values("date").copy()
    if t.empty:
        return t
    t["cf"] = t[["cf_ev", "cf_pp", "cf_sh"]].sum(axis=1)
    t["ca"] = t[["ca_ev", "ca_pp", "ca_sh"]].sum(axis=1)
    t["xgf"] = t[["xgf_ev", "xgf_pp", "xgf_sh"]].sum(axis=1)
    t["xga"] = t[["xga_ev", "xga_pp", "xga_sh"]].sum(axis=1)
    return t


def league_team_table(tg: pd.DataFrame, season: int, last_n: int | None = None) -> pd.DataFrame:
    """Per team per game: shots, attempts, xG for and against, goals, this season (or last n)."""
    t = tg[(tg.season == season) & (tg.game_type == 2)].sort_values("date").copy()
    if last_n:
        t = t.groupby("team").tail(last_n)
    t["cf"] = t[["cf_ev", "cf_pp", "cf_sh"]].sum(axis=1)
    t["ca"] = t[["ca_ev", "ca_pp", "ca_sh"]].sum(axis=1)
    t["xgf"] = t[["xgf_ev", "xgf_pp", "xgf_sh"]].sum(axis=1)
    t["xga"] = t[["xga_ev", "xga_pp", "xga_sh"]].sum(axis=1)
    agg = t.groupby("team").agg(GP=("game_id", "size"), SF=("sog", "mean"), SA=("sog_against", "mean"),
                                CF=("cf", "mean"), CA=("ca", "mean"), xGF=("xgf", "mean"), xGA=("xga", "mean"),
                                GF=("goals", "mean"), GA=("goals_against", "mean"))
    return agg


def head_to_head(tg: pd.DataFrame, team: str, opp: str, since_season: int) -> pd.DataFrame:
    """Every meeting since `since_season`, from `team`'s side."""
    t = tg[(tg.team == team) & (tg.opp == opp) & (tg.season >= since_season)].sort_values("date", ascending=False)
    return t


def leaderboard(gg: pd.DataFrame, season: int, min_starts: int = 5) -> pd.DataFrame:
    s = gg[(gg.season == season) & (gg.game_type == 2) & (gg.toi > 0)]
    if s.empty:
        return pd.DataFrame()
    g = s.groupby("goalie")
    out = pd.DataFrame({"Goalie": g.name.last(), "Team": g.team.last(), "GP": g.size(), "Starts": g.starter.sum(),
                        "SA/gm": g.shots_against.mean(), "SV/gm": g.saves.mean(),
                        "SV%": g.saves.sum() / g.shots_against.sum().replace(0, np.nan),
                        "GAA-ish": g.goals_against.sum() / (g.toi.sum() / 3600).replace(0, np.nan)})
    if "gsax" in s:
        out["GSAx"] = g.gsax.sum()
        out["GSAx/60"] = out.GSAx / (g.toi.sum() / 3600)
    st_ = s[s.starter]
    out["Quality starts %"] = st_.assign(q=st_.saves / st_.shots_against.replace(0, np.nan) >= 0.9).groupby("goalie").q.mean()
    return out[out.Starts >= min_starts].sort_values("GSAx" if "GSAx" in out else "SV%", ascending=False)


SCENARIOS = {
    "Model": Adjust(),
    "Busy night (+15% shots)": Adjust(shots_mult=1.15),
    "Quiet night (-15% shots)": Adjust(shots_mult=0.85),
    "Hot goalie (+1.0 sv% pts)": Adjust(talent_add=0.010),
    "Cold goalie (-1.0 sv% pts)": Adjust(talent_add=-0.010),
    "Better shot quality against (+15% xG/shot)": Adjust(xg_mult=1.15),
    "No pull risk (plays 60)": Adjust(pull=False),
    "Wild game (wider range)": Adjust(dispersion_mult=1.6),
    "Opponent fires more (+15% attempts)": Adjust(attempts_mult=1.15),
}
