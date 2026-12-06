"""NHL skater game projections: Slate · Game · Lines & goalies · Player · Trends · Edges · Results · How it works.

    run_app.bat            # http://localhost:8670
"""
from __future__ import annotations

import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import cloud
import config as C
import edges
import hbf
import linecheck
import live
import markets
import model
import odds
import store
import tracking
import trends
import ui
from saves import live as saves_live

st.set_page_config(page_title="NHL Projections", page_icon="🏒", layout="wide")
ui.setup()
PROJ, ACT, MUTED = "#2a78d6", "#eb6834", "#8a8984"   # palette slots 1-2 + muted ink


@st.cache_data(ttl=600, show_spinner="Loading the latest projections...")
def _sync() -> str | None:
    """On Streamlit Cloud: pull the refresh workflow's newest files (no-op locally)."""
    return cloud.sync()


_sync()
HIST_COLS = ["game_id", "date", "season", "game_type", "team", "opp", "is_home", "player", "name", "pos",
             "toi", "toi_pp", "toi_sh", "sog", "goals", "assists", "points", "g_pp", "a_pp", "line", "pp_unit", "pk_unit",
             "ixg_ev", "ixg_pp", "ixg_sh", "hits", "blocks"]


# ---------------------------------------------------------------- data

# Memory: Streamlit Cloud gives the app ~1 GB. Big tables are cache_resource (one shared copy,
# never copied per call; callers only read them) with max_entries=1, so a newer file from the
# refresh replaces the old copy instead of piling up next to it (3+ refreshes a day). Every other
# cache has a cap.
@st.cache_resource(max_entries=1)
def _state(mtime: float) -> dict | None:
    return live.load_state()


def state() -> dict | None:
    p = live.LIVE / "state.pkl"
    return _state(p.stat().st_mtime) if p.exists() else None


@st.cache_resource(max_entries=1)
def history(mtime: float) -> pd.DataFrame:
    h = pd.read_parquet(C.LAKE / "player_games.parquet", columns=HIST_COLS)
    for c in ("team", "opp", "name", "pos"):
        h[c] = h[c].astype(str)
    h["ppp"] = h.g_pp + h.a_pp
    h["blk"] = h.blocks
    # faceoffs from the play-by-play events table where it exists (local), else unknown
    fo = [f for f in sorted(C.LAKE.glob("hbf_[0-9][0-9][0-9][0-9].parquet"))]
    if fo:
        e = pd.concat([pd.read_parquet(f, columns=["game_id", "player", "fo_w", "fo_l"]) for f in fo], ignore_index=True)
        h = h.merge(e, on=["game_id", "player"], how="left")
        h["fo"] = (h.fo_w + h.fo_l).fillna(0)
        h["fo_w"] = h.fo_w.fillna(0)
    else:
        h["fo"] = h["fo_w"] = np.nan
    return h


def hist() -> pd.DataFrame:
    return history((C.LAKE / "player_games.parquet").stat().st_mtime)


@st.cache_data(ttl=900, show_spinner="Reading Daily Faceoff lines and starters...", max_entries=16)
def _dfo_deployments(day: str, built_at: str, slot: int) -> dict:
    return live.deployments(state(), day, use_dfo=True, log=True, overrides=False)


DFO_FRESH_NEAR_START = 5 * 60   # seconds between Daily Faceoff reads close to puck drop (else 15 min)


def _dfo_slot(day: str) -> int:
    """Cache slot for the Daily Faceoff read: 5-minute slots from 90 minutes before a game on
    `day` starts until 15 minutes after (half of the charts change in that last stretch), else 15."""
    now = pd.Timestamp.now(tz="UTC")
    g = state()["games"]
    start = pd.to_datetime(g[g.date == day].start_utc, utc=True)
    near = ((start - now).dt.total_seconds().between(-15 * 60, 90 * 60)).any()
    step = DFO_FRESH_NEAR_START if near else 900
    return int(now.timestamp() // step) * step


def deployments(day: str) -> dict:
    s = state()
    deps = json.loads(json.dumps(_dfo_deployments(day, s["built_at"], _dfo_slot(day)), default=str))  # a copy
    deps = {t: {**d, "skaters": {int(k): v for k, v in d["skaters"].items()}} for t, d in deps.items()}
    for k, v in live.load_overrides().items():  # overrides are read fresh on every run
        d, t = k.split(":")
        if d == day and t in deps:
            deps[t] = {**live.apply_override(deps[t], live._from_json(v)), "dfo": deps[t].get("dfo")}
    for d in deps.values():
        for k in ("goalie", "backup"):
            d[k] = int(d[k]) if d.get(k) not in (None, "None") else None
    return deps


def projections(day: str) -> pd.DataFrame:
    s = state()
    slate = s["slate"][s["slate"].date == pd.Timestamp(day)]
    p = live.project(slate, deployments(day), s)
    if p.empty:
        return p
    p = p.assign(pos=p.pos.astype(str))
    return p.join(season_avgs(tuple(p.player.tolist()), day), on="player")


@st.cache_data(max_entries=16)
def season_avgs(players: tuple, day: str) -> pd.DataFrame:
    """This season's (or, before 5 games, last season's) per-game averages, and last-10 TOI."""
    h = hist()
    h = h[h.player.isin(players) & (h.date < pd.Timestamp(day))].sort_values("date")
    out = pd.DataFrame(index=pd.Index(players, name="player"))
    cur = h[h.season == C.CURRENT_SEASON].groupby("player")
    prev = h[(h.season == C.CURRENT_SEASON - 1) & (h.game_type == 2)].groupby("player")
    n = cur.size().reindex(out.index).fillna(0)
    for c in ("points", "sog", "goals", "assists"):
        out[f"avg_{c}"] = np.where(n >= 5, cur[c].mean().reindex(out.index), prev[c].mean().reindex(out.index))
    out["l10_toi"] = h.groupby("player").toi.apply(lambda s: s.tail(10).mean() / 60).reindex(out.index)
    return out


def info(team: str) -> pd.DataFrame:
    """Today's roster: player, name, pos, shoots, number, headshot, birth."""
    r = state()["rosters"].get(team)
    return r.assign(player=r.player.astype(int)) if r is not None and len(r) else \
        pd.DataFrame(columns=["player", "name", "pos", "shoots", "number", "headshot", "birth"])


def names() -> pd.Series:
    """Names for every player id we know: today's rosters (goalies included) and history."""
    s = state()
    ros = [r[["player", "name"]] for r in s["rosters"].values() if r is not None and len(r)]
    allp = pd.concat(ros + [s["known"][["player", "name"]]], ignore_index=True)
    allp["player"] = allp.player.astype(int)
    return allp.drop_duplicates("player").set_index("player").name


def when(ts) -> str:
    """Daily Faceoff's ISO timestamp as local Eastern time."""
    try:
        return pd.Timestamp(ts).tz_convert("America/New_York").strftime("%b %d, %I:%M %p ET")
    except Exception:
        return str(ts or "")


def no_state():
    st.warning("No projections cached yet. Run `python live.py` (or refresh.bat) first.")
    st.stop()



def hit_rate_cfg(pc: list[str]) -> dict:
    """Prop table columns: a bar for the model, compact percentages for the history windows (fits without scrolling)."""
    cfg = {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width="small") for c in pc if c != "Model"}
    return cfg | {"Model": st.column_config.ProgressColumn("Model", format="%d%%", min_value=0, max_value=100, width="medium"),
                  "Line": st.column_config.TextColumn("Line", width="medium", pinned=True),
                  "Over": st.column_config.TextColumn("Fair over", width="small"),
                  "Under": st.column_config.TextColumn("Fair under", width="small")}

def american(p) -> str:
    """Fair (no-vig) American odds for probability p: -150 means risk 150 to win 100."""
    if p is None or not np.isfinite(p) or p <= 0 or p >= 1:
        return "—"
    p = min(max(p, 0.005), 0.995)
    o = -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p
    o = 5 * round(o / 5)
    return "EVEN" if abs(o) <= 100 else f"{o:+d}"


def odds_mode() -> bool:
    return st.session_state.get("prob_view", "%") == "Fair odds"


def odds_toggle():
    st.sidebar.segmented_control("Probabilities", ["%", "Fair odds"], default="%", key="prob_view",
                                 help="Fair odds = the no-vig American price implied by the model's probability.")


def pick_day(s: dict) -> str:
    days = sorted(s["games"].date.unique())
    if not days:
        st.info("No upcoming games in the next few days.")
        st.stop()
    return st.sidebar.selectbox("Date", days, key="day")


def pick_game(s: dict, day: str):
    games = s["games"][s["games"].date == day]
    label = {r.game_id: f"{r.away} @ {r.home}" for r in games.itertuples()}
    gid = st.sidebar.selectbox("Game", list(label), format_func=label.get, key=f"game_{day}")
    return games[games.game_id == gid].iloc[0]


# ---------------------------------------------------------------- shared table

# prop columns, in display order: (header, probability column). Shown as a % bar, or as the
# fair (no-vig) American price for the over when the sidebar is set to Fair odds.
PROP_COLS = [("o0.5 PTS", "p_pts_1"), ("o1.5 PTS", "p_pts_2"), ("o0.5 G", "p_g_1"), ("o1.5 G", "p_g_2"),
             ("o0.5 A", "p_a_1"), ("o1.5 A", "p_a_2"), ("o0.5 PP PTS", "p_ppp_1"),
             ("o1.5 SOG", "p_sog_2"), ("o2.5 SOG", "p_sog_3"), ("o3.5 SOG", "p_sog_4"), ("o4.5 SOG", "p_sog_5"),
             ("o2.5 Hits", "p_hits_2.5"), ("o3.5 Hits", "p_hits_3.5"), ("o1.5 Blk", "p_blk_1.5"), ("o2.5 Blk", "p_blk_2.5"),
             ("o6.5 FOW", "p_fow_6.5"), ("o9.5 FOW", "p_fow_9.5"), ("o12.5 FOW", "p_fow_12.5")]
PROP_NAMES = [h for h, _ in PROP_COLS]

SPOT_ORDER = {"LW": 0, "C": 1, "RW": 2, "LD": 0, "RD": 1}


def player_table(p: pd.DataFrame, deps: dict, with_team: bool = True) -> pd.DataFrame:
    """Projection rows in depth-chart order, with readable column names."""
    meta = {}
    for team, g in p.groupby("team"):
        roster = info(team)
        if roster.empty:
            roster = g[["player", "pos"]]
        chart = live.assign_spots(deps[team], roster)
        for (grp, line, spot), pl in chart.items():
            meta[(team, pl)] = (spot, f"{grp}{line}", (0 if grp == "F" else 1, line, SPOT_ORDER[spot]))
    m = [meta.get((t, pl), ("", f"{gr}{int(l)}", (0 if gr == "F" else 1, int(l), 3)))
         for t, pl, gr, l in zip(p.team, p.player, p.grp, p.given_line)]
    t = p.assign(Spot=[x[0] for x in m], LineLab=[x[1] for x in m], order=[x[2] for x in m]).sort_values(["team", "order"])
    slot = np.where(t.Spot != "", t.LineLab.str[1:] + t.Spot, t.LineLab)  # 1LW, 2C, 3RD
    out = pd.DataFrame({
        "Team": t.team, "Slot": slot, "Line": t.LineLab, "Player": t["name"],
        "PP": t.given_pp.astype(int).map({0: "", 1: "PP1", 2: "PP2"}),
        "TOI": t.toi_hat, "PP TOI": t.toi_pp_hat, "SOG": t.sog_hat,
        "G": t.g_hat, "A": t.a_hat, "PTS": t.pts_hat, "PPP": t.ppp_hat,
        "Hits": t.get("hits_hat"), "Blocks": t.get("blk_hat"), "FO": t.get("fo_hat"),
        "FO%": pd.to_numeric(pd.Series(np.where(t.get("fo_hat", 0) >= 1, t.get("fo_pct_hat"), np.nan), index=t.index), errors="coerce"),
        "FOW": t.get("fow_hat"),
        **{h: t[c] if c in t else np.nan for h, c in PROP_COLS},
        "L10 TOI": t.l10_toi})
    return out if with_team else out.drop(columns=["Team", "L10 TOI"])


def view_picker(key: str, default: str = "Overview") -> str:
    return st.segmented_control("View", list(ui.VIEWS), default=default, key=key,
                                help="Which stats to show; every view keeps the player and slot columns") or default


ID_COLS = ["Team", "Slot", "Line", "Player", "PP"]


def show(t: pd.DataFrame, height="auto", view: str | None = None):
    t = t.copy()
    if view:
        keep = [c for c in ID_COLS if c in t] + [c for c in ui.VIEWS[view] if c in t]
        t = t[keep]
    if "FO%" in t:    # blank (not "None") for players who don't take draws
        v = pd.to_numeric(t["FO%"], errors="coerce")
        t["FO%"] = [f"{x:.1%}" if pd.notna(x) else "" for x in v]
    pcols = [c for c in t.columns if c in PROP_NAMES]
    if odds_mode():  # same columns, shown as the fair price for the over
        for c in pcols:
            t[c] = t[c].map(american)
        pcols = []
    else:
        t[pcols] = (t[pcols] * 100).round()
    cfg = {c: st.column_config.NumberColumn(format="%.2f", width="small") for c in ("SOG", "G", "A", "PTS", "Hits", "Blocks", "FOW")}
    cfg["FO"] = st.column_config.NumberColumn("FO", format="%.1f", width="small", help="Faceoffs taken")
    cfg["FO%"] = st.column_config.TextColumn("FO%", width="small",
                                             help="Projected faceoff win %, against tonight's opposing centres")
    cfg["FOW"] = st.column_config.NumberColumn("FOW", format="%.2f", width="small", help="Faceoffs won")
    cfg["PPP"] = st.column_config.NumberColumn("PPP", format="%.2f", width="small",
                                               help="Power-play points (goals + assists on the power play)")
    cfg |= {c: st.column_config.NumberColumn(format="%.1f", width="small") for c in ("TOI", "PP TOI")}
    cfg |= {c: st.column_config.TextColumn(width="small", pinned=c != "PP") for c in ("Slot", "PP", "Team")}
    cfg["Player"] = st.column_config.TextColumn("Player", pinned=True, width="medium")  # names stay put while the props scroll
    cfg["Line"] = None  # kept for filtering, not shown
    cfg |= {c: st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100, width=78 if len(pcols) > 4 else "small")
            for c in pcols}
    cfg["L10 TOI"] = st.column_config.NumberColumn("Last-10 TOI", format="%.1f")
    for c in ("Team", "Slot", "PP"):     # identity columns: as narrow as their content
        if c in cfg:
            cfg[c] = st.column_config.TextColumn(c, width=46 if c != "Slot" else 52, pinned=c != "PP")
    cfg["Player"] = st.column_config.TextColumn("Player", pinned=True, width=150)
    st.dataframe(t, hide_index=True, column_config=cfg, width="stretch", height=height)


# ---------------------------------------------------------------- goalies

@st.cache_resource(max_entries=1)
def _saves_state(mtime: float) -> dict | None:
    return saves_live.load_state()


def saves_state() -> dict | None:
    p = saves_live.STATE
    return _saves_state(p.stat().st_mtime) if p.exists() else None


@st.cache_data(show_spinner="Simulating goalie saves...", max_entries=400)
def _team_goalies(built_at: str, game_id: int, team: str, key: str) -> list[dict]:
    """Saves projections for one team-game. `key` is the deployment that decides who starts
    (goalie, Daily Faceoff status, source) plus the opposing skaters' projected SOG under
    tonight's lineup, so a new report, override or lineup change re-simulates."""
    S = saves_state()
    goalie, status, source, opp_sog, pinned = (json.loads(key) + [None, True])[:5]
    cand = S["cand"][(S["cand"].game_id == game_id) & (S["cand"].team == team)]
    probs = saves_live.starter_probs(cand, {team: {"goalie": goalie, "goalie_status": status, "source": source,
                                                   "goalie_pinned": pinned}})
    return saves_live.project_team(S, game_id, team, probs, seed=game_id % 100000, opp_sog=opp_sog)


def _goalie_key(day: str, deps: dict, game_id: int, team: str, opp: str) -> str:
    """Cache key for _team_goalies: who starts, and what the opposing skaters shoot tonight."""
    d = deps.get(team, {})
    try:
        p = projections(day)
        sog = p[(p.game_id == game_id) & (p.team == opp)].sog_hat.sum() if len(p) else None
        sog = round(float(sog), 2) if sog else None
    except Exception:
        sog = None
    return json.dumps([d.get("goalie"), d.get("goalie_status", ""), d.get("source", ""), sog, d.get("goalie_pinned", True)])


# saves props, in display order: shown like the skater props (% bar, or the fair price for the over)
SAVE_LINES = [21.5, 22.5, 23.5, 24.5, 25.5, 26.5, 27.5, 28.5, 29.5]
GOALIE_PROP_COLS = [(f"o{x:g} SV", f"p_over_{x}") for x in SAVE_LINES]
GOALIE_PROP_NAMES = [h for h, _ in GOALIE_PROP_COLS]
GOALIE_NOTE = ("Saves props are priced as if he starts (books void a goalie prop when he doesn't). "
               "Who starts follows Lines & goalies: an override there pins him.")


def goalie_table(day: str, deps: dict, game_id: int | None = None, backups: bool = True) -> pd.DataFrame:
    """One row per plausible starter (starter, then backup, for every team), most likely first."""
    S = saves_state()
    if S is None:
        return pd.DataFrame()
    games = state()["games"]
    games = games[games.date == day] if game_id is None else games[games.game_id == game_id]
    nm = names()
    rows = []
    for g in games.itertuples():
        for team, opp in ((g.away, g.home), (g.home, g.away)):
            key = _goalie_key(day, deps, int(g.game_id), team, opp)
            for i, p in enumerate(_team_goalies(S["built_at"], int(g.game_id), team, key)):
                if i and not backups:
                    break
                rows.append({"Team": team, "Opp": opp, "Goalie": nm.get(p["goalie"], p["name"]),
                             "Role": "Starter" if i == 0 else "Backup", "Start %": p["p_start"],
                             "Status": p["status"], "SV": p["mean"], "Median": p["median"],
                             "Range": f"{p['p10']:.0f}–{p['p90']:.0f}", "SA": p["shots_faced"],
                             "GA": p["goals_against"], "SV%": p["exp_sv_pct"], "Pull %": p["pull_rate"],
                             **{h: p[c] for h, c in GOALIE_PROP_COLS}})
    return pd.DataFrame(rows)


def show_goalies(t: pd.DataFrame, height="auto"):
    t = t.copy()
    pcols = list(GOALIE_PROP_NAMES)
    if odds_mode():  # same columns, shown as the fair price for the over
        for c in pcols:
            t[c] = t[c].map(american)
        pcols = []
    else:
        t[pcols] = (t[pcols] * 100).round()
    t["Start %"] = (t["Start %"] * 100).round()
    t["Pull %"] = t["Pull %"] * 100
    cfg = {c: st.column_config.TextColumn(width="small", pinned=True) for c in ("Team", "Opp")}
    cfg["Goalie"] = st.column_config.TextColumn("Goalie", pinned=True)
    cfg["Role"] = st.column_config.TextColumn(width="small")
    cfg["Start %"] = st.column_config.ProgressColumn(
        format="%d%%", min_value=0, max_value=100, width="small",
        help="Chance he starts: the starter model, moved by Daily Faceoff news, or pinned by an override")
    cfg["Status"] = st.column_config.TextColumn(width="small", help="Daily Faceoff's report on him, or Override")
    cfg["SV"] = st.column_config.NumberColumn("SV", format="%.1f", width="small",
                                              help="Projected saves if he starts (includes the chance he is pulled)")
    cfg["Median"] = st.column_config.NumberColumn(format="%.0f", width="small")
    cfg["Range"] = st.column_config.TextColumn(width="small", help="10th to 90th percentile of his saves")
    cfg["SA"] = st.column_config.NumberColumn("SA", format="%.1f", width="small", help="Shots on goal he faces")
    cfg["GA"] = st.column_config.NumberColumn(format="%.2f", width="small")
    cfg["SV%"] = st.column_config.NumberColumn(format="%.3f", width="small", help="Expected save percentage")
    cfg["Pull %"] = st.column_config.NumberColumn(format="%.1f%%", width="small", help="Chance he doesn't finish")
    cfg |= {c: st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100, width="small") for c in pcols}
    st.dataframe(t, hide_index=True, column_config=cfg, width="stretch", height=height)


# ---------------------------------------------------------------- game lines

def game_lines(p: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Fair moneyline, puck line and total per game, from the summed player goal projections."""
    lam = p.groupby(["game_id", "team"]).g_hat.sum()
    g = games[games.game_id.isin(p.game_id.unique())].copy()
    g["lh"] = [lam.get((gid, t), np.nan) for gid, t in zip(g.game_id, g.home)]
    g["la"] = [lam.get((gid, t), np.nan) for gid, t in zip(g.game_id, g.away)]
    g = g.dropna(subset=["lh", "la"]).reset_index(drop=True)
    if g.empty:
        return g
    P = markets.game_probs(g.lh.to_numpy(), g.la.to_numpy())
    g["p_home"], g["p_home_m15"], g["p_away_m15"] = P["home_win"], P["home_m15"], P["away_m15"]
    lines = [markets.fair_total({t: P["over"][t][i] for t in markets.TOTALS}) for i in range(len(g))]
    g["total"] = lines
    g["p_over"] = [P["over"][t][i] for i, t in enumerate(lines)]
    g["over_by_line"] = [{t: float(P["over"][t][i]) for t in markets.TOTALS} for i in range(len(g))]  # alt totals
    # alt puck lines: P(the favourite, by expected goals, wins by more than k)
    g["fav_by"] = [{k: float((P["home_by"] if lh >= la else P["away_by"])[k][i]) for k in markets.SPREADS}
                   for i, (lh, la) in enumerate(zip(g.lh, g.la))]
    return g


def _fmt(p: float) -> str:
    return f"{american(p)} ({p:.0%})"


BOARD_CSS = """<style>
.gb{font-family:"Source Sans Pro","Segoe UI",sans-serif;max-width:860px;border:1px solid var(--line);border-radius:10px;padding:10px 12px 8px;
    background:var(--card);color:var(--ink)}
.gb .bar{display:flex;height:6px;border-radius:3px;overflow:hidden;margin:2px 0 4px}
.gb .bar span{display:block}
.gb .barlab{display:flex;justify-content:space-between;font-size:11px;color:var(--ink2);margin-bottom:6px}
.gb table{width:100%;border-collapse:separate;border-spacing:4px 4px}
.gb th{font-size:11px;font-weight:600;color:var(--ink2);text-align:center;padding:0 4px;text-transform:uppercase;letter-spacing:.03em}
.gb th.t{text-align:left}
.gb td{text-align:center;border-radius:7px;padding:4px 6px;background:var(--cell);line-height:1.15}
.gb td.t{text-align:left;background:none;padding-left:0;white-space:nowrap}
.gb td.fav{background:var(--tint)}
.gb .o{font-weight:700;font-size:15px}.gb .p{font-size:11px;color:var(--ink2)}
.gb .tm{font-weight:700;font-size:15px}.gb .xg{font-size:11px;color:var(--ink2)}
.gb.sm{padding:8px 9px 6px}.gb.sm .o,.gb.sm .tm{font-size:13px}.gb.sm td{padding:3px 4px}
.gb .ttl{font-size:12px;font-weight:600;color:var(--ink2);margin-bottom:2px}
.gb .ar{display:inline-flex;flex-direction:column;margin-left:5px;vertical-align:middle;gap:2px}
.gb .ar b{display:block;font-size:8px;line-height:8px;height:8px;font-weight:400;color:var(--ink2);cursor:pointer;
    user-select:none;padding:0 2px}
.gb .ar b:hover{color:var(--acc)}
</style>"""


def _cell(line: str, p: float, fav: bool) -> str:
    return (f"<td class='{'fav' if fav else ''}'><div class='o'>{line}{american(p)}</div>"
            f"<div class='p'>{p:.0%}</div></td>")


def _step_cell(bid: str, key: str, label: str, p: float, fav: bool, title: str) -> str:
    """A price cell with small up / down arrows that step its market's line (see _step_script).
    key = market letter + side, e.g. 'to' (total over) or 'pf' (puck line favourite)."""
    return (f"<td id='{bid}-{key}' class='{'fav' if fav else ''}'><div class='o'><span class='tl'>{label}</span> "
            f"<span class='to'>{american(p)}</span><span class='ar' data-g='{key[0]}' title='{title}'>"
            f"<b data-d='1'>&#9650;</b><b data-d='-1'>&#9660;</b></span></div><div class='p'>{p:.0%}</div></td>")


def _step_rows(pairs: list) -> list:
    """[label, price, pct, tint] for both cells of each line, formatted here so the stepped
    prices match the rest of the app exactly. pairs = [(label_a, p_a, tint_a, label_b, p_b, tint_b)]."""
    return [[la, american(pa), f"{pa:.0%}", bool(fa), lb, american(pb), f"{pb:.0%}", bool(fb)]
            for la, pa, fa, lb, pb, fb in pairs]


def _step_script(bid: str, grp: str, keys: tuple[str, str], rows: list, start: int) -> str:
    """Steps one market of a board through its alternate lines in the browser (no rerun)."""
    return f"""<script>(function(){{
const L={json.dumps(rows)}, id="{bid}"; let i={start};
const b=document.getElementById(id); if(!b) return;
const a=document.getElementById(id+"-{keys[0]}"), c=document.getElementById(id+"-{keys[1]}");
const put=(td,l,od,pc,fav)=>{{td.querySelector(".tl").textContent=l;td.querySelector(".to").textContent=od;
  td.querySelector(".p").textContent=pc;td.classList.toggle("fav",fav);}};
b.querySelectorAll(".ar[data-g='{grp}'] b").forEach(x=>x.addEventListener("click",()=>{{
  i=Math.max(0,Math.min(L.length-1,i+Number(x.dataset.d)));const r=L[i];
  put(a,r[0],r[1],r[2],r[3]);put(c,r[4],r[5],r[6],r[7]);}}));
}})();</script>"""


def board_html(g, small: bool = False, title: str = "") -> str:
    """A compact sportsbook-style card: win-probability bar, then away / home rows with fair
    moneyline, puck line and total (odds bold, probability under it, favourite tinted). The
    arrows on the puck line and the total step through their alternate lines."""
    bid = f"gb{g.game_id}{'s' if small else ''}"
    pa, ph = 1 - g.p_home, g.p_home
    home_fav = g.lh >= g.la
    p15 = g.fav_by[1.5]
    rows = ""
    for side, team, lam, p_win in (("away", g.away, g.la, pa), ("home", g.home, g.lh, ph)):
        fav = (side == "home") == home_fav
        # favourite -1.5 / underdog +1.5 (= not losing by 2+); tint whichever side is above 50%
        pl = _step_cell(bid, "pf", "-1.5", p15, p15 >= 0.5, "Alternate puck lines") if fav else \
            _step_cell(bid, "pd", "+1.5", 1 - p15, 1 - p15 > 0.5, "Alternate puck lines")
        tot = _step_cell(bid, "to", f"o{g.total:g}", g.p_over, g.p_over >= 0.5, "Alternate totals") if side == "away" else \
            _step_cell(bid, "tu", f"u{g.total:g}", 1 - g.p_over, g.p_over < 0.5, "Alternate totals")
        rows += (f"<tr><td class='t'><span class='tm'>{team}</span> <span class='xg'>{lam:.2f} xG</span></td>"
                 f"{_cell('', p_win, p_win >= 0.5)}{pl}{tot}</tr>")
    bar = (f"<div class='bar'><span style='width:{pa:.1%};background:#eb6834'></span>"
           f"<span style='width:{ph:.1%};background:#2a78d6'></span></div>"
           f"<div class='barlab'><span>{g.away} {pa:.0%}</span><span>win probability</span><span>{ph:.0%} {g.home}</span></div>")
    ttl = f"<div class='ttl'>{title}</div>" if title else ""
    return (f"<div class='gb{' sm' if small else ''}' id='{bid}'>{ttl}{bar}<table><tr><th class='t'></th><th>Moneyline</th>"
            f"<th>Puck line</th><th>Total</th></tr>{rows}</table></div>"
            + _step_script(bid, "t", ("to", "tu"), _step_rows(
                [(f"o{t:g}", o, o >= 0.5, f"u{t:g}", 1 - o, o < 0.5) for t, o in sorted(g.over_by_line.items())]),
                sorted(g.over_by_line).index(g.total))
            + _step_script(bid, "p", ("pf", "pd"), _step_rows(
                [(f"-{k:g}", q, q >= 0.5, f"+{k:g}", 1 - q, 1 - q > 0.5) for k, q in sorted(g.fav_by.items())]), 0))


# ---------------------------------------------------------------- Slate

def game_cards(p: pd.DataFrame, games: pd.DataFrame, deps: dict) -> str:
    """One compact card per game: time, fair moneyline / total, projected team totals, goalies."""
    gl = game_lines(p, games).set_index("game_id") if len(p) else pd.DataFrame()
    nm = names()
    out = ['<div class="cards games">']
    for g in games.sort_values("start_utc").itertuples():
        q = p[p.game_id == g.game_id]
        if q.empty:
            continue
        r = gl.loc[g.game_id] if g.game_id in gl.index else None
        rows = ""
        for team in (g.away, g.home):
            tq = q[q.team == team]
            gk = nm.get(deps.get(team, {}).get("goalie"), "?")
            ml = american(r.p_home if team == g.home else 1 - r.p_home) if r is not None else "—"
            rows += (f"<tr><td><b>{team}</b></td><td class='r gk' title='{html_escape(str(gk))}'>{html_escape(short_name(gk))}</td>"
                     f"<td class=r>{tq.g_hat.sum():.2f}</td><td class=r>{tq.sog_hat.sum():.1f}</td>"
                     f"<td class=r>{tq.hits_hat.sum() if 'hits_hat' in tq else float('nan'):.0f}</td><td class=r><b>{ml}</b></td></tr>")
        tot = ""
        if r is not None:   # fair total, and the puck line: the favourite (by expected goals) -1.5, the other +1.5
            fav, dog = (g.home, g.away) if r.lh >= r.la else (g.away, g.home)
            p_fav = r.p_home_m15 if r.lh >= r.la else r.p_away_m15
            tot = (f"Total {r.total:g}: o {american(r.p_over)} / u {american(1 - r.p_over)}<br>"
                   f"Puck line: {fav} -1.5 {american(p_fav)} / {dog} +1.5 {american(1 - p_fav)}")
        tm = ui.et(g.start_utc, "%I:%M %p ET").lstrip("0")
        out.append(f'<div class="card"><div class="t"><span>{g.away} @ {g.home}</span><span class=note>{tm}</span></div>'
                   f'<div class="s">{tot}</div><table class="gl"><colgroup><col class=tm><col class=w><col class=n><col class=n><col class=n>'
                   f'<col class=ml></colgroup><tr class=h><td class=m></td><td class="r m">Goalie</td><td class="r m">Goals</td><td class="r m">SOG</td>'
                   f'<td class="r m">Hits</td><td class="r m">ML</td></tr>{rows}</table></div>')
    out.append("</div>")
    return "".join(out)


def short_name(x) -> str:
    """'Yaroslav Askarov' -> 'Y.Askarov' (hyphenated first names keep both initials: 'U-P.Luukkonen')."""
    parts = str(x).split()
    if len(parts) < 2:
        return str(x)
    first = "-".join(w[:1] for w in parts[0].split("-"))
    return f"{first}.{' '.join(parts[1:])}"


def html_escape(x: str) -> str:
    import html as _h
    return _h.escape(x)


def page_slate():
    s = state() or no_state()
    day = pick_day(s)
    odds_toggle()
    p = projections(day)
    games = s["games"][s["games"].date == day]
    ui.header(f"Slate · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker="Today",
              sub=f"{len(games)} games · every dressed skater and goalie, projected before puck drop",
              meta=ui.fresh(s["built_at"]))
    if p.empty:
        st.info("Nothing to project for this date.")
        return
    deps = deployments(day)
    st.html(ui.CSS + game_cards(p, games, deps))
    tab_sk, tab_g, tab_lines, tab_src = st.tabs(["Skaters", "Goalies", "Game lines", "Lineup sources"])
    with tab_sk:
        c1, c2, c3, c4 = st.columns([2, 1.4, 1.2, 1.4])
        teams = c1.multiselect("Teams", sorted(p.team.unique()), placeholder="All teams")
        pos = c2.multiselect("Position", ["C", "L", "R", "D"], placeholder="All")
        search = c3.text_input("Find player", placeholder="Name")
        view = view_picker("slate_view")
        q = p[p.team.isin(teams)] if teams else p
        q = q[q.pos.isin(pos)] if pos else q
        t = player_table(q, deps)
        if search:
            t = t[t.Player.str.contains(search, case=False, na=False)]
        sortable = [c for c in ui.VIEWS[view] if c not in ("TOI", "PP TOI")] or ["PTS"]
        sort = st.selectbox("Sort by", sortable + ["TOI"], key=f"slate_sort_{view}", width=200)
        t = t.sort_values(sort, ascending=False)
        show(t, height=min(760, ui.fit_height(len(t))), view=view)
        st.caption(f"{len(t)} skaters · probabilities are for the over; switch the sidebar to Fair odds for no-vig prices.")
        st.download_button("Download all columns (CSV)", t.to_csv(index=False), f"projections_{day}.csv", "text/csv")
    with tab_g:
        slate_goalies(s, day, p, deps)
    with tab_lines:
        gl = game_lines(p, s["games"])
        cards = [board_html(r, small=True, title=f"{r.away} @ {r.home} · " + ui.et(r.start_utc, "%I:%M %p ET"))
                 for r in gl.itertuples()]
        for i in range(0, len(cards), 3):
            cols = st.columns(3)
            for c, h in zip(cols, cards[i:i + 3]):
                with c:
                    st.html(BOARD_CSS + h, unsafe_allow_javascript=True)
        st.caption("Fair = no-vig prices from the projected score; overtime and shootouts count, as books grade them. "
                   "Blue = the more likely side. The arrows on the puck line and total step through alternate lines.")
    with tab_src:
        nm = names()
        st.dataframe(pd.DataFrame([{
            "Team": t, "Lines from": d["source"] + (f" ({d['dfo']['source']})" if d.get("dfo") else ""),
            "Updated": when((d.get("dfo") or {}).get("updated")), "Goalie": nm.get(d.get("goalie"), d.get("goalie")),
            "Goalie status": d.get("goalie_status", "")} for t, d in sorted(deps.items())]), hide_index=True, width="stretch")
        st.caption("Daily Faceoff is read every 15 minutes (every 5 near puck drop). Overrides on Lines & goalies win over it.")


def slate_goalies(s: dict, day: str, p: pd.DataFrame, deps: dict):
    if saves_state() is None:
        st.info("No goalie projections cached yet. Run `python live.py` (or refresh.bat) first.")
        return
    c1, c2, c3 = st.columns([2, 2, 1])
    teams = c1.multiselect("Teams", sorted(p.team.unique()), key="g_teams")
    backups = c2.toggle("Include backups", value=False, key="g_backups")
    sort = c3.selectbox("Sort by", ["SV", "SA", "Start %", "Pull %"] + GOALIE_PROP_NAMES, key="g_sort")
    t = goalie_table(day, deps, backups=backups)
    if t.empty:
        st.info("No goalie projections for this date.")
        return
    t = t[t.Team.isin(teams)] if teams else t
    t = t.sort_values(sort, ascending=False)
    st.caption(f"{p.game_id.nunique()} games · {len(t)} goalies · built {saves_state()['built_at']}")
    show_goalies(t, height=min(720, 35 * (len(t) + 1) + 3))
    st.caption(GOALIE_NOTE)
    st.download_button("Download CSV", t.to_csv(index=False), f"goalies_{day}.csv", "text/csv")


# ---------------------------------------------------------------- Game

def team_panel(team: str, name: str, p: pd.DataFrame, d: dict):
    nm = names()
    tp = p[p.team == team]
    status = d.get("goalie_status", "")
    st.markdown(f"#### {name}")
    st.markdown(ui.pill(f"G {nm.get(d.get('goalie'), '?')}" + (f" · {status}" if status else ""))
                + ui.pill("Lines: " + d["source"] + (f" ({d['dfo']['source']})" if d.get("dfo") else ""), "grey"),
                unsafe_allow_html=True)
    if tp.empty:
        return
    a, b, c, e = st.columns(4)
    a.metric("Goals", f"{tp.g_hat.sum():.2f}")
    b.metric("Shots", f"{tp.sog_hat.sum():.1f}")
    c.metric("Hits", f"{tp.hits_hat.sum():.1f}" if "hits_hat" in tp else "—")
    e.metric("Blocks", f"{tp.blk_hat.sum():.1f}" if "blk_hat" in tp else "—")
    a, b, c, e = st.columns(4)
    fo, fow = (tp.fo_hat.sum(), tp.fow_hat.sum()) if "fo_hat" in tp else (np.nan, np.nan)
    a.metric("Points", f"{tp.pts_hat.sum():.2f}")
    b.metric("FO%", f"{fow / fo:.1%}" if fo and np.isfinite(fo) else "—")
    c.metric("PP min", f"{tp.team_pp.iloc[0] / 60:.1f}")
    e.metric("PK min", f"{tp.team_sh.iloc[0] / 60:.1f}")


def page_game():
    s = state() or no_state()
    day = pick_day(s)
    g = pick_game(s, day)
    odds_toggle()
    deps = deployments(day)
    p = projections(day)
    p = p[p.game_id == g.game_id]
    ui.header(f"{g.away_name} @ {g.home_name}", kicker="Game", sub=ui.et(g.start_utc), meta=ui.fresh(s["built_at"]))
    gl = game_lines(p, s["games"][s["games"].game_id == g.game_id])
    if len(gl):
        st.html(BOARD_CSS + board_html(gl.iloc[0]), unsafe_allow_javascript=True)
    left, right = st.columns(2, gap="large")
    with left:
        team_panel(g.away, g.away_name, p, deps[g.away])
    with right:
        team_panel(g.home, g.home_name, p, deps[g.home])
    st.divider()
    c1, c2 = st.columns([1, 3])
    view_team = c1.segmented_control("Team", [g.away, g.home], default=g.away, key=f"gv_{g.game_id}") or g.away
    with c2:
        view = view_picker("game_view")
    t = player_table(p[p.team == view_team], deps, with_team=False)
    tab_all, tab_fw, tab_d, tab_g, tab_ch, tab_h2h = st.tabs(["All skaters", "Forwards", "Defence", "Goalies", "Chart", "Head to head"])
    with tab_all:
        show(t, height=ui.fit_height(len(t)), view=view)
        st.caption("Forwards by line, then defence pairs. Switch the team above, or the View for other stats.")
    with tab_fw:
        fw = t[t.Line.str.startswith("F")]
        show(fw, height=ui.fit_height(len(fw)), view=view)
    with tab_d:
        dm = t[t.Line.str.startswith("D")]
        show(dm, height=ui.fit_height(len(dm)), view=view)
    with tab_g:
        gt = goalie_table(day, deps, game_id=g.game_id)
        if len(gt):
            show_goalies(gt.drop(columns=["Opp"]), height=ui.fit_height(len(gt)))
            st.caption(GOALIE_NOTE)
        else:
            st.info("No goalie projections for this game.")
    with tab_ch:
        stat = st.segmented_control("Stat", ["PTS", "SOG", "G", "A", "PPP", "Hits", "Blocks", "FOW", "TOI"], default="PTS", key="gstat") or "PTS"
        both = player_table(p, deps)
        ch = both[["Team", "Player", "Slot", "TOI"]].assign(val=both[stat].to_numpy())
        ch = ch.nlargest(20, "val")
        bar = alt.Chart(ch).mark_bar(cornerRadiusEnd=3, height=14).encode(
            y=alt.Y("Player:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("val:Q", title=f"Projected {stat}"),
            color=alt.Color("Team:N", scale=alt.Scale(domain=[g.away, g.home], range=[ACT, PROJ]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["Player", "Team", "Slot", alt.Tooltip("TOI:Q", format=".1f"), alt.Tooltip("val:Q", title=stat, format=".2f")])
        text = bar.mark_text(align="left", dx=4, fontSize=11, color=MUTED).encode(text=alt.Text("val:Q", format=".2f"), color=alt.value(MUTED))
        st.altair_chart((bar + text).properties(height=20 * len(ch) + 50), width="stretch")
        st.caption("Top 20 in the game, both teams.")
    with tab_h2h:
        tg = team_games()
        if tg is None or tg.empty:
            st.info("No team history available.")
        else:
            h2h = tg[(tg.team.astype(str) == g.home) & (tg.opp.astype(str) == g.away)].sort_values("date").tail(10)
            if h2h.empty:
                st.info("These teams have not met in the data.")
            else:
                st.dataframe(pd.DataFrame({"Date": pd.to_datetime(h2h.date).dt.strftime("%Y-%m-%d"),
                                           "Venue": np.where(h2h.is_home, f"at {g.home}", f"at {g.away}"),
                                           f"{g.home}": h2h.goals.astype(int), f"{g.away}": h2h.goals_against.astype(int),
                                           f"{g.home} SOG": h2h.sog.astype(int), f"{g.away} SOG": h2h.sog_against.astype(int)}).iloc[::-1],
                             hide_index=True, width="stretch")
                st.caption("Last 10 meetings in the data (regular season and playoffs). See History for projected vs actual.")


# ---------------------------------------------------------------- Lines & goalies

def page_lines():
    s = state() or no_state()
    day = pick_day(s)
    g = pick_game(s, day)
    team = st.sidebar.radio("Team", [g.away, g.home], horizontal=True, key=f"lt_{g.game_id}")
    deps = deployments(day)
    d = deps[team]
    inf = info(team)
    nm = names()
    ui.header(f"Lines & goalies · {team}", kicker="Today",
              sub=f"{g.away} @ {g.home} · {pd.Timestamp(day):%b %d} · lines currently from <b>{d['source']}</b>"
                  + (f" ({d['dfo']['source']}, updated {when(d['dfo']['updated'])})" if d.get("dfo") else ""),
              meta=ui.fresh(s["built_at"]))
    st.caption("Saving stores a manual override for this team on this date, shared with everyone using the app; "
               "projections update at once.")
    if cloud.enabled() and store.backend() == "file":
        st.warning("Overrides are not connected to their gist (add gist_id and github_token to the app's secrets), "
                   "so saves only last until the app restarts.")
    sk_info = inf[inf.pos != "G"][["player", "name", "pos", "shoots"]]
    extra = [pl for pl in d["skaters"] if pl not in set(sk_info.player)]
    if extra:  # dressed per the line chart but not on today's NHL roster (e.g. a fresh call-up)
        sk_info = pd.concat([sk_info, pd.DataFrame({"player": extra, "name": [nm.get(pl, str(pl)) for pl in extra],
                                                    "pos": "?", "shoots": None})], ignore_index=True)
    pos_of = dict(zip(sk_info.player, sk_info.pos))
    label = {int(r.player): f"{r.name} ({r.pos})" for r in sk_info.itertuples()}
    fwd = sorted([pl for pl in label if pos_of[pl] != "D"], key=label.get)
    dmen = sorted([pl for pl in label if pos_of[pl] == "D"], key=label.get)
    chart = live.assign_spots(d, sk_info)
    goalies = inf[inf.pos == "G"]
    gopts = [int(x) for x in goalies.player]
    for x in (d.get("goalie"), d.get("backup")):
        if x and x not in gopts:
            gopts.append(x)
    gname = {x: nm.get(x, str(x)) for x in gopts} | dict(zip(goalies.player, goalies.name))
    fmt = lambda pl: "—" if pl is None else label.get(pl, str(pl))
    key = f"{day}{team}"
    view = st.segmented_control("View", ["Depth chart", "Table"], default="Depth chart", key="lines_view") or "Depth chart"
    proj = projections(day)
    proj_t = proj[proj.team == team].set_index("player")

    problems: list[str] = []
    if view == "Depth chart":
        new_chart = {}
        for grp, title, spots, n_lines, pool in (("F", "Forwards", live.F_SPOTS, 4, fwd), ("D", "Defence", live.D_SPOTS, 4, dmen)):
            st.markdown(f"##### {title}")
            widths = [0.5] + [3] * len(spots) + ([3] if grp == "D" else [])
            hdr = st.columns(widths)
            for c, h in zip(hdr[1:], spots):
                c.markdown(f"**{h}**")
            for line in range(1, n_lines + 1):
                cols = st.columns(widths, vertical_alignment="center")
                cols[0].markdown(f"**{line}**" if grp == "F" or line < 4 else "**7th**",
                                 help=None if grp == "F" or line < 4 else "Pair 4 is for a 7th defenceman "
                                 "(an 11 F + 7 D lineup); leave it empty for 12 + 6.")
                for c, spot in zip(cols[1:], spots):
                    cur = chart.get((grp, line, spot))
                    opts = [None] + pool + ([cur] if cur is not None and cur not in pool else [])
                    new_chart[(grp, line, spot)] = c.selectbox(
                        f"{grp}{line}{spot}", opts, index=opts.index(cur) if cur in opts else 0, format_func=fmt,
                        label_visibility="collapsed", key=f"{key}{grp}{line}{spot}")
        st.markdown("##### Goalies")
        c1, c2, _ = st.columns([3, 3, 3.5])
        starter = c1.selectbox("Starter", gopts, index=gopts.index(d["goalie"]) if d.get("goalie") in gopts else 0,
                               format_func=lambda x: gname.get(x, str(x)), key=f"{key}G1")
        back_opts = [None] + [x for x in gopts if x != starter]
        backup = c2.selectbox("Backup", back_opts, index=back_opts.index(d["backup"]) if d.get("backup") in back_opts else 0,
                              format_func=lambda x: "—" if x is None else gname.get(x, str(x)), key=f"{key}G2")
        st.markdown("##### Special teams")
        dressed = [pl for pl in new_chart.values() if pl is not None]
        cur_unit = lambda k, u: [pl for pl, v in d["skaters"].items() if v.get(k) == u and pl in dressed]
        short = lambda pl: label.get(pl, str(pl)).split(" (")[0]
        cs = st.columns(2)
        pp = {u: cs[u - 1].multiselect(f"PP{u} (up to 5)", dressed, cur_unit("pp", u), max_selections=5, format_func=short,
                                        key=f"{key}pp{u}") for u in (1, 2)}
        cs = st.columns(2)
        pk = {u: cs[u - 1].multiselect(f"PK{u} (up to 4)", dressed, cur_unit("pk", u), max_selections=4, format_func=short,
                                        key=f"{key}pk{u}") for u in (1, 2)}
        sk = {}
        for (grp, line, spot), pl in new_chart.items():
            if pl is not None:
                sk[int(pl)] = {"line": line, "spot": spot, "pp": 0, "pk": 0,
                               **({"toi": d["skaters"][pl]["toi"]} if d["skaters"].get(pl, {}).get("toi") else {})}
        for u in (1, 2):
            for pl in pp[u]:
                sk[pl]["pp"] = u
            for pl in pk[u]:
                if not sk[pl]["pk"]:
                    sk[pl]["pk"] = u
        new_dep = {"skaters": sk, "goalie": starter, "backup": backup}
        dupes = pd.Series(dressed, dtype="Int64").value_counts()
        problems = [f"{label.get(int(x), x)} is in two spots" for x in dupes[dupes > 1].index]
    else:
        spot_of = {pl: (line, spot) for (grp, line, spot), pl in chart.items()}
        sk0 = d["skaters"]
        tab = sk_info[["player", "name", "pos"]].copy()
        tab.insert(0, "dressed", tab.player.isin(list(sk0)))
        tab["line"] = tab.player.map(lambda x: spot_of.get(x, (None, None))[0])
        tab["spot"] = tab.player.map(lambda x: spot_of.get(x, (None, None))[1])
        tab["pp"] = tab.player.map(lambda x: (sk0.get(x) or {}).get("pp", 0))
        tab["pk"] = tab.player.map(lambda x: (sk0.get(x) or {}).get("pk", 0))
        tab["proj_toi"] = tab.player.map(proj_t.toi_hat)
        tab["toi"] = tab.player.map(lambda x: (sk0.get(x) or {}).get("toi"))
        tab = tab.sort_values(["dressed", "pos", "line", "spot"], ascending=[False, True, True, True])
        st.caption("**TOI override** sets a player's total minutes: his EV / PP / PK time is scaled to hit it, and the EV "
                   "minutes he gains or loses come out of (or go to) his teammates in proportion to their own EV time. "
                   "Leave it blank to let the model decide.")
        ed = st.data_editor(tab, hide_index=True, width="stretch", key=f"ed_{key}", column_config={
            "player": None,
            "dressed": st.column_config.CheckboxColumn("Dressed"),
            "name": st.column_config.TextColumn("Player", disabled=True),
            "pos": st.column_config.TextColumn("Pos", disabled=True),
            "line": st.column_config.NumberColumn("Line / pair", min_value=1, max_value=4, step=1),
            "spot": st.column_config.SelectboxColumn("Spot", options=["LW", "C", "RW", "LD", "RD"]),
            "pp": st.column_config.NumberColumn("PP unit", min_value=0, max_value=2, step=1),
            "pk": st.column_config.NumberColumn("PK unit", min_value=0, max_value=2, step=1),
            "proj_toi": st.column_config.NumberColumn("Projected TOI", disabled=True, format="%.1f"),
            "toi": st.column_config.NumberColumn("TOI override (min)", min_value=3.0, max_value=32.0, step=0.5, format="%.1f")})
        c1, _ = st.columns([3, 6.5])
        starter = c1.selectbox("Starting goalie", gopts, index=gopts.index(d["goalie"]) if d.get("goalie") in gopts else 0,
                               format_func=lambda x: gname.get(x, str(x)), key=f"{key}tG1")
        dr = ed[ed.dressed]
        new_dep = {"skaters": {int(r.player): {"line": int(r.line) if pd.notna(r.line) else None,
                                               "spot": r.spot if isinstance(r.spot, str) else None,
                                               "pp": int(r.pp or 0), "pk": int(r.pk or 0),
                                               **({"toi": float(r.toi)} if pd.notna(r.toi) else {})}
                               for r in dr.itertuples()},
                   "goalie": starter, "backup": next((x for x in gopts if x != starter), None)}
    nf = sum(pos_of.get(x) != "D" for x in new_dep["skaters"])
    nd = len(new_dep["skaters"]) - nf
    st.caption(f"{nf} forwards and {nd} defence dressed" + ("" if (nf, nd) in ((12, 6), (11, 7)) else " · a usual lineup is 12 + 6 or 11 + 7"))
    for msg in problems:
        st.error(msg)
    c1, c2, _ = st.columns([1.2, 2.3, 5])
    # the goalie is pinned only if he was changed here (or was already pinned): saving lines for
    # skater reasons must not freeze the starter and drop Daily Faceoff's report
    was_pinned = d.get("source") == "manual override" and d.get("goalie_pinned", True)
    new_dep["goalie_pinned"] = was_pinned or new_dep.get("goalie") != d.get("goalie")
    if c1.button("Save lines", type="primary", disabled=bool(problems)):
        live.save_override(day, team, new_dep)
        st.toast("Saved. Projections updated.")
        st.rerun()
    if c2.button("Reset to Daily Faceoff / last game"):
        live.save_override(day, team, None)
        for k in [k for k in st.session_state if str(k).startswith(key) or k == f"ed_{key}"]:
            del st.session_state[k]
        st.rerun()
    st.divider()
    st.markdown("##### Projections with the saved lines")
    st.html(depth_chart_html(d, proj_t, sk_info, nm))


def depth_chart_html(d: dict, proj_t: pd.DataFrame, sk_info: pd.DataFrame, nm: pd.Series) -> str:
    chart = live.assign_spots(d, sk_info)

    def cell(pl):
        if pl is None or pl not in proj_t.index:
            return "<td class='e'>—</td>"
        r = proj_t.loc[pl]
        pp = f" · PP{int(r.given_pp)}" if r.given_pp else ""
        return (f"<td><div class='n'>{r['name']}</div><div class='s'>{r.toi_hat:.1f} min{pp}</div>"
                f"<div class='s'>{r.pts_hat:.2f} pts · {r.sog_hat:.1f} SOG · o0.5 PTS {r.p_pts_1:.0%}</div></td>")

    rows_f = "".join(f"<tr><th>{l}</th>{''.join(cell(chart.get(('F', l, s))) for s in live.F_SPOTS)}</tr>" for l in range(1, 5))
    rows_d = "".join(f"<tr><th>{l if l < 4 else '7th'}</th>{''.join(cell(chart.get(('D', l, s))) for s in live.D_SPOTS)}"
                     "<td class='b'></td></tr>"
                     for l in range(1, 5) if l < 4 or any(('D', 4, s) in chart for s in live.D_SPOTS))
    css = """<style>
    .dc{color:var(--ink);border-collapse:separate;border-spacing:6px;width:100%;font-family:"Source Sans Pro",sans-serif}
    .dc th{color:var(--ink2);font-weight:600;font-size:13px;text-align:left;padding:2px 6px;width:28px}
    .dc td{background:var(--tint2);border-radius:8px;padding:8px 10px;vertical-align:top;width:32%}
    .dc td.e{color:var(--ink2)}.dc td.b{background:none}
    .dc .n{font-weight:600;font-size:14px}.dc .s{font-size:12px;color:var(--ink2)}
    .h{color:var(--ink);font-weight:700;margin:8px 0 0 6px;font-family:"Source Sans Pro",sans-serif}
    </style>"""
    return (css + "<div class='h'>Forwards</div><table class='dc'><tr><th></th><th>LW</th><th>C</th><th>RW</th></tr>"
            + rows_f + "</table><div class='h'>Defence</div><table class='dc'><tr><th></th><th>LD</th><th>RD</th><th></th></tr>"
            + rows_d + "</table><div class='h'>Goalies</div><table class='dc'>"
            f"<tr><th>Starter</th><td><div class='n'>{nm.get(d.get('goalie'), '—')}</div></td><th>Backup</th><td><div class='n'>{nm.get(d.get('backup'), '—')}</div></td></tr></table>")


# ---------------------------------------------------------------- Player

MARKETS = [("SOG", "sog", 2), ("SOG", "sog", 3), ("SOG", "sog", 4), ("SOG", "sog", 5), ("Points", "points", 1),
           ("Points", "points", 2), ("Points", "points", 3), ("Goals", "goals", 1), ("Goals", "goals", 2),
           ("Assists", "assists", 1), ("Assists", "assists", 2), ("PP points", "ppp", 1), ("PP points", "ppp", 2),
           *[("Hits", "hits", k) for k in (1, 2, 3, 4, 5)], *[("Blocks", "blk", k) for k in (1, 2, 3, 4)],
           *[("Faceoffs won", "fo_w", k) for k in (6, 8, 10, 12, 14)],
           *[("Faceoffs taken", "fo", k) for k in (13, 16, 19)]]
FO_REGULAR = 8   # projected (or this season's average) draws a game to count as a regular faceoff taker
PROB = {"sog": "p_sog_{}", "points": "p_pts_{}", "goals": "p_g_{}", "assists": "p_a_{}", "ppp": "p_ppp_{}"}
NEW_PROB = {"hits": "p_hits_{:.1f}", "blk": "p_blk_{:.1f}", "fo_w": "p_fow_{:.1f}", "fo": "p_fo_{:.1f}"}   # half-point line = k - 0.5


def prob_col(col: str, k: int) -> str:
    return NEW_PROB[col].format(k - 0.5) if col in NEW_PROB else PROB[col].format(k)


GOALIE_GAMES = C.DATA / "saves" / "goalie_games_app.parquet"   # the cloud copy (published by the refresh)


@st.cache_resource(max_entries=1)
def _goalie_games(path: str, mtime: float) -> pd.DataFrame:
    g = pd.read_parquet(path)
    g["date"] = pd.to_datetime(g.date)
    g = g[g.toi > 0]
    return g.assign(sv_pct=g.saves / g.shots_against.where(g.shots_against > 0))


def goalie_games() -> pd.DataFrame:
    """Every goalie appearance since 2021-22 (the saves model's lake locally, a slim copy on the cloud)."""
    for p in (C.DATA / "saves" / "lake" / "goalies.parquet", GOALIE_GAMES):
        if p.exists():
            return _goalie_games(str(p), p.stat().st_mtime)
    return pd.DataFrame()


def day_goalies(day: str, deps: dict) -> list[dict]:
    """Every plausible starter on the date with his saves projection and his game."""
    S = saves_state()
    if S is None:
        return []
    out = []
    for g in state()["games"][state()["games"].date == day].itertuples():
        for team, opp, home in ((g.away, g.home, False), (g.home, g.away, True)):
            k = _goalie_key(day, deps, int(g.game_id), team, opp)
            for i, q in enumerate(_team_goalies(S["built_at"], int(g.game_id), team, k)):
                out.append({**q, "team": team, "opp": opp, "is_home": home, "game_id": int(g.game_id),
                            "role": "Starter" if i == 0 else "Backup"})
    return out


def page_player():
    s = state() or no_state()
    day = pick_day(s)
    p = projections(day)
    if p.empty:
        st.stop()
    p = p.sort_values(["team", "pts_hat"], ascending=[True, False])
    deps = deployments(day)
    gl = day_goalies(day, deps)
    nm = names()
    # skaters and goalies in one list, grouped by team (goalies after their team's skaters)
    opts, lab = [], {}
    for team in sorted(set(p.team) | {g["team"] for g in gl}):
        for i, r in zip(p.index[p.team == team], p[p.team == team].itertuples()):
            opts.append(f"s{i}"); lab[f"s{i}"] = f"{r.name} · {r.team}"
        for j, g in enumerate(gl):
            if g["team"] == team:
                opts.append(f"g{j}"); lab[f"g{j}"] = f"{nm.get(g['goalie'], g['name'])} · {team} · G"
    sel = st.sidebar.selectbox("Player", opts, index=opts.index(f"s{p.pts_hat.idxmax()}"), format_func=lab.get,
                               key=f"pp_{day}", help="Skaters and goalies; type to search")
    if sel[0] == "g":
        page_goalie(day, gl[int(sel[1:])], deps)
        return
    i = int(sel[1:])
    r = p.loc[i]
    ph = hist()
    ph = ph[(ph.player == r.player) & (ph.date < pd.Timestamp(day))].sort_values("date")
    inf = info(r.team)
    me = inf[inf.player == r.player]
    me = me.iloc[0] if len(me) else None
    nm = names()
    deps = deployments(day)

    # ---- header
    c0, c1, c2 = st.columns([1, 4, 4])
    if me is not None and isinstance(me.get("headshot"), str):
        c0.image(me["headshot"], width=110)
    bits = [f"#{int(me['number'])}" if me is not None and pd.notna(me.get("number")) else None, r.team, r.pos,
            f"age {r.age:.0f}" if pd.notna(r.age) else None,
            f"shoots {me['shoots']}" if me is not None and isinstance(me.get("shoots"), str) else None]
    c1.title(r["name"])
    c1.markdown(" · ".join(b for b in bits if b))
    mates = [nm.get(int(x), "") for x in (r.given_m1, r.given_m2, r.given_d1) if pd.notna(x)]
    c2.markdown(f"**Tonight** {'vs' if r.is_home else '@'} {r.opp} · {day}  \n"
                f"**Deployment** {'line' if r.grp == 'F' else 'pair'} {int(r.given_line)}"
                f"{' · PP' + str(int(r.given_pp)) if r.given_pp else ''}{' · PK' + str(int(r.given_pk)) if r.given_pk else ''}  \n"
                f"**With** {', '.join(m for m in mates if m) or '—'}  \n"
                f"**Opposing goalie** {nm.get(deps[r.opp].get('goalie'), '?')}")

    # ---- projection vs averages
    st.markdown("#### Tonight's projection")
    cur = ph[ph.season == C.CURRENT_SEASON]
    taker = bool(r.get("fo_hat", 0) >= FO_REGULAR or (len(cur) >= 5 and cur.fo.mean() >= FO_REGULAR))
    last = ph[(ph.season == C.CURRENT_SEASON - 1) & (ph.game_type == 2)]
    tiles = [("TOI", f"{r.toi_hat:.1f}"), ("Shots", f"{r.sog_hat:.2f}"), ("Goals", f"{r.g_hat:.2f}"),
             ("Assists", f"{r.a_hat:.2f}"), ("Points", f"{r.pts_hat:.2f}"), ("PP points", f"{r.ppp_hat:.2f}")]
    tiles2 = [("Hits", f"{r.get('hits_hat', np.nan):.2f}"), ("Blocks", f"{r.get('blk_hat', np.nan):.2f}"),
              ("Faceoffs", f"{r.get('fo_hat', np.nan):.1f}"),
              ("FO%", f"{r.get('fo_pct_hat', np.nan):.0%}" if r.get("fo_hat", 0) >= 1 else "—"),
              ("FO won", f"{r.get('fow_hat', np.nan):.2f}"), ("o0.5 PTS", f"{r.p_pts_1:.0%}")]
    for row in (tiles, tiles2):
        for c, (title, v) in zip(st.columns(6), row):
            c.metric(title, v)
    stats = [("TOI", "toi", 60, r.toi_hat), ("PP TOI", "toi_pp", 60, r.toi_pp_hat), ("SOG", "sog", 1, r.sog_hat),
             ("Goals", "goals", 1, r.g_hat), ("Assists", "assists", 1, r.a_hat), ("Points", "points", 1, r.pts_hat),
             ("PP points", "ppp", 1, r.ppp_hat), ("Hits", "hits", 1, r.get("hits_hat", np.nan)),
             ("Blocks", "blk", 1, r.get("blk_hat", np.nan)), ("Faceoffs won", "fo_w", 1, r.get("fow_hat", np.nan))]
    if taker:
        stats += [("Faceoffs taken", "fo", 1, r.get("fo_hat", np.nan))]
    comp = pd.DataFrame({
        "Tonight": [v for *_, v in stats],
        **{f"{wl} ({len(w)} gp)": [w[c].mean() / f if len(w) else np.nan for _, c, f, _ in stats]
           for wl, w in (("Last 10", ph.tail(10)), ("This season", cur), ("Last season", last), ("Career", ph[ph.game_type == 2]))}},
        index=[s[0] for s in stats])
    st.dataframe(comp.style.format("{:.2f}", na_rep="—"), width="stretch", height=ui.fit_height(len(comp)))

    # ---- prop lines + hit rates
    st.markdown("#### Prop lines and hit rates")
    opp_games = ph[ph.opp == r.opp]
    windows = [("Last 5", ph.tail(5)), ("Last 10", ph.tail(10)), ("Last 20", ph.tail(20)),
               ("This season", cur), ("Last season", ph[(ph.season == C.CURRENT_SEASON - 1) & (ph.game_type == 2)]),
               (f"vs {r.opp}", opp_games)]
    rows = []
    for title, col, k in MARKETS:
        if prob_col(col, k) not in r or (col == "fo_w" and r.get("fo_hat", 0) < 3) or (col == "fo" and not taker):
            continue
        pr = r[prob_col(col, k)]
        if col in ("hits", "blk", "fo_w") and k > 1 and pr < 0.01:   # skip near-impossible lines
            continue
        row = {"Line": f"{title} o{k - 0.5:g}", "Model": pr, "Over": american(pr), "Under": american(1 - pr)}
        for wl, w in windows:
            row[wl] = (w[col] >= k).mean() if len(w) else np.nan
        rows.append(row)
    hr = pd.DataFrame(rows)
    pc = [c for c in hr.columns if c not in ("Line", "Over", "Under")]
    hr[pc] = (hr[pc] * 100).round()
    cfg = hit_rate_cfg(pc)
    st.dataframe(hr, hide_index=True, width="stretch", column_config=cfg, height=35 * (len(hr) + 1) + 3)
    fair = []
    for title, col in (("SOG", "sog"), ("Points", "points")):
        ks = [k for t2, c2, k in MARKETS if c2 == col]
        k = min(ks, key=lambda k: abs(r[prob_col(col, k)] - 0.5))
        p_ = r[prob_col(col, k)]
        fair.append(f"**{title} {k - 0.5:g}** (over {american(p_)} / under {american(1 - p_)})")
    st.caption("Fair line, the one closest to a coin flip: " + " · ".join(fair)
               + ". Fair odds carry no vig; a book's price has to beat them to be worth it. "
               + "Hit rate = share of games over the line; games in each window: "
               + " · ".join(f"{wl}: {len(w)}" for wl, w in windows) + ".")

    # ---- game log
    st.markdown("#### Game log")
    c1, c2, c3 = st.columns([5.2, 1.5, 1.0])
    gl_opts = ["SOG", "Points", "Goals", "Assists", "PPP", "Hits", "Blocks"] + (["FO taken", "FOW", "FO%"] if taker else ["FOW"]) + ["TOI"]
    stat = c1.segmented_control("Stat", gl_opts, default="SOG", key="pl_stat") or "SOG"
    if stat not in gl_opts:
        stat = "SOG"
    n = c2.segmented_control("Games", [10, 20, 40, 82], default=20, key="pl_n") or 20
    col = {"SOG": "sog", "Points": "points", "Goals": "goals", "Assists": "assists", "PPP": "ppp", "TOI": "toi", "PP TOI": "toi_pp",
           "Hits": "hits", "Blocks": "blk", "FOW": "fo_w", "FO taken": "fo", "FO%": "fo_pct"}[stat]
    scale = 60 if col in ("toi", "toi_pp") else 1
    proj_v = {"sog": r.sog_hat, "points": r.pts_hat, "goals": r.g_hat, "assists": r.a_hat, "ppp": r.ppp_hat, "toi": r.toi_hat,
              "toi_pp": r.toi_pp_hat, "hits": r.get("hits_hat", np.nan), "blk": r.get("blk_hat", np.nan), "fo_w": r.get("fow_hat", np.nan),
              "fo": r.get("fo_hat", np.nan), "fo_pct": r.get("fo_pct_hat", np.nan) * 100}[col]
    default_line = {"sog": 2.5, "points": 0.5, "goals": 0.5, "assists": 0.5, "ppp": 0.5, "toi": round(proj_v * 2) / 2, "toi_pp": 1.5,
                    "hits": 1.5, "blk": 0.5, "fo_w": max(0.5, np.floor(proj_v) + 0.5) if np.isfinite(proj_v) else 4.5,
                    "fo": max(0.5, np.floor(proj_v) + 0.5) if np.isfinite(proj_v) else 12.5, "fo_pct": 50.0}[col]
    line = c3.number_input("Line", value=float(default_line), step=0.5, key=f"pl_line_{col}")
    log = ph.tail(n).copy()
    if col == "fo_pct":   # FO% per game, only games where he took draws
        log = log[log.fo > 0].assign(fo_pct=lambda x: x.fo_w / x.fo * 100)
    if len(log):
        log["value"] = log[col] / scale
        log["game"] = log.date.dt.strftime("%m-%d") + np.where(log.is_home, " v ", " @ ") + log.opp
        log["result"] = np.where(log.value > line, f"over {line:g}", f"under {line:g}")
        log["slot"] = (np.where(log.pos == "D", "D", "F") + log.line.fillna(0).astype(int).astype(str)
                       + np.where(log.pp_unit > 0, " · PP" + log.pp_unit.astype(int).astype(str), ""))
        log["toi_min"] = log.toi / 60
        bars = alt.Chart(log).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("value:Q", title=stat),
            color=alt.Color("result:N", scale=alt.Scale(domain=[f"over {line:g}", f"under {line:g}"], range=[PROJ, "#c3c2b7"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("game:N", title="Game"), alt.Tooltip("value:Q", title=stat, format=".1f"),
                     alt.Tooltip("slot:N", title="Deployment"), alt.Tooltip("toi_min:Q", title="TOI", format=".1f")])
        rule = alt.Chart(pd.DataFrame({"y": [line]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
        proj_rule = alt.Chart(pd.DataFrame({"y": [proj_v], "t": [f"{proj_v:.2f}"]})).mark_rule(color=ACT, strokeWidth=2).encode(
            y="y:Q", tooltip=alt.Tooltip("t:N", title="Tonight's projection"))
        st.altair_chart((bars + rule + proj_rule).properties(height=280), width="stretch")
        st.caption(f"Over {line:g} in {(log.value > line).mean():.0%} of the last {len(log)} games. "
                   f"Orange line: tonight's projection ({proj_v:.2f}). Dashed: the line.")
    else:
        st.info("No NHL games yet.")

    t1, t2, t3 = st.tabs(["Recent games", "Season by season", "Splits"])
    with t1:
        rec = ph.tail(15).iloc[::-1]
        st.dataframe(pd.DataFrame({
            "Date": rec.date.dt.strftime("%Y-%m-%d"), "Opp": np.where(rec.is_home, "vs ", "@ ") + rec.opp,
            "Line": np.where(rec.pos == "D", "D", "F") + rec.line.fillna(0).astype(int).astype(str),
            "PP": rec.pp_unit.map({0: "", 1: "PP1", 2: "PP2"}), "TOI": rec.toi / 60, "PP TOI": rec.toi_pp / 60,
            "SOG": rec.sog, "G": rec.goals, "A": rec.assists, "PTS": rec.points, "PPP": rec.ppp,
            "Hits": rec.hits, "Blk": rec.blk, "FO": rec.fo_w.astype("Int64").astype(str) + "/" + rec.fo.astype("Int64").astype(str)}),
            hide_index=True, width="stretch",
            column_config={"TOI": st.column_config.NumberColumn(format="%.1f"), "PP TOI": st.column_config.NumberColumn(format="%.1f")})
    with t2:
        reg = ph[ph.game_type == 2].groupby("season")
        ss = pd.DataFrame({"GP": reg.size(), "TOI/gm": reg.toi.mean() / 60, "PP TOI/gm": reg.toi_pp.mean() / 60,
                           "G": reg.goals.sum(), "A": reg.assists.sum(), "PTS": reg.points.sum(), "SOG": reg.sog.sum(),
                           "PTS/gm": reg.points.mean(), "SOG/gm": reg.sog.mean(), "Hits/gm": reg.hits.mean(), "Blk/gm": reg.blk.mean(),
                           "FO%": reg.fo_w.sum() / reg.fo.sum().replace(0, np.nan),
                           "SH%": reg.goals.sum() / reg.sog.sum().replace(0, np.nan)})
        ss.index = [f"{y}-{str(y + 1)[2:]}" for y in ss.index]
        st.dataframe(ss.iloc[::-1], width="stretch", column_config={
            "TOI/gm": st.column_config.NumberColumn(format="%.1f"), "PP TOI/gm": st.column_config.NumberColumn(format="%.1f"),
            "PTS/gm": st.column_config.NumberColumn(format="%.2f"), "SOG/gm": st.column_config.NumberColumn(format="%.2f"),
            "Hits/gm": st.column_config.NumberColumn(format="%.2f"), "Blk/gm": st.column_config.NumberColumn(format="%.2f"),
            "FO%": st.column_config.NumberColumn(format="percent"), "SH%": st.column_config.NumberColumn(format="percent")})
        if len(ss) > 1:
            trend = ss.reset_index(names="season")[["season", "PTS/gm", "SOG/gm"]].melt("season", var_name="stat")
            st.altair_chart(alt.Chart(trend).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("season:N", title=None), y=alt.Y("value:Q", title="per game"),
                color=alt.Color("stat:N", scale=alt.Scale(range=[PROJ, ACT]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["season", "stat", alt.Tooltip("value:Q", format=".2f")]).properties(height=220), width="stretch")
    with t3:
        recent = ph[ph.season >= C.CURRENT_SEASON - 1]

        def split(df, by, label):
            g = df.groupby(by)
            out = pd.DataFrame({"GP": g.size(), "TOI": g.toi.mean() / 60, "PTS/gm": g.points.mean(), "SOG/gm": g.sog.mean(),
                                "o0.5 PTS": g.points.apply(lambda x: (x >= 1).mean()), "o2.5 SOG": g.sog.apply(lambda x: (x >= 3).mean())})
            out.index = [f"{label}: {k}" for k in out.index]
            return out
        parts = [split(recent.assign(k=np.where(recent.is_home, "home", "away")), "k", "Venue"),
                 split(recent.assign(k=np.where(recent.pos == "D", "D", "F") + recent.line.fillna(0).astype(int).astype(str)), "k", "Line"),
                 split(recent.assign(k=recent.pp_unit.map({0: "none", 1: "PP1", 2: "PP2"})), "k", "PP unit")]
        if len(opp_games):
            parts.append(split(opp_games.assign(k=r.opp), "k", "Career vs"))
        st.dataframe(pd.concat(parts), width="stretch", column_config={
            "TOI": st.column_config.NumberColumn(format="%.1f"), "PTS/gm": st.column_config.NumberColumn(format="%.2f"),
            "SOG/gm": st.column_config.NumberColumn(format="%.2f"),
            "o0.5 PTS": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "o2.5 SOG": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        st.caption("Venue, line and PP-unit splits cover last season and this season; 'Career vs' covers every game in the data.")

    with st.expander("How tonight's projection is calculated"):
        breakdown(r, p, i, s)


def page_goalie(day: str, g: dict, deps: dict):
    """The Player page for a goalie: tonight's saves projection, saves prop lines with hit
    rates, his game log and seasons. Props are priced as if he starts, as books grade them."""
    nm = names()
    gid = int(g["goalie"])
    gh = goalie_games()
    mine = gh[(gh.goalie == gid) & (gh.date < pd.Timestamp(day))].sort_values("date") if len(gh) else gh
    starts = mine[mine.starter] if len(mine) else mine
    inf = info(g["team"])
    me = inf[inf.player == gid]
    me = me.iloc[0] if len(me) else None
    name = nm.get(gid, g["name"])

    # ---- header
    c0, c1, c2 = st.columns([1, 4, 4])
    if me is not None and isinstance(me.get("headshot"), str):
        c0.image(me["headshot"], width=110)
    age = None
    if me is not None and isinstance(me.get("birth"), str):
        age = (pd.Timestamp(day) - pd.Timestamp(me["birth"])).days / 365.25
    bits = [f"#{int(me['number'])}" if me is not None and pd.notna(me.get("number")) else None, g["team"], "G",
            f"age {age:.0f}" if age else None,
            f"catches {me['shoots']}" if me is not None and isinstance(me.get("shoots"), str) else None]
    c1.title(name)
    c1.markdown(" · ".join(b for b in bits if b))
    status = g.get("status") or ""
    c2.markdown(f"**Tonight** {'vs' if g['is_home'] else '@'} {g['opp']} · {day}  \n"
                f"**Start chance** {g['p_start']:.0%} ({g['role'].lower()}{', ' + status if status else ''})  \n"
                f"**Team shots against** {g['mu_team_sa']:.1f} expected  \n"
                f"**Lines & goalies** pins the starter: an override there sets this to 100%")

    # ---- projection vs averages
    st.markdown("#### Tonight's projection")
    st.caption("If he starts. Books void a goalie's props when he doesn't start, so they're priced the same way.")
    cols = st.columns(6)
    for c, (t, v) in zip(cols, [("Start %", f"{g['p_start']:.0%}"), ("Saves", f"{g['mean']:.1f}"),
                                ("Shots faced", f"{g['shots_faced']:.1f}"), ("Goals against", f"{g['goals_against']:.2f}"),
                                ("Save %", f"{g['exp_sv_pct']:.3f}"), ("Pulled %", f"{g['pull_rate']:.1%}")]):
        c.metric(t, v, border=True)
    cur = starts[starts.season == C.CURRENT_SEASON] if len(starts) else starts
    last = starts[(starts.season == C.CURRENT_SEASON - 1) & (starts.game_type == 2)] if len(starts) else starts
    car = starts[starts.game_type == 2] if len(starts) else starts
    wins = (("Last 10 starts", starts.tail(10)), ("This season", cur), ("Last season", last), ("Career", car))

    def avg(w, c):
        if not len(w):
            return np.nan
        return w.saves.sum() / w.shots_against.sum() if c == "sv_pct" else w[c].mean()
    comp = pd.DataFrame({"Tonight": [g["mean"], g["shots_faced"], g["goals_against"], g["exp_sv_pct"]],
                         **{f"{wl} ({len(w)} gp)": [avg(w, c) for c in ("saves", "shots_against", "goals_against", "sv_pct")]
                            for wl, w in wins}},
                        index=["Saves", "Shots against", "Goals against", "Save %"])
    st.dataframe(comp.style.format("{:.2f}", na_rep="—").format("{:.3f}", subset=pd.IndexSlice["Save %", :], na_rep="—"),
                 width="stretch")

    # ---- saves lines + hit rates
    st.markdown("#### Saves lines and hit rates")
    pmf = np.asarray(g["pmf"])
    x = np.arange(len(pmf))
    mid = int(round(g["median"]))
    windows = [("Last 5", starts.tail(5)), ("Last 10", starts.tail(10)), ("Last 20", starts.tail(20)), ("This season", cur),
               ("Last season", last), (f"vs {g['opp']}", starts[starts.opp == g["opp"]] if len(starts) else starts)]
    rows = []
    for ln in [k + 0.5 for k in range(mid - 6, mid + 6)]:
        pr = float(pmf[x > ln].sum())
        row = {"Line": f"Saves o{ln:g}", "Model": pr, "Over": american(pr), "Under": american(1 - pr)}
        for wl, w in windows:
            row[wl] = (w.saves > ln).mean() if len(w) else np.nan
        rows.append(row)
    hr = pd.DataFrame(rows)
    pc = [c for c in hr.columns if c not in ("Line", "Over", "Under")]
    hr[pc] = (hr[pc] * 100).round()
    cfg = hit_rate_cfg(pc)
    st.dataframe(hr, hide_index=True, width="stretch", column_config=cfg, height=35 * (len(hr) + 1) + 3)
    k = min(range(len(rows)), key=lambda j: abs(rows[j]["Model"] - 0.5))
    st.caption(f"Fair line, the one closest to a coin flip: **{rows[k]['Line'][7:]} saves** (over {rows[k]['Over']} / "
               f"under {rows[k]['Under']}). Hit rates count his starts only. Games in each window: "
               + " · ".join(f"{wl} {len(w)}" for wl, w in windows) + ".")

    # ---- game log
    st.markdown("#### Game log")
    if not len(gh):
        st.warning("The goalie game log hasn't loaded yet; it arrives with the next data sync (within 10 minutes).")
        return
    if not len(starts):
        st.info("No NHL starts in the data (2021-22 on).")
        return
    c1, c2, c3 = st.columns([3, 2, 1.3])
    stat = c1.segmented_control("Stat", ["Saves", "Shots against", "Goals against", "Save %"], default="Saves",
                                key="gl_stat") or "Saves"
    n = c2.segmented_control("Starts", [10, 20, 40, 82], default=20, key="gl_n") or 20
    col = {"Saves": "saves", "Shots against": "shots_against", "Goals against": "goals_against", "Save %": "sv_pct"}[stat]
    proj_v = {"saves": g["mean"], "shots_against": g["shots_faced"], "goals_against": g["goals_against"],
              "sv_pct": g["exp_sv_pct"]}[col]
    default = {"saves": rows[k]["Line"][7:], "shots_against": round(proj_v) + 0.5, "goals_against": 2.5, "sv_pct": 0.9}[col]
    line = c3.number_input("Line", value=float(default), step=0.01 if col == "sv_pct" else 0.5, key=f"gl_line_{col}")
    log = starts.tail(n).copy()
    log["value"] = log[col]
    log["game"] = log.date.dt.strftime("%m-%d") + np.where(log.is_home, " v ", " @ ") + log.opp.astype(str)
    log["result"] = np.where(log.value > line, f"over {line:g}", f"under {line:g}")
    bars = alt.Chart(log).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("value:Q", title=stat, scale=alt.Scale(zero=col != "sv_pct")),
        color=alt.Color("result:N", scale=alt.Scale(domain=[f"over {line:g}", f"under {line:g}"], range=[PROJ, "#c3c2b7"]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("game:N", title="Game"), alt.Tooltip("value:Q", title=stat, format=".3f" if col == "sv_pct" else ".0f"),
                 alt.Tooltip("shots_against:Q", title="Shots"), alt.Tooltip("decision:N", title="Decision")])
    rule = alt.Chart(pd.DataFrame({"y": [line]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
    proj_rule = alt.Chart(pd.DataFrame({"y": [proj_v], "t": [f"{proj_v:.2f}"]})).mark_rule(color=ACT, strokeWidth=2).encode(
        y="y:Q", tooltip=alt.Tooltip("t:N", title="Tonight's projection"))
    st.altair_chart((bars + rule + proj_rule).properties(height=280), width="stretch")
    st.caption(f"Over {line:g} in {(log.value > line).mean():.0%} of his last {len(log)} starts. "
               f"Orange line: tonight's projection ({proj_v:.2f}). Dashed: the line.")

    t1, t2 = st.tabs(["Recent starts", "Season by season"])
    with t1:
        rec = mine.tail(15).iloc[::-1]
        st.dataframe(pd.DataFrame({
            "Date": rec.date.dt.strftime("%Y-%m-%d"), "Opp": np.where(rec.is_home, "vs ", "@ ") + rec.opp.astype(str),
            "Started": np.where(rec.starter, "yes", "relief"), "TOI": rec.toi / 60, "Shots": rec.shots_against,
            "Saves": rec.saves, "GA": rec.goals_against, "Save %": rec.sv_pct, "Decision": rec.decision}),
            hide_index=True, width="stretch", column_config={"TOI": st.column_config.NumberColumn(format="%.1f"),
                                                             "Save %": st.column_config.NumberColumn(format="%.3f")})
    with t2:
        reg = mine[mine.game_type == 2].groupby("season")
        ss = pd.DataFrame({"GP": reg.size(), "Starts": reg.starter.sum(), "Shots/gm": reg.shots_against.mean(),
                           "Saves/gm": reg.saves.mean(), "GA/gm": reg.goals_against.mean(),
                           "Save %": reg.saves.sum() / reg.shots_against.sum().replace(0, np.nan)})
        ss.index = [f"{y}-{str(y + 1)[2:]}" for y in ss.index]
        st.dataframe(ss.iloc[::-1], width="stretch", column_config={
            "Shots/gm": st.column_config.NumberColumn(format="%.1f"), "Saves/gm": st.column_config.NumberColumn(format="%.1f"),
            "GA/gm": st.column_config.NumberColumn(format="%.2f"), "Save %": st.column_config.NumberColumn(format="%.3f")})


def breakdown(r, p, i, s):
    mult = model.multipliers(p.loc[[i]], p.loc[[i]], s["coefs"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Ice time** = team minutes × his share")
        st.table(pd.DataFrame({"team minutes": [r.team_pool / 60, r.team_pp / 60, r.team_sh / 60],
                               "his share": [r.share_ev, r.share_pp, r.share_sh],
                               "his minutes": [r.toi_ev_hat, r.toi_pp_hat, r.toi_sh_hat]},
                              index=["EV (all " + ("forward" if r.grp == "F" else "defence") + " EV minutes)", "PP", "PK"]).round(3))
        st.markdown("**Shots** = Σ minutes × shots per minute × context")
        st.table(pd.DataFrame({"minutes": [r.toi_ev_hat, r.toi_pp_hat, r.toi_sh_hat],
                               "shots / min": [r.sog_pm_ev, r.sog_pm_pp, r.sog_pm_sh]},
                              index=["EV", "PP", "PK"]).assign(shots=lambda d: d["minutes"] * d["shots / min"]).round(3))
    with right:
        st.markdown(f"**Goals** = shots {r.sog_hat:.2f} × shooting % {r.sh_pct:.1%} (regressed) × context = **{r.g_hat:.2f}**")
        st.markdown(f"**Assists** = Σ minutes × team goals per minute on ice × his assist share × context = **{r.a_hat:.2f}**")
        st.markdown(f"**PP points** = {r.toi_pp_hat:.2f} PP minutes × {r.gf_pm_pp * 60:.2f} team PP goals per 60 with "
                    f"him on (÷ 60) × his PP point share {r.ipp_pp:.0%} × context = **{r.ppp_hat:.2f}**")
        st.table(pd.DataFrame({"minutes": [r.toi_ev_hat, r.toi_pp_hat], "on-ice GF / 60": [r.gf_pm_ev * 60, r.gf_pm_pp * 60],
                               "assist share": [r.ashare_ev, r.ashare_pp]}, index=["EV", "PP"]).round(3))
        m = pd.concat({k: v.iloc[0] for k, v in mult.items()}, axis=1).rename(columns={"sog": "SOG", "g": "Goals", "a": "Assists"})
        st.markdown("**Context multipliers** (1.00 = no effect)")
        st.dataframe(m.round(3), width="stretch")


# ---------------------------------------------------------------- How it works

@st.cache_resource(max_entries=1)
def _calibration(path: str, mtime: float) -> pd.DataFrame:
    """The backtest columns the calibration chart needs (the full file is ~200 MB in memory)."""
    cols = ["game_type", "gp_16", "points", "goals", "assists", "sog", "p_pts_1", "p_g_1", "p_a_1", "p_sog_2", "p_sog_3", "p_sog_4"]
    b = pd.read_parquet(path, columns=cols)
    return b[(b.game_type == 2) & (b.gp_16 > 0)].reset_index(drop=True)


def page_model():
    ui.header("How it works", kicker="Research", sub="What goes into each projection, and how well it holds up")
    doc = C.ROOT / "HOW_IT_WORKS.md"
    txt = doc.read_text(encoding="utf-8") if doc.exists() else ""
    st.markdown(txt.split(chr(10), 1)[1] if txt.startswith("# ") else txt)   # page header already shows the title
    bt = C.DATA / "backtest" / "backtest_last.parquet"
    if not bt.exists():
        return
    st.subheader("Calibration check (walk-forward, regular season)")
    b = _calibration(str(bt), bt.stat().st_mtime)
    opts = {"o0.5 PTS": ("p_pts_1", b.points >= 1), "o0.5 G": ("p_g_1", b.goals >= 1),
            "o0.5 A": ("p_a_1", b.assists >= 1), "o1.5 SOG": ("p_sog_2", b.sog >= 2),
            "o2.5 SOG": ("p_sog_3", b.sog >= 3), "o3.5 SOG": ("p_sog_4", b.sog >= 4)}
    which = st.segmented_control("Event", list(opts), default="o0.5 PTS") or "o0.5 PTS"
    col, y = opts[which]
    bins = pd.cut(b[col], np.linspace(0, 1, 21))
    t = pd.DataFrame({"pred": b[col], "act": y.astype(float)}).groupby(bins, observed=True).agg(
        predicted=("pred", "mean"), actual=("act", "mean"), n=("act", "size")).reset_index(drop=True)
    t = t[t.n >= 100]
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(
        x=alt.X("x:Q", title="Projected probability", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("y:Q", title="Actual frequency", scale=alt.Scale(domain=[0, 1])))
    line = alt.Chart(t).mark_line(color=PROJ, strokeWidth=2, point=alt.OverlayMarkDef(size=80, filled=True, color=PROJ)).encode(
        x="predicted:Q", y="actual:Q",
        tooltip=[alt.Tooltip("predicted:Q", format=".1%", title="Projected"), alt.Tooltip("actual:Q", format=".1%", title="Actual"),
                 alt.Tooltip("n:Q", format=",", title="Player-games")])
    st.altair_chart((diag + line).properties(height=380), width="stretch")
    st.caption("On the dashed diagonal = perfectly calibrated.")
    with st.expander("Current coefficients"):
        st.json(state()["coefs"] if state() else {})


# ---------------------------------------------------------------- Edges

EDGE_TYPES = {"Moneyline": "Moneyline", "Puck line": "Puck line", "Total": "Total", "PTS": "Points", "SOG": "Shots",
              "G": "Goals", "A": "Assists", "PPP": "PP points", "Saves": "Saves"}
ODDS_COOLDOWN_MIN = 2   # the Refresh odds button: stops double clicks and public-app spam


@st.cache_data(ttl=600, show_spinner=False, max_entries=2)
def _odds(mtime: float) -> pd.DataFrame | None:
    return odds.load()


@st.cache_data(show_spinner="Comparing prices with the projections...", max_entries=8)
def _edges(odds_mtime: float, day: str, built_at: str, deps_key: str) -> tuple[pd.DataFrame, dict]:
    """The full comparison, cached until the odds, the projections or a lineup change, so
    filtering and sorting the table is instant."""
    s, deps = state(), deployments(day)
    return edges.compare(_odds(odds_mtime), s["games"], projections(day), s["coefs"], goalie_lines(day, deps))


def goalie_lines(day: str, deps: dict) -> pd.DataFrame:
    """Every plausible starter's P(over) at each saves line, for pricing saves props."""
    S = saves_state()
    if S is None:
        return pd.DataFrame()
    nm = names()
    rows = []
    for g in state()["games"][state()["games"].date == day].itertuples():
        for team, opp in ((g.away, g.home), (g.home, g.away)):
            k = _goalie_key(day, deps, int(g.game_id), team, opp)
            for p in _team_goalies(S["built_at"], int(g.game_id), team, k):
                rows.append({"game_id": int(g.game_id), "team": team, "goalie": nm.get(p["goalie"], p["name"]),
                             "mean": p["mean"], "p_over": {float(c[7:]): v for c, v in p.items() if c.startswith("p_over_")}})
    return pd.DataFrame(rows)


CHECK_MARKETS = {"Points": ("PTS", "pts_hat", "pts"), "Shots": ("SOG", "sog_hat", "sog"), "Goals": ("G", "g_hat", "g"),
                 "Assists": ("A", "a_hat", "a"), "PP points": ("PPP", "ppp_hat", "ppp"), "Saves": ("Saves", None, None),
                 "Moneyline": ("Moneyline", None, None), "Puck line": ("Puck line", None, None), "Total": ("Total", None, None)}
PLAY_EDGE = 0.08   # the backtest: below about 8 points the books' margin eats the edge


def _odds_in(label: str, default: str, key: str, help: str | None = None) -> float | None:
    raw = st.text_input(label, value=default, key=key, help=help).strip().replace("+", "")
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if abs(v) >= 100 else None


def check_line(day: str, s: dict, expanded: bool = False):
    """Price one line typed in from a book against tonight's projection."""
    with st.expander("Check a line from a book", expanded=expanded):
        p = projections(day)
        games = s["games"][s["games"].date == day]
        if p.empty or games.empty:
            st.info("No projections for this date.")
            return
        c1, c2, c3 = st.columns([2, 2, 3])
        market = c1.selectbox("Market", list(CHECK_MARKETS), key="chk_market")
        glab = {r.game_id: f"{r.away} @ {r.home}" for r in games.itertuples()}
        gid = c2.selectbox("Game", list(glab), format_func=glab.get, key="chk_game")
        g = games[games.game_id == gid].iloc[0]
        kind, col, akey = CHECK_MARKETS[market]
        d1, d2, d3, d4 = st.columns(4)
        lam = p[p.game_id == gid].groupby("team").g_hat.sum()
        proj_text, win_push = "", None
        if market in ("Moneyline", "Puck line", "Total"):
            if market == "Total":
                side = d1.segmented_control("Side", ["Over", "Under"], default="Over", key="chk_ou") or "Over"
                line = d2.number_input("Line", value=6.5, step=0.5, key="chk_tot")
                win_push = linecheck.game(lam[g.home], lam[g.away], "Total", True, line, side == "Over")
                proj_text = f"{lam[g.home] + lam[g.away]:.2f} total goals projected"
                bet = f"{side} {line:g} goals, {glab[gid]}"
            else:
                team = c3.segmented_control("Team", [g.away, g.home], default=g.away, key="chk_team") or g.away
                line = 0.0 if market == "Moneyline" else d2.number_input(
                    "Handicap", value=-1.5, step=1.0, key="chk_pl", help="This team's puck line, e.g. -1.5 or +1.5")
                win_push = linecheck.game(lam[g.home], lam[g.away], market, team == g.home, line)
                opp = g.home if team == g.away else g.away
                proj_text = f"projected score {team} {lam[team]:.2f} – {lam[opp]:.2f} {opp}"
                bet = f"{team} {'moneyline' if market == 'Moneyline' else f'{line:+g}'}"
                side = None
        elif market == "Saves":
            gl = [x for x in day_goalies(day, deployments(day)) if x["game_id"] == gid]
            if not gl:
                st.info("No goalie projections for this game.")
                return
            nm = names()
            j = c3.selectbox("Goalie", range(len(gl)), format_func=lambda j: f"{nm.get(gl[j]['goalie'], gl[j]['name'])} "
                             f"· {gl[j]['team']} ({gl[j]['p_start']:.0%} to start)", key="chk_goalie")
            q = gl[j]
            side = d1.segmented_control("Side", ["Over", "Under"], default="Over", key="chk_sv_ou") or "Over"
            line = d2.number_input("Line", value=float(round(q["median"])) + 0.5, step=1.0, key="chk_sv")
            win_push = linecheck.from_pmf(np.asarray(q["pmf"]), line, side == "Over")
            proj_text = f"{q['mean']:.1f} saves projected if he starts ({q['shots_faced']:.1f} shots)"
            bet = f"{nm.get(q['goalie'], q['name'])} {side.lower()} {line:g} saves"
        else:
            pg = p[p.game_id == gid].sort_values(col, ascending=False)
            who = c3.selectbox("Player", pg.index, format_func=lambda i: f"{pg.at[i, 'name']} · {pg.at[i, 'team']}",
                               key="chk_player")
            r = pg.loc[who]
            side = d1.segmented_control("Side", ["Over", "Under"], default="Over", key="chk_p_ou") or "Over"
            default = {"Points": 0.5, "Shots": 2.5, "Goals": 0.5, "Assists": 0.5, "PP points": 0.5}[market]
            line = d2.number_input("Line", value=default, step=0.5, key=f"chk_line_{market}")
            win_push = linecheck.skater(float(r[col]), akey, s["coefs"], line, side == "Over")
            proj_text = f"{r[col]:.2f} {market.lower()} projected ({r.toi_hat:.1f} min)"
            bet = f"{r['name']} {side.lower()} {line:g} {market.lower()}"
        with d3:
            price = _odds_in("Book odds", "-110", "chk_odds", "American odds, e.g. -115 or +130")
        with d4:
            other = _odds_in("Other side's odds (optional)", "", "chk_other",
                             "Adding the other side's price removes the book's margin from its probability")
        if price is None:
            st.warning("Enter the book's odds as an American price, e.g. -115 or +130.")
            return
        ev = linecheck.evaluate(*win_push, price, other)
        if kind == "Moneyline":
            side = "Favourite" if ev["book_p"] >= 0.5 else "Underdog"
        elif kind == "Puck line":
            side = "Favourite -" if line < 0 else "Underdog +"
        a, b, c, d, e = st.columns(5)
        a.metric("Our probability", f"{ev['p']:.1%}", border=True,
                 help="Given no push" if ev["push"] > 0 else None)
        b.metric("Our fair odds", american(ev["p"]), border=True, help="The price with no margin, by the model")
        c.metric("Book probability", f"{ev['book_p']:.1%}", border=True,
                 help="Margin removed" if ev["novig"] else "Includes the book's margin; add the other side to remove it")
        d.metric("Edge", f"{100 * ev['edge']:+.1f} pts", border=True, help="Our probability minus the book's")
        e.metric("EV per $100", f"{ev['ev']:+.2f}", border=True, help="Expected profit at the book's odds, by the model")
        # how this market and side did in the 2024-26 backtest at an 8+ point edge (closing lines)
        bt = results("Backtest 2024-26")
        hist_txt, roi8 = "", None
        if len(bt):
            h8 = bt[(bt.snap == "close") & (bt.kind == kind) & (bt.side == side) & (bt.bucket.map(BUCKET_LO) >= PLAY_EDGE)]
            if h8.bets.sum() >= 20:
                roi8 = h8.pnl.sum() / h8.bets.sum()
                hist_txt = (f"Backtest, {EDGE_TYPES[kind].lower()} {side.lower()} bets with an 8+ point edge: "
                            f"{roi8:+.1%} ROI on {int(h8.bets.sum()):,} bets.")
        msg = f"**{bet}** at {price:+.0f}: {proj_text}."
        if ev["ev"] <= 0 or ev["edge"] < 0.02:
            st.error(f"No edge. {msg} The book's price is at or above the model's fair value.")
        elif ev["edge"] < PLAY_EDGE:
            st.warning(f"Small edge. {msg} Historically, edges under about 8 points have not beaten the books' margin.")
        elif roi8 is not None and roi8 < 0:
            st.warning(f"Edge, but this market has not paid historically. {msg} {hist_txt}")
        else:
            st.success(f"Edge worth a look. {msg} Check the lineup and goalie news before playing.")
        if hist_txt:
            st.caption(hist_txt + (f" Push chance {ev['push']:.0%}, refunded." if ev["push"] > 0 else ""))


def page_edges():
    s = state() or no_state()
    day = pick_day(s)
    ui.header(f"Edges · {pd.Timestamp(day):%b %d}", kicker="Betting",
              sub="Sportsbook prices next to the model's own probability for the same bet", meta=ui.fresh(s["built_at"]))
    o = _odds(odds.ODDS_FILE.stat().st_mtime) if odds.ODDS_FILE.exists() else None
    head, btn = st.columns([5, 1], vertical_alignment="bottom")
    if odds.api_key() is not None:   # odds update only when someone clicks (no automatic fetches)
        last = pd.Timestamp(o.fetched_at.iloc[0]) if o is not None and len(o) else None
        wait = last is not None and pd.Timestamp.now(tz="UTC") - last < pd.Timedelta(minutes=ODDS_COOLDOWN_MIN)
        if btn.button("Refresh odds", type="primary", disabled=wait, width="stretch",
                      help=f"Fetch the latest sportsbook prices from OpticOdds now (about one API call per 5 games). "
                           f"At most once every {ODDS_COOLDOWN_MIN} minutes."):
            with st.spinner("Fetching sportsbook odds..."):
                try:
                    odds.fetch(verbose=False)
                except Exception as e:
                    st.error(f"Could not fetch odds: {e}")
                    st.stop()
            _odds.clear()
            st.rerun()
    check_line(day, s, expanded=o is None or o.empty)
    if o is None or o.empty:
        head.info("No sportsbook odds yet. Click **Refresh odds** to fetch them (needs `opticodds_api_key` in the "
                  "app's secrets, or in `.streamlit/secrets.toml` locally).")
        return
    p = projections(day)
    if p.empty:
        st.info("Nothing to project for this date.")
        return
    deps = deployments(day)
    df, stats = _edges(odds.ODDS_FILE.stat().st_mtime, day, s["built_at"], json.dumps(deps, sort_keys=True, default=str))
    head.caption("Odds update only when you click Refresh odds (no automatic fetches).")
    if df.empty:
        st.info("No pregame odds match this date's games yet.")
        return
    df = df.assign(type=df.kind.map(EDGE_TYPES))
    # Over / Under on two-sided lines; Milestone = an alternate line the book posts only as an over
    main = df["main"].fillna(True).astype(bool) if "main" in df else pd.Series(True, index=df.index)
    df["side_kind"] = np.where(df.line.str.startswith("Over"), "Over", np.where(df.line.str.startswith("Under"), "Under", "Game"))
    df.loc[~main & df.novig.isna() & (df.side_kind == "Over"), "side_kind"] = "Milestone"
    shown = df[df.novig.notna()].sort_values("dec", ascending=False).drop_duplicates(["game_id", "market", "bet"])
    t_up = pd.Timestamp(o.fetched_at.iloc[0]).tz_convert("America/New_York")
    a, b, c, d = st.columns(4)
    a.metric("Odds updated", t_up.strftime("%I:%M %p ET").lstrip("0"), border=True, help=t_up.strftime("%a %b %d, %Y"))
    b.metric("Sportsbooks", f"{o.book.nunique()}", border=True)
    c.metric("Bets priced", f"{len(shown):,}", border=True, help="Distinct bets with both sides posted")
    d.metric("Positive EV", f"{(shown.ev > 0).sum():,}", border=True,
             help="Bets where the model's probability beats the best available price")

    c1, c2, c3, c4 = st.columns(4)
    game_order = df.sort_values("commence_time").game.drop_duplicates().tolist()
    games_sel = c1.multiselect("Game", game_order, key="edge_games")
    pool = df[df.game.isin(games_sel)] if games_sel else df
    plab = pool[pool.team.notna()].drop_duplicates("subject")    # players with a prop (skaters and goalies)
    plab = dict(zip(plab.subject, plab.subject + " (" + plab.team.astype(str) + ")"))
    players = c2.multiselect("Player", sorted(plab), format_func=plab.get, key="edge_players",
                             placeholder="Search a player",
                             help="Every line posted for him, whatever its EV")
    kind = c3.multiselect("Bet type", [k for k in EDGE_TYPES.values() if k in set(df.type)], key="edge_type")
    books = c4.multiselect("Sportsbooks", sorted(df.book.unique()), key="edge_books")
    c5, c6, c7, c8, c9, _ = st.columns([1, 1, 1, 1, 1.6, 0.4], vertical_alignment="bottom")
    min_ev = c5.number_input("Min EV %", value=0.0, step=1.0, format="%.0f", key="edge_min",
                             disabled=bool(players), help="Ignored while a player is picked")
    sort = c6.selectbox("Sort by", ["EV", "Edge"], key="edge_sort",
                        help="EV ranks by expected profit (it favours long odds); Edge by the probability gap")
    best = c7.toggle("Best price", value=True, key="edge_best", help="One row per bet, at the book with the best odds")
    both = c8.toggle("Both sides", value=True, key="edge_both",
                     help="Only bets the book posts both sides of, so its probability can be read without its margin. "
                          "Off adds one-sided longshots, where the model is least reliable.")
    side = c9.segmented_control("Side", ["All", "Over", "Under", "Milestone"], default="All", key="edge_side",
                                help="Over / Under: two-sided lines. Milestone: alternate overs the book posts on "
                                     "their own (o1.5 assists +350); priced without a book % to compare") or "All"
    q = df[df.game.isin(games_sel)] if games_sel else df
    q = q[q.side_kind == side] if side != "All" else q
    both = both and side != "Milestone"
    q = q[q.subject.isin(players)] if players else q
    q = q[q.type.isin(kind)] if kind else q
    q = q[q.book.isin(books)] if books else q
    q = q[q.novig.notna()] if both else q
    if best:
        q = q.sort_values("dec", ascending=False).drop_duplicates(["game_id", "market", "bet"])
    q = q if players else q[q.ev * 100 >= min_ev]
    q = q.sort_values("ev" if sort == "EV" else "edge", ascending=False)
    t = pd.DataFrame({"Game": q.game, "Bet": q.subject, "Line": q.line, "Projection": q.proj_text,
                      "Book": q.book, "Book odds": [f"{x:+.0f}" for x in q.price], "Our odds": q.p_model.map(american),
                      "Book %": (q.novig * 100).round(), "Our %": (q.p_model * 100).round(),
                      "Edge": q.edge * 100, "EV": q.ev * 100})
    bar = lambda h: st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100, width="small", help=h)
    st.dataframe(t, hide_index=True, width="stretch", height=720, column_config={
        "Game": st.column_config.TextColumn(width="small", pinned=True),
        "Bet": st.column_config.TextColumn(width="medium", pinned=True, help="The player, the team, or the game total"),
        "Line": st.column_config.TextColumn(help="The bet as the book lists it"),
        "Projection": st.column_config.TextColumn(
            help="The model's number for this bet: the player's projected stat, the projected total, or the "
                 "projected score (this team first)"),
        "Book": st.column_config.TextColumn(width="small"),
        "Book odds": st.column_config.TextColumn(width="small", help="The book's price"),
        "Our odds": st.column_config.TextColumn(width="small", help="The model's fair price (no margin)"),
        "Book %": bar("The book's probability with its margin removed"),
        "Our %": bar("The model's probability (saves: as if he starts)"),
        "Edge": st.column_config.NumberColumn(format="%+.1f", width="small",
                                              help="Our % minus Book %, in percentage points"),
        "EV": st.column_config.NumberColumn(format="%+.1f%%", width="small",
                                            help="Expected profit per $100 bet at the book's odds, by the model")})
    st.caption("**Book %** the book's probability without its margin · **Our %** the model's · **Edge** Our % − Book % · "
               "**EV** expected profit per $100 at the book's odds. Saves are priced as if the goalie starts. Books often "
               "know about late scratches and line changes first, so check the lineup before trusting a big edge. "
               f"Matched {stats.get('skater props matched', 0) + stats.get('saves props matched', 0):,} of "
               f"{stats.get('skater props', 0) + stats.get('saves props', 0):,} player prices to tonight's projections.")
    st.download_button("Download CSV", t.to_csv(index=False), f"edges_{day}.csv", "text/csv")


# ---------------------------------------------------------------- Results

RESULT_FILES = {"Live (this season)": tracking.RESULTS_LIVE, "Backtest 2024-26": tracking.RESULTS_BACKTEST}
EDGE_MIN = {"All bets": None, "Edge 0%+": 0.0, "Edge 2%+": 0.02, "Edge 5%+": 0.05, "Edge 8%+": 0.08, "Edge 12%+": 0.12}
BUCKET_LO = {lab: lo for lo, _, lab in tracking.BUCKETS}


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def _results(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def results(name: str) -> pd.DataFrame:
    p = RESULT_FILES[name]
    if not p.exists():   # locally, the published copy (the cloud app syncs it like the projections)
        try:
            cloud._download(p.name, p)
        except Exception:
            return pd.DataFrame()
    return _results(str(p), p.stat().st_mtime)


def page_results():
    ui.header("Results", kicker="Betting", sub="The model's projections graded against the sportsbooks' opening (10 AM ET) "
              "and closing lines: 1-unit bets at the best price of DraftKings, FanDuel, BetMGM, Caesars and Fanatics.")
    c1, c2, c3, c4 = st.columns([2, 1, 2, 1], vertical_alignment="bottom")
    first = "Live (this season)" if not results("Live (this season)").empty else "Backtest 2024-26"
    src = c1.segmented_control("Results", list(RESULT_FILES), default=first, key="res_src") or first
    snap = c2.segmented_control("Price", ["Close", "Open"], default="Close", key="res_snap") or "Close"
    r = results(src)
    if r.empty:
        st.info("No graded games yet. Each morning's refresh grades the previous day's games against their "
                "opening and closing lines (it needs the `ODDS_API_KEY` secret in the GitHub repo).")
        return
    r = r[r.snap == snap.lower()]
    kinds = [k for k in EDGE_TYPES if k in set(r.kind)]
    kind = c3.multiselect("Bet type", kinds, format_func=EDGE_TYPES.get, key="res_kind")
    th = EDGE_MIN[c4.selectbox("Bets", list(EDGE_MIN), index=4, key="res_edge",
                               help="Only bets where the model's probability beat the books' no-vig "
                                    "probability by at least this much")]
    q = r[r.kind.isin(kind)] if kind else r
    sel = q if th is None else q[q.bucket.map(BUCKET_LO) >= th]
    bets, wins, pnl = sel.bets.sum(), sel.wins.sum(), sel.pnl.sum()
    acc = q[q.primary]
    a, b, c, d = st.columns(4)
    a.metric("Bets", f"{int(bets):,}", border=True, help=f"{q.date.min()} to {q.date.max()}" if len(q) else None)
    b.metric("Win rate", f"{wins / bets:.1%}" if bets else "—", border=True)
    c.metric("ROI", f"{pnl / bets:+.1%}" if bets else "—", border=True, help="Profit per unit staked")
    d.metric("Profit", f"{pnl:+,.1f} u" if bets else "—", border=True, help="Units won at 1 unit per bet")

    def table(by: list[str]) -> pd.DataFrame:
        g = sel.groupby(by, observed=True)[["bets", "wins", "pnl"]].sum().reset_index()
        g = g[g.bets > 0]
        g["Win %"] = 100 * g.wins / g.bets
        g["ROI"] = 100 * g.pnl / g.bets
        return g

    roi = st.column_config.NumberColumn(format="%+.1f%%", width="small")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**By market and side**")
        t = table(["kind", "side"])
        t = t.assign(kind=t.kind.map(EDGE_TYPES)).rename(columns={"kind": "Market", "side": "Side", "bets": "Bets",
                                                                  "pnl": "Profit (u)"})
        t["order"] = t.Market.map({v: i for i, v in enumerate(EDGE_TYPES.values())})
        st.dataframe(t.sort_values(["order", "Side"])[["Market", "Side", "Bets", "Win %", "ROI", "Profit (u)"]],
                     hide_index=True, width="stretch", height=35 * (len(t) + 1) + 3, column_config={
                         "Win %": st.column_config.NumberColumn(format="%.1f%%", width="small"), "ROI": roi,
                         "Profit (u)": st.column_config.NumberColumn(format="%+.1f", width="small")})
    with right:
        st.markdown("**By edge**")
        e = q.groupby("bucket", observed=True)[["bets", "wins", "pnl"]].sum().reset_index()
        e["lo"] = e.bucket.map(BUCKET_LO)
        e = e.sort_values("lo")
        e = pd.DataFrame({"Model edge": e.bucket, "Bets": e.bets, "Win %": 100 * e.wins / e.bets, "ROI": 100 * e.pnl / e.bets})
        st.dataframe(e, hide_index=True, width="stretch", column_config={
            "Win %": st.column_config.NumberColumn(format="%.1f%%", width="small"), "ROI": roi})
        if acc.bets.sum():
            st.caption(f"Accuracy (log loss, lower is better): model **{acc.ll_model.sum() / acc.bets.sum():.4f}** · "
                       f"books' no-vig **{acc.ll_mkt.sum() / acc.bets.sum():.4f}**, on {int(acc.bets.sum()):,} bets "
                       "(all edges, one side per bet)")
    daily = sel.groupby("date").pnl.sum().sort_index().cumsum().reset_index()
    if len(daily) > 1:
        daily["date"] = pd.to_datetime(daily.date)
        ch = alt.Chart(daily).mark_line(color=PROJ, strokeWidth=2).encode(
            x=alt.X("date:T", title=None), y=alt.Y("pnl:Q", title="Cumulative profit (units)"),
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("pnl:Q", format="+.1f", title="Profit")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(y="y:Q")
        st.markdown("**Running profit**")
        st.altair_chart((zero + ch).properties(height=260), width="stretch")
    st.caption("Edge = the model's probability minus the books' consensus no-vig probability. Saves are graded only "
               "when the goalie started (books void the prop otherwise); pushes and void bets are left out. "
               "Backtest = 2024-26 game lines and a 2025-26 prop sample, priced with last game's lineups.")


# ---------------------------------------------------------------- trends

TEAM_GAMES = C.LAKE / "team_games.parquet"


@st.cache_resource(max_entries=1)
def _team_games(path: str, mtime: float) -> pd.DataFrame:
    t = pd.read_parquet(path)
    return t.assign(date=pd.to_datetime(t.date), team=t.team.astype(str), opp=t.opp.astype(str),
                    last_period_type=t.last_period_type.astype(str))


def team_games() -> pd.DataFrame:
    return _team_games(str(TEAM_GAMES), TEAM_GAMES.stat().st_mtime) if TEAM_GAMES.exists() else pd.DataFrame()


@st.cache_resource(max_entries=1)
def _careers(mtime: float) -> pd.DataFrame:
    return pd.read_parquet(trends.CAREERS)


def careers() -> pd.DataFrame | None:
    return _careers(trends.CAREERS.stat().st_mtime) if trends.CAREERS.exists() else None


@st.cache_data(show_spinner="Finding streaks, slumps and milestones...", max_entries=8)
def _trends(day: str, built_at: str, deps_key: str, hist_mtime: float) -> dict:
    s, deps, h, p = state(), deployments(day), hist(), projections(day)
    starters = pd.DataFrame([{"goalie": g["goalie"], "team": g["team"]} for g in day_goalies(day, deps)
                             if g["role"] == "Starter"], columns=["goalie", "team"])
    gg = goalie_games()
    return {"form": trends.form(h, p, day), "streaks": trends.streaks(h, p, day), "matchups": trends.matchups(h, p, day),
            "roles": trends.role_changes(h, p, day), "out": trends.out_of_lineup(h, p, day), "finishing": trends.finishing(h, p, day),
            "milestones": trends.milestones(careers(), h, p, starters, day, s["coefs"]),
            "goalies": trends.goalie_form(gg, starters.goalie, day) if len(gg) and len(starters) else pd.DataFrame(),
            "starters": starters}


def _tonight(opp, is_home) -> list[str]:
    return [f"{'vs' if h else '@'} {o}" for o, h in zip(opp, is_home)]


PCT = dict(format="%d%%", min_value=0, max_value=100, width="small")
STREAK_P = {"Point streak": "p_pts_1", "Goal streak": "p_g_1", "Assist streak": "p_a_1", "Multi-point streak": "p_pts_2",
            "3+ shots streak": "p_sog_3", "Goal drought": "p_g_1", "Point drought": "p_pts_1", "Shot slump (under 2)": "p_sog_2"}
STREAK_BET = {"p_pts_1": "o0.5 PTS", "p_g_1": "o0.5 G", "p_a_1": "o0.5 A", "p_pts_2": "o1.5 PTS", "p_sog_3": "o2.5 SOG",
              "p_sog_2": "o1.5 SOG"}
REGULAR_PTS = 0.35   # usual points per game for a skater to count as a regular (Hot & cold)


def page_trends():
    s = state() or no_state()
    day = pick_day(s)
    ui.header(f"Trends · {pd.Timestamp(day):%b %d}", kicker="Research",
              sub="Streaks, slumps, role changes, matchups and milestones for tonight's players", meta=ui.fresh(s["built_at"]))
    p = projections(day)
    if p.empty:
        st.info("Nothing to project for this date.")
        return
    deps = deployments(day)
    T = _trends(day, s["built_at"], json.dumps(deps, sort_keys=True, default=str),
                (C.LAKE / "player_games.parquet").stat().st_mtime)
    nm = names()
    games = s["games"][s["games"].date == day]
    opp = {t: (o, h) for g in games.itertuples() for t, o, h in ((g.home, g.away, True), (g.away, g.home, False))}
    glab = {f"{g.away} @ {g.home}": {g.away, g.home} for g in games.itertuples()}
    st.caption("From games before this date. Context only: none of it changes a projection (recent form added nothing in testing once ice time "
               "and longer-run rates are known), so each table shows what the model expects tonight next to it.")
    c1, c2, _ = st.columns([2, 2, 3])
    sel = c1.multiselect("Game", list(glab), key="tr_games", placeholder="All games")
    teams = set().union(*(glab[g] for g in sel)) if sel else set(opp)
    tsel = c2.multiselect("Team", sorted(teams), key="tr_teams", placeholder="All teams")
    teams = set(tsel) if tsel else teams

    def keep(df: pd.DataFrame) -> pd.DataFrame:
        return df[df.team.isin(teams)] if len(df) else df

    fm, sk, mu, ms = keep(T["form"]), keep(T["streaks"]), keep(T["matchups"]), T["milestones"]
    if len(ms):
        team_of = dict(zip(p.player, p.team)) | dict(zip(T["starters"].goalie, T["starters"].team))
        ms = ms.assign(team=ms.player.map(team_of))
        ms = ms[ms.team.isin(teams)]

    # ---- storylines: who, in the label; the number, as the value
    a, b, c, d = st.columns(4)
    tile = dict(delta_color="off", delta_arrow="off", border=True)
    hs = sk[(sk.kind == "Hot") & sk.streak.str.contains("Point streak")] if len(sk) else sk
    if len(hs):
        r = hs.sort_values(["games", "pts_hat"]).iloc[-1]
        a.metric(f"Longest point streak · {r['name']}", f"{r.games} games", r.during.rsplit(",", 1)[0], **tile)
    else:
        a.metric("Longest point streak", "—", border=True)
    reg = fm[fm.base_pts >= REGULAR_PTS] if len(fm) else fm
    for col, title, asc in ((b, "Hottest regular", False), (c, "Coldest regular", True)):
        if len(reg):
            r = reg.sort_values("heat", ascending=asc).iloc[0]
            col.metric(f"{title} · {r['name']}", f"{int(r.pts)} PTS in {int(r.gp)}",
                       f"usually {r.base_pts * r.gp:.1f} · {int(r.sog)} SOG (usually {r.base_sog * r.gp:.0f})", **tile)
        else:
            col.metric(title, "—", border=True)
    car = ms[(ms.scope == "Career") & (ms.stat != "gp") & (ms.target > 1)] if len(ms) else ms
    if len(car):
        r = car.sort_values(["needs", "target"], ascending=[True, False]).iloc[0]
        chance = f" · {r.p_tonight:.0%} tonight" if np.isfinite(r.p_tonight) else ""
        d.metric(f"Milestone watch · {nm.get(r.player, str(r.player))}", r.milestone.replace(" career", ""),
                 f"needs {r.needs}{chance}", **tile)
    else:
        d.metric("Milestone watch", "—", border=True)

    tabs = st.tabs(["Role changes", "Hot & cold", "Streaks", "Finishing", "Matchups", "Milestones", "Hit rates", "Teams"])
    with tabs[0]:
        trends_roles(T["roles"], T["out"], deps, teams)
    with tabs[1]:
        trends_form(fm, T["goalies"], T["starters"], teams, nm, opp)
    with tabs[2]:
        trends_streaks(sk)
    with tabs[3]:
        trends_finishing(keep(T["finishing"]))
    with tabs[4]:
        trends_matchups(mu, games, teams, day)
    with tabs[5]:
        trends_milestones(ms, nm, opp)
    with tabs[6]:
        trends_hits(keep(p), s, day)
    with tabs[7]:
        trends_teams(games, teams, opp, day)


def trends_form(fm: pd.DataFrame, gf: pd.DataFrame, starters: pd.DataFrame, teams: set, nm: pd.Series, opp: dict):
    if fm.empty:
        st.info("Not enough games yet this season.")
        return
    depth = st.toggle("Include depth players", value=False, key="tr_depth",
                      help=f"Off: only skaters who usually score {REGULAR_PTS} points a game or more. A small usual rate "
                           "makes a short hot run look extreme.")
    f = fm if depth else fm[fm.base_pts >= REGULAR_PTS]

    def table(x: pd.DataFrame):
        st.dataframe(pd.DataFrame({
            "Player": x["name"], "Team": x.team, "Tonight": _tonight(x.opp, x.is_home),
            "Last 10": [f"{int(g)} G, {int(a)} A, {int(sg)} SOG" for g, a, sg in zip(x.g, x.a, x.sog)],
            "PTS/gm": x.pts_gm, "Usual PTS": x.base_pts, "SOG/gm": x.sog_gm, "Usual SOG": x.base_sog,
            "TOI": x.toi, "Usual TOI": x.base_toi, "Heat": x.heat, "Proj PTS": x.pts_hat, "What's behind it": x.driver}),
            hide_index=True, width="stretch", column_config={
                "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
                **{c: st.column_config.NumberColumn(format="%.2f", width="small")
                   for c in ("PTS/gm", "Usual PTS", "SOG/gm", "Usual SOG", "Proj PTS")},
                **{c: st.column_config.NumberColumn(format="%.1f", width="small") for c in ("TOI", "Usual TOI")},
                "What's behind it": st.column_config.TextColumn(width="large"),
                "Heat": st.column_config.NumberColumn(format="%+.1f", width="small",
                                                      help="Points and shots in the last 10 against his usual rates, in "
                                                           "standard deviations (0 = as usual)")})
    st.markdown("#### Running hot")
    table(f.sort_values("heat", ascending=False).head(15))
    st.markdown("#### Running cold")
    table(f.sort_values("heat").head(15))
    st.caption("Usual = this season and last season's regular season before the last 10 games (at least 20 games). "
               "What's behind it: ice time, shot volume or shooting % where they differ clearly from usual. A run built "
               "on shooting % alone tends to fade; one built on more ice time or more shots tends to last.")

    if len(gf):
        st.markdown("#### Goalies, last 5 starts")
        g = gf.merge(starters, on="goalie")
        g = g[g.team.isin(teams)].sort_values("sv_diff", ascending=False)
        st.dataframe(pd.DataFrame({
            "Goalie": g.goalie.map(nm), "Team": g.team,
            "Tonight": [("vs " if opp[t][1] else "@ ") + opp[t][0] for t in g.team],
            "Record": g.record, "Streak": g.streak, "SV% last 5": g.sv_last, "SV% season": g.sv_season,
            "SV% last season": g.sv_prev, "vs usual": g.sv_diff * 1000, "GAA last 5": g.gaa_last, "Saves/gm": g.saves_last}),
            hide_index=True, width="stretch", column_config={
                **{c: st.column_config.NumberColumn(format="%.3f", width="small")
                   for c in ("SV% last 5", "SV% season", "SV% last season")},
                "vs usual": st.column_config.NumberColumn(format="%+.0f", width="small",
                                                          help="Save % in the last 5 starts minus this season's (last "
                                                               "season's before 5 starts), in points: .010 = 10"),
                "GAA last 5": st.column_config.NumberColumn(format="%.2f", width="small"),
                "Saves/gm": st.column_config.NumberColumn(format="%.1f", width="small")})
        st.caption("Tonight's expected starters (see Lines & goalies). Record: W-L-OT in those starts.")


def trends_streaks(sk: pd.DataFrame):
    if sk.empty:
        st.info("No active streaks of note.")
        return

    def table(x: pd.DataFrame):
        pcol = [STREAK_P[v.split(" · ")[0].rsplit(" ", 1)[0]] for v in x.streak]
        pr = [getattr(r, c) for r, c in zip(x.itertuples(), pcol)]
        st.dataframe(pd.DataFrame({
            "Player": x["name"], "Team": x.team, "Tonight": _tonight(x.opp, x.is_home), "Streak": x.streak, "Games": x.games,
            "Since": pd.to_datetime(x.since).dt.strftime("%b %d"), "During it": x.during,
            "Tonight's bet": [STREAK_BET[c] for c in pcol], "Model %": [round(100 * v) for v in pr],
            "Fair odds": [american(v) for v in pr]}),
            hide_index=True, width="stretch", column_config={
                "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
                "Games": st.column_config.NumberColumn(width="small"), "Model %": st.column_config.ProgressColumn(**PCT),
                "Fair odds": st.column_config.TextColumn(width="small")})
    st.markdown("#### Active streaks")
    table(sk[sk.kind == "Hot"].sort_values(["games", "pts_hat"], ascending=False))
    st.markdown("#### Slumps")
    cold = sk[sk.kind == "Cold"]
    if len(cold):
        table(cold.sort_values(["games", "pts_hat"], ascending=False))
    else:
        st.caption("No slumps of note.")
    st.caption("Counted in consecutive games played this season. A slump is listed only for a player who usually "
               "produces (a goal drought from 0.30 goals a game, a point drought from 0.65 points a game, a shot slump "
               "from 3 shots a game), at least 3 games long and 2 goals or points below his usual pace. Model % is "
               "the projection's chance of the streak's bet tonight.")


def trends_matchups(mu: pd.DataFrame, games: pd.DataFrame, teams: set, day: str):
    if len(mu):
        def table(x: pd.DataFrame):
            st.dataframe(pd.DataFrame({
                "Player": x["name"], "Team": x.team, "Tonight": _tonight(x.opp, x.is_home), "GP vs": x.gp_vs.astype(int),
                "PTS vs": x.pts_vs.astype(int), "G vs": x.g_vs.astype(int), "PTS/gm vs": x.pts_gm_vs,
                "PTS/gm others": x.pts_gm, "SOG/gm vs": x.sog_gm_vs, "SOG/gm others": x.sog_gm,
                "Last meeting": x["last"], "Proj PTS": x.pts_hat}),
                hide_index=True, width="stretch", column_config={
                    "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
                    **{c: st.column_config.NumberColumn(format="%.2f")
                       for c in ("PTS/gm vs", "PTS/gm others", "SOG/gm vs", "SOG/gm others", "Proj PTS")}})
        st.markdown("#### Plays well against tonight's opponent")
        table(mu[mu.score > 0].sort_values("score", ascending=False).head(15))
        st.markdown("#### Struggles against tonight's opponent")
        table(mu[mu.score < 0].sort_values("score").head(15))
        st.caption("Every game since 2018-19 against tonight's opponent (at least 5), next to his rate against everyone "
                   "else over the same years, ranked by the gap shrunk toward zero for small samples. Matchup history "
                   "mostly reflects who was on both teams back then, so treat it as colour rather than signal.")
    tg = team_games()
    opts = [g for g in games.itertuples() if {g.home, g.away} & teams]
    if tg.empty or not opts:
        return
    st.markdown("#### Head to head")
    g = st.selectbox("Game", opts, format_func=lambda g: f"{g.away} @ {g.home}", key="tr_h2h")
    m = trends.head_to_head(tg, g.home, g.away, day, n=10)
    if m.empty:
        st.info("No meetings since 2018-19.")
        return
    hw = int((m.goals > m.goals_against).sum())
    tot = m.goals + m.goals_against
    a, b, c = st.columns(3)
    a.metric(f"Last {len(m)} meetings", f"{g.home} {hw}–{len(m) - hw} {g.away}", border=True)
    b.metric("Goals per game", f"{tot.mean():.1f}", f"over 5.5 in {(tot > 5.5).mean():.0%}", delta_color="off", border=True)
    c.metric("Went to OT / SO", f"{m.last_period_type.isin(['OT', 'SO']).mean():.0%}", border=True)
    st.dataframe(pd.DataFrame({
        "Date": m.date.dt.strftime("%Y-%m-%d"), "Venue": np.where(m.is_home, f"at {g.home}", f"at {g.away}"),
        "Score": [f"{g.home} {x}–{y} {g.away}" for x, y in zip(m.goals, m.goals_against)],
        "Winner": np.where(m.goals > m.goals_against, g.home, g.away),
        "Final": m.last_period_type.replace({"REG": ""}), "Total": tot.astype(int),
        f"{g.home} SOG": m.sog, f"{g.away} SOG": m.sog_against}), hide_index=True, width="stretch")


def trends_milestones(ms: pd.DataFrame, nm: pd.Series, opp: dict):
    if ms.empty:
        st.info("No milestones within reach tonight.")
        return
    scope = st.segmented_control("Show", ["All", "Career", "Season"], default="All", key="tr_ms") or "All"
    x = ms if scope == "All" else ms[ms.scope == scope]
    x = x.assign(order=x.stat.eq("gp")).sort_values(["needs", "order", "p_tonight"], ascending=[True, True, False])
    st.dataframe(pd.DataFrame({
        "Player": x.player.map(nm), "Team": x.team,
        "Tonight": [("vs " if opp[t][1] else "@ ") + opp[t][0] for t in x.team],
        "Milestone": x.milestone, "Now": x.now, "Needs": x.needs, "Model % tonight": (x.p_tonight * 100).round()}),
        hide_index=True, width="stretch", column_config={
            "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
            "Now": st.column_config.NumberColumn(format="%d", width="small"),
            "Needs": st.column_config.NumberColumn(width="small"), "Model % tonight": st.column_config.ProgressColumn(**PCT)})
    c = careers()
    asof = (f" Career totals are the NHL's regular-season numbers (refreshed {c.fetched_at.iloc[0][:10]})."
            if c is not None else " Career totals arrive with the next refresh.")
    st.caption("Career: every 50 goals; every 100 assists, points and games (games only when tonight is the game); "
               "goalie wins every 50 and shutouts every 10 (expected starters). Season: 10, 20, 30... goals and 25, "
               "50... assists and points. First NHL goal or point for anyone without one." + asof +
               " Model % tonight: the projection's chance of getting there in this game.")


HIT_STATS = {"Points": ("points", "pts_hat", "pts", 0.5), "Goals": ("goals", "g_hat", "g", 0.5),
             "Assists": ("assists", "a_hat", "a", 0.5), "Shots on goal": ("sog", "sog_hat", "sog", 2.5),
             "PP points": ("ppp", "ppp_hat", "ppp", 0.5)}


def trends_hits(p: pd.DataFrame, s: dict, day: str):
    c1, c2, c3, c4 = st.columns([3.2, 1, 2.4, 1.6])
    stat = c1.segmented_control("Stat", list(HIT_STATS), default="Points", key="tr_hstat") or "Points"
    col, hat, a, default = HIT_STATS[stat]
    line = c2.number_input("Over", value=default, min_value=0.5, step=1.0, format="%.1f", key=f"tr_hline_{col}")
    win = c3.segmented_control("Games", ["Last 5", "Last 10", "Last 20", "Season"], default="Last 10", key="tr_hwin") or "Last 10"
    least = c4.slider("Hit at least", 0, 100, 70, 5, format="%d%%", key="tr_hmin")
    k = int(np.floor(line)) + 1
    n = None if win == "Season" else int(win.split()[1])
    hr = trends.hit_rates(hist(), p, day, col, k, n)
    hr = hr[(hr.gp >= (3 if n is None else min(n, 5))) & (hr.rate * 100 >= least)]
    if hr.empty:
        st.info("Nobody has cleared that line that often.")
        return
    proj = p.set_index("player")[hat].reindex(hr.index)
    hr = hr.assign(proj=proj, model=model.prop_prob(a, proj.to_numpy(), k, s["coefs"]))
    hr = hr.sort_values(["rate", "gp", "model"], ascending=False)
    st.dataframe(pd.DataFrame({
        "Player": hr["name"], "Team": hr.team, "Tonight": _tonight(hr.opp, hr.is_home),
        "Hit": [f"{int(h)}/{int(g)}" for h, g in zip(hr.hits, hr.gp)], "Hit rate": (hr.rate * 100).round(),
        "This season": (hr.season_rate * 100).round(), "In a row": hr.run.astype(int),
        "Projection": hr.proj, "Model %": (hr.model * 100).round(), "Fair odds": [american(v) for v in hr.model]}),
        hide_index=True, width="stretch", column_config={
            "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
            "Hit": st.column_config.TextColumn(width="small"), "Hit rate": st.column_config.ProgressColumn(**PCT),
            "This season": st.column_config.ProgressColumn(**PCT), "In a row": st.column_config.NumberColumn(width="small"),
            "Projection": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Model %": st.column_config.ProgressColumn(**PCT), "Fair odds": st.column_config.TextColumn(width="small")})
    st.caption(f"Over {line:g} {stat.lower()} in the games he played (last season's games fill a window early in the "
               "season). Model % is tonight's projection for the same line; a hit rate far above it is usually a "
               "small sample or a role he no longer has.")


ROLE_TOI_MOVE = 1.5   # minutes of projected TOI against the last 10 that make a line move worth showing


def trends_roles(rc: pd.DataFrame, out: pd.DataFrame, deps: dict, teams: set):
    big = st.toggle("Big moves only", value=True, key="tr_rbig",
                    help=f"First games for a team, players back after missing 2+ games, moves onto or off PP1, and line moves "
                         f"the model expects to change his ice time by {ROLE_TOI_MOVE:g}+ minutes against his last 10 games")
    if len(rc):
        rc = rc[rc.team.isin(teams)].assign(d_toi=rc.toi_hat - rc.l10_toi)
        if big:
            missed = pd.to_numeric(rc.change.str.extract(r"missed (\d+)")[0], errors="coerce").fillna(0)
            rc = rc[(rc["rank"] <= 1) | (missed >= 2) | rc.change.str.contains("PP1")
                    | (rc.d_toi.abs() >= ROLE_TOI_MOVE)]
        rc = rc.assign(first=rc["rank"] > 1, order=rc.d_toi.abs().fillna(0)).sort_values(["first", "order"], ascending=[True, False])
    st.markdown("#### Moving up, down or back in")
    if rc.empty:
        st.caption("No role changes of note.")
    else:
        st.dataframe(pd.DataFrame({
            "Player": rc["name"], "Team": rc.team, "Tonight": _tonight(rc.opp, rc.is_home), "Change": rc.change,
            "Tonight's role": rc.tonight, "Last game": rc.before, "Proj TOI": rc.toi_hat, "Last-10 TOI": rc.l10_toi,
            "TOI change": rc.d_toi, "Proj PTS": rc.pts_hat, "Proj SOG": rc.sog_hat}),
            hide_index=True, width="stretch", column_config={
                "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
                **{c: st.column_config.NumberColumn(format="%.1f", width="small") for c in ("Proj TOI", "Last-10 TOI")},
                "TOI change": st.column_config.NumberColumn(format="%+.1f", width="small"),
                **{c: st.column_config.NumberColumn(format="%.2f", width="small") for c in ("Proj PTS", "Proj SOG")}})
    out = out[out.team.isin(teams)]
    st.markdown("#### Played last game, not in tonight's lineup")
    if out.empty:
        st.caption("Everyone from last game is dressed.")
    else:
        st.dataframe(pd.DataFrame({
            "Player": out["name"], "Team": out.team,
            "Last game": [trends._role("D" if p_ == "D" else "F", ln, u) for p_, ln, u in zip(out.pos, out.line, out.pp_unit)],
            "TOI then": out.toi / 60, "Points then": out.points.astype(int)}),
            hide_index=True, width="stretch", column_config={
                "Player": st.column_config.TextColumn(pinned=True), "TOI then": st.column_config.NumberColumn(format="%.1f")})
    stale = sorted(t for t in teams if str((deps.get(t, {}).get("dfo") or {}).get("source", "")).lower().startswith("last game")
                   or deps.get(t, {}).get("source", "").startswith("last game"))
    st.caption("Tonight's lines are Daily Faceoff's (or your overrides on Lines & goalies); last game's role is the line he "
               "played by ice time, which follows the coach's numbering only about half the time, so a one-line move can be "
               "noise. The TOI change is the model's own read of what the move means."
               + (f" No updated chart yet for {', '.join(stale)}: their lines are last game's, so they show no changes."
                  if stale else ""))


def trends_finishing(fz: pd.DataFrame):
    if fz.empty:
        st.info("Not enough games yet.")
        return

    def table(x: pd.DataFrame):
        st.dataframe(pd.DataFrame({
            "Player": x["name"], "Team": x.team, "Tonight": _tonight(x.opp, x.is_home), "GP": x.gp.astype(int),
            "Goals": x.goals.astype(int), "xG": x.ixg, "Goals - xG": x["diff"], "SOG": x.sog.astype(int), "SH%": x.shp * 100,
            "Career SH%": x.career_shp * 100, "Proj goals": x.g_hat, "P(goal)": (x.p_g_1 * 100).round(),
            "Fair odds": [american(v) for v in x.p_g_1]}),
            hide_index=True, width="stretch", column_config={
                "Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
                "xG": st.column_config.NumberColumn(format="%.1f", width="small"),
                "Goals - xG": st.column_config.NumberColumn(format="%+.1f", width="small"),
                **{c: st.column_config.NumberColumn(format="%.1f%%", width="small") for c in ("SH%", "Career SH%")},
                "Proj goals": st.column_config.NumberColumn(format="%.2f", width="small"),
                "P(goal)": st.column_config.ProgressColumn(**PCT), "Fair odds": st.column_config.TextColumn(width="small")})
    st.markdown("#### Scoring above expected (likely to cool)")
    table(fz.sort_values("diff", ascending=False).head(15))
    st.markdown("#### Scoring below expected (due)")
    table(fz.sort_values("diff").head(15))
    st.caption("Last 20 games (last season's fill in early on). xG = the chance each shot attempt becomes a goal from its "
               "location, type and situation, summed. Finishing well above or below xG rarely lasts, so the model leans on "
               "shots and chances rather than recent goals: P(goal) is tonight's projection, not the streak.")


@st.cache_data(max_entries=1)
def _rest_history(mtime: float) -> pd.DataFrame:
    return trends.rest_history(team_games())


def trends_schedule(games: pd.DataFrame, teams: set, day: str):
    tg = team_games()
    sp = trends.schedule_spots(tg, games, day)
    sp = sp[sp.index.isin(teams)]
    hist_ = _rest_history(TEAM_GAMES.stat().st_mtime)

    def spot(r) -> str:
        if r.rest == 0 and r.opp_rest > 0:
            return "back-to-back vs rested"
        if r.rest > 0 and r.opp_rest == 0:
            return "rested vs back-to-back"
        return "both on a back-to-back" if r.rest == 0 else "both rested"

    kinds = [spot(r) for r in sp.itertuples()]
    won = [hist_.win.get((k, h), np.nan) for k, h in zip(kinds, sp.is_home)]
    st.dataframe(pd.DataFrame({
        "Team": sp.index, "Tonight": [("vs " if h else "@ ") + o for o, h in zip(sp.opp, sp.is_home)],
        "Days off": sp.rest.astype("Int64"), "Opp days off": sp.opp_rest.astype("Int64"),
        "Spot": [k if k != "both rested" else "" for k in kinds],
        "Games in 7 nights": sp.games_7, "Trip": [f"{'Home' if h else 'Road'} game {n}" for h, n in zip(sp.is_home, sp.run)],
        "Teams in this spot won": [round(100 * w) if np.isfinite(w) else None for w in won]}),
        hide_index=True, width="stretch", column_config={
            "Team": st.column_config.TextColumn(width="small", pinned=True),
            "Days off": st.column_config.NumberColumn(width="small"), "Opp days off": st.column_config.NumberColumn(width="small"),
            "Games in 7 nights": st.column_config.NumberColumn(width="small", help="Tonight included"),
            "Teams in this spot won": st.column_config.ProgressColumn(**PCT,
                                                                       help="Regular seasons since 2018-19, same rest matchup and venue")},
        height=35 * (len(sp) + 1) + 3)
    st.caption("Days off before tonight (0 = second night of a back-to-back). Trip: tonight's place in the current road "
               "trip or homestand. The model already prices rest through ice time and opponent strength; this is the "
               "league's raw record in the same spot, for context.")


def trends_teams(games: pd.DataFrame, teams: set, opp: dict, day: str):
    tg = team_games()
    if tg.empty:
        st.info("Team results arrive with the next refresh.")
        return
    st.markdown("#### Schedule spots")
    trends_schedule(games, teams, day)
    st.markdown("#### Form")
    win = st.segmented_control("Games", ["Last 5", "Last 10", "Season"], default="Last 10", key="tr_twin") or "Last 10"
    n = None if win == "Season" else int(win.split()[1])
    tf = trends.team_form(tg, sorted(teams), day, n)
    if tf.empty:
        st.info("No games yet this season.")
        return
    tf = tf.loc[[t for g in games.itertuples() for t in (g.away, g.home) if t in tf.index]]
    pct = lambda v: (v * 100).round()
    st.dataframe(pd.DataFrame({
        "Team": tf.index, "Tonight": [("vs " if opp[t][1] else "@ ") + opp[t][0] for t in tf.index],
        "Record": tf.record, "Streak": tf.streak, "Last 5": tf.last5, "GF/gm": tf.gf, "GA/gm": tf.ga,
        "SF/gm": tf.sf, "SA/gm": tf.sa, "PP G/gm": tf.ppg, "Total o5.5": pct(tf.o55), "Total o6.5": pct(tf.o65),
        "Team o2.5": pct(tf.gf3), "Allowed u2.5": pct(tf.ga2), "Covered -1.5": pct(tf.cover), "To OT": pct(tf.ot_rate)}),
        hide_index=True, width="stretch", column_config={
            "Team": st.column_config.TextColumn(width="small", pinned=True),
            "Last 5": st.column_config.TextColumn(width="small", help="Oldest to newest; O = overtime or shootout loss"),
            **{c: st.column_config.NumberColumn(format="%.2f", width="small") for c in ("GF/gm", "GA/gm", "PP G/gm")},
            **{c: st.column_config.NumberColumn(format="%.1f", width="small") for c in ("SF/gm", "SA/gm")},
            **{c: st.column_config.ProgressColumn(**PCT) for c in ("Total o5.5", "Total o6.5", "Team o2.5",
                                                                   "Allowed u2.5", "Covered -1.5", "To OT")}},
        height=35 * (len(tf) + 1) + 3)
    st.caption(f"{win + ' games of this season' if n else 'This season'}, in tonight's game order. Record W-L-OT. "
               "Covered -1.5 = won by 2+ goals (empty-netters count); a shootout win counts one goal for the winner, as the "
               "final score does.")


# ---------------------------------------------------------------- History

ARCHIVE = C.DATA / "backtest" / "archive.parquet"
H_STATS = {"Points": ("points", "pts_hat"), "Shots": ("sog", "sog_hat"), "Goals": ("goals", "g_hat"), "Assists": ("assists", "a_hat"),
           "PP points": ("ppp", "ppp_hat"), "Hits": ("hits", "hits_hat"), "Blocks": ("blk", "blk_hat"),
           "Faceoffs won": ("fo_w", "fow_hat"), "TOI": ("toi_min", "toi_hat")}


@st.cache_resource(max_entries=1)
def _archive(mtime: float) -> pd.DataFrame:
    a = pd.read_parquet(ARCHIVE)
    a["date"] = pd.to_datetime(a.date)
    a["toi_min"] = a.toi / 60
    for c in ("team", "opp", "name", "pos"):
        a[c] = a[c].astype(str)
    return a


def archive() -> pd.DataFrame | None:
    return _archive(ARCHIVE.stat().st_mtime) if ARCHIVE.exists() else None


H_VIEWS = {"Scoring": ["Points", "Goals", "Assists", "Shots"], "Physical & faceoffs": ["Hits", "Blocks", "Faceoffs won"]}


def season_label(y: int) -> str:
    return f"{y}-{str(y + 1)[2:]}"


def page_history():
    a = archive()
    ui.header("History", kicker="Research", sub="Every game since 2023-24: what the model projected the morning of the game, "
              "next to what happened. Earlier seasons are walk-forward (fitted on prior seasons only).")
    if a is None:
        st.info("No archive yet: run `python archive.py`.")
        return
    mode = st.segmented_control("Look up", ["Games by date", "Player", "Team"], default="Games by date", key="h_mode") or "Games by date"
    if mode == "Games by date":
        history_games(a)
    elif mode == "Player":
        history_player(a)
    else:
        history_team(a)


def history_games(a: pd.DataFrame):
    days = a.date.dt.date.unique()
    c1, c2 = st.columns([1, 3])
    day = c1.date_input("Date", value=max(days), min_value=min(days), max_value=max(days), key="h_day")
    d = a[a.date.dt.date == day]
    if d.empty:
        st.info("No games on this date.")
        return
    tg = team_games()
    games = d.drop_duplicates("game_id")[["game_id", "team", "opp", "is_home"]]
    games = games.assign(home=np.where(games.is_home, games.team, games.opp), away=np.where(games.is_home, games.opp, games.team)).drop_duplicates("game_id")
    lab = {}
    for g in games.itertuples():
        sc = tg[(tg.game_id == g.game_id) & (tg.team.astype(str) == g.home)] if tg is not None else pd.DataFrame()
        score = f"  {int(sc.goals_against.iloc[0])}-{int(sc.goals.iloc[0])}" if len(sc) else ""
        lab[g.game_id] = f"{g.away} @ {g.home}{score}"
    gid = c2.selectbox("Game", list(lab), format_func=lab.get, key=f"h_game_{day}")
    g = games[games.game_id == gid].iloc[0]
    q = d[d.game_id == gid]
    # team summary: projected vs actual
    rows = []
    for team in (g.away, g.home):
        tq = q[q.team == team]
        r = {"Team": team}
        for lab_, (y, ph) in H_STATS.items():
            if lab_ == "TOI":
                continue
            r[f"{lab_}"] = f"{tq[y].sum():.0f}  ({tq[ph].sum():.1f})"
        rows.append(r)
    st.markdown("##### Team totals: actual (projected)")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c1, c2 = st.columns([1, 3])
    team = c1.segmented_control("Team", [g.away, g.home], default=g.away, key=f"h_team_{gid}") or g.away
    hv = c2.segmented_control("View", list(H_VIEWS), default="Scoring", key="h_view") or "Scoring"
    tq = q[q.team == team].sort_values(["pos", "toi"], ascending=[True, False])
    tq = tq.assign(grp=np.where(tq.pos == "D", "D", "F")).sort_values(["grp", "toi"], ascending=[False, False])
    out = pd.DataFrame({"Player": tq["name"], "Pos": tq.pos,
                        "Line": np.where(tq.grp == "D", "D", "F") + tq.given_line.fillna(0).astype(int).astype(str),
                        "TOI": tq.toi_min, "TOI proj": tq.toi_hat})
    for lab_ in H_VIEWS[hv]:
        y, ph = H_STATS[lab_]
        out[lab_] = tq[y].to_numpy()
        out[f"{lab_} proj"] = tq[ph].to_numpy()
    st.dataframe(out, hide_index=True, width="stretch", height=ui.fit_height(len(out)),
                 column_config={c: st.column_config.NumberColumn(format="%.1f" if "TOI" in c else "%.2f") for c in out.columns if "proj" in c or c == "TOI"})
    st.caption("Each stat shows the actual count next to the pregame projection. Lines are those the model assumed (the previous game's).")


def history_player(a: pd.DataFrame):
    ppl = a.drop_duplicates("player", keep="last")[["player", "name", "team"]].sort_values("name")
    lab = dict(zip(ppl.player, ppl.name + " · " + ppl.team))
    c1, c2, c3 = st.columns([2, 1, 1.4])
    default = int(ppl.player[ppl.name == "Connor McDavid"].iloc[0]) if (ppl.name == "Connor McDavid").any() else int(ppl.player.iloc[0])
    who = c1.selectbox("Player", list(lab), index=list(lab).index(default), format_func=lab.get, key="h_player",
                       help="Type to search")
    me = a[a.player == who]
    seasons = sorted(me.season.unique())
    sea = c2.selectbox("Season", seasons, index=len(seasons) - 1, format_func=season_label, key=f"h_sea_{who}")
    stat = c3.selectbox("Stat", list(H_STATS), key="h_stat")
    y, ph = H_STATS[stat]
    g = me[(me.season == sea)].sort_values("date")
    if g.empty:
        st.info("No games.")
        return
    m = st.columns(5)
    m[0].metric("Games", len(g))
    m[1].metric(f"Actual {stat.lower()}", f"{g[y].sum():.0f}" if stat != "TOI" else f"{g[y].mean():.1f}/gm")
    m[2].metric("Projected", f"{g[ph].sum():.1f}" if stat != "TOI" else f"{g[ph].mean():.1f}/gm")
    m[3].metric("Avg miss / game", f"{np.abs(g[y] - g[ph]).mean():.2f}")
    m[4].metric("Per game", f"{g[y].mean():.2f} vs {g[ph].mean():.2f}")
    gg = g.assign(game=g.date.dt.strftime("%m-%d") + np.where(g.is_home, " v ", " @ ") + g.opp)
    roll = gg[["date", "game", y, ph]].assign(**{"Actual (5-game avg)": gg[y].rolling(5, min_periods=1).mean(), "Projected": gg[ph]})
    lg = roll.melt(id_vars=["date", "game"], value_vars=["Projected", "Actual (5-game avg)"], var_name="series")
    dots = alt.Chart(gg).mark_circle(color=ACT, opacity=0.35, size=36).encode(
        x="date:T", y=alt.Y(f"{y}:Q"), tooltip=[alt.Tooltip("game:N"), alt.Tooltip(f"{y}:Q", title="actual", format=".1f"),
                                               alt.Tooltip(f"{ph}:Q", title="projected", format=".2f")])
    lines = alt.Chart(lg).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=stat),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Projected", "Actual (5-game avg)"], range=[PROJ, ACT]),
                        legend=alt.Legend(orient="top")))
    st.altair_chart((dots + lines).properties(height=300), width="stretch")
    st.caption("Dots: each game's actual. Lines: the morning projection and a 5-game rolling actual.")
    hv = st.segmented_control("Table view", list(H_VIEWS), default="Scoring", key="h_pview") or "Scoring"
    tbl = pd.DataFrame({"Date": g.date.dt.strftime("%Y-%m-%d"), "Opp": np.where(g.is_home, "vs ", "@ ") + g.opp,
                        "Line": g.given_line.fillna(0).astype(int), "TOI": g.toi_min, "TOI proj": g.toi_hat})
    for lab_ in H_VIEWS[hv]:
        yy, pp = H_STATS[lab_]
        tbl[lab_] = g[yy].to_numpy()
        tbl[f"{lab_} proj"] = g[pp].to_numpy()
    st.dataframe(tbl.iloc[::-1], hide_index=True, width="stretch", height=420,
                 column_config={c: st.column_config.NumberColumn(format="%.1f" if "TOI" in c else "%.2f") for c in tbl.columns if "proj" in c or c == "TOI"})
    st.download_button("Download (CSV)", tbl.to_csv(index=False), f"history_{who}_{sea}.csv", "text/csv")


def history_team(a: pd.DataFrame):
    teams = sorted(a.team.unique())
    c1, c2, c3 = st.columns([1, 1, 1.4])
    team = c1.selectbox("Team", teams, key="h_tm")
    seasons = sorted(a.season.unique())
    sea = c2.selectbox("Season", seasons, index=len(seasons) - 1, format_func=season_label, key="h_tm_sea")
    stat = c3.selectbox("Stat", [k for k in H_STATS if k != "TOI"], key="h_tm_stat")
    y, ph = H_STATS[stat]
    t = a[(a.team == team) & (a.season == sea)]
    g = t.groupby(["game_id", "date", "opp", "is_home"]).agg(act=(y, "sum"), proj=(ph, "sum")).reset_index().sort_values("date")
    m = st.columns(4)
    m[0].metric("Games", len(g))
    m[1].metric(f"{stat} per game", f"{g.act.mean():.2f}")
    m[2].metric("Projected per game", f"{g.proj.mean():.2f}")
    m[3].metric("Avg miss / game", f"{np.abs(g.act - g.proj).mean():.2f}")
    lg = g.assign(**{"Projected": g.proj, "Actual": g.act}).melt(id_vars=["date", "opp"], value_vars=["Projected", "Actual"], var_name="series")
    st.altair_chart(alt.Chart(lg).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30, filled=True)).encode(
        x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=f"Team {stat.lower()}"),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Projected", "Actual"], range=[PROJ, ACT]), legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("date:T"), "opp", "series", alt.Tooltip("value:Q", format=".1f")]).properties(height=300), width="stretch")
    pl = t.groupby(["player", "name"]).agg(GP=("game_id", "size"), act=(y, "sum"), proj=(ph, "sum")).reset_index()
    pl = pl.assign(diff=pl.act - pl.proj).sort_values("act", ascending=False)
    st.markdown("##### Players")
    st.dataframe(pl.rename(columns={"name": "Player", "act": f"Actual {stat}", "proj": "Projected", "diff": "Actual − projected"}).drop(columns="player"),
                 hide_index=True, width="stretch", column_config={"Projected": st.column_config.NumberColumn(format="%.1f"),
                                                                  "Actual − projected": st.column_config.NumberColumn(format="%+.1f")})



# ---------------------------------------------------------------- Hits, blocks & faceoffs

HBF_SHOW = {"hits": (0.5, 1.5, 2.5, 3.5, 4.5), "blk": (0.5, 1.5, 2.5, 3.5),
            "fow": (5.5, 7.5, 9.5, 11.5, 13.5)}   # over-lines shown: 1-5 hits, 1-4 blocks, 6/8/10/12/14 faceoffs won


def _card_lines(r, stat: str) -> list[float]:
    """The player's own balanced line (over chance closest to 50%) with one line either side."""
    lines = list(hbf.LINES[stat])
    pr = [r.get(f"p_{stat}_{L}", np.nan) for L in lines]
    if all(pd.isna(x) for x in pr):
        return lines[:3]
    i = int(np.nanargmin([abs(x - 0.5) for x in pr]))
    i = min(max(i, 1), len(lines) - 2)
    return lines[i - 1:i + 2]


def _line_txt(p: float) -> str:
    return american(p) if odds_mode() else f"{p:.0%}"


def _leaders(q: pd.DataFrame, stat: str, hat: str, unit: str, foot):
    top = q.sort_values(hat, ascending=False).head(4)
    ui.leader_cards([{"rank": f"#{i + 1} projected", "name": r["name"],
                      "meta": f"{r.team} {'vs' if r.is_home else '@'} {r.opp} · {_slot_lab(r.to_frame().T).iloc[0]}",
                      "value": f"{r[hat]:.2f}", "unit": unit,
                      "lines": [(f"o{L:g}", _line_txt(r[f'p_{stat}_{L}'])) for L in _card_lines(r, stat)],
                      "foot": foot(r)} for i, (_, r) in enumerate(top.iterrows())])


HBF_STATS = {"Hits": ("hits", "hits_hat"), "Blocks": ("blk", "blk_hat"), "Faceoffs won": ("fo_w", "fow_hat"),
             "Faceoffs taken": ("fo", "fo_hat")}
HBF_TERMS = {   # model term -> plain-English driver
    "hits": {"lrel5": "His own hit rate vs league", "lrel20": "His own hit rate vs league",
             "lrel80": "His own hit rate vs league", "lrel160": "His own hit rate vs league",
             "opp_hits_taken": "Opponent gets hit a lot", "own_without_puck": "Own team without the puck",
             "home": "Home ice", "pp1": "PP1 role", "pp2": "PP2 role", "line1": "Line slot", "line2": "Line slot",
             "line3": "Line slot", "height": "Size", "weight": "Size", "age": "Age", "playoffs": "Playoffs"},
    "blk": {"opp_attempts": "Opponent's shot volume", "opp_blocked_share": "Opponent's shots get blocked",
            "own_attempts_against": "Own team's shots against", "home": "Home / away", "line1": "Line slot",
            "line2": "Line slot", "line3": "Line slot", "dz_share": "Defensive-zone starts", "playoffs": "Playoffs"}}


@st.cache_resource(max_entries=1)
def _hbf_review(mtime: float) -> dict | None:
    import pickle
    with open(C.DATA / "backtest" / "hbf_review.pkl", "rb") as fh:
        return pickle.load(fh)


def hbf_review() -> dict | None:
    p = C.DATA / "backtest" / "hbf_review.pkl"
    return _hbf_review(p.stat().st_mtime) if p.exists() else None


@st.cache_data(max_entries=8)
def hbf_form(players: tuple, day: str) -> pd.DataFrame:
    """Per-game averages over the last 10 and this season (before `day`) for hits, blocks, faceoffs."""
    h = hist()
    h = h[h.player.isin(players) & (h.date < pd.Timestamp(day)) & (h.game_type == 2)].sort_values("date")
    out = pd.DataFrame(index=pd.Index(players, name="player"))
    cur = h[h.season == C.CURRENT_SEASON]
    for c in ("hits", "blk", "fo", "fo_w"):
        out[f"l10_{c}"] = h.groupby("player")[c].apply(lambda s: s.tail(10).mean()).reindex(out.index)
        out[f"s_{c}"] = cur.groupby("player")[c].mean().reindex(out.index)
    out["s_gp"] = cur.groupby("player").size().reindex(out.index).fillna(0)
    fo_s = cur.groupby("player")[["fo_w", "fo"]].sum().reindex(out.index)
    out["s_fo_pct"] = fo_s.fo_w / fo_s.fo.where(fo_s.fo >= 20)
    return out


def _pct_or_odds(t: pd.DataFrame, cols: list[str]) -> dict:
    """Probability columns as % bars, or fair American odds when the sidebar says so (edits t in place)."""
    if odds_mode():
        for c in cols:
            t[c] = t[c].map(american)
        return {c: st.column_config.TextColumn(c, width="small") for c in cols}
    t[cols] = (t[cols] * 100).round()
    return {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width="small") for c in cols}


def _hbf_filters(p: pd.DataFrame, key: str, positions=("All", "F", "D")):
    games = p.drop_duplicates("game_id")
    glab = {r.game_id: (f"{r.opp} @ {r.team}" if r.is_home else f"{r.team} @ {r.opp}") for r in games.itertuples()}
    c1, c2, c3 = st.columns([3, 1.4, 2])
    sel = c1.multiselect("Games", list(glab), format_func=glab.get, key=f"{key}_g", placeholder="All games")
    pos = c2.segmented_control("Position", list(positions), default=positions[0], key=f"{key}_p") or positions[0]
    q = c3.text_input("Find player", key=f"{key}_q", placeholder="Name")
    m = p.game_id.isin(sel) if sel else pd.Series(True, index=p.index)
    if pos == "F":
        m &= p.grp == "F"
    elif pos == "D":
        m &= p.grp == "D"
    elif pos in ("C", "W"):
        m &= p.P3 == pos
    if q:
        m &= p["name"].str.contains(q, case=False, na=False)
    return p[m], glab


def _slot_lab(p: pd.DataFrame) -> pd.Series:
    pp = p.given_pp.fillna(0).astype(int).map({0: "", 1: " · PP1", 2: " · PP2"})
    return p.grp + p.given_line.fillna(4).astype(int).astype(str) + pp


def _hbf_drivers(p: pd.DataFrame, stat: str, s: dict, key: str):
    """One player's projection as a chain of multipliers: league rate in his minutes x each fitted term."""
    co = s["coefs"].get("hbf")
    if not co:
        return
    labs = dict(zip(p.player, p["name"] + " · " + p.team))
    order = p.sort_values(f"{stat}_hat", ascending=False).player.tolist()
    who = st.selectbox("Explain a player's projection", order, format_func=labs.get, key=f"{key}_who")
    r = p[p.player == who]
    m = hbf.multipliers(r, None, co)[stat].iloc[0]
    base = sum(r[f"toi_{st_}_hat"].iloc[0] * 60 * r[f"lr_{stat}_{st_}"].iloc[0] *
               (r[f"blk_rel_{st_}"].iloc[0] if stat == "blk" else 1.0) for st_ in hbf.ST)
    rows = []
    for term, lab in HBF_TERMS[stat].items():
        if term in m and abs(m[term] - 1) > 0.004:
            rows.append((lab, float(m[term])))
    d = pd.DataFrame(rows, columns=["Driver", "x"]).groupby("Driver", sort=False).x.prod().reset_index()
    const = float(m.get("const", 1.0))
    start = base * const
    lab0 = ("the league's hit rate × his projected minutes" if stat == "hits"
            else "the league's block rate × his projected minutes × his own block rate vs league")
    c1, c2 = st.columns([2, 3])
    c1.metric("Projection", f"{r[f'{stat}_hat'].iloc[0]:.2f}",
              f"{r.toi_hat.iloc[0]:.1f} min projected · {_slot_lab(r).iloc[0]}", delta_color="off", delta_arrow="off")
    c1.caption(f"Starts from **{start:.2f}** ({lab0}), then each driver multiplies it. "
               "Above 1.00 pushes it up, below pulls it down.")
    d["Effect"] = (d.x - 1) * 100
    d["one"] = 1.0
    d["lab"] = d.x.map(lambda v: f"×{v:.2f}")
    d = d.sort_values("x", ascending=False)
    r_ = max(d.x.max(), 1 / d.x.min(), 1.1) ** 1.2
    lo, hi = 1 / r_, r_
    d["tx"] = d.x.clip(lower=1.0)          # labels sit right of the bar end or of the 1.0 line
    y = alt.Y("Driver:N", sort=d.Driver.tolist(), title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12))
    x = alt.X("x:Q", title="Multiplier on the projection (log scale; 1 = no effect)",
              scale=alt.Scale(type="log", domain=[lo, hi], nice=False), axis=alt.Axis(format="~g", tickCount=6))
    bars = alt.Chart(d).mark_bar(cornerRadius=3).encode(
        x=x, x2="one:Q", y=y, color=alt.condition("datum.x >= 1", alt.value(PROJ), alt.value(ACT)),
        tooltip=["Driver", alt.Tooltip("x:Q", title="multiplier", format=".3f"), alt.Tooltip("Effect:Q", title="% change", format="+.1f")])
    txt = alt.Chart(d).mark_text(align="left", dx=4, color=MUTED, fontSize=11).encode(
        x=alt.X("tx:Q", scale=alt.Scale(type="log", domain=[lo, hi], nice=False)), y=y, text="lab:N")
    rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color=MUTED).encode(x="x:Q")
    c2.altair_chart((bars + rule + txt).properties(height=alt.Step(30)), width="stretch")


def hbf_player_tab(p: pd.DataFrame, s: dict, stat: str, day: str):
    """Shared layout for Hits and Blocked shots: leaders, slate table with form + lines, drivers."""
    label, unit = ("Hits", "hits") if stat == "hits" else ("Blocked shots", "blocks")
    lines = hbf.LINES[stat]
    f = hbf_form(tuple(p.player.tolist()), day)
    q = p.join(f, on="player")
    q, _ = _hbf_filters(q, f"hb_{stat}")
    if q.empty:
        st.info("No players match.")
        return
    _leaders(q, stat, f"{stat}_hat", f"projected {unit}",
             lambda r: f"Last 10: {r[f'l10_{stat}']:.1f}/gm · Season: {r[f's_{stat}']:.1f}/gm")
    show_lines = HBF_SHOW[stat]
    t = pd.DataFrame({"Player": q["name"], "Team": q.team, "Opp": np.where(q.is_home, "vs ", "@ ") + q.opp,
                      "Role": _slot_lab(q), "TOI": q.toi_hat, "Proj": q[f"{stat}_hat"],
                      "Last 10": q[f"l10_{stat}"], "Season": q[f"s_{stat}"],
                      **{f"o{L:g}": q[f"p_{stat}_{L}"] for L in show_lines}})
    t = t.sort_values("Proj", ascending=False)
    cfg = _pct_or_odds(t, [f"o{L:g}" for L in show_lines])
    cfg |= {"Player": st.column_config.TextColumn(pinned=True), "TOI": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Proj": st.column_config.NumberColumn(f"Proj {unit}", format="%.2f", width="small"),
            "Last 10": st.column_config.NumberColumn("Last 10 avg", format="%.2f", width="small"),
            "Season": st.column_config.NumberColumn("Season avg", format="%.2f", width="small"),
            "Team": st.column_config.TextColumn(width="small"), "Opp": st.column_config.TextColumn(width="small")}
    st.dataframe(t, hide_index=True, width="stretch", height=min(ui.fit_height(len(t)), 560), column_config=cfg)
    st.caption(f"Proj = tonight's projected {unit}; oX.5 = chance of going over that line "
               "(switch the sidebar to Fair odds for no-vig prices). Averages are regular-season games before tonight.")
    st.markdown(f"##### What drives a {unit} projection")
    _hbf_drivers(p, stat, s, f"hb_{stat}")


@st.cache_resource(max_entries=1)
def _fo_pairs(mtime: float) -> pd.DataFrame:
    """Every faceoff, winner vs loser, from the play-by-play (fo_pairs_YYYY.parquet), with dates."""
    files = sorted(C.LAKE.glob("fo_pairs_[0-9][0-9][0-9][0-9].parquet"))
    f = pd.concat([pd.read_parquet(x) for x in files], ignore_index=True)
    tg = team_games()[["game_id", "date", "season"]].drop_duplicates("game_id")
    return f.merge(tg, on="game_id", how="left")


def fo_pairs() -> pd.DataFrame | None:
    files = sorted(C.LAKE.glob("fo_pairs_[0-9][0-9][0-9][0-9].parquet"))
    return _fo_pairs(max(f.stat().st_mtime for f in files)) if files else None


@st.cache_data(max_entries=8)
def fo_h2h(day: str, a_ids: tuple, b_ids: tuple) -> pd.DataFrame:
    """Head-to-head draws before `day` for every (a, b) pair: a's wins, total, this-season split, by zone."""
    f = fo_pairs()
    if f is None:
        return pd.DataFrame()
    f = f[f.date < pd.Timestamp(day)]
    A, B = set(a_ids), set(b_ids)
    x = f[(f.winner.isin(A) & f.loser.isin(B)) | (f.winner.isin(B) & f.loser.isin(A))]
    if x.empty:
        return pd.DataFrame(columns=["a", "b", "w", "n", "w_s", "n_s", "last"])
    a = np.where(x.winner.isin(A), x.winner, x.loser)
    b = np.where(x.winner.isin(A), x.loser, x.winner)
    won = np.where(x.winner.isin(A), x.n, 0)
    cur = (x.season == C.CURRENT_SEASON).to_numpy()
    d = pd.DataFrame({"a": a, "b": b, "w": won, "n": x.n.to_numpy(), "w_s": won * cur, "n_s": x.n.to_numpy() * cur,
                      "date": x.date.to_numpy()})
    return d.groupby(["a", "b"]).agg(w=("w", "sum"), n=("n", "sum"), w_s=("w_s", "sum"), n_s=("n_s", "sum"),
                                     last=("date", "max")).reset_index()


def fo_matchups(q: pd.DataFrame, day: str):
    """Likely centre-vs-centre matchups in one game: each side's main takers, their head-to-head
    record (career in the data and this season) next to what their own FO% would expect."""
    games = q.drop_duplicates("game_id")
    glab = {r.game_id: (f"{r.opp} @ {r.team}" if r.is_home else f"{r.team} @ {r.opp}") for r in games.sort_values("game_id").itertuples()}
    if not glab:
        return
    gid = st.selectbox("Game", list(glab), format_func=glab.get, key="fo_h2h_game")
    g = q[q.game_id == gid]
    away, home = glab[gid].split(" @ ")
    ta = g[(g.team == away) & (g.fo_hat >= 3)].sort_values("fo_hat", ascending=False).head(4)
    tb = g[(g.team == home) & (g.fo_hat >= 3)].sort_values("fo_hat", ascending=False).head(4)
    if ta.empty or tb.empty:
        st.info("Not enough projected faceoff takers in this game.")
        return
    h = fo_h2h(day, tuple(int(x) for x in ta.player), tuple(int(x) for x in tb.player))
    h = h.set_index(["a", "b"]) if len(h) else h
    # expected share of draws between a pair: both sides' projected draws, as a weight
    rows = []
    for ra in ta.itertuples():
        for rb in tb.itertuples():
            k = (int(ra.player), int(rb.player))
            w = int(h.loc[k, "w"]) if len(h) and k in h.index else 0
            n = int(h.loc[k, "n"]) if len(h) and k in h.index else 0
            ws = int(h.loc[k, "w_s"]) if len(h) and k in h.index else 0
            ns = int(h.loc[k, "n_s"]) if len(h) and k in h.index else 0
            la = (np.log(ra.fo_pct_own / (1 - ra.fo_pct_own)) - np.log(rb.fo_pct_own / (1 - rb.fo_pct_own)))
            exp = 1 / (1 + np.exp(-la))
            rows.append({"Matchup": f"{ra.name} ({away}) vs {rb.name} ({home})", "a": ra.name, "b": rb.name,
                         "Likely": min(ra.fo_hat, rb.fo_hat), "Record": f"{w}-{n - w}" if n else "—", "H2H %": w / n * 100 if n else np.nan,
                         "Draws": n, "This season": f"{ws}-{ns - ws}" if ns else "—",
                         "Expected %": exp * 100, "Edge": f"{(w / n - exp) * 100:+.1f} pts" if n >= 10 else "",
                         "Last met": pd.Timestamp(h.loc[k, "last"]).strftime("%m/%d/%y") if n else "—"})
    t = pd.DataFrame(rows).sort_values(["Likely", "Draws"], ascending=False)
    # heat-map style grid of H2H win % for the main takers
    st.markdown(f"###### {away} takers (rows) vs {home} takers (columns) · head-to-head win % for the row player")
    grid = t.pivot_table(index="a", columns="b", values="H2H %", aggfunc="first").reindex(index=ta.name, columns=tb.name)
    cnt = t.pivot_table(index="a", columns="b", values="Draws", aggfunc="first").reindex(index=ta.name, columns=tb.name)
    cell = grid.copy().astype(object)
    for i in grid.index:
        for j in grid.columns:
            v, n = grid.loc[i, j], cnt.loc[i, j]
            cell.loc[i, j] = f"{v:.0f}% · {int(n)} draws" if pd.notna(v) and n else "no history"
    cell.index.name = None
    st.dataframe(cell, width="stretch")
    st.markdown("###### Every pairing")
    show_t = t.drop(columns=["a", "b", "Likely"])
    st.dataframe(show_t, hide_index=True, width="stretch", height=min(ui.fit_height(len(show_t)), 600), column_config={
        "Matchup": st.column_config.TextColumn(width="large"),
        "Record": st.column_config.TextColumn("H2H record", help="Row player's wins-losses against this opponent, every game in the data (2018-19 on)"),
        "H2H %": st.column_config.ProgressColumn("H2H win %", format="%.0f%%", min_value=0, max_value=100),
        "Draws": st.column_config.NumberColumn("H2H draws", format="%d"),
        "This season": st.column_config.TextColumn(help="Wins-losses this season"),
        "Expected %": st.column_config.ProgressColumn("Expected from FO%", format="%.0f%%", min_value=0, max_value=100,
                                                     help="What the two players' own (regressed) FO% would expect head to head"),
        "Edge": st.column_config.TextColumn("H2H vs expected", help="Head-to-head win % minus expected, shown at 10+ draws"),
        "Last met": st.column_config.TextColumn(width="small")})
    st.caption("Head-to-head records are context, not part of the projection: across 330,000 draws since 2023 a matchup's "
               "history adds only about a point of FO% beyond each player's own FO%, and small samples swing a lot. "
               "Lean on pairings with plenty of draws.")


def hbf_faceoffs_tab(p: pd.DataFrame, day: str):
    f = hbf_form(tuple(p.player.tolist()), day)
    q = p.join(f, on="player")
    takers = q[q.fo_hat >= 3]
    # ---- each game's draw battle
    st.markdown("##### The draw battle, game by game")
    games = q.drop_duplicates("game_id")
    cols = st.columns(min(3, max(1, len(games))))
    for i, g in enumerate(games.sort_values("game_id").itertuples()):
        away, home = (g.opp, g.team) if g.is_home else (g.team, g.opp)
        rows = ""
        for team in (away, home):
            tq = q[q.team == team]
            fo, fow = tq.fo_hat.sum(), tq.fow_hat.sum()
            rows += (f"<tr><td><b>{team}</b></td><td class=r>{fow:.1f}</td><td class=r>{fo:.1f}</td>"
                     f"<td class=r><b>{fow / fo:.1%}</b></td></tr>" if fo > 0 else "")
        top = takers[takers.game_id == g.game_id].sort_values("fo_hat", ascending=False).head(4)
        tk = " · ".join(f"{r.name.split()[-1]} {r.fo_hat:.0f} ({r.fo_pct_hat:.0%})" for r in top.itertuples())
        cols[i % len(cols)].markdown(
            f'<div class="card"><div class="t"><span>{away} @ {home}</span><span class=note>projected draws</span></div>'
            f'<table><tr><td class=m></td><td class="r m">Won</td><td class="r m">Taken</td><td class="r m">FO%</td></tr>{rows}</table>'
            f'<div class="s" style="margin-top:6px">{html_escape(tk)}</div></div>', unsafe_allow_html=True)
    st.caption("Takers: projected draws (projected FO% against tonight's opposing centres).")
    # ---- takers table
    st.markdown("##### Faceoff takers")
    if len(takers):
        _leaders(takers, "fow", "fow_hat", "projected faceoffs won",
                 lambda r: f"{r.fo_hat:.0f} draws at {r.fo_pct_hat:.1%} · season "
                           + (f"{r.s_fo_pct:.1%}" if pd.notna(r.s_fo_pct) else "—"))
    q2, _ = _hbf_filters(takers if len(takers) else q, "hb_fo", positions=("All", "C", "W"))
    if q2.empty:
        st.info("No faceoff takers match.")
        st.markdown("##### Head-to-head: likely centre matchups")
        fo_matchups(q, day)
        return
    t = pd.DataFrame({"Player": q2["name"], "Team": q2.team, "Opp": np.where(q2.is_home, "vs ", "@ ") + q2.opp,
                      "Role": _slot_lab(q2), "Draws": q2.fo_hat, "L10 taken": q2.l10_fo, "FO%": q2.fo_pct_hat * 100,
                      "Season FO%": q2.s_fo_pct * 100, "Won": q2.fow_hat,
                      **{f"o{L:g} FOW": q2[f"p_fow_{L}"] for L in HBF_SHOW["fow"]}}).sort_values("Draws", ascending=False)
    cfg = _pct_or_odds(t, [c for c in t.columns if c.endswith(" FOW")])
    cfg |= {"Player": st.column_config.TextColumn(pinned=True), "Team": st.column_config.TextColumn(width="small"),
            "Opp": st.column_config.TextColumn(width="small"), "Role": st.column_config.TextColumn(width="small"),
            "Draws": st.column_config.NumberColumn("Proj taken", format="%.1f", width="small"),
            "FO%": st.column_config.NumberColumn("Proj FO%", format="%.1f%%", width="small",
                                                 help="His own FO% (heavily regressed) against tonight's opposing takers, plus home ice"),
            "Season FO%": st.column_config.NumberColumn(format="%.1f%%", width="small", help="This season, 20+ draws"),
            "Won": st.column_config.NumberColumn("Proj won", format="%.1f", width="small"),
            "L10 taken": st.column_config.NumberColumn("Last 10 taken", format="%.1f", width="small"),
            "Role": st.column_config.TextColumn(width="small")}
    st.dataframe(t, hide_index=True, width="stretch", height=min(ui.fit_height(len(t)), 560), column_config=cfg)
    st.caption("Draws taken come from his share of the team's draws and of the draws taken while he is on the ice "
               "(last game counts, so a centre moved to the wing shows up), scaled so each team adds up to the game's "
               "expected draws. Season FO% is shown for reference; the projection regresses it heavily.")
    st.markdown("##### Head-to-head: likely centre matchups")
    fo_matchups(q, day)


def hbf_teams_tab(p: pd.DataFrame, s: dict):
    co = s["coefs"].get("hbf") or {}
    ta = co.get("team_alpha", {})
    tm = p.groupby(["game_id", "team", "opp", "is_home"]).agg(
        hits=("hits_hat", "sum"), blk=("blk_hat", "sum"), fo=("fo_hat", "sum"), fow=("fow_hat", "sum"),
        opp_att=("otpg_att_for", "first"), hits_tkn=("otpg_hits_tkn", "first")).reset_index()
    tm["fo_pct"] = tm.fow / tm.fo
    hl = int(np.floor(tm.hits.median())) + 0.5 if len(tm) else 20.5
    bl = int(np.floor(tm.blk.median())) + 0.5 if len(tm) else 13.5
    tm[f"Hits o{hl:g}"] = hbf.prob_over(tm.hits, ta.get("hits", 0), hl)
    tm[f"Blocks o{bl:g}"] = hbf.prob_over(tm.blk, ta.get("blk", 0), bl)
    t = pd.DataFrame({"Team": tm.team, "Opp": np.where(tm.is_home, "vs ", "@ ") + tm.opp, "Hits": tm.hits,
                      f"Hits o{hl:g}": tm[f"Hits o{hl:g}"], "Blocks": tm.blk, f"Blocks o{bl:g}": tm[f"Blocks o{bl:g}"],
                      "FO won": tm.fow, "FO%": tm.fo_pct * 100, "Opp attempts/gm": tm.opp_att, "Opp hit/gm": tm.hits_tkn})
    t = t.sort_values("Hits", ascending=False)
    cfg = _pct_or_odds(t, [f"Hits o{hl:g}", f"Blocks o{bl:g}"])
    cfg |= {c: st.column_config.NumberColumn(format="%.1f", width="small") for c in ("Hits", "Blocks", "FO won", "Opp attempts/gm", "Opp hit/gm")}
    cfg["FO%"] = st.column_config.NumberColumn(format="%.1f%%", width="small")
    cfg["Opp attempts/gm"] = st.column_config.NumberColumn(format="%.1f", help="Opponent's recent shot attempts per game (drives blocks)")
    cfg["Opp hit/gm"] = st.column_config.NumberColumn(format="%.1f", help="How often the opponent gets hit, per game (drives hits)")
    st.dataframe(t, hide_index=True, width="stretch", height=ui.fit_height(len(t)), column_config=cfg)
    st.caption("Team totals are the sum of the dressed skaters. Over/under chances use a wider spread than "
               "independent players would give: shared game script and the home scorer move a whole team together.")
    # season so far: team per-game rates from the play-by-play
    tt = sorted(C.LAKE.glob(f"hbf_team_{C.CURRENT_SEASON}.parquet"))
    if tt:
        x = pd.read_parquet(tt[0]).merge(team_games()[["game_id", "team", "game_type"]], on=["game_id", "team"], how="left")
        x = x[x.game_type == 2]
        g = x.groupby("team").agg(GP=("game_id", "size"), Hits=("hits", "mean"), Hit=("hits_tkn", "mean"),
                                  Blocks=("blk", "mean"), Att=("att_ag", "mean"), fow=("fo_w", "sum"), fo=("fo", "sum")).reset_index()
        g["FO%"] = g.fow / g.fo * 100
        g["Block %"] = g.Blocks / g.Att * 100
        playing = set(p.team)
        st.markdown("##### This season, per game")
        only = st.toggle("Only tonight's teams", value=True, key="hb_tm_only")
        g = g[g.team.isin(playing)] if only else g
        g = g.assign(GP=g.GP.astype(int))
        st.dataframe(g.drop(columns=["fow", "fo"]).rename(columns={"team": "Team", "Hit": "Hits taken", "Att": "Attempts against"})
                     .sort_values("Hits", ascending=False), hide_index=True, width="stretch",
                     height=min(ui.fit_height(len(g)), 560),
                     column_config={**{c: st.column_config.NumberColumn(format="%.1f") for c in ("Hits", "Hits taken", "Blocks", "Attempts against")},
                                    "FO%": st.column_config.NumberColumn(format="%.1f%%"),
                                    "Block %": st.column_config.NumberColumn(format="%.1f%%",
                                                                             help="Share of opponent shot attempts this team blocks")})


def hbf_accuracy_tab():
    R = hbf_review()
    if R is None:
        st.info("The accuracy report runs locally (python -m research.hbf_check).")
        return
    summ = pd.DataFrame(R["summary"])
    reg = summ[summ.games == "regular season"]
    nice = {"hits": "Hits", "blk": "Blocked shots", "fo": "Faceoffs taken", "fow": "Faceoffs won"}
    cols = st.columns(4)
    for c, k in zip(cols, nice):
        lab = hbf.LABELS[k] + (" (centres)" if k in ("fo", "fow") else "")
        r = reg[reg.stat == lab].set_index("method")
        c.metric(nice[k], f"r = {r.loc['model', 'r']:.2f}",
                 f"{(1 - r.loc['model', 'deviance'] / r.loc['season-to-date', 'deviance']) * 100:.0f}% less error than season-to-date",
                 delta_color="off", delta_arrow="off", border=True)
    st.caption("Walk-forward 2023-26: every game projected by a model fitted on earlier seasons only, with the lines "
               "from the player's previous game. r = correlation with the actual count in one game; error = Poisson "
               "deviance. One game is mostly luck for hits and blocks, so r ≈ 0.5 is near the ceiling.")
    k = st.segmented_control("Stat", list(nice), format_func=nice.get, default="hits", key="hb_acc_stat") or "hits"
    c1, c2 = st.columns(2)
    cal = pd.DataFrame(R["calib"])
    rows = [{"line": f"over {r.line}", "predicted": pp, "actual": aa}
            for r in cal[cal.stat == k].itertuples() for pp, aa in zip(r.dec_pred, r.dec_act)]
    cd = pd.DataFrame(rows)
    diag = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="x:Q")
    pts = alt.Chart(cd).mark_line(point=alt.OverlayMarkDef(size=50, filled=True), strokeWidth=2).encode(
        x=alt.X("predicted:Q", title="Predicted chance (decile average)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("actual:Q", title="How often it happened", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("line:N", title=None, scale=alt.Scale(scheme="blues"), legend=alt.Legend(orient="top")),
        tooltip=["line", alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%")])
    c1.markdown("**Are the over-line chances honest?**")
    c1.altair_chart((diag + pts).properties(height=320), width="stretch")
    de = pd.DataFrame(R["deciles"])
    de = de[de.stat == k].assign(d=lambda x: x.decile + 1).melt(id_vars=["d"], value_vars=["pred", "actual"], var_name="s") \
        .replace({"pred": "Projected", "actual": "Actual"})
    ln = alt.Chart(de).mark_line(point=alt.OverlayMarkDef(size=50, filled=True), strokeWidth=2).encode(
        x=alt.X("d:O", title="Projection decile (low → high)"), y=alt.Y("value:Q", title="Average per game"),
        color=alt.Color("s:N", title=None, scale=alt.Scale(domain=["Projected", "Actual"], range=[PROJ, ACT]), legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("d:O", title="decile"), "s", alt.Tooltip("value:Q", format=".2f")])
    c2.markdown("**Low vs high projections**")
    c2.altair_chart(ln.properties(height=320), width="stretch")
    ro = pd.DataFrame(R["roles"])
    ro = ro[ro.stat == k][["role", "ratio", "n"]].rename(columns={"role": "Role", "ratio": "Projected ÷ actual", "n": "Player-games"})
    rt = ro.set_index("Role").T.astype(object)
    rt.loc["Projected ÷ actual"] = [f"{v:.2f}" for v in ro["Projected ÷ actual"]]
    rt.loc["Player-games"] = [f"{int(v):,}" for v in ro["Player-games"]]
    st.dataframe(rt, width="stretch")
    st.caption("Projected ÷ actual by role (position + line slot): 1.00 = right on; within ±0.03 is noise-level.")


def page_hbf():
    s = state() or no_state()
    day = pick_day(s)
    odds_toggle()
    ui.header(f"Hits, blocks & faceoffs · {pd.Timestamp(day):%b %d}", kicker="Today",
              sub="Tonight's physical and faceoff projections, the drivers behind them, team totals and track record",
              meta=ui.fresh(s["built_at"]))
    p = projections(day)
    if p.empty or "hits_hat" not in p:
        st.info("Nothing to project for this date.")
        return
    tabs = st.tabs(["Faceoffs", "Hits", "Blocked shots", "Teams", "Accuracy"])
    with tabs[0]:
        hbf_faceoffs_tab(p, day)
    with tabs[1]:
        hbf_player_tab(p, s, "hits", day)
    with tabs[2]:
        hbf_player_tab(p, s, "blk", day)
    with tabs[3]:
        hbf_teams_tab(p, s)
    with tabs[4]:
        hbf_accuracy_tab()


# ---------------------------------------------------------------- Goalies (the goalie tool's pages, embedded)

import goalie_app as GA   # noqa: E402  (imported here: EMBEDDED mode, its module code renders nothing)

GA.state, GA.saves = state, saves_state   # one shared copy of each refresh file, not two


def _goalie_page(fn):
    def run():
        GA.setup_css()
        fn()
    run.__name__ = f"goalies_{fn.__name__}"
    return run


_start = os.environ.get("APP_PAGE", "slate")  # headless tests pick the page to open
SECTIONS = {"Today": [("slate", page_slate, "Slate", ":material/calendar_today:"), ("game", page_game, "Game", ":material/sports_hockey:"),
                       ("lines", page_lines, "Lines & goalies", ":material/format_list_numbered:"),
                       ("player", page_player, "Player", ":material/person:"),
                       ("physical", page_hbf, "Hits, blocks & faceoffs", ":material/sports_kabaddi:")],
            "Goalies": [("goalies", _goalie_page(GA.page_tonight), "Tonight's goalies", ":material/shield:"),
                        ("goalie-matchup", _goalie_page(GA.page_matchup), "Matchup", ":material/compare_arrows:"),
                        ("goalie", _goalie_page(GA.page_goalie), "Goalie profile", ":material/badge:"),
                        ("goalie-teams", _goalie_page(GA.page_teams), "Team profile", ":material/groups:"),
                        ("goalie-league", _goalie_page(GA.page_league), "League", ":material/leaderboard:"),
                        ("goalie-pins", _goalie_page(GA.page_overrides), "Pins & scenarios", ":material/push_pin:")],
            "Research": [("history", page_history, "History", ":material/history:"), ("trends", page_trends, "Trends", ":material/trending_up:"),
                         ("model", page_model, "How it works", ":material/info:"),
                         ("goalie-model", _goalie_page(GA.page_model), "How saves work", ":material/info:")],
            "Betting": [("edges", page_edges, "Edges", ":material/paid:"), ("results", page_results, "Results", ":material/leaderboard:")]}
PAGES = [(k, f, t) for sec in SECTIONS.values() for k, f, t, _ in sec]
_PAGE_OBJ = {k: st.Page(f, title=t, icon=ic, url_path=k, default=_start == k)
             for items in SECTIONS.values() for k, f, t, ic in items}
GA.PAGE_OBJ.update({"tonight": _PAGE_OBJ["goalies"], "matchup": _PAGE_OBJ["goalie-matchup"], "goalie": _PAGE_OBJ["goalie"],
                    "teams": _PAGE_OBJ["goalie-teams"], "league": _PAGE_OBJ["goalie-league"],
                    "overrides": _PAGE_OBJ["goalie-pins"], "model": _PAGE_OBJ["goalie-model"]})
st.navigation({sec: [_PAGE_OBJ[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
