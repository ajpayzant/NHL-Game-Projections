"""NHL Goalie Projections — a goalie-only companion to app.py.

    run_goalie_app.bat     # http://localhost:8675

Pages: Tonight · Matchup · Overrides (slate) · Goalie · Teams · League (research) · How it works.

Reads the same refresh output as the skater tool (data/live/state.pkl, data/saves/models/live.pkl),
the same Daily Faceoff reads and the same override store, so a starter pinned here is pinned in
the skater tool and the other way round. Saves are the saves model's, re-simulated here when a
lineup, a scenario or an adjustment changes what the goalie faces (goalie_engine.py).
"""
from __future__ import annotations

import json
import os
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import cloud
import config as C
import goalie_engine as E
import live
import store
from saves import live as saves_live

# EMBEDDED: imported by app.py, whose navigation shows these pages in its Goalies section. Then this
# module must not set the page config, sync, register its chart theme globally or run its own navigation.
EMBEDDED = __name__ != "__main__"
if not EMBEDDED:
    st.set_page_config(page_title="NHL Goalie Projections", page_icon="🥅", layout="wide",
                       initial_sidebar_state="expanded")

# Reference palette (dataviz skill, palette.md): slots 1-3 validate all-pairs in light and dark.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c9ced6"
RULE, RULE2 = "#8a8984", "#9a9993"   # reference lines on charts: visible in light and dark mode

CSS = """
<style>
:root { --blue:#257de0; }   /* --ink, --ink2, --line, --card come from ui.py (light / dark) */
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px; }
h1 { font-size: 1.8rem !important; font-weight: 700 !important; letter-spacing: -.01em; margin-bottom: 0 !important; padding-bottom: .2rem !important; }
.sub { color: var(--ink2); font-size: .92rem; margin: 0 0 1rem 0; }
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap:.6rem; margin:.3rem 0 1rem 0; }
.ctitle { font-size:.95rem; font-weight:600; color:var(--ink); line-height:1.3; margin:.5rem 0 .35rem; }
.ctitle span { display:block; font-size:.78rem; font-weight:400; color:var(--ink2); }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:.65rem .9rem; }
.kpi[title] { cursor:help; }
.kpi .l .q { opacity:.55; font-size:.7rem; }
.kpi .l { color:var(--ink2); font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; }
.kpi .v { font-size:1.5rem; font-weight:650; color:var(--ink); line-height:1.25; font-variant-numeric: tabular-nums; }
.kpi .s { color:var(--ink2); font-size:.77rem; }
.gcard { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem .6rem 1rem; margin-bottom:.35rem; }
.ghead { display:flex; justify-content:space-between; align-items:baseline; border-bottom:1px solid var(--line); padding-bottom:.4rem; margin-bottom:.4rem; }
.ghead .t { font-weight:650; font-size:1.02rem; color:var(--ink); }
.ghead .m { color:var(--ink2); font-size:.8rem; }
.side { display:flex; gap:.75rem; align-items:center; padding:.35rem 0; }
.side img { width:50px; height:50px; border-radius:50%; background:var(--surf); object-fit:cover; border:1px solid var(--line); flex:0 0 auto; }
.side .who { flex: 1 1 auto; min-width:0; }
.side .nm { font-weight:600; color:var(--ink); font-size:.96rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.side .meta { color:var(--ink2); font-size:.77rem; }
.side .num { text-align:right; min-width:120px; }
.side .num .big { font-size:1.35rem; font-weight:650; color:var(--ink); line-height:1.1; font-variant-numeric: tabular-nums; }
.side .num .rng { color:var(--ink2); font-size:.75rem; }
.badge { display:inline-block; padding:.05rem .45rem; border-radius:999px; font-size:.7rem; font-weight:600; border:1px solid transparent; margin-left:.3rem; vertical-align:1px; }
.b-conf { background:#e7f6ea; color:#006c10; border-color:#bfe5c6; }
.b-like { background:#eaf3fd; color:#1b64be; border-color:#c6dcf7; }
.b-unc { background:#fff4dc; color:#8a5a00; border-color:#f6dca0; }
.b-ovr { background:#efeafd; color:#4b33b5; border-color:#d5ccf6; }
.b-mod { background:var(--grey-bg); color:var(--ink2); border-color:var(--line); }
.b-adj { background:#fdece4; color:#a8461a; border-color:#f6cfbd; }
.bar { position:relative; height:8px; background:var(--surf); border-radius:4px; margin:.3rem 0 .1rem 0; }
.bar .rng { position:absolute; top:0; height:8px; background:var(--tint); border-radius:4px; }
.bar .mu { position:absolute; top:-3px; width:3px; height:14px; background:var(--blue); border-radius:2px; }
.pbar { height:4px; background:var(--surf); border-radius:2px; margin-top:.25rem; overflow:hidden; max-width:220px; }
.pbar > div { height:4px; background:var(--blue); }
.hero { display:flex; gap:1.1rem; align-items:center; background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1rem 1.2rem; margin:.3rem 0 1rem 0; }
.hero img { width:92px; height:92px; border-radius:50%; background:var(--surf); border:1px solid var(--line); object-fit:cover; }
.hero .nm { font-size:1.5rem; font-weight:700; color:var(--ink); line-height:1.15; }
.hero .meta { color:var(--ink2); font-size:.88rem; margin-top:.15rem; }
.hero .tonight { margin-left:auto; text-align:right; padding-left:1rem; border-left:1px solid var(--line); }
.hero .tonight .big { font-size:2rem; font-weight:700; color:var(--ink); line-height:1.1; font-variant-numeric: tabular-nums; }
.note { color:var(--ink2); font-size:.82rem; margin:.2rem 0 .6rem 0; }
div[data-testid="stMetric"] { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:.5rem .8rem; }
div[data-testid="stMetricLabel"] p { color:var(--ink2); font-size:.76rem; }
:root.st-dark .b-conf { background:#14301f; color:#7fd39a; border-color:#24503a; }
:root.st-dark .b-like { background:#1b2a3d; color:#8fbdf3; border-color:#2a4060; }
:root.st-dark .b-unc { background:#36290f; color:#f0c46f; border-color:#5a4520; }
:root.st-dark .b-ovr { background:#2a2347; color:#b9a9f5; border-color:#40366a; }
:root.st-dark .b-adj { background:#3a2116; color:#f2a27c; border-color:#5c3424; }
:root.st-dark .bar .rng { background:rgba(90,159,240,.35); }
</style>
"""
if EMBEDDED:
    CSS = chr(10).join(l for l in CSS.splitlines() if not l.startswith((".block-container", "h1 ")))


def setup_css():
    st.markdown(CSS, unsafe_allow_html=True)


if not EMBEDDED:
    setup_css()


@alt.theme.register("goalie", enable=not EMBEDDED)
def _alt_theme():
    return alt.theme.ThemeConfig({"config": {
        "font": "system-ui, -apple-system, 'Segoe UI', sans-serif", "view": {"stroke": None},
        "axis": {"labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": 500},   # colours follow light / dark
        "legend": {"orient": "top", "labelFontSize": 11},
        "title": {"fontSize": 13, "fontWeight": 600, "anchor": "start"},
        "bar": {"cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4}, "line": {"strokeWidth": 2}}})


@st.cache_data(ttl=600, show_spinner="Loading the latest projections...")
def _sync() -> str | None:
    return cloud.sync()


if not EMBEDDED:
    _sync()



def chart(ch, title: str, height: int, where=st):
    """An Altair chart with its title as text above it: Vega titles never wrap, so long ones were
    cut off in narrow columns. 'Main · note' renders the note smaller and grey."""
    main, _, note = title.partition(" · ")
    where.markdown(f'<div class="ctitle">{_esc(main)}{f"<span>{_esc(note)}</span>" if note else ""}</div>',
                   unsafe_allow_html=True)
    where.altair_chart(ch.properties(height=height), width="stretch")

# ================================================================ data (one shared copy each; capped caches)

@st.cache_resource(max_entries=1)
def _state(mtime: float) -> dict | None:
    return live.load_state()


def state() -> dict | None:
    p = live.LIVE / "state.pkl"
    return _state(p.stat().st_mtime) if p.exists() else None


@st.cache_resource(max_entries=1)
def _saves(mtime: float) -> dict | None:
    return saves_live.load_state()


def saves() -> dict | None:
    p = saves_live.STATE
    return _saves(p.stat().st_mtime) if p.exists() else None


@st.cache_resource(max_entries=1)
def _gg(path: str, mtime: float) -> pd.DataFrame:
    g = pd.read_parquet(path)
    g["date"] = pd.to_datetime(g.date)
    for c in ("team", "opp", "name"):
        g[c] = g[c].astype(str)
    g = g[g.toi > 0].copy()
    g["starter"] = g.starter.astype(bool)
    g["sv_pct"] = g.saves / g.shots_against.where(g.shots_against > 0)
    if "xg_on_faced" in g:
        g["gsax"] = g.xg_on_faced - g.pbp_ga
    return g


def gg() -> pd.DataFrame:
    """Every goalie appearance since 2021-22 (the saves lake locally, a slim copy on the cloud)."""
    for p in (C.DATA / "saves" / "lake" / "goalies.parquet", C.DATA / "saves" / "goalie_games_app.parquet"):
        if p.exists():
            return _gg(str(p), p.stat().st_mtime)
    return pd.DataFrame()


@st.cache_resource(max_entries=1)
def _tg(path: str, mtime: float) -> pd.DataFrame:
    t = pd.read_parquet(path)
    t["date"] = pd.to_datetime(t.date)
    for c in ("team", "opp"):
        t[c] = t[c].astype(str)
    return t


def tg() -> pd.DataFrame:
    p = C.LAKE / "team_games.parquet"
    return _tg(str(p), p.stat().st_mtime) if p.exists() else pd.DataFrame()


BT_COLS = ["game_id", "season", "game_type", "date", "team", "opp", "goalie", "name", "saves", "shots_against",
           "goals_against", "goalies_used", "m_mean", "m_p10", "m_p90", "m_shots_faced", "m_pull_rate"]


@st.cache_resource(max_entries=1)
def _bt(paths: tuple, mtime: float) -> pd.DataFrame:
    b = pd.concat([pd.read_parquet(p, columns=BT_COLS) for p in paths])
    b["date"] = pd.to_datetime(b.date)
    return b


def backtest() -> pd.DataFrame:
    local = tuple(str(p) for p in sorted((C.DATA / "saves" / "backtest").glob("preds_*.parquet")))
    if local:
        return _bt(local, max(os.path.getmtime(p) for p in local))
    p = C.DATA / "saves" / "saves_backtest_app.parquet"
    return _bt((str(p),), p.stat().st_mtime) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=900, show_spinner="Reading Daily Faceoff lines and starters...", max_entries=16)
def _dfo_deployments(day: str, built_at: str, slot: int) -> dict:
    return live.deployments(state(), day, use_dfo=True, log=False, overrides=False)


def _slot(day: str) -> int:
    now = pd.Timestamp.now(tz="UTC")
    g = state()["games"]
    start = pd.to_datetime(g[g.date == day].start_utc, utc=True)
    near = ((start - now).dt.total_seconds().between(-15 * 60, 90 * 60)).any()
    step = 300 if near else 900
    return int(now.timestamp() // step) * step


def deployments(day: str) -> dict:
    """Override > Daily Faceoff > last game, exactly as the skater tool resolves it."""
    s = state()
    deps = json.loads(json.dumps(_dfo_deployments(day, s["built_at"], _slot(day)), default=str))
    deps = {t: {**d, "skaters": {int(k): v for k, v in d["skaters"].items()}} for t, d in deps.items()}
    for k, v in live.load_overrides().items():
        d, t = k.split(":")
        if d == day and t in deps:
            deps[t] = {**live.apply_override(deps[t], live._from_json(v)), "dfo": deps[t].get("dfo")}
    for d in deps.values():
        for k in ("goalie", "backup"):
            d[k] = int(d[k]) if d.get(k) not in (None, "None") else None
    return deps


def adjustments(day: str) -> dict[str, E.Adjust]:
    out = {}
    for k, v in live.load_goalie_adjustments().items():
        d, t = k.split(":")
        if d == day:
            out[t] = E.Adjust(**{f: v[f] for f in E.Adjust.__dataclass_fields__ if f in v})
    return out


def roster_info() -> dict[int, dict]:
    """Goalie id -> name, team, number, headshot, catches, birth (today's rosters)."""
    out = {}
    for t, r in (state() or {}).get("rosters", {}).items():
        for p in r[r.pos == "G"].itertuples():
            out[int(p.player)] = {"name": p.name, "team": t, "number": p.number, "headshot": getattr(p, "headshot", None),
                                  "shoots": getattr(p, "shoots", None), "birth": getattr(p, "birth", None)}
    return out


def names() -> dict:
    S = saves()
    nm = dict(S["names"]) if S else {}
    nm.update({k: v["name"] for k, v in roster_info().items()})
    return nm


def _int_keys(d: dict) -> dict:
    return {int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k: v for k, v in d.items()}


@st.cache_data(show_spinner="Projecting the opposing skaters' shots...", max_entries=32)
def _skater_shots(day: str, built_at: str, deps_key: str) -> pd.DataFrame:
    return E.skater_shots(state(), day, json.loads(deps_key, object_hook=_int_keys))


def skater_shots(day: str, deps: dict) -> pd.DataFrame:
    return _skater_shots(day, state()["built_at"], json.dumps(deps, sort_keys=True, default=str))


@st.cache_data(show_spinner=False, max_entries=800)
def _project(built_at: str, mu: float, xg: float, goalie: int, backup: int | None, adj_json: str, seed: int,
             base_json: str | None = None) -> dict:
    return E.project(saves(), mu, xg, goalie, backup, E.Adjust(**json.loads(adj_json)), seed=seed,
                     base=json.loads(base_json) if base_json else None)


def adj_json(a: E.Adjust | None) -> str:
    a = a or E.Adjust()
    return json.dumps({f: getattr(a, f) for f in E.Adjust.__dataclass_fields__}, sort_keys=True)


def project(mu, xg, goalie, backup, adj: E.Adjust | None, seed: int, base: dict | None = None) -> dict:
    """base: the team-game's shot-process baseline (E.process_base), needed when the adjustment
    changes attempts / blocks / misses."""
    return _project(saves()["built_at"], round(float(mu), 3), round(float(xg), 5), int(goalie),
                    int(backup) if backup is not None else None, adj_json(adj), int(seed),
                    json.dumps({k: round(v, 5) for k, v in base.items()}, sort_keys=True) if base else None)


# ================================================================ formatting helpers

def american(p: float) -> str:
    if not (0 < p < 1):
        return "—"
    return f"{-100 * p / (1 - p):+.0f}" if p >= 0.5 else f"+{100 * (1 - p) / p:.0f}"


def fair_line(pmf) -> float:
    pmf = np.asarray(pmf)
    lines = np.arange(9.5, 45.5)
    p = np.array([E.prob_over(pmf, l) for l in lines])
    return float(lines[int(np.argmin(np.abs(p - 0.5)))])


BADGE = {"Confirmed": ("b-conf", "Confirmed"), "Likely": ("b-like", "Likely"), "Expected": ("b-like", "Expected"),
         "Unconfirmed": ("b-unc", "Unconfirmed"), "Override": ("b-ovr", "Pinned"), "DFO lines": ("b-unc", "DFO lines")}


def badge(status: str) -> str:
    cls, lab = BADGE.get(status or "", ("b-mod", "Model"))
    return f'<span class="badge {cls}">{lab}</span>'


def status_text(status: str) -> str:
    return BADGE.get(status or "", (None, "Model"))[1]


def local_time(ts) -> str:
    try:
        t = pd.Timestamp(ts)
    except Exception:
        return ""
    if pd.isna(t):
        return ""
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert("America/New_York").strftime("%I:%M %p ET").lstrip("0")


HELP: dict[str, str] = {
    # ---- projection columns
    "Start %": "Chance he starts tonight. Starts from the starter model (rest, back-to-backs, recent usage, who started "
               "last game), then moved by Daily Faceoff's report (Confirmed/Likely near 100%) or set to 100% by a pin.",
    "Backup %": "Chance the second goalie starts instead.",
    "Status": "Daily Faceoff's report on the starter: Confirmed, Likely, Unconfirmed, or Model (no report yet, starter "
              "model only). Pinned = a manual override.",
    "Saves": "Projected (mean) saves IF he starts. Books void saves props when he doesn't start, so the start chance is "
             "not baked in. Includes the chance he's pulled early, which lowers the mean.",
    "10th": "10th percentile of saves: he makes fewer than this about 1 start in 10. With the 90th it's the 80% range.",
    "90th": "90th percentile of saves: he makes more than this about 1 start in 10.",
    "Fair line": "The saves line closest to a 50/50 over/under under this projection (a .5 line).",
    "Shots faced": "Shots on goal he's expected to face himself. Lower than the team's total when there's a chance he's "
                   "pulled and the backup faces the rest.",
    "Team SA": "Shots on goal the team is expected to allow in the whole game (both goalies): the team shots model "
               "blended 50/50 with the opposing skaters' projected shots under tonight's lineup.",
    "GA": "Goals against: expected goals he allows (projection) or goals allowed (history).",
    "SV%": "Save percentage: saves ÷ shots on goal. In projections, his expected save % tonight from his talent and the "
           "expected quality (xG) of the shots he'll face.",
    "Pull %": "Chance he's pulled before the end of the game (usually after allowing several goals), so the backup faces "
              "the rest. It's in the Saves mean already: a pull ends his saves early. 'No pull risk' in Scenarios "
              "removes it.",
    "Backup": "The other goalie most likely to start / to relieve him if he's pulled.",
    "Scenario": "A saved scenario (Matchup → Scenarios) is applied to this projection.",
    "Line": "A saves line (or a forward line / defence pair number in the lineup editor).",
    "Over": "Chance he goes over the line (more saves than the line).",
    "Under": "Chance he stays under the line.",
    "Fair over": "No-margin American odds for the over at this projection (not a price from any book).",
    "Fair under": "No-margin American odds for the under at this projection.",
    "vs model": "Change in projected saves against the unadjusted model.",
    "Model": "The model's chance of going over this line tonight.",
    # ---- history
    "GP": "Games played.", "Games": "Games.", "Starts": "Games he started.",
    "Relief": "Games he entered in relief (did not start).",
    "Share": "His share of the team's starts this season.",
    "Last start": "Date of his most recent start.",
    "SA": "Shots on goal against.", "SV": "Saves.", "SF": "Shots on goal for.",
    "SA/gm": "Shots on goal faced per game.", "SV/gm": "Saves per game.", "GA/gm": "Goals allowed per game.",
    "W": "Wins.", "Dec": "Decision: W win, L loss, O overtime/shootout loss.",
    "TOI": "Time on ice, minutes.", "Role": "Started the game, or came on in relief.",
    "GSAx": "Goals saved above expected: the expected goals (xG) of the shots he faced minus the goals he allowed. "
            "Positive = he stopped more than an average goalie would have on those shots.",
    "GSAx/60": "Goals saved above expected per 60 minutes, so goalies with different workloads compare.",
    "Quality starts %": "Share of his starts with a save % of .900 or better.",
    "Last 5 starts SV%": "Save % over his last five starts: a short form read, noisy.",
    "Date": "Game date.", "Opp": "Opponent (vs = home, @ = road).", "Opponent": "The opposing team.",
    "Rink": "Home team (whose rink).", "Team": "Team.", "team": "Team.", "Goalie": "Goalie.", "#": "Sweater number.",
    "Tonight": "Tonight's projection, if he starts.",
    "Last 5": "Share of his last 5 starts that went over the line.",
    "Last 10": "Share of his last 10 starts that went over the line (or his last 10 starts).",
    "Last 20": "Share of his last 20 starts that went over the line.",
    "This season": "This season's starts.", "Career": "All starts in the data (2010-11 on).",
    "NHL roster list": "Whether he's on the NHL's current roster list. Unlisted goalies (IR or AHL) get no start chance "
                       "unless Daily Faceoff or a pin names him.",
    # ---- opponents / team effects
    "Shots vs": "Average shots on goal starters faced against this team.",
    "Shots +/-": "Shots faced vs this team minus those same goalies' own season average: the opponent's effect, with the "
                 "goalie's usual workload removed.",
    "Saves vs": "Average saves starters made against this team.",
    "Saves +/-": "Saves vs this team minus those same goalies' own season average. Positive = this team gives goalies "
                 "more saves than usual.",
    "GA vs": "Average goals starters allowed against this team.",
    "GA +/-": "Goals allowed vs this team minus those goalies' own season average.",
    "SV% vs": "Save % starters posted against this team.",
    "SV% +/-": "Save % vs this team minus those goalies' own season save %. Negative = this team finishes better than "
               "average.",
    "SV vs his avg": "His saves against this team minus his own season average.",
    "Opp effect, all goalies": "Saves +/- for every starter against that team since last season: how much this "
                               "opponent typically moves a goalie's saves.",
    "CF": "Shot attempts for (Corsi): shots on goal + missed + blocked, per game.",
    "CA": "Shot attempts against (Corsi) per game.",
    "xGF": "Expected goals for per game: the summed scoring chance of every unblocked shot (location, type, rebound...).",
    "xGA": "Expected goals against per game.",
    "GF": "Goals for per game.",
    "Driver": "What drives the goalie's workload: own defence vs the opponent's offence.",
    # ---- model page
    "MAE": "Mean absolute error of projected saves (actual − projected, ignoring sign), walk-forward.",
    "Bias": "Average of actual − projected saves. Near zero = not projecting too high or too low overall.",
    "Inside": "Share of starts whose saves fell inside the projected 10th–90th range (target about 80%).",
    "Accuracy": "Share of team-games where the model's most likely starter did start (model alone, before Daily Faceoff).",
    "Pick": "Average probability the model gave its pick. Close to Accuracy = well calibrated.",
    # ---- lineup editor
    "dressed": "In tonight's lineup. Untick to scratch, tick to dress a player from the roster.",
    "pp": "Power-play unit (1 or 2; 0 = not on the PP). PP1 gets most of the PP time and shots.",
    "pk": "Penalty-kill unit (1 or 2; 0 = doesn't kill penalties).",
    "toi": "Override his total minutes. His EV / PP / PK time scales to hit it, and teammates' EV time adjusts. "
           "Blank = the model decides.",
    "proj_toi": "Projected minutes under the lineup as it's saved now.",
    "sog": "His projected shots on goal under the saved lineup. The team's total drives shots at the other net.",
    "line": "Forward line (1-4) or defence pair (1-3; 4 = a 7th defenceman).",
}
HELP_PATTERNS = [
    (r"(.+) allows \(recent\)|(.+) allows$", "What {t}'s defence allows per 60 (long half-life: recent ~20 games, last "
                                             "season carried in, shrunk toward the league)."),
    (r"(.+) generates \(recent\)|(.+) generates$", "What {t}'s offence generates per 60, same weighting."),
    (r"Slate avg allows", "Average of every team on tonight's slate (defence side), for reference."),
    (r"Slate avg generates", "Average of every team on tonight's slate (offence side)."),
    (r"(.+) goals$", "Goals {t} scored in that meeting."),
    (r"(.+) SOG$", "Shots on goal {t} had in that meeting."),
    (r"(Career|Last 10|This season|Last 5|Last 20) \((\d+)\)", "His {t} split ({n} games)."),
    (r"Over (\d+(\.\d+)?)$", "Chance he goes over {t} saves under this scenario."),
]


def help_for(c) -> str | None:
    c = str(c)
    if c in HELP:
        return HELP[c]
    for pat, txt in HELP_PATTERNS:
        m = re.fullmatch(pat, c)
        if m:
            g = [x for x in m.groups() if x]
            return txt.format(t=g[0] if g else "", n=g[1] if len(g) > 1 else "")
    return None


KPI_HELP = {
    "Shots on goal": "Expected shots on goal at this net, whole game: team shots model blended 50/50 with the opposing "
                     "skaters' projected shots under tonight's lineup.",
    "xG per shot": "Expected goals per shot on goal he faces (shot quality). Higher = harder shots, lower save %.",
    "Rest": "Days since each team's last game (B2B = second night of a back-to-back).",
    "Rink count bias": "How many more (+) or fewer (−) shots this rink's scorers record per game than average. Shot "
                       "counting varies by building; the model corrects for it.",
    "Implied SOG": "Attempts × (1 − block share) × (1 − miss share): the shot-process view of shots on goal per 60.",
    "Miss the net": "Share of unblocked attempts that miss the net.",
    "Saves MAE": HELP["MAE"], "Bias": HELP["Bias"], "Inside 80% range": HELP["Inside"],
    "Pick accuracy": HELP["Accuracy"],
}


def _esc(t: str) -> str:
    return t.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def kpis(items: list[tuple]):
    """Stat cards: (label, value, sub[, help]). Help (or KPI_HELP / HELP by label) shows on hover."""
    cards = []
    for it in items:
        l, v, s_ = it[:3]
        h = it[3] if len(it) > 3 else KPI_HELP.get(l) or help_for(l)
        if h is None and str(l).endswith(" attempts"):
            h = "Opponent shot attempts per 60 (shots on goal + missed + blocked) at this net, blend of what the team allows and the opponent generates."
        if h is None and str(l).endswith(" blocks"):
            h = "Share of opponent attempts this team blocks before they reach the net."
        tip = f' title="{_esc(h)}"' if h else ""
        mark = ' <span class="q">ⓘ</span>' if h else ""
        cards.append(f'<div class="kpi"{tip}><div class="l">{l}{mark}</div><div class="v">{v}</div><div class="s">{s_}</div></div>')
    html = "".join(cards)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def header(title: str, sub: str = ""):
    if EMBEDDED:
        import ui
        S = saves()
        ui.header(title, sub=sub, kicker="Goalies", meta=ui.fresh(S["built_at"]) if S else "")
        return
    st.title(title)
    if sub:
        st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


def note(text: str):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def season_label(y: int) -> str:
    return f"{y}-{str(y + 1)[2:]}"


BLANK = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 10 10'>"
         "<rect width='10' height='10' fill='%23eef1f5'/></svg>")


def headshot(gid: int) -> str:
    h = roster_info().get(int(gid), {}).get("headshot")
    return h if isinstance(h, str) and h.startswith("http") else BLANK


NUM = st.column_config.NumberColumn


def table(df: pd.DataFrame, column_config: dict | None = None, **kw):
    """st.dataframe with a hover definition (HELP) on every column header that has one."""
    cfg = dict(column_config or {})
    cols = list(df.columns) + ([df.index.name] if df.index.name and not kw.get("hide_index") else [])
    for c in cols:
        h = help_for(c)
        if not h:
            if os.environ.get("HELP_AUDIT"):
                with open("research/_help_missing.txt", "a", encoding="utf-8") as f:
                    f.write(str(c) + "\n")
            continue
        cur = cfg.get(c)
        if cur is None and c in cfg:          # explicitly hidden
            continue
        cur = dict(cur) if isinstance(cur, dict) else ({"label": cur} if isinstance(cur, str) else {})
        if not cur.get("help"):
            cur["help"] = h
        cfg[c] = cur
    return st.dataframe(df, column_config=cfg, **kw)


def pct_col(label=None, help=None):
    return st.column_config.ProgressColumn(label, format="%d%%", min_value=0, max_value=100, help=help)


# ================================================================ slate assembly

def team_rows(day: str, deps: dict, adj: dict[str, E.Adjust]) -> list[dict]:
    """One dict per team playing on `day`: candidates with start chances, shots faced under
    tonight's lineups, and each candidate's saves projection (with any saved scenario)."""
    S, s = saves(), state()
    games = s["games"][s["games"].date == day]
    if games.empty or S is None:
        return []
    probs = E.starters(S, day, deps)
    sk = skater_shots(day, deps)
    sog_by = sk.groupby(["game_id", "team"]).sog_hat.sum() if len(sk) else pd.Series(dtype=float)
    nm = names()
    out = []
    for g in games.itertuples():
        for team, opp, home in ((g.away, g.home, False), (g.home, g.away, True)):
            if S["slate"][(S["slate"].game_id == g.game_id) & (S["slate"].team == team)].empty:
                continue
            ctx = E.context(S, int(g.game_id), team)
            opp_sog = sog_by.get((g.game_id, opp)) if len(sog_by) else None
            sf = E.shots_faced(S, int(g.game_id), team, float(opp_sog) if opp_sog else None)
            c = probs[(probs.game_id == g.game_id) & (probs.team == team)].sort_values("p", ascending=False)
            a = adj.get(team)
            gl = []
            for i, r in enumerate(c.itertuples(index=False)):
                if i >= 2 and r.p < saves_live.MIN_SHOWN_P:
                    continue
                others = c[c.goalie != r.goalie]
                backup = int(others.goalie.iloc[0]) if len(others) else None
                pr = project(sf["mu"], ctx["matchup_xg"], int(r.goalie), backup, a, seed=int(g.game_id) % 100000,
                             base=ctx["process"])
                gl.append({**pr, "goalie": int(r.goalie), "name": nm.get(int(r.goalie), r.name), "p_start": float(r.p),
                           "p_model": float(r.p_model), "status": r.status, "backup": backup,
                           "unlisted": bool(getattr(r, "unlisted", False))})
            out.append({"game_id": int(g.game_id), "team": team, "opp": opp, "is_home": home, "start_utc": g.start_utc,
                        "ctx": ctx, "shots": sf, "goalies": gl, "adjusted": a is not None and not a.is_default(),
                        "adj": a, "dep": deps.get(team, {})})
    return out


@st.cache_data(show_spinner="Building the goalie slate...", max_entries=24, ttl=300)
def _slate(day: str, built_at: str, deps_key: str, adj_key: str) -> list[dict]:
    return team_rows(day, json.loads(deps_key, object_hook=_int_keys),
                     {t: E.Adjust(**v) for t, v in json.loads(adj_key).items()})


def get_slate(day: str, deps: dict | None = None) -> list[dict]:
    deps = deps if deps is not None else deployments(day)
    adj = adjustments(day)
    return _slate(day, saves()["built_at"], json.dumps(deps, sort_keys=True, default=str),
                  json.dumps({t: json.loads(adj_json(a)) for t, a in adj.items()}, sort_keys=True))


def need_data():
    if state() is None or saves() is None:
        st.warning("No projections yet. Run `python live.py` locally, or wait for the next scheduled refresh.")
        st.stop()


def refresh_all():
    _dfo_deployments.clear()
    _slate.clear()


# ================================================================ sidebar

def sidebar() -> str:
    s = state()
    days = sorted(s["games"].date.unique())
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    default = next((d for d in days if d >= today), days[0])
    if st.session_state.get("day") not in days:
        st.session_state.day = default
    with st.sidebar:
        st.selectbox("Date" if EMBEDDED else "Slate date", days, key="day",
                     format_func=(lambda d: d) if EMBEDDED else (lambda d: pd.Timestamp(d).strftime("%a %b %d")))
        n = int((s["games"].date == st.session_state.day).sum())
        st.caption(f"{n} game{'s' if n != 1 else ''} · projections built {saves()['built_at'].replace('T', ' ')}")
        if st.button("↻ Re-read Daily Faceoff", width="stretch", help="Fetch starters and lines now instead of waiting for the next check"):
            refresh_all(); st.rerun()
        st.divider()
        st.caption("**Start %** — starter model, moved by Daily Faceoff's report, or pinned by an override.  \n"
                   "**Saves** — if he starts (books void saves props otherwise), including the chance he's pulled.  \n"
                   "**Range** — 10th to 90th percentile.")
    return st.session_state.day


# ================================================================ page: Tonight

def _scale(v: float) -> float:
    return max(0.0, min(100.0, (v - 5) / 40 * 100))


def _side_html(r: dict) -> str:
    if not r["goalies"]:
        return f'<div class="side"><div class="who"><div class="nm">{r["team"]}</div><div class="meta">No candidates</div></div></div>'
    g = r["goalies"][0]
    b = r["goalies"][1] if len(r["goalies"]) > 1 else None
    lo, hi, mu = g["p10"], g["p90"], g["mean"]
    adj = '<span class="badge b-adj">Scenario</span>' if r["adjusted"] else ""
    backup = f'backup {b["name"]} {b["p_start"]:.0%}' if b else "no backup listed"
    return (f'<div class="side"><img src="{headshot(g["goalie"])}"/>'
            f'<div class="who"><div class="nm">{g["name"]}{badge(g["status"])}{adj}</div>'
            f'<div class="meta">{r["team"]} · start {g["p_start"]:.0%} · {backup}</div>'
            f'<div class="pbar"><div style="width:{g["p_start"] * 100:.0f}%"></div></div></div>'
            f'<div class="num"><div class="big">{mu:.1f}</div><div class="rng">saves · range {lo:.0f}–{hi:.0f}</div>'
            f'<div class="bar"><div class="rng" style="left:{_scale(lo):.1f}%;width:{_scale(hi) - _scale(lo):.1f}%"></div>'
            f'<div class="mu" style="left:{_scale(mu):.1f}%"></div></div></div></div>')


def page_tonight():
    need_data()
    day = sidebar()
    header("Tonight's goalies", "Projected starters, saves and ranges for every game. Open a matchup for the drivers, "
                                "lineups, scenarios and history behind each number.")
    rows = get_slate(day)
    if not rows:
        st.info("No games on this date.")
        return
    starters_ = [r["goalies"][0] for r in rows if r["goalies"]]
    confirmed = sum(g["status"] in ("Confirmed", "Override") for g in starters_)
    likely = sum(g["status"] in ("Likely", "Expected") for g in starters_)
    uncertain = [g for g in starters_ if g["p_start"] < 0.8]
    top = max(starters_, key=lambda g: g["mean"]) if starters_ else None
    low = min(starters_, key=lambda g: g["mean"]) if starters_ else None
    kpis([("Games", f"{len(rows) // 2}", pd.Timestamp(day).strftime("%A %b %d")),
          ("Confirmed or pinned", f"{confirmed} of {len(starters_)}", f"{likely} more likely"),
          ("Uncertain starters", f"{len(uncertain)}", "start chance under 80%"),
          ("Most saves", f"{top['mean']:.1f}" if top else "—", top["name"] if top else ""),
          ("Fewest saves", f"{low['mean']:.1f}" if low else "—", low["name"] if low else "")])

    c = st.columns([1.6, 2.4, 1.6, 2])
    view = c[0].segmented_control("View", ["Cards", "Table"], default="Cards", key="t_view") or "Cards"
    filt = c[1].segmented_control("Show", ["All games", "Uncertain", "All confirmed"], default="All games", key="t_filt") or "All games"
    sort = c[2].selectbox("Sort by", ["Puck drop", "Most saves", "Least certain"], key="t_sort")

    games: dict[int, list] = {}
    for r in rows:
        games.setdefault(r["game_id"], []).append(r)
    items = list(games.items())

    def g0s(pair):
        return [r["goalies"][0] for r in pair if r["goalies"]]
    if filt == "Uncertain":
        items = [it for it in items if any(g["p_start"] < 0.8 for g in g0s(it[1]))]
    elif filt == "All confirmed":
        items = [it for it in items if all(g["status"] in ("Confirmed", "Override") for g in g0s(it[1]))]
    if sort == "Most saves":
        items.sort(key=lambda it: -max((g["mean"] for g in g0s(it[1])), default=0))
    elif sort == "Least certain":
        items.sort(key=lambda it: min((g["p_start"] for g in g0s(it[1])), default=1))
    if not items:
        st.info("No games match this filter.")
        return
    if view == "Table":
        _tonight_table([r for _, pair in items for r in pair])
        return
    cols = st.columns(2, gap="medium")
    for i, (gid, pair) in enumerate(items):
        away = next(r for r in pair if not r["is_home"])
        home = next(r for r in pair if r["is_home"])
        with cols[i % 2]:
            st.markdown(f'<div class="gcard"><div class="ghead"><span class="t">{away["team"]} @ {home["team"]}</span>'
                        f'<span class="m">{local_time(away["start_utc"])} · shots on goal {away["shots"]["mu"]:.1f} – '
                        f'{home["shots"]["mu"]:.1f}</span></div>{_side_html(away)}{_side_html(home)}</div>',
                        unsafe_allow_html=True)
            if st.button("Open matchup →", key=f"open_{gid}", type="tertiary"):
                st.session_state.game_pick = gid
                st.switch_page(PAGE_OBJ["matchup"])


def _tonight_table(rows: list[dict]):
    t = []
    for r in rows:
        if not r["goalies"]:
            continue
        g0 = r["goalies"][0]
        g1 = r["goalies"][1] if len(r["goalies"]) > 1 else None
        t.append({"Time": local_time(r["start_utc"]), "Team": r["team"], "Opp": ("vs " if r["is_home"] else "@ ") + r["opp"],
                  "Starter": g0["name"], "Start %": g0["p_start"] * 100, "Status": status_text(g0["status"]),
                  "Saves": g0["mean"], "10th": g0["p10"], "90th": g0["p90"], "Fair line": fair_line(g0["pmf"]),
                  "Shots faced": g0["shots_faced"], "Team SA": r["shots"]["mu"], "GA": g0["goals_against"],
                  "SV%": g0["exp_sv_pct"], "Pull %": g0["pull_rate"] * 100,
                  "Backup": g1["name"] if g1 else "", "Backup %": g1["p_start"] * 100 if g1 else np.nan,
                  "Scenario": "Yes" if r["adjusted"] else ""})
    df = pd.DataFrame(t)
    table(df, hide_index=True, width="stretch", height=min(36 * (len(df) + 1) + 4, 1200), column_config={
        "Start %": pct_col(), "Backup %": pct_col(),
        "Saves": NUM(format="%.1f", help="Projected saves if he starts"),
        "10th": NUM(format="%.0f", help="10th percentile of saves"), "90th": NUM(format="%.0f", help="90th percentile of saves"),
        "Fair line": NUM(format="%.1f", help="Saves line closest to 50/50"),
        "Shots faced": NUM(format="%.1f", help="Shots he faces (fewer if pulled)"),
        "Team SA": NUM(format="%.1f", help="Shots on goal the team is expected to allow"),
        "GA": NUM(format="%.2f"), "SV%": NUM(format="%.3f"), "Pull %": NUM(format="%.1f%%")})
    st.download_button("Download CSV", df.to_csv(index=False).encode(), "goalie_projections.csv", "text/csv")


# ================================================================ page: Matchup

def page_matchup():
    need_data()
    day = sidebar()
    s = state()
    games = s["games"][s["games"].date == day]
    header("Matchup", "Both nets in one game: the projection, what drives it, the lineups, scenarios and history.")
    if games.empty:
        st.info("No games on this date.")
        return
    labels = {int(g.game_id): f"{g.away} @ {g.home}  ·  {local_time(g.start_utc)}" for g in games.itertuples()}
    if st.session_state.get("game_pick") not in labels:
        st.session_state.game_pick = next(iter(labels))
    gid = st.selectbox("Game", list(labels), format_func=labels.get, key="game_pick")
    g = games[games.game_id == gid].iloc[0]
    deps = deployments(day)
    rows = {r["team"]: r for r in get_slate(day, deps) if r["game_id"] == gid}
    away, home = rows.get(g.away), rows.get(g.home)
    if not away or not home:
        st.info("No saves projection for this game yet.")
        return
    c = st.columns(2, gap="medium")
    for col, r in zip(c, (away, home)):
        col.markdown(f'<div class="gcard"><div class="ghead"><span class="t">{r["team"]} net</span>'
                     f'<span class="m">{"vs" if r["is_home"] else "@"} {r["opp"]} · {r["shots"]["mu"]:.1f} shots on goal expected</span></div>'
                     f'{_side_html(r)}</div>', unsafe_allow_html=True)

    tabs = st.tabs(["Projection", "Drivers", "Lineups", "Scenarios", "History"])
    with tabs[0]:
        _matchup_projection(away, home)
    with tabs[1]:
        _matchup_drivers(away, home)
    with tabs[2]:
        _matchup_lineups(day, gid, deps, away, home)
    with tabs[3]:
        _matchup_scenarios(day, away, home)
    with tabs[4]:
        _matchup_history(day, away, home)


def _dist_chart(series: list[tuple[str, np.ndarray, str]], line: float | None = None, height: int = 220,
                lo: int = 5, hi: int = 48):
    rows = []
    for lab, pmf, _ in series:
        pmf = np.asarray(pmf)
        x = np.arange(len(pmf))
        m = (x >= lo) & (x <= hi)
        rows.append(pd.DataFrame({"Saves": x[m], "Probability": pmf[m], "Series": lab}))
    d = pd.concat(rows)
    color = alt.Color("Series:N", scale=alt.Scale(domain=[s[0] for s in series], range=[s[2] for s in series]),
                      legend=alt.Legend(title=None) if len(series) > 1 else None)
    base = alt.Chart(d).encode(x=alt.X("Saves:Q", scale=alt.Scale(domain=[lo, hi]), title="Saves"),
                               y=alt.Y("Probability:Q", axis=alt.Axis(format="%"), title=None), color=color)
    tip = ["Series", alt.Tooltip("Saves:Q"), alt.Tooltip("Probability:Q", format=".1%")]
    if len(series) == 1:
        ch = base.mark_bar(size=8, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(tooltip=tip)
    else:
        ch = base.mark_line(interpolate="step-after").encode(tooltip=tip)
    if line is not None:
        ch = ch + alt.Chart(pd.DataFrame({"x": [line], "t": [f"Line {line:g}"]})).mark_rule(color=RULE, strokeWidth=1.4).encode(
            x="x:Q", tooltip="t:N")
    return ch.properties(height=height)


def _line_table(pmf, mid: float, n: int = 5) -> pd.DataFrame:
    rows = []
    for ln in [x + 0.5 for x in range(int(mid) - n, int(mid) + n + 1)]:
        p = E.prob_over(pmf, ln)
        rows.append({"Line": f"o{ln:g}", "Over": p * 100, "Under": (1 - p) * 100, "Fair over": american(p), "Fair under": american(1 - p)})
    return pd.DataFrame(rows)


def _matchup_projection(away: dict, home: dict):
    c = st.columns(2, gap="large")
    for col, r in zip(c, (away, home)):
        with col:
            if not r["goalies"]:
                st.info(f"No candidates for {r['team']}.")
                continue
            cand = {g["goalie"]: g for g in r["goalies"]}
            gsel = st.radio(f"{r['team']} goalie", list(cand), horizontal=True, key=f"pj_{r['game_id']}_{r['team']}",
                            format_func=lambda x: f"{cand[x]['name']} · {cand[x]['p_start']:.0%}")
            g0 = cand[gsel]
            fl = fair_line(g0["pmf"])
            line = st.number_input("Saves line", value=fl, step=1.0, min_value=5.5, max_value=49.5,
                                   key=f"line_{r['game_id']}_{r['team']}_{gsel}")
            p = E.prob_over(g0["pmf"], line)
            m = st.columns(4)
            m[0].metric("Saves", f"{g0['mean']:.1f}", help=HELP["Saves"])
            m[1].metric("80% range", f"{g0['p10']:.0f}–{g0['p90']:.0f}", help=HELP["10th"] + " " + HELP["90th"])
            m[2].metric(f"Over {line:g}", f"{p:.0%}", f"fair {american(p)}", delta_color="off",
                        help="Chance he goes over this saves line if he starts, with no-margin American odds.")
            m[3].metric("If plays 60", f"{g0['finish_saves']:.1f}", help="Mean saves in the simulated games where he isn't pulled: what a full 60-minute start looks like. Higher than "
                             "Saves because Saves includes the early-exit games.")
            others = [x for x in cand.values() if x["goalie"] != gsel]
            series = [(g0["name"], g0["pmf"], BLUE)]
            if others and st.toggle(f"Overlay {others[0]['name']}", key=f"cmp_{r['game_id']}_{r['team']}"):
                series.append((others[0]["name"], others[0]["pmf"], ORANGE))
            st.altair_chart(_dist_chart(series, line), width="stretch")
            lt = _line_table(g0["pmf"], fl)
            table(lt, hide_index=True, width="stretch", height=36 * (len(lt) + 1) + 4, column_config={
                "Line": st.column_config.TextColumn("Line"), "Over": pct_col("Over %"), "Under": pct_col("Under %")})
            note(f'Shots faced {g0["shots_faced"]:.1f} · goals against {g0["goals_against"]:.2f} · expected SV% '
                 f'{g0["exp_sv_pct"]:.3f} · pulled {g0["pull_rate"]:.1%} · start chance {g0["p_start"]:.0%} '
                 f'(model alone {g0["p_model"]:.0%})')


DRIVERS = [("Shots on goal", "d_sa_faced_l", "o_sf_faced_l"), ("Shot attempts", "d_ca_l", "o_cf_l"),
           ("Unblocked attempts", "d_fa_l", "o_ff_l"), ("Expected goals", "d_xga_l", "o_xgf_l"),
           ("Power-play shots", "d_sa_pp_l", "o_sf_pp_l"), ("xG per shot on goal", "d_xg_per_sa_l", "o_xg_per_sf_l")]


def _league_avg(dc: str, oc: str) -> float:
    sl = saves()["slate"]
    return float((sl[dc].mean() + sl[oc].mean()) / 2)


def _driver_chart(r: dict):
    row = r["ctx"]["row"]
    d = []
    for lab, dc, oc in DRIVERS:
        avg = _league_avg(dc, oc)
        d.append({"Driver": lab, "Side": f"{r['team']} defence allows", "value": row[dc], "avg": avg})
        d.append({"Driver": lab, "Side": f"{r['opp']} offence generates", "value": row[oc], "avg": avg})
    d = pd.DataFrame(d)
    d["pct"] = (d.value / d.avg - 1) * 100
    lim = max(10.0, float(d.pct.abs().max()) * 1.15)
    sides = [f"{r['team']} defence allows", f"{r['opp']} offence generates"]
    bars = alt.Chart(d).mark_bar(height=9, cornerRadius=3).encode(
        y=alt.Y("Driver:N", title=None, sort=[x[0] for x in DRIVERS], axis=alt.Axis(labelLimit=200, labelFontSize=12)),
        yOffset=alt.YOffset("Side:N", sort=sides),
        x=alt.X("pct:Q", title="% vs slate average · right = more for the goalie", scale=alt.Scale(domain=[-lim, lim])),
        color=alt.Color("Side:N", scale=alt.Scale(domain=sides, range=[BLUE, ORANGE]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["Driver", "Side", alt.Tooltip("value:Q", format=".3f", title="Value"), alt.Tooltip("avg:Q", format=".3f", title="Slate avg"),
                 alt.Tooltip("pct:Q", format="+.1f", title="% vs avg")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=RULE2).encode(x="x:Q")
    return (bars + zero).properties(height=46 * len(DRIVERS))


def _matchup_drivers(away: dict, home: dict):
    note("Per 60 minutes, recent ~20 games with last season carried in and shrunk toward the league. Blue = the goalie's own "
         "defence; orange = the opponent's offence. Bars to the right mean more work for the goalie than an average matchup.")
    c = st.columns(2, gap="large")
    for col, r in zip(c, (away, home)):
        with col:
            st.markdown(f"##### {r['team']} net")
            sh, rs = r["shots"], r["ctx"]["rest"]
            kpis([("Shots on goal", f"{sh['mu']:.1f}", f"team model {sh['team_model']:.1f} · skaters {sh['skaters_now']:.1f}"),
                  ("xG per shot", f"{r['ctx']['matchup_xg']:.3f}", f"slate avg {_league_avg('d_xg_per_sa_l', 'o_xg_per_sf_l'):.3f}"),
                  ("Rest", f"{'B2B' if rs['own_b2b'] else str(int(rs['own_rest'])) + 'd'} / {'B2B' if rs['opp_b2b'] else str(int(rs['opp_rest'])) + 'd'}",
                   f"{r['team']} / {r['opp']}"),
                  ("Rink count bias", f"{rs['venue']:+.1f}", "shots per game at this rink")])
            pr = r["ctx"]["process"]
            st.markdown("###### Shot process (per 60)")
            kpis([(f"{r['opp']} attempts", f"{pr['attempts']:.1f}", "Corsi: all shot attempts"),
                  (f"{r['team']} blocks", f"{pr['block_rate']:.1%}", "of attempts"),
                  ("Miss the net", f"{pr['miss_rate']:.1%}", "of unblocked attempts"),
                  ("Implied SOG", f"{pr['implied_sog']:.1f}", "attempts × unblocked × on net")])
            st.altair_chart(_driver_chart(r), width="stretch")
            f = r["ctx"]["form"].set_index("Driver")
            st.markdown("###### Last ~8 games")
            table(f, width="stretch", column_config={c_: NUM(format="%.1f") for c_ in f.columns})
            note(f'{r["opp"]} lineup vs its recent lineups: {r["ctx"]["lineup_dev"]["opp_lineup_sog_dev"]:+.2f} expected shots '
                 'on goal (who dressed last game).')


def _lineup_table(team: str, dep: dict, sk_team: pd.DataFrame) -> pd.DataFrame:
    """Editable lineup for `team`: everyone on today's roster plus anyone dressed who isn't."""
    ros = state()["rosters"].get(team)
    ros = ros[ros.pos != "G"][["player", "name", "pos"]].assign(player=lambda x: x.player.astype(int)) \
        if ros is not None and len(ros) else pd.DataFrame(columns=["player", "name", "pos"])
    nm = names()
    extra = [p for p in dep.get("skaters", {}) if p not in set(ros.player)]
    if extra:
        ros = pd.concat([ros, pd.DataFrame({"player": extra, "name": [nm.get(p, str(p)) for p in extra], "pos": "?"})],
                        ignore_index=True)
    sk0 = dep.get("skaters", {})
    proj = sk_team.set_index("player")
    t = ros.copy()
    t.insert(0, "dressed", t.player.isin(list(sk0)))
    t["line"] = t.player.map(lambda x: (sk0.get(x) or {}).get("line"))
    t["pp"] = t.player.map(lambda x: int((sk0.get(x) or {}).get("pp") or 0))
    t["pk"] = t.player.map(lambda x: int((sk0.get(x) or {}).get("pk") or 0))
    t["toi"] = t.player.map(lambda x: (sk0.get(x) or {}).get("toi"))
    t["proj_toi"] = t.player.map(proj.toi_hat) if len(proj) else np.nan
    t["sog"] = t.player.map(proj.sog_hat) if len(proj) else np.nan
    t["_d"] = (t.pos == "D").astype(int)
    return t.sort_values(["dressed", "_d", "line", "sog"], ascending=[False, True, True, False]).drop(columns="_d") \
        .reset_index(drop=True)


def _lineup_from_table(ed: pd.DataFrame, dep: dict) -> dict:
    """The skaters dict of a deployment from the edited table, keeping each player's spot."""
    sk0 = dep.get("skaters", {})
    out = {}
    for r in ed[ed.dressed].itertuples():
        v = dict(sk0.get(int(r.player)) or {})
        v.update({"line": int(r.line) if pd.notna(r.line) else None, "pp": int(r.pp or 0), "pk": int(r.pk or 0)})
        if v.get("line") != (sk0.get(int(r.player)) or {}).get("line"):
            v["spot"] = None          # moved line: let the depth chart place him
        v.pop("toi", None)
        if pd.notna(r.toi):
            v["toi"] = float(r.toi)
        out[int(r.player)] = v
    return out


def _matchup_lineups(day: str, gid: int, deps: dict, away: dict, home: dict):
    note("Edit either team's lineup: who dresses, lines, power play and penalty kill units, ice time. The skater model "
         "re-projects every skater's shots, and <b>shots on goal at the other net</b> move with them (team model blended "
         "50/50 with the skaters' total). <b>Save lineup</b> stores it as a shared override, the same one the skater "
         "tool's Lines & goalies page edits; it does not pin anyone's starter.")
    c = st.columns([1.3, 3])
    team = c[0].segmented_control("Lineup of", [away["team"], home["team"]], default=away["team"],
                                  key=f"lu_team_{gid}") or away["team"]
    net = home if team == away["team"] else away          # the net this lineup shoots at
    dep = deps.get(team, {})
    src = dep.get("source", "")
    c[1].markdown(f'<div style="padding-top:.4rem">{team} lineup from <b>{src}</b>'
                  + (' <span class="badge b-ovr">Saved lineup</span>' if src == "manual override" and dep.get("lineup_saved", True) else "")
                  + f' · shooting at <b>{net["team"]}</b></div>', unsafe_allow_html=True)
    sk_all = skater_shots(day, deps)
    sk_team = sk_all[(sk_all.game_id == gid) & (sk_all.team == team)]
    tab = _lineup_table(team, dep, sk_team)
    ekey = f"lu_ed_{day}_{gid}_{team}"
    ed = st.data_editor(tab, hide_index=True, width="stretch", key=ekey, height=36 * min(len(tab) + 1, 16) + 4,
                        column_order=["dressed", "name", "pos", "line", "pp", "pk", "toi", "proj_toi", "sog"],
                        column_config={
                            "dressed": st.column_config.CheckboxColumn("Dressed", width="small", help=HELP["dressed"]),
                            "name": st.column_config.TextColumn("Skater", disabled=True),
                            "pos": st.column_config.TextColumn("Pos", disabled=True, width="small"),
                            "line": st.column_config.NumberColumn("Line / pair", min_value=1, max_value=4, step=1, width="small", help=HELP["line"]),
                            "pp": st.column_config.NumberColumn("PP unit", min_value=0, max_value=2, step=1, width="small",
                                                                help=HELP["pp"]),
                            "pk": st.column_config.NumberColumn("PK unit", min_value=0, max_value=2, step=1, width="small", help=HELP["pk"]),
                            "toi": st.column_config.NumberColumn("TOI override", min_value=3.0, max_value=32.0, step=0.5,
                                                                 format="%.1f", help=HELP["toi"]),
                            "proj_toi": NUM("Proj TOI", format="%.1f", disabled=True, help=HELP["proj_toi"]),
                            "sog": NUM("Proj SOG", format="%.2f", disabled=True, help=HELP["sog"])})
    new_sk = _lineup_from_table(ed, dep)
    changed = new_sk != {int(k): v for k, v in dep.get("skaters", {}).items()}
    nd = sum(1 for p in new_sk if (tab.set_index("player").pos.get(p) == "D"))
    nf = len(new_sk) - nd
    if (nf, nd) not in ((12, 6), (11, 7)):
        st.caption(f"{nf} forwards and {nd} defence dressed · a usual lineup is 12 + 6 or 11 + 7")
    deps_w = deps
    if changed:
        deps_w = json.loads(json.dumps(deps, default=str), object_hook=_int_keys)
        deps_w[team] = {**deps_w[team], "skaters": new_sk}
    sk_new = skater_shots(day, deps_w) if changed else sk_all
    S = saves()
    before = float(sk_team.sog_hat.sum())
    now = sk_new[(sk_new.game_id == gid) & (sk_new.team == team)]
    tot = float(now.sog_hat.sum())
    sf = E.shots_faced(S, gid, net["team"], tot)
    m = st.columns(4)
    m[0].metric(f"{team} skater SOG", f"{tot:.1f}", f"{tot - before:+.1f}" if changed else None,
                help="Sum of the projected shots on goal of every dressed skater under this lineup.")
    m[1].metric(f"Shots at {net['team']} net", f"{sf['mu']:.1f}", f"{sf['mu'] - net['shots']['mu']:+.1f}" if changed else None,
                help=HELP["Team SA"])
    for i, g0 in enumerate(net["goalies"][:2]):
        res = project(sf["mu"], net["ctx"]["matchup_xg"], g0["goalie"], g0["backup"], net["adj"], seed=gid % 100000,
                      base=net["ctx"]["process"])
        m[2 + i].metric(f"{g0['name'].split()[-1]} saves · {g0['p_start']:.0%} start", f"{res['mean']:.1f}",
                        f"{res['mean'] - g0['mean']:+.1f}" if changed else None)
    if changed:
        mv = now.set_index("player").sog_hat.sub(sk_team.set_index("player").sog_hat, fill_value=0)
        mv = mv[mv.abs() >= 0.05].sort_values(key=abs, ascending=False).head(8)
        if len(mv):
            nm = names() | dict(zip(tab.player, tab.name))
            st.caption("Biggest moves: " + " · ".join(f"{nm.get(int(p), p)} {v:+.2f}" for p, v in mv.items()))
    cc = st.columns([1.3, 2.2, 5])
    is_saved = src == "manual override" and dep.get("lineup_saved", True)
    if cc[0].button("Save lineup", type="primary", disabled=not changed, key=f"lu_save_{gid}_{team}"):
        pinned = src == "manual override" and dep.get("goalie_pinned", True)
        live.save_override(day, team, {"skaters": new_sk, "goalie": dep.get("goalie"), "backup": dep.get("backup"),
                                       "goalie_pinned": pinned, "lineup_saved": True})
        st.session_state.pop(ekey, None)
        refresh_all(); st.toast(f"{team} lineup saved"); st.rerun()
    if is_saved and cc[1].button("Reset to Daily Faceoff / last game", key=f"lu_reset_{gid}_{team}"):
        if dep.get("goalie_pinned", True):     # keep a pinned starter, drop only the lineup
            live.save_override(day, team, {**dep, "lineup_saved": False})
        else:
            live.save_override(day, team, None)
        st.session_state.pop(ekey, None)
        refresh_all(); st.rerun()
    if changed:
        note("Unsaved: the numbers above are a preview. Save to make this the lineup on every page (and in the skater tool).")


def _matchup_scenarios(day: str, away: dict, home: dict):
    note("Compare preset scenarios, or build your own. <b>Save scenario</b> stores it for this team-game, so the Tonight page "
         "and everyone using the tool see the scenario's numbers (the skater tool is not affected).")
    c = st.columns([1.2, 3])
    team = c[0].segmented_control("Net", [away["team"], home["team"]], default=away["team"], key=f"sc_team_{away['game_id']}") or away["team"]
    r = away if team == away["team"] else home
    if not r["goalies"]:
        st.info("No candidates.")
        return
    cand = {g["goalie"]: g for g in r["goalies"]}
    gsel = c[1].radio("Starter", list(cand), horizontal=True, key=f"sc_g_{r['game_id']}_{team}",
                      format_func=lambda x: f"{cand[x]['name']} · {cand[x]['p_start']:.0%}")
    g = cand[gsel]
    mu, xg, seed = r["shots"]["mu"], r["ctx"]["matchup_xg"], r["game_id"] % 100000
    line = st.number_input("Saves line", value=fair_line(g["pmf"]), step=1.0, key=f"sc_line_{r['game_id']}_{team}")

    st.markdown("##### Preset scenarios")
    rows = []
    for name, a in E.SCENARIOS.items():
        p = project(mu, xg, g["goalie"], g["backup"], a, seed, base=r["ctx"]["process"])
        po = E.prob_over(p["pmf"], line)
        rows.append({"Scenario": name, "Saves": p["mean"], "10th": p["p10"], "90th": p["p90"],
                     "Shots faced": p["shots_faced"], "GA": p["goals_against"], "SV%": p["exp_sv_pct"],
                     "Over": po * 100, "Fair over": american(po)})
    sc = pd.DataFrame(rows)
    sc.insert(2, "vs model", sc.Saves - sc.Saves.iloc[0])
    table(sc, hide_index=True, width="stretch", height=36 * (len(sc) + 1) + 4, column_config={
        "Saves": NUM(format="%.1f"), "vs model": NUM(format="%+.1f"), "10th": NUM(format="%.0f"), "90th": NUM(format="%.0f"),
        "Shots faced": NUM(format="%.1f"), "GA": NUM(format="%.2f"), "SV%": NUM(format="%.3f"), "Over": pct_col(f"Over {line:g}")})

    st.markdown("##### Build a scenario")
    saved = r["adj"] or E.Adjust()
    k = f"cust_{r['game_id']}_{team}"
    c = st.columns(5)
    shots = c[0].number_input("Shots against", value=float(round(saved.shots_set or mu, 1)), step=0.5, min_value=5.0, max_value=60.0,
                              key=k + "_sa", help=f"Expected shots on goal at his net for the whole game. Model: {mu:.1f}. Setting it directly "
                                                  "overrides the shot-process sliders below.")
    use_sv = c[1].toggle("Set save %", value=saved.sv_pct_set is not None, key=k + "_svon",
                         help="Type his expected save % yourself instead of the model's talent × shot quality. "
                              "Turns off Shot quality and Goalie form.")
    svp = c[1].number_input("Save %", value=float(saved.sv_pct_set or round(g["exp_sv_pct"], 3)), min_value=0.800, max_value=0.960,
                            step=0.002, format="%.3f", key=k + "_sv", disabled=not use_sv, label_visibility="collapsed",
                            help=f"Model: {g['exp_sv_pct']:.3f}")
    xgm = c[2].slider("Shot quality ×", 0.7, 1.3, float(saved.xg_mult), 0.01, key=k + "_xg", disabled=use_sv,
                      help="Scales the expected goals per shot he faces. 1.10 = shots 10% more dangerous than the model expects "
                           "(e.g. a strong finishing team, a weak defence in front of him), so a lower save %.")
    tal = c[3].slider("Goalie form (sv% pts)", -1.5, 1.5, float(saved.talent_add * 100), 0.1, key=k + "_tal", disabled=use_sv,
                      help="Adds to his expected save %, in percentage points: +0.5 = .905 becomes .910. Use for a hot or cold "
                           "streak, an injury, or a view on him the model doesn't have.")
    disp = c[4].slider("Range width ×", 0.5, 2.0, float(saved.dispersion_mult), 0.05, key=k + "_disp",
                       help="Widens (>1) or narrows (<1) the spread of shots faced around the mean, without moving the mean. "
                            "Wider = more blowouts and shot-fests, so a wider saves range and fatter tails.")
    pull = c[4].toggle("Pull risk", value=saved.pull, key=k + "_pull",
                       help="On: the simulation can pull him after goals against (the model's Pull %), and the backup "
                            "faces the rest. Off: he plays all 60 minutes no matter the score.")
    proc = r["ctx"]["process"]
    st.markdown("###### Shot process · shots on goal = attempts × (1 − blocked) × (1 − missed)")
    pc = st.columns(4)
    att = pc[0].slider(f"{r['opp']} shot attempts ×", 0.7, 1.3, float(saved.attempts_mult), 0.01, key=k + "_att",
                       help=f"Scales all shot attempts (on goal + missed + blocked) {r['opp']} takes. Baseline {proc['attempts']:.1f} "
                            f"per 60 at {team}'s net. 1.10 = 10% more attempts, about 10% more shots on goal.")
    blk = pc[1].slider(f"{team} blocks (% of attempts)", 10.0, 40.0,
                       float(round((saved.block_rate if saved.block_rate is not None else proc["block_rate"]) * 100, 1)), 0.5,
                       key=k + "_blk", help=f"Share of {r['opp']}'s attempts that {team}'s skaters block before they reach the net. "
                                            f"Baseline {proc['block_rate']:.1%}. More blocks = fewer shots on goal.")
    mis = pc[2].slider("Unblocked attempts that miss (%)", 20.0, 45.0,
                       float(round((saved.miss_rate if saved.miss_rate is not None else proc["miss_rate"]) * 100, 1)), 0.5,
                       key=k + "_mis", help=f"Share of unblocked attempts that miss the net (wide, high, posts). Baseline "
                                            f"{proc['miss_rate']:.1%}. Fewer misses = more shots on goal.")
    blk_v = None if abs(blk / 100 - proc["block_rate"]) < 0.0026 else blk / 100
    mis_v = None if abs(mis / 100 - proc["miss_rate"]) < 0.0026 else mis / 100
    shots_v = None if abs(shots - round(mu, 1)) < 0.05 else shots
    a = E.Adjust(shots_set=shots_v, xg_mult=xgm if not use_sv else 1.0,
                 sv_pct_set=svp if use_sv else None, talent_add=tal / 100 if not use_sv else 0.0, pull=pull, dispersion_mult=disp,
                 attempts_mult=att, block_rate=blk_v, miss_rate=mis_v)
    implied = mu * E.process_ratio(proc, a)
    pc[3].metric("Shots on goal from process", f"{implied:.1f}" if shots_v is None else f"{shots_v:.1f}",
                 None if shots_v is not None or abs(implied - mu) < 0.05 else f"{implied - mu:+.1f}",
                 help="Model shots on goal scaled by the process changes. A set 'Shots against' overrides them.")
    if shots_v is not None and (att != 1 or blk_v is not None or mis_v is not None):
        note("'Shots against' is set directly, so the shot-process sliders are ignored. Reset it to the model value to use them.")
    res = project(mu, xg, g["goalie"], g["backup"], a, seed, base=proc)
    base = project(mu, xg, g["goalie"], g["backup"], None, seed, base=proc)
    m = st.columns(5)
    same = a.is_default()
    m[0].metric("Saves", f"{res['mean']:.1f}", help=HELP["Saves"], delta=None if same else f"{res['mean'] - base['mean']:+.1f} vs model")
    m[1].metric("80% range", f"{res['p10']:.0f}–{res['p90']:.0f}", help=HELP["10th"] + " " + HELP["90th"], delta=None if same else f"model {base['p10']:.0f}–{base['p90']:.0f}", delta_color="off")
    po, pb = E.prob_over(res["pmf"], line), E.prob_over(base["pmf"], line)
    m[2].metric(f"Over {line:g}", f"{po:.0%}", help="Chance of going over this line under the scenario.", delta=None if same else f"{(po - pb) * 100:+.0f} pts")
    m[3].metric("Goals against", f"{res['goals_against']:.2f}", help=HELP["GA"], delta=None if same else f"{res['goals_against'] - base['goals_against']:+.2f}", delta_color="inverse")
    m[4].metric("Save %", f"{res['exp_sv_pct']:.3f}", help=HELP["SV%"], delta=None if same else f"{(res['exp_sv_pct'] - base['exp_sv_pct']) * 1000:+.1f} pts", delta_color="off")
    st.altair_chart(_dist_chart([("Model", base["pmf"], BLUE), ("Scenario", res["pmf"], ORANGE)], line), width="stretch")
    b = st.columns([1.3, 1.3, 5])
    if b[0].button("💾 Save scenario", key=k + "_save", disabled=a.is_default(), type="primary"):
        live.save_goalie_adjustment(day, team, json.loads(adj_json(a)))
        refresh_all(); st.toast(f"Scenario saved for {team}"); st.rerun()
    if r["adjusted"] and b[1].button("Clear saved", key=k + "_clear"):
        live.save_goalie_adjustment(day, team, None)
        refresh_all(); st.rerun()
    if r["adjusted"]:
        note("A saved scenario is active for this team-game; the cards above include it. 'Model' here is always the unadjusted projection.")


def _matchup_history(day: str, away: dict, home: dict):
    G, T = gg(), tg()
    since = C.CURRENT_SEASON - 2
    st.markdown(f"##### {away['team']} vs {home['team']} since {season_label(since)}")
    h2h = E.head_to_head(T, away["team"], home["team"], since) if len(T) else pd.DataFrame()
    h2h = h2h[h2h.date < pd.Timestamp(day)] if len(h2h) else h2h
    if len(h2h):
        h = h2h.head(12)
        table(pd.DataFrame({
            "Date": h.date.dt.strftime("%Y-%m-%d"), "Rink": np.where(h.is_home, away["team"], home["team"]),
            f"{away['team']} goals": h.goals, f"{home['team']} goals": h.goals_against,
            f"{away['team']} SOG": h.sog, f"{home['team']} SOG": h.sog_against}), hide_index=True, width="stretch")
        note(f'Average shots on goal in these meetings: {away["team"]} {h2h.sog.mean():.1f}, {home["team"]} '
             f'{h2h.sog_against.mean():.1f} ({len(h2h)} games). Small sample: the projection uses each team\'s overall form.')
    else:
        st.info("No meetings in the data.")
    st.markdown("##### Each starter against this opponent")
    c = st.columns(2, gap="large")
    for col, r in zip(c, (away, home)):
        with col:
            if not r["goalies"] or G.empty:
                continue
            g0 = r["goalies"][0]
            vs = E.vs_opponent(G, g0["goalie"], r["opp"], before=day)
            st.markdown(f"**{g0['name']} vs {r['opp']}**")
            if vs.empty:
                st.caption("No starts against them since 2021-22.")
                continue
            allst = E.goalie_log(G, g0["goalie"], day)
            cmp_ = pd.DataFrame({f"vs {r['opp']}": E.summary(vs), "All starts": E.summary(allst[allst.starter])}).T
            table(cmp_, width="stretch", column_config={"SV/gm": NUM(format="%.1f"), "SA/gm": NUM(format="%.1f"),
                                                                "GA/gm": NUM(format="%.2f"), "SV%": NUM(format="%.3f")})
            table(pd.DataFrame({"Date": vs.date.dt.strftime("%Y-%m-%d"), "SA": vs.shots_against, "SV": vs.saves,
                                       "GA": vs.goals_against, "SV%": vs.sv_pct}).head(8),
                         hide_index=True, width="stretch", column_config={"SV%": NUM(format="%.3f")})


# ================================================================ page: Goalie

def page_goalie():
    need_data()
    day = sidebar()
    G = gg()
    header("Goalie profile", "Tonight's projection, form, game log, splits and history for any goalie.")
    if G.empty:
        st.warning("The goalie game log hasn't loaded yet; it arrives with the next data sync.")
        return
    rows = get_slate(day)
    tonight = {g["goalie"]: (r, g) for r in rows for g in r["goalies"]}
    nm, info = names(), roster_info()
    recent = G[G.season >= C.CURRENT_SEASON - 1].sort_values("date").drop_duplicates("goalie", keep="last")
    first = [r["goalies"][0]["goalie"] for r in rows if r["goalies"]]
    pool = first + [x for x in tonight if x not in first] + \
        [int(x) for x in recent.sort_values("name").goalie if int(x) not in tonight]
    last_team = dict(zip(recent.goalie.astype(int), recent.team))

    def lab(x):
        n = nm.get(x) or (recent[recent.goalie == x].name.iloc[-1] if (recent.goalie == x).any() else str(x))
        t = info.get(x, {}).get("team") or last_team.get(x, "")
        return f"{n} · {t}" + (f" · tonight, start {tonight[x][1]['p_start']:.0%}" if x in tonight else "")
    if st.session_state.get("goalie_pick") not in pool:
        st.session_state.goalie_pick = pool[0]
    gid = st.selectbox("Goalie", pool, format_func=lab, key="goalie_pick")
    log = E.goalie_log(G, gid, before=day)
    starts = log[log.starter]
    me = info.get(gid, {})
    name = nm.get(gid, log.name.iloc[-1] if len(log) else str(gid))
    team = me.get("team") or last_team.get(gid, "")
    cur = starts[starts.season == C.CURRENT_SEASON]
    age = f"age {(pd.Timestamp(day) - pd.Timestamp(me['birth'])).days / 365.25:.0f}" if isinstance(me.get("birth"), str) else ""
    tal = saves()["talent"].g_talent.get(gid)
    meta = " · ".join(x for x in [team, f"#{int(me['number'])}" if pd.notna(me.get("number")) else "", age,
                                  f"catches {me['shoots']}" if isinstance(me.get("shoots"), str) else ""] if x)
    line1 = (f"{season_label(C.CURRENT_SEASON)}: {len(cur)} starts · {E._sv(cur):.3f} SV% · {cur.saves.mean():.1f} saves per start"
             + (f" · GSAx {cur.gsax.sum():+.1f}" if "gsax" in cur else "")) if len(cur) else f"No starts in {season_label(C.CURRENT_SEASON)}"
    line2 = f"Model talent {tal * 1000:+.1f} goals saved above expected per 1,000 shots" if tal is not None else ""
    tn = ""
    if gid in tonight:
        r, g = tonight[gid]
        tn = (f'<div class="tonight"><div class="meta">Tonight {"vs" if r["is_home"] else "@"} {r["opp"]} · start '
              f'{g["p_start"]:.0%}{badge(g["status"])}</div><div class="big">{g["mean"]:.1f}</div>'
              f'<div class="meta">projected saves · range {g["p10"]:.0f}–{g["p90"]:.0f}</div></div>')
    st.markdown(f'<div class="hero"><img src="{headshot(gid)}"/><div><div class="nm">{name}</div><div class="meta">{meta}</div>'
                f'<div class="meta">{line1}</div><div class="meta">{line2}</div></div>{tn}</div>', unsafe_allow_html=True)

    tabs = st.tabs(["Tonight", "Form & trends", "Game log", "Splits", "Vs opponents", "Saves lines", "Seasons"])
    with tabs[0]:
        if gid not in tonight:
            st.info("Not a projected candidate on this date. Pin him on the Overrides page to project him.")
        else:
            r, g = tonight[gid]
            m = st.columns(6)
            for col, (t, v) in zip(m, [("Start chance", f"{g['p_start']:.0%}"), ("Saves", f"{g['mean']:.1f}"),
                                       ("80% range", f"{g['p10']:.0f}–{g['p90']:.0f}"), ("Shots faced", f"{g['shots_faced']:.1f}"),
                                       ("Expected SV%", f"{g['exp_sv_pct']:.3f}"), ("Pulled", f"{g['pull_rate']:.1%}")]):
                col.metric(t, v)
            st.altair_chart(_dist_chart([(name, g["pmf"], BLUE)], fair_line(g["pmf"]), 230), width="stretch")
            comp = pd.DataFrame({
                "Tonight": [g["mean"], g["shots_faced"], g["goals_against"], g["exp_sv_pct"]],
                **{f"{w} ({len(d)})": ([d.saves.mean(), d.shots_against.mean(), d.goals_against.mean(), E._sv(d)] if len(d) else [np.nan] * 4)
                   for w, d in (("Last 10", starts.tail(10)), ("This season", cur), ("Career", starts))}},
                index=["Saves", "Shots against", "Goals against", "Save %"])
            table(comp.style.format("{:.2f}", na_rep="—").format("{:.3f}", subset=pd.IndexSlice["Save %", :], na_rep="—"),
                         width="stretch")
            if st.button("Open his matchup →", key="g_open", type="tertiary"):
                st.session_state.game_pick = r["game_id"]
                st.switch_page(PAGE_OBJ["matchup"])
    with tabs[1]:
        _goalie_trends(log)
    with tabs[2]:
        _goalie_log(log, starts, tonight.get(gid))
    with tabs[3]:
        sp = E.splits(log)
        if sp.empty:
            st.info("No starts.")
        else:
            table(sp, width="stretch", column_config={
                "GP": NUM(format="%d"), "SV/gm": NUM(format="%.1f"), "SA/gm": NUM(format="%.1f"), "GA/gm": NUM(format="%.2f"),
                "SV%": NUM(format="%.3f"), "W": NUM(format="%d")})
            note("Descriptive only. Rest and venue reach the projection through the team shot model and the starter model; a "
                 "goalie's own save % splits are mostly noise at these sample sizes.")
    with tabs[4]:
        _goalie_vs_opp(G, starts, tonight.get(gid))
    with tabs[5]:
        _goalie_lines(starts, cur, tonight.get(gid))
    with tabs[6]:
        reg = log[log.game_type == 2].groupby("season")
        if not len(log):
            st.info("No games.")
        else:
            ss = pd.DataFrame({"GP": reg.size(), "Starts": reg.starter.sum(), "SA/gm": reg.shots_against.mean(),
                               "SV/gm": reg.saves.mean(), "GA/gm": reg.goals_against.mean(),
                               "SV%": reg.saves.sum() / reg.shots_against.sum().replace(0, np.nan)})
            if "gsax" in log:
                ss["GSAx"] = reg.gsax.sum()
            ss.index = [season_label(y) for y in ss.index]
            table(ss.iloc[::-1], width="stretch", column_config={
                "SA/gm": NUM(format="%.1f"), "SV/gm": NUM(format="%.1f"), "GA/gm": NUM(format="%.2f"),
                "SV%": NUM(format="%.3f"), "GSAx": NUM(format="%+.1f")})


def _goalie_trends(log: pd.DataFrame):
    c = st.columns([2, 2.4, 3])
    w = c[0].segmented_control("Rolling window (starts)", [5, 10, 20], default=10, key="tr_w") or 10
    span = c[1].segmented_control("Span", ["This season", "2 seasons", "All"], default="2 seasons", key="tr_span") or "2 seasons"
    lo = {"This season": C.CURRENT_SEASON, "2 seasons": C.CURRENT_SEASON - 1, "All": 0}[span]
    r = E.rolling(log, w)
    r = r[r.season >= lo] if len(r) else r
    if r.empty:
        st.info("No starts in this span.")
        return
    G = gg()
    gs = G[(G.season >= lo) & G.starter]
    lg_sv = float(gs.saves.sum() / gs.shots_against.sum())
    sv = alt.Chart(r).mark_line(color=BLUE).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("roll_sv_pct:Q", title=f"Save %, rolling {w} starts", scale=alt.Scale(zero=False), axis=alt.Axis(format=".3f")),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("opp:N", title="Opp"), alt.Tooltip("roll_sv_pct:Q", format=".3f", title="Rolling SV%")])
    lgr = alt.Chart(pd.DataFrame({"y": [lg_sv], "t": [f"League {lg_sv:.3f}"]})).mark_rule(color=RULE).encode(y="y:Q", tooltip="t:N")
    chart((lgr + sv), "Save % trend · gray line = league average", 230)
    c = st.columns(2, gap="large")
    pts = alt.Chart(r).mark_circle(color=ORANGE, opacity=.25, size=24).encode(
        x=alt.X("date:T", title=None), y=alt.Y("shots_against:Q", title="Shots against"),
        tooltip=[alt.Tooltip("date:T"), "opp", "shots_against"])
    sa = alt.Chart(r).mark_line(color=ORANGE).encode(x="date:T", y="roll_sa:Q")
    chart((pts + sa), f"Workload · dots = starts, line = rolling {w}", 220, where=c[0])
    if "gsax" in r:
        cum = r.assign(cum=r.gsax.cumsum())
        ar = alt.Chart(cum).mark_line(color=BLUE).encode(
            x=alt.X("date:T", title=None), y=alt.Y("cum:Q", title="Goals saved above expected"),
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("cum:Q", format="+.1f", title="Cumulative GSAx")])
        z = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=RULE2).encode(y="y:Q")
        chart((z + ar), "Cumulative GSAx over the span", 220, where=c[1])
    note("Form is context. Research on this model found recent form adds almost nothing beyond the career-weighted talent "
         "estimate, so the projection doesn't chase streaks; use a scenario on the Matchup page if you disagree.")


def _goalie_log(log: pd.DataFrame, starts: pd.DataFrame, tonight):
    if starts.empty:
        st.info("No NHL starts since 2021-22.")
        return
    c = st.columns([2, 4.5, 1.5])
    n = c[0].segmented_control("Starts", [10, 20, 40, 82], default=20, key="g_n") or 20
    stat = c[1].segmented_control("Stat", ["Saves", "Shots against", "Goals against", "Save %", "GSAx"], default="Saves", key="g_stat") or "Saves"
    col = {"Saves": "saves", "Shots against": "shots_against", "Goals against": "goals_against", "Save %": "sv_pct", "GSAx": "gsax"}[stat]
    if col not in starts:
        st.info("GSAx arrives with the next data refresh.")
        return
    proj = None
    if tonight:
        g = tonight[1]
        proj = {"saves": g["mean"], "shots_against": g["shots_faced"], "goals_against": g["goals_against"], "sv_pct": g["exp_sv_pct"]}.get(col)
    default = {"saves": fair_line(tonight[1]["pmf"]) if tonight else float(round(starts.saves.tail(20).median()) + 0.5),
               "shots_against": float(round(starts.shots_against.tail(20).median()) + 0.5), "goals_against": 2.5, "sv_pct": 0.900, "gsax": 0.0}[col]
    line = c[2].number_input("Line", value=float(default), step=0.005 if col == "sv_pct" else 0.5, key=f"gl_line_{col}",
                             format="%.3f" if col == "sv_pct" else "%.1f")
    lg = starts.tail(n).copy()
    lg["game"] = lg.date.dt.strftime("%m-%d") + np.where(lg.is_home, " v ", " @ ") + lg.opp
    lg["Result"] = np.where(lg[col] > line, "Over", "Under")
    bars = alt.Chart(lg).mark_bar(width={"band": 0.72}).encode(
        x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-50, labelFontSize=10)),
        y=alt.Y(f"{col}:Q", title=stat, scale=alt.Scale(zero=col != "sv_pct")),
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Over", "Under"], range=[BLUE, MUTE]), legend=alt.Legend(title=None)),
        tooltip=[alt.Tooltip("game:N", title="Game"), alt.Tooltip("shots_against:Q", title="Shots"), alt.Tooltip("saves:Q", title="Saves"),
                 alt.Tooltip("goals_against:Q", title="GA"), alt.Tooltip("sv_pct:Q", format=".3f", title="SV%")])
    layers = bars + alt.Chart(pd.DataFrame({"y": [line]})).mark_rule(color=RULE, strokeWidth=1.4).encode(y="y:Q")
    if proj is not None:
        layers += alt.Chart(pd.DataFrame({"y": [proj], "t": [f"Tonight {proj:.2f}"]})).mark_rule(color=ORANGE, strokeWidth=2).encode(
            y="y:Q", tooltip="t:N")
    st.altair_chart(layers.properties(height=280), width="stretch")
    note(f'Over {line:g} in <b>{(lg[col] > line).mean():.0%}</b> of his last {len(lg)} starts. Black line = the line'
         + (f'; orange line = tonight\'s projection ({proj:.2f})' if proj is not None else '') + '.')
    show = log.tail(40).iloc[::-1]
    table(pd.DataFrame({
        "Date": show.date.dt.strftime("%Y-%m-%d"), "Team": show.team, "Opp": np.where(show.is_home, "vs ", "@ ") + show.opp,
        "Role": np.where(show.starter, "Start", "Relief"), "TOI": show.toi / 60, "SA": show.shots_against, "SV": show.saves,
        "GA": show.goals_against, "SV%": show.sv_pct, "GSAx": show.gsax if "gsax" in show else np.nan, "Dec": show.decision}),
        hide_index=True, width="stretch", height=420,
        column_config={"TOI": NUM(format="%.1f"), "SV%": NUM(format="%.3f"), "GSAx": NUM(format="%+.2f")})
    st.download_button("Download game log", log.iloc[::-1].to_csv(index=False).encode(), "goalie_log.csv", "text/csv")


def _goalie_vs_opp(G, starts, tonight):
    if starts.empty:
        st.info("No starts.")
        return
    agg = starts.groupby("opp").agg(GP=("game_id", "size"), SA=("shots_against", "mean"), SV=("saves", "mean"),
                                    GA=("goals_against", "mean"), sv=("saves", "sum"), sa=("shots_against", "sum"))
    agg["SV%"] = agg.sv / agg.sa
    base = E.summary(starts)
    agg["SV vs his avg"] = agg.SV - base["SV/gm"]
    eff = E.opponent_effect(G, None, C.CURRENT_SEASON - 1)
    agg["Opp effect, all goalies"] = eff["Saves +/-"].reindex(agg.index)
    agg = agg.drop(columns=["sv", "sa"]).sort_values("GP", ascending=False)
    agg.index.name = "Opponent"
    opp = tonight[0]["opp"] if tonight else None
    if opp:
        bits = [f"**Tonight: {opp}.**"]
        bits.append(f"{int(agg.loc[opp, 'GP'])} career starts, {agg.loc[opp, 'SV']:.1f} saves per start, {agg.loc[opp, 'SV%']:.3f}."
                    if opp in agg.index else "No career starts against them.")
        if opp in eff.index:
            bits.append(f"Across all starters since {season_label(C.CURRENT_SEASON - 1)}, {opp} means "
                        f"{eff.loc[opp, 'Saves +/-']:+.1f} saves vs the goalies' own averages.")
        st.markdown(" ".join(bits))
    table(agg, width="stretch", height=min(36 * (len(agg) + 1) + 4, 700), column_config={
        "SA": NUM(format="%.1f"), "SV": NUM(format="%.1f"), "GA": NUM(format="%.2f"), "SV%": NUM(format="%.3f"),
        "SV vs his avg": NUM(format="%+.1f"),
        "Opp effect, all goalies": NUM(format="%+.1f", help="Saves +/- for every starter vs that team, since last season")})
    note("Head-to-head samples are small (often 2–6 starts). The pooled 'opponent effect' column is more reliable than his "
         "personal record against a team.")


def _goalie_lines(starts, cur, tonight):
    if starts.empty:
        st.info("No starts.")
        return
    pmf = np.asarray(tonight[1]["pmf"]) if tonight else None
    mid = int(round(tonight[1]["median"])) if tonight else int(starts.saves.tail(20).median())
    wins = [("Last 5", starts.tail(5)), ("Last 10", starts.tail(10)), ("Last 20", starts.tail(20)), ("This season", cur), ("Career", starts)]
    rr = []
    for ln in [x + 0.5 for x in range(mid - 6, mid + 6)]:
        row = {"Line": f"o{ln:g}"}
        if pmf is not None:
            row["Model"] = E.prob_over(pmf, ln) * 100
            row["Fair over"] = american(E.prob_over(pmf, ln))
        for w, d in wins:
            row[w] = (d.saves > ln).mean() * 100 if len(d) else np.nan
        rr.append(row)
    hr = pd.DataFrame(rr)
    cfg = {c: pct_col() for c in hr.columns if c not in ("Line", "Fair over")}
    cfg["Line"] = st.column_config.TextColumn("Line")
    table(hr, hide_index=True, width="stretch", height=36 * (len(hr) + 1) + 4, column_config=cfg)
    note("Hit rates count his starts only. Model = tonight's projection if he starts. Sample sizes: "
         + " · ".join(f"{w} {len(d)}" for w, d in wins) + ".")


# ================================================================ page: Teams

def page_teams():
    need_data()
    day = sidebar()
    G, T = gg(), tg()
    header("Team profile", "Goalie usage and rotation, the team's shot profile, and what it does to the goalies it faces.")
    teams = sorted(G[G.season == C.CURRENT_SEASON].team.unique())
    tonight_teams = sorted({r["team"] for r in get_slate(day)})
    if st.session_state.get("team_pick") not in teams:
        st.session_state.team_pick = tonight_teams[0] if tonight_teams else teams[0]
    team = st.selectbox("Team", teams, key="team_pick", format_func=lambda t: t + ("  · plays tonight" if t in tonight_teams else ""))
    tabs = st.tabs(["Goalie usage", "Shot profile", "Against opposing goalies"])
    with tabs[0]:
        u = E.team_goalie_usage(G, team, C.CURRENT_SEASON)
        if len(u):
            table(u.assign(Share=u.Share * 100).drop(columns=["goalie"]), hide_index=True, width="stretch", column_config={
                "Share": pct_col("Share of starts"), "Last start": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "SV%": NUM(format="%.3f"), "Last 5 starts SV%": NUM(format="%.3f"), "SV/gm": NUM(format="%.1f")})
        rs = E.recent_team_starts(G, team, 20, before=day)
        if len(rs):
            rs = rs.assign(game=rs.date.dt.strftime("%m-%d") + np.where(rs.is_home, " v ", " @ ") + rs.opp)
            order = rs.name.value_counts().index.tolist()
            dom = order[:3]
            rs["Goalie"] = np.where(rs.name.isin(dom), rs.name, "Other")
            doms = dom + (["Other"] if (rs.Goalie == "Other").any() else [])
            ch = alt.Chart(rs).mark_square(size=230).encode(
                x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-50, labelFontSize=10)),
                y=alt.Y("Goalie:N", title=None, sort=doms),
                color=alt.Color("Goalie:N", scale=alt.Scale(domain=doms, range=[BLUE, ORANGE, AQUA][:len(dom)] + [MUTE] * (len(doms) - len(dom))), legend=None),
                tooltip=[alt.Tooltip("game:N", title="Game"), alt.Tooltip("name:N", title="Goalie"), "shots_against", "saves", "goals_against", "decision"])
            chart(ch, "Rotation · last 20 starts", 38 * len(doms) + 60)
        rost = state()["rosters"].get(team)
        if rost is not None:
            gl = rost[rost.pos == "G"]
            un = {g["goalie"] for g in saves()["rosters"].get(team, []) if g.get("unlisted")}
            st.markdown("###### Goalies the tool can project")
            table(pd.DataFrame({"Goalie": gl.name, "#": gl.number, "NHL roster list": [
                "Not listed (IR or AHL) · counts only if Daily Faceoff or an override names him" if int(p) in un else "Listed"
                for p in gl.player]}), hide_index=True, width="stretch")
    with tabs[1]:
        prof = E.team_profile(T, team, C.CURRENT_SEASON) if len(T) else pd.DataFrame()
        if prof.empty:
            st.info("No games this season.")
        else:
            lt = E.league_team_table(T, C.CURRENT_SEASON)
            n10 = E.league_team_table(T, C.CURRENT_SEASON, 10)
            lg, me, me10 = lt.mean(), lt.loc[team], n10.loc[team]
            rk = lambda c_, asc: int(lt[c_].rank(ascending=asc, method="min")[team])
            kpis([("Shots for / game", f"{me.SF:.1f}", f"#{rk('SF', False)} in NHL · last 10: {me10.SF:.1f}"),
                  ("Shots against / game", f"{me.SA:.1f}", f"#{rk('SA', True)} fewest · last 10: {me10.SA:.1f}"),
                  ("Attempts against / game", f"{me.CA:.1f}", f"league {lg.CA:.1f} · last 10: {me10.CA:.1f}"),
                  ("xG against / game", f"{me.xGA:.2f}", f"league {lg.xGA:.2f} · last 10: {me10.xGA:.2f}"),
                  ("Goals against / game", f"{me.GA:.2f}", f"league {lg.GA:.2f}")])
            metric = st.segmented_control("Metric", ["Shots on goal", "Shot attempts", "Expected goals"], default="Shots on goal", key="tp_m") or "Shots on goal"
            f_, a_ = {"Shots on goal": ("sog", "sog_against"), "Shot attempts": ("cf", "ca"), "Expected goals": ("xgf", "xga")}[metric]
            d = prof[["date", "opp", f_, a_]].rename(columns={f_: "For", a_: "Against"})
            for c_ in ("For", "Against"):
                d[c_] = d[c_].rolling(10, min_periods=3).mean()
            long = d.melt(id_vars=["date", "opp"], value_vars=["For", "Against"], var_name="Series", value_name="v").dropna()
            ch = alt.Chart(long).mark_line().encode(
                x=alt.X("date:T", title=None), y=alt.Y("v:Q", title=f"{metric} per game, rolling 10", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["For", "Against"], range=[BLUE, ORANGE]), legend=alt.Legend(title=None)),
                tooltip=[alt.Tooltip("date:T"), "Series", alt.Tooltip("v:Q", format=".2f")])
            lgl = alt.Chart(pd.DataFrame({"y": [float(lg[{"sog": "SF", "cf": "CF", "xgf": "xGF"}[f_]])], "t": ["League average"]})).mark_rule(
                color=RULE).encode(y="y:Q", tooltip="t:N")
            chart((lgl + ch), f"{team} {metric.lower()} for and against · gray = league", 260)
            with st.expander("League table · per game, this season"):
                table(lt.sort_values("SA"), width="stretch", height=420, column_config={
                    **{c_: NUM(format="%.1f") for c_ in ("SF", "SA", "CF", "CA")}, **{c_: NUM(format="%.2f") for c_ in ("xGF", "xGA", "GF", "GA")}})
    with tabs[2]:
        eff = E.opponent_effect(G, None, C.CURRENT_SEASON - 1)
        if team in eff.index:
            e = eff.loc[team]
            kpis([("Shots vs goalies' usual", f"{e['Shots +/-']:+.1f}", f"{int(e.GP)} starts since {season_label(C.CURRENT_SEASON - 1)}"),
                  ("Saves vs usual", f"{e['Saves +/-']:+.1f}", "positive = pushes saves up"),
                  ("Goals vs usual", f"{e['GA +/-']:+.2f}", "per start"), ("SV% vs usual", f"{e['SV% +/-']:+.3f}", "negative = finishers")])
        vs = G[(G.opp == team) & G.starter & (G.season >= C.CURRENT_SEASON - 1) & (G.date < pd.Timestamp(day))].sort_values("date", ascending=False)
        st.markdown(f"###### Goalies who started against {team}")
        table(pd.DataFrame({"Date": vs.date.dt.strftime("%Y-%m-%d"), "Goalie": vs.name, "Team": vs.team, "SA": vs.shots_against,
                                   "SV": vs.saves, "GA": vs.goals_against, "SV%": vs.sv_pct}).head(40),
                     hide_index=True, width="stretch", height=420, column_config={"SV%": NUM(format="%.3f")})


# ================================================================ page: League

def page_league():
    need_data()
    sidebar()
    G = gg()
    header("League", "Goalie leaderboards and how each opponent changes what goalies face.")
    tabs = st.tabs(["Goalie leaderboard", "Opponent effects"])
    with tabs[0]:
        c = st.columns([2, 2, 5])
        season = c[0].selectbox("Season", [C.CURRENT_SEASON, C.CURRENT_SEASON - 1, C.CURRENT_SEASON - 2], format_func=season_label, key="lb_s")
        mn = c[1].number_input("Minimum starts", 1, 60, 5, key="lb_min")
        lb = E.leaderboard(G, season, mn)
        if lb.empty:
            st.info("No starts.")
        else:
            lb = lb.drop(columns=["GAA-ish"], errors="ignore").assign(**{"Quality starts %": lambda d: d["Quality starts %"] * 100})
            table(lb, width="stretch", hide_index=True, height=560, column_config={
                "SA/gm": NUM(format="%.1f"), "SV/gm": NUM(format="%.1f"), "SV%": NUM(format="%.3f"), "GSAx": NUM(format="%+.1f"),
                "GSAx/60": NUM(format="%+.2f"), "Quality starts %": pct_col(help="Starts with a save % of .900 or better")})
            if "GSAx" in lb:
                ch = alt.Chart(lb).mark_circle(size=70, color=BLUE, opacity=.8).encode(
                    x=alt.X("SA/gm:Q", title="Shots against per game", scale=alt.Scale(zero=False)),
                    y=alt.Y("GSAx/60:Q", title="GSAx per 60"),
                    tooltip=["Goalie", "Team", "Starts", alt.Tooltip("SV%:Q", format=".3f"), alt.Tooltip("GSAx:Q", format="+.1f")])
                z = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=RULE2).encode(y="y:Q")
                chart((z + ch), "Workload vs quality · above the line = saving more than expected", 320)
    with tabs[1]:
        since = st.segmented_control("Since", [C.CURRENT_SEASON, C.CURRENT_SEASON - 1, C.CURRENT_SEASON - 2], format_func=season_label,
                                     default=C.CURRENT_SEASON - 1, key="oe_since") or C.CURRENT_SEASON - 1
        eff = E.opponent_effect(G, None, since)
        note("Starters' numbers against each team minus those same goalies' averages that season: the opponent's effect, not "
             "the goalies'. Orange = the team pushes goalies' saves up (volume shooters); blue = fewer saves.")
        ch = eff.reset_index()
        ch["Direction"] = np.where(ch["Saves +/-"] >= 0, "More saves", "Fewer saves")
        bars = alt.Chart(ch).mark_bar(height=12, cornerRadius=3).encode(
            y=alt.Y("Opponent:N", sort="-x", title=None), x=alt.X("Saves +/-:Q", title="Saves vs the goalies' own average"),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["More saves", "Fewer saves"], range=[ORANGE, BLUE]), legend=alt.Legend(title=None)),
            tooltip=["Opponent", alt.Tooltip("Saves +/-:Q", format="+.2f"), alt.Tooltip("Shots +/-:Q", format="+.2f"),
                     alt.Tooltip("SV% +/-:Q", format="+.3f"), "GP"])
        c = st.columns([3, 4], gap="large")
        c[0].altair_chart(bars.properties(height=20 * len(ch) + 40), width="stretch")
        with c[1]:
            table(eff, width="stretch", height=20 * len(ch) + 80, column_config={
            "GP": NUM(format="%d"), "Shots vs": NUM(format="%.1f"), "Saves vs": NUM(format="%.1f"),
            "Shots +/-": NUM(format="%+.1f"), "Saves +/-": NUM(format="%+.1f"), "GA vs": NUM(format="%.2f"), "GA +/-": NUM(format="%+.2f"),
            "SV% vs": NUM(format="%.3f"), "SV% +/-": NUM(format="%+.3f")})


# ================================================================ page: Overrides

def _adj_text(a: E.Adjust) -> str:
    bits = [f"shots {a.shots_set:.1f}" if a.shots_set else (f"shots ×{a.shots_mult:.2f}" if a.shots_mult != 1 else ""),
            f"SV% {a.sv_pct_set:.3f}" if a.sv_pct_set else "", f"shot quality ×{a.xg_mult:.2f}" if a.xg_mult != 1 else "",
            f"form {a.talent_add * 100:+.1f} pts" if a.talent_add else "", "no pull risk" if not a.pull else "",
            f"range ×{a.dispersion_mult:.2f}" if a.dispersion_mult != 1 else "",
            f"attempts ×{a.attempts_mult:.2f}" if a.attempts_mult != 1 else "",
            f"blocks {a.block_rate:.0%}" if a.block_rate is not None else "", f"misses {a.miss_rate:.0%}" if a.miss_rate is not None else ""]
    return " · ".join(x for x in bits if x) or "no change"


def page_overrides():
    need_data()
    day = sidebar()
    s, S = state(), saves()
    header("Overrides", "Pin starters and manage saved scenarios for this slate. A pinned starter is shared with the skater "
                        "tool (Lines & goalies); a saved scenario affects this tool only.")
    deps, adj = deployments(day), adjustments(day)
    nm = names()
    games = s["games"][s["games"].date == day]
    probs = E.starters(S, day, deps)
    is_pin = lambda d: d.get("source") == "manual override" and d.get("goalie_pinned", True)
    pinned = sum(1 for t in deps if is_pin(deps[t]))
    kpis([("Pinned starters", f"{pinned}", "manual overrides on this slate"), ("Saved scenarios", f"{len(adj)}", "team-games"),
          ("Saved to", "Shared gist" if store.backend() == "gist" else "Local file", "seen by everyone using this deployment")])
    if pinned or adj:
        if st.button("Clear all pins and scenarios on this slate"):
            for t in [t for t in deps if deps[t].get("source") == "manual override"]:
                live.save_override(day, t, None)   # pins and saved lineups
            for t in adj:
                live.save_goalie_adjustment(day, t, None)
            refresh_all(); st.rerun()
    for g in games.itertuples():
        with st.container(border=True):
            st.markdown(f"**{g.away} @ {g.home}** · {local_time(g.start_utc)}")
            cols = st.columns(2, gap="large")
            for c, team in zip(cols, (g.away, g.home)):
                d = deps.get(team, {})
                cand = probs[(probs.game_id == g.game_id) & (probs.team == team)].sort_values("p", ascending=False)
                opts = cand.goalie.astype(int).tolist()
                rg = s["rosters"].get(team)
                if rg is not None:
                    opts += [int(p) for p in rg[rg.pos == "G"].player if int(p) not in opts]
                with c:
                    if not opts:
                        st.caption(f"{team}: no goalies found")
                        continue
                    cur, is_ovr = d.get("goalie"), is_pin(d)
                    has_lineup = d.get("source") == "manual override"
                    pr = dict(zip(cand.goalie.astype(int), cand.p))
                    top = cand.iloc[0] if len(cand) else None
                    lab = {o: f"{nm.get(o, o)}" + (f" · {pr[o]:.0%}" if o in pr else " · not a candidate") for o in opts}
                    st.markdown(f"{team} · projected: **{nm.get(int(top.goalie), top.name) if top is not None else '—'}**"
                                f"{badge(top.status) if top is not None else ''}", unsafe_allow_html=True)
                    k = f"ovr_{g.game_id}_{team}"
                    cc = st.columns([3, 1, 1])
                    pick = cc[0].selectbox("Starter", opts, index=opts.index(cur) if cur in opts else 0, format_func=lab.get, key=k,
                                           label_visibility="collapsed")
                    if cc[1].button("Pin", key=k + "_pin", type="primary", width="stretch", help="Make him the starter (100%)"):
                        live.save_override(day, team, {"skaters": d.get("skaters", {}), "goalie": int(pick), "goalie_pinned": True,
                                                       "lineup_saved": has_lineup and d.get("lineup_saved", True),
                                                       "backup": next((o for o in opts if o != pick), None)})
                        refresh_all(); st.toast(f"{team}: {nm.get(pick, pick)} pinned"); st.rerun()
                    if is_ovr and cc[2].button("Unpin", key=k + "_clr", width="stretch"):
                        if d.get("lineup_saved", True):   # keep a saved lineup; only release the goalie
                            live.save_override(day, team, {**d, "goalie_pinned": False})
                        else:
                            live.save_override(day, team, None)
                        refresh_all(); st.rerun()
                    if has_lineup and d.get("lineup_saved", True):
                        st.markdown('<span class="badge b-ovr">Saved lineup</span> edit on Matchup → Lineups', unsafe_allow_html=True)
                    if team in adj:
                        st.markdown(f'<span class="badge b-adj">Scenario</span> {_adj_text(adj[team])}', unsafe_allow_html=True)
                        if st.button("Clear scenario", key=k + "_adjclr", type="tertiary"):
                            live.save_goalie_adjustment(day, team, None); refresh_all(); st.rerun()
    note("A pin changes only the starter: lines keep following Daily Faceoff unless you saved a lineup on Matchup → Lineups. "
         "Build scenarios (shots, attempts, blocks, misses, save %) on Matchup → Scenarios.")


# ================================================================ page: Model

def page_model():
    need_data()
    sidebar()
    header("How saves work" if EMBEDDED else "How it works", "What goes into each number, and how accurate it has been.")
    tabs = st.tabs(["Method", "Saves accuracy", "Starter accuracy"])
    with tabs[0]:
        c = st.columns(2, gap="large")
        c[0].markdown("""
##### 1 · Who starts
A conditional logit over each team's candidate goalies (the last 10 games' dressed goalies plus today's roster): share of
recent starts (follows him across trades), started last game × the team's repeat habit, back-to-backs, team rest days,
his rest, streaks, pulled last time, dressed last game, talent, and opponent / home for the #1. Goalies off the NHL's
roster list (IR, AHL) only count if Daily Faceoff or an override names them.

Daily Faceoff then moves the odds: **Confirmed** and **Likely** are close to certain (right 320 of 320 this season),
**Unconfirmed** multiplies the odds by 3. An override pins him.

##### 2 · Shots he faces
A Poisson GLM + gradient boosting blend over both teams' recent shot, attempt, xG and penalty rates (his defence vs their
offence), team quality (score effects), rest, rink counting bias and lineup changes, corrected online for league drift;
then blended 50/50 (in logs) with the opposing skaters' projected shots under tonight's lineup.
""")
        c[1].markdown("""
##### 3 · Goals
Expected goals per shot on goal for the matchup (what his defence allows × what their offence creates), minus his talent
(goals saved above expected per shot, career-weighted and shrunk toward the league for small samples), scaled by an
online league save-rate correction.

##### 4 · Saves
10,000 simulated games: shots ~ negative binomial; each a goal with that probability (slightly lower-quality shots in very
busy games, a score effect); a pull hazard after each goal by period; the backup takes the rest. Saves are his alone, as
books grade them. Ranges are the 10th–90th percentile.

##### Tested and left out
Recent form beyond talent, goalie-specific history against an opponent, referees, travel, and looking ahead to tomorrow's
game. A goalie's save % on any one night is mostly unpredictable, so most of the remaining error is irreducible.
""")
    with tabs[1]:
        bt = backtest()
        if bt.empty:
            st.info("The saves backtest isn't in this deployment yet; it arrives with the next refresh.")
        else:
            b = bt[(bt.game_type == 2) & bt.saves.notna() & bt.m_mean.notna()].copy()
            b["err"] = b.saves - b.m_mean
            b["in80"] = (b.saves >= b.m_p10) & (b.saves <= b.m_p90)
            kpis([("Saves MAE", f"{b.err.abs().mean():.2f}", "mean absolute error, all seasons"),
                  ("Bias", f"{b.err.mean():+.2f}", "actual − projected"), ("Inside 80% range", f"{b.in80.mean():.0%}", "target ≈ 80%"),
                  ("Starts graded", f"{len(b):,}", "walk-forward, never in-sample")])
            by = b.groupby("season").agg(Starts=("err", "size"), MAE=("err", lambda e: e.abs().mean()), Bias=("err", "mean"),
                                         Inside=("in80", "mean"))
            by.index = [season_label(y) for y in by.index]
            table(by.assign(Inside=by.Inside * 100), width="stretch", column_config={
                "MAE": NUM(format="%.2f"), "Bias": NUM(format="%+.2f"), "Inside": NUM("Inside 80% range", format="%.0f%%")})
            b["bin"] = pd.qcut(b.m_mean, 8, duplicates="drop")
            cal = b.groupby("bin", observed=True).agg(Projected=("m_mean", "mean"), Actual=("saves", "mean"), n=("err", "size")).reset_index(drop=True)
            lo_, hi_ = float(cal[["Projected", "Actual"]].min().min()) - 1, float(cal[["Projected", "Actual"]].max().max()) + 1
            ch = alt.Chart(cal).mark_line(point=alt.OverlayMarkDef(size=60), color=BLUE).encode(
                x=alt.X("Projected:Q", scale=alt.Scale(domain=[lo_, hi_]), title="Projected saves (octile average)"),
                y=alt.Y("Actual:Q", scale=alt.Scale(domain=[lo_, hi_]), title="Actual saves"),
                tooltip=[alt.Tooltip("Projected:Q", format=".1f"), alt.Tooltip("Actual:Q", format=".1f"), "n"])
            diag = alt.Chart(pd.DataFrame({"x": [lo_, hi_]})).mark_line(color=RULE2).encode(x="x:Q", y="x:Q")
            chart((diag + ch), "Calibration · gray diagonal = perfect", 300)
            note("Error includes pulled starts (about 6% of starts, ~13 saves short each). Finished starts land above the mean; "
                 "that's the pull risk the mean prices in. 'If he plays 60' on the Matchup page shows the finished-game number.")
    with tabs[2]:
        p = C.ROOT / "research" / "_cache" / "starter_wf_tg.parquet"
        if not p.exists():
            st.info("The starter-model evaluation runs locally (research/starter_study.py) and isn't in this deployment.")
        else:
            tgx = pd.read_parquet(p)
            r = tgx[tgx.gtype == "reg"]
            by = r.groupby("season").agg(Games=("hit", "size"), Accuracy=("hit", "mean"), Pick=("p_pick", "mean"))
            by.index = [season_label(y) for y in by.index]
            kpis([("Pick accuracy", f"{r.hit.mean():.1%}", "model alone, before Daily Faceoff"),
                  ("With Daily Faceoff", "Confirmed/Likely 100%", "320 of 320 this season")])
            table(by.assign(Accuracy=by.Accuracy * 100, Pick=by.Pick * 100), width="stretch", column_config={
                "Accuracy": NUM(format="%.1f%%"), "Pick": NUM("Avg pick probability", format="%.1f%%")})
            cal = r.assign(bin=pd.cut(r.p_pick, [0, .5, .6, .7, .8, .9, 1.0])).groupby("bin", observed=True).agg(
                n=("hit", "size"), Predicted=("p_pick", "mean"), Actual=("hit", "mean")).reset_index()
            cal["bin"] = cal.bin.astype(str)
            ch = alt.Chart(cal).mark_line(point=alt.OverlayMarkDef(size=60), color=BLUE).encode(
                x=alt.X("Predicted:Q", scale=alt.Scale(domain=[0.4, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Actual:Q", scale=alt.Scale(domain=[0.4, 1]), axis=alt.Axis(format="%")), tooltip=["bin", "n"])
            diag = alt.Chart(pd.DataFrame({"x": [0.4, 1]})).mark_line(color=RULE2).encode(x="x:Q", y="x:Q")
            chart((diag + ch), "Starter calibration · gray diagonal = perfect", 280)


# ================================================================ navigation

PAGE_OBJ: dict = {}   # filled by whoever runs the navigation (below, or app.py when embedded)
PAGES = [("tonight", page_tonight, "Tonight", "🏒"), ("matchup", page_matchup, "Matchup", "⚔️"),
         ("overrides", page_overrides, "Overrides", "📌"), ("goalie", page_goalie, "Goalie profile", "🥅"),
         ("teams", page_teams, "Team profile", "🏟️"), ("league", page_league, "League", "📊"),
         ("model", page_model, "How it works", "ℹ️")]
if not EMBEDDED:
    _start = os.environ.get("APP_PAGE", "tonight")  # headless tests pick the page to open
    PAGE_OBJ.update({k: st.Page(f, title=t, icon=i, url_path=k, default=_start == k) for k, f, t, i in PAGES})
    st.navigation({"Slate": [PAGE_OBJ[k] for k in ("tonight", "matchup", "overrides")],
                   "Research": [PAGE_OBJ[k] for k in ("goalie", "teams", "league")],
                   "About": [PAGE_OBJ["model"]]}).run()
